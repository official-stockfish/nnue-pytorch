import operator
import struct
from collections.abc import Sequence
from dataclasses import replace
from functools import reduce
from typing import BinaryIO, Literal

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from ..config import ModelConfig
from ..model import NNUEModel
from ..modules.stack_table import table_to_str
from .huffman import HUFFMAN_MAGIC, encode_huffman, read_huffman


def ascii_hist(name, x, bins=7):
    start, end = int(x.min()), int(x.max())
    if start >= end - bins:
        start -= (bins + 1) // 2
        end += bins // 2
    edges = np.linspace(start, end + 1, bins + 1).astype(int)
    edges = np.unique(edges)
    N, X = np.histogram(x, bins=edges)
    width = 50
    nmax = N.max()

    print(name)
    for xi, n in zip(X, N):
        bar = "#" * int(n * 1.0 * width / nmax)
        xi = f"{xi: <8.4g}".ljust(10)
        print(f"{xi}| {bar}")


def get_histogram_callback(hist_title: str, verbose: bool):
    if not verbose:
        return None

    def histogram_callback(
        hist_subtitle: str,
        values: torch.Tensor,
    ):
        total_elements = values.numel()
        hist_desc = [hist_title, hist_subtitle]
        hist_desc = " ".join(filter(None, hist_desc))

        if total_elements == 0:
            print(f"Layer '{hist_desc}' is empty.")
            return

        print("-" * 15)

        min_value = values.min().item()
        num_argmin = int((values == min_value).sum().item())
        max_value = values.max().item()
        num_argmax = int((values == max_value).sum().item())

        ascii_hist(f"{hist_desc}: ", values.detach().cpu().numpy())
        print(f"Number of elements: {total_elements}")
        print(f"Minimum value in layer is {min_value}, occurring {num_argmin} times.")
        print(f"Maximum value in layer is {max_value}, occurring {num_argmax} times.")
        print("-" * 15)

    return histogram_callback


# hardcoded for now
VERSION = 0x4ED1BEF8

STACK_TABLE_HASH = 0x5A7AB1E5
DEFAULT_DESCRIPTION = "Network trained with the https://github.com/official-stockfish/nnue-pytorch trainer."


class BufferExporter:
    """The default exporter — an in-memory buffer."""

    def __init__(self):
        self.buf = bytearray()

    def extend(self, data) -> None:
        self.buf.extend(data)


class CountingExporter:
    """A counting exporter — tallies the bytes written without producing output."""

    def __init__(self):
        self.size = 0

    def extend(self, data) -> None:
        self.size += len(data)


class NNUEWriter:
    """
    All values are stored in little endian.
    """

    def __init__(
        self,
        model: NNUEModel,
        description: str | None = None,
        verbose: bool = False,
        exporter: BufferExporter | CountingExporter | None = None,
        compression: Literal["none", "huffman"] = "none",
    ):
        if description is None:
            description = DEFAULT_DESCRIPTION

        self.verbose = verbose

        if exporter is None:
            exporter = BufferExporter()
        self.exporter = exporter

        fc_hash = self.fc_hash(model)
        layer_stacks = model.layer_stacks

        # 1. Plaintext header
        self.write_header(model, fc_hash ^ STACK_TABLE_HASH, description)

        self.int32(STACK_TABLE_HASH)
        self.int32(layer_stacks.raw_count)
        self.int32(layer_stacks.count)
        self.exporter.extend(
            struct.pack(
                f"<{layer_stacks.raw_count}H", *layer_stacks.stack_fallback.tolist()
            )
        )

        # 2. Payload (Feature Transformer + Layer Stacks)
        self.int32(model.feature_hash ^ (model.L1 * 2))  # Feature transformer hash
        self.write_feature_transformer(model, compression == "huffman")
        for bucket, (l1, l2, output) in enumerate(
            layer_stacks.get_coalesced_layer_stacks()
        ):
            self.int32(fc_hash)  # FC layers hash
            self.write_fc_layer(
                model, l1, layer_stacks.l1.layer_key, f"bucket {bucket}"
            )
            self.write_fc_layer(
                model, l2, layer_stacks.l2.layer_key, f"bucket {bucket}"
            )
            self.write_fc_layer(
                model, output, layer_stacks.output.layer_key, f"bucket {bucket}"
            )

    @property
    def buf(self) -> bytearray:
        """The default exporter's in-memory buffer (kept for compatibility)."""
        return self.exporter.buf

    @staticmethod
    def fc_hash(model: NNUEModel) -> int:
        # InputSlice hash
        prev_hash = 0xEC42E90D
        prev_hash ^= model.L1 * 2

        # Fully connected layers
        layers = [
            model.layer_stacks.l1.linear,
            model.layer_stacks.l2.linear,
            model.layer_stacks.output.linear,
        ]
        for layer in layers:
            layer_hash = 0xCC03DAE4
            layer_hash += layer.out_features // model.num_ls_buckets
            layer_hash ^= prev_hash >> 1
            layer_hash ^= (prev_hash << 31) & 0xFFFFFFFF
            if layer.out_features // model.num_ls_buckets != 1:
                # Clipped ReLU hash
                layer_hash = (layer_hash + 0x538D24C7) & 0xFFFFFFFF
            prev_hash = layer_hash
        return layer_hash

    def write_header(self, model: NNUEModel, fc_hash: int, description: str) -> None:
        self.int32(VERSION)  # version
        self.int32(fc_hash ^ model.feature_hash ^ (model.L1 * 2))  # halfkp network hash
        encoded_description = description.encode("utf-8")
        self.int32(len(encoded_description))  # Network definition
        self.exporter.extend(encoded_description)

    def write_tensor(self, arr: torch.Tensor, huffman: bool = False) -> None:
        arr = arr.detach().flatten().cpu().numpy()
        if huffman:
            for chunk in encode_huffman(arr):
                self.exporter.extend(chunk)
        else:
            self.exporter.extend(arr.tobytes())

    def write_feature_transformer(
        self, model: NNUEModel, huffman: bool = False
    ) -> None:
        layer = model.input

        bias = layer.bias.data[: model.L1]

        # Get export weights (coalesced + remapped 12→11 piece types)
        weight = layer.get_export_weights()

        # biases are exported as i16s
        biases = model.quantization.quantize_feature_transformer_bias(
            bias, get_histogram_callback("", self.verbose)
        )

        self.write_tensor(biases, huffman)

        # Weights stored as [num_features][outputs]
        offset = 0
        for f in layer.features:
            n = f.NUM_REAL_FEATURES
            f_export_dtype = f.EXPORT_WEIGHT_DTYPE

            ft_histogram_callback = get_histogram_callback(f.FEATURE_NAME, self.verbose)
            segment_weight = weight[offset : offset + n]
            segment_weight = model.quantization.quantize_feature_transformer_weights(
                segment_weight, f_export_dtype, ft_histogram_callback
            )
            offset += n

            self.write_tensor(segment_weight, huffman)

    def write_fc_layer(
        self,
        model: NNUEModel,
        layer: nn.Linear,
        layer_key: str | None,
        desc: str,
    ) -> None:
        # FC layers are stored as int8 weights, and int32 biases
        bias = layer.bias.data
        weight = layer.weight.data

        if layer_key is None:
            raise RuntimeError("layer_key required for quantization.")

        bias, weight = model.quantization.quantize_fc_layer(
            bias, weight, layer_key, get_histogram_callback(desc, self.verbose)
        )

        # FC inputs are padded to 32 elements by spec.
        num_input = weight.shape[1]
        if num_input % 32 != 0:
            num_input += 32 - (num_input % 32)
            new_w = torch.zeros(weight.shape[0], num_input, dtype=torch.int8)
            new_w[:, : weight.shape[1]] = weight
            weight = new_w

        self.write_tensor(bias)
        # Weights stored as [outputs][inputs], so we can flatten
        self.write_tensor(weight)

    def int32(self, v: int) -> None:
        self.exporter.extend(struct.pack("<I", v))


class NNUEReader:
    def __init__(
        self,
        f: BinaryIO,
        feature_name: str,
        config: ModelConfig,
    ):
        self.f = f
        self.feature_name = feature_name

        header_hash = self.read_header()
        self.read_int32(STACK_TABLE_HASH)
        raw_count = self.read_int32()
        stored_count = self.read_int32()
        remap = list(struct.unpack(f"<{raw_count}H", self.f.read(2 * raw_count)))
        assert all(f < raw_count and remap[f] == f for f in remap), (
            "invalid layer-stack table"
        )
        assert sum(s == f for s, f in enumerate(remap)) == stored_count, (
            "layer-stack table count mismatch"
        )
        config = replace(config, ls_remap_table=table_to_str(remap))

        self.model = NNUEModel(feature_name, config)
        self.config = config
        fc_hash = NNUEWriter.fc_hash(self.model)
        ls = self.model.layer_stacks
        expected = (
            fc_hash ^ self.model.feature_hash ^ (config.L1 * 2) ^ STACK_TABLE_HASH
        )
        if header_hash != expected:
            raise ValueError(f"Expected: {expected:x}, got: {header_hash:x}")
        assert ls.count == stored_count and ls.raw_count == raw_count, (
            ls.count,
            stored_count,
        )
        self.read_int32(
            self.model.feature_hash ^ (self.config.L1 * 2)
        )  # Feature transformer hash
        self.model.zero_virtual_weights()

        self.read_feature_transformer(self.model.input)

        layers = [
            self.model.layer_stacks.l1,
            self.model.layer_stacks.l2,
            self.model.layer_stacks.output,
        ]
        num_ls_buckets = self.model.num_ls_buckets
        l_w_slices = [
            torch.chunk(layer.linear.weight.data, num_ls_buckets, dim=0)
            for layer in layers
        ]
        l_b_slices = [
            torch.chunk(layer.linear.bias.data, num_ls_buckets, dim=0)
            for layer in layers
        ]

        for b in range(num_ls_buckets):
            self.read_int32(fc_hash)  # FC layers hash
            for layer_idx in range(len(layers)):
                self.read_fc_layer(
                    l_w_slices[layer_idx][b],
                    l_b_slices[layer_idx][b],
                    layers[layer_idx].layer_key,
                )

    def read_header(self) -> int:
        self.read_int32(VERSION)  # version
        header_hash = self.read_int32()
        desc_len = self.read_int32()
        self.description = self.f.read(desc_len).decode("utf-8")
        return header_hash

    def tensor(
        self, dtype: npt.DTypeLike, shape: Sequence[int], huffman: bool = False
    ) -> torch.Tensor:
        count = reduce(operator.mul, shape, 1)
        dtype = np.dtype(dtype)
        if huffman:
            d = read_huffman(self.f, dtype, count)
        else:
            num_bytes = count * dtype.itemsize
            raw = self.f.read(num_bytes)
            if len(raw) != num_bytes:
                raise EOFError(
                    f"Unexpected end of file: expected {num_bytes} bytes, "
                    f"got {len(raw)}"
                )
            d = np.frombuffer(raw, dtype=dtype)
        d = torch.from_numpy(d.astype(np.float32))
        d = d.reshape(shape)
        return d

    def read_feature_transformer(self, layer) -> None:
        L1 = layer.num_outputs

        start = self.f.tell()
        huffman = self.f.read(len(HUFFMAN_MAGIC)) == HUFFMAN_MAGIC
        self.f.seek(start)

        bias = self.tensor(np.int16, [L1], huffman=huffman)
        segments = []

        for feature in layer.features:
            dtype = np.int8 if feature.EXPORT_WEIGHT_DTYPE == torch.int8 else np.int16
            s = self.tensor(dtype, [feature.NUM_REAL_FEATURES, L1], huffman)
            segments.append(s)

        weight = torch.cat(segments, dim=0)

        bias, weight = self.model.quantization.dequantize_feature_transformer(
            bias, weight
        )

        layer.bias.data = bias.to(torch.float32)
        layer.load_export_weights(weight.to(torch.float32))

    def read_fc_layer(
        self,
        layer_weight_t: torch.Tensor,
        layer_bias_t: torch.Tensor,
        layer_key: str,
    ) -> None:
        # FC inputs are padded to 32 elements by spec.
        non_padded_shape = layer_weight_t.shape
        padded_shape = (non_padded_shape[0], ((non_padded_shape[1] + 31) // 32) * 32)

        bias = self.tensor(np.int32, layer_bias_t.shape)
        weight = self.tensor(np.int8, padded_shape)

        bias, weight = self.model.quantization.dequantize_fc_layer(
            bias, weight, layer_key
        )

        layer_bias = bias.to(torch.float32)
        # Strip padding.
        layer_weight = weight[: non_padded_shape[0], : non_padded_shape[1]].to(
            torch.float32
        )

        layer_bias_t.data.copy_(layer_bias)
        layer_weight_t.data.copy_(layer_weight)

    def read_int32(self, expected: int | None = None) -> int:
        v = struct.unpack("<I", self.f.read(4))[0]
        if expected is not None and v != expected:
            raise ValueError(f"Expected: {expected:x}, got: {v:x}")
        return v
