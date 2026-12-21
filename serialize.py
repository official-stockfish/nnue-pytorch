import hashlib
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Annotated, Literal

import torch
import tyro
from tyro.conf import OmitArgPrefixes, Positional

try:
    from data_loader.config import DataloaderSkipConfig
except ImportError as e:
    print(f"Error importing DataloaderSkipConfig: {e}")
    DataloaderSkipConfig = None

import model as M
from model.utils.serialize import CountingExporter, NNUEWriter


@dataclass(frozen=True)
class SerializeConfig:
    # Flags and Options
    out_sha: bool = False
    """Ignore target file name and save as nn-<sha>.nnue. If target is a directory,
    the file is placed there; otherwise it goes to dirname(target) or CWD."""

    description: str | None = None
    """The description string to include in the network.
    Only works when serializing into a .nnue file."""

    compression: str | None = None
    """Compression method to use for FT weights and biases.
    Either 'none' (default) or 'huffman'. Only allowed when saving to .nnue."""

    ft_compression: str | None = None
    """Deprecated alias for compression."""

    histogram: bool = False
    """Print a histogram and min/max stats of the quantized values of every
    exported layer."""

    ft_perm: str | None = None
    """Path to a file that defines the permutation to use on the feature transformer."""

    ft_optimize: bool = False
    """Whether to perform full feature transformer optimization (ftperm.py)
    on the resulting network. This process is very time consuming."""

    ft_optimize_data: str | None = None
    """Path to the dataset to use for FT optimization."""

    ft_optimize_count: int = 10000
    """Number of positions to use for FT optimization."""

    use_cupy: Annotated[bool, tyro.conf.arg(name="cupy")] = True
    """Whether to run FT optimization on the resolved torch device.
    Disable this to force FT optimization to run on the CPU instead."""

    device: int | Literal["cpu", "mps"] = 0
    """Device to use for ft_optimize acceleration."""

    loader_num_workers: int = 4
    """Number of workers to use for data loading during FT optimization."""

    dataloader_config: OmitArgPrefixes[DataloaderSkipConfig] = field(
        default_factory=DataloaderSkipConfig
        if DataloaderSkipConfig is not None
        else lambda: None
    )


@dataclass(frozen=True)
class CliConfig:
    # Positional arguments
    source: Positional[str]
    """Source file (can be .ckpt, .pt or .nnue)"""

    target: Positional[str]
    """Target file (can be .pt or .nnue)"""
    serialize_config: OmitArgPrefixes[SerializeConfig] = field(
        default_factory=SerializeConfig
    )
    nnue_config: OmitArgPrefixes[M.NNUEConfig] = field(default_factory=M.NNUEConfig)


@dataclass(frozen=True)
class EstimateConfig:
    """The config for --estimate-size: the model config only (no source/target)."""

    nnue_config: OmitArgPrefixes[M.NNUEConfig] = field(default_factory=M.NNUEConfig)


def main():
    # --estimate-size: dry-run the NNUEWriter with a CountingExporter to print
    # the expected (uncompressed) .nnue size from the model config alone
    # (no source/target)
    if "--estimate-size" in sys.argv:
        sys.argv.remove("--estimate-size")
        args = tyro.cli(EstimateConfig)
        nnue_config = args.nnue_config

        nnue = M.NNUE(config=nnue_config)
        counting = CountingExporter()
        NNUEWriter(nnue.model, verbose=False, exporter=counting)
        print(
            f"Estimated .nnue size: {counting.size:,} bytes "
            f"({counting.size / 2**20:.1f} MiB)"
        )
        return

    args = tyro.cli(CliConfig)
    serialize_config = args.serialize_config
    nnue_config = args.nnue_config
    feature_name = nnue_config.features

    compression = (
        serialize_config.compression or serialize_config.ft_compression or "none"
    ).lower()
    if compression not in ("none", "huffman"):
        warnings.warn(
            f"Unsupported compression '{compression}'. Using uncompressed output.",
            UserWarning,
            stacklevel=2,
        )
        compression = "none"

    print(f"Converting {args.source} to {args.target}")

    # Treat --out-sha as targeting .nnue even if target doesn't end with .nnue
    target_is_nnue = serialize_config.out_sha or args.target.endswith(".nnue")

    model_description = serialize_config.description
    if args.source.endswith(".ckpt"):
        checkpoint = torch.load(
            args.source, map_location=torch.device("cpu"), weights_only=False
        )
        M.use_checkpoint_stack_table(nnue_config, checkpoint)
        nnue = M.NNUE(config=nnue_config)
        nnue.load_state_dict(checkpoint["state_dict"])
        nnue.eval()
    elif args.source.endswith(".pt"):
        nnue = torch.load(args.source, weights_only=False)
    elif args.source.endswith(".nnue"):
        with open(args.source, "rb") as f:
            reader = M.NNUEReader(
                f,
                feature_name,
                config=nnue_config.model_config,
            )
            nnue_config.model_config.ls_remap_table = reader.config.ls_remap_table
            nnue = M.NNUE(
                config=nnue_config,
            )
            nnue.model = reader.model
            if serialize_config.description is None:
                model_description = reader.description
    else:
        raise ValueError("Invalid network input format.")

    # Guarantee weights are clipped within valid range before export or optimization
    nnue.model.clip_weights(include_input=True)

    if serialize_config.ft_optimize and serialize_config.ft_perm is not None:
        raise ValueError("Options --ft_perm and --ft_optimize are mutually exclusive.")

    if serialize_config.ft_perm is not None and target_is_nnue:
        import ftperm

        if not args.source.endswith(".nnue"):
            nnue.model.input.coalesce()
            nnue.model.layer_stacks.coalesce_layer_stacks_inplace()

        ftperm.ft_permute(nnue.model, serialize_config.ft_perm)

    if serialize_config.ft_optimize and target_is_nnue:
        import ftperm

        if serialize_config.ft_optimize_data is None:
            raise ValueError(
                "Invalid dataset path for FT optimization. (--ft_optimize_data)"
            )
        if (
            serialize_config.ft_optimize_count is None
            or serialize_config.ft_optimize_count < 1
        ):
            raise ValueError(
                "Invalid number of positions to optimize FT with. (--ft_optimize_count)"
            )

        if not args.source.endswith(".nnue"):
            nnue.model.input.coalesce()
            nnue.model.layer_stacks.coalesce_layer_stacks_inplace()

        ftperm.ft_optimize(
            nnue.model,
            serialize_config.ft_optimize_data,
            serialize_config.ft_optimize_count,
            use_cupy=serialize_config.use_cupy,
            device=serialize_config.device,
            loader_num_workers=serialize_config.loader_num_workers,
            loader_config=serialize_config.dataloader_config,
        )

    if args.target.endswith(".ckpt"):
        raise ValueError("Cannot convert into .ckpt")
    elif args.target.endswith(".pt"):
        torch.save(nnue, args.target)
    elif target_is_nnue:
        if os.path.isdir(args.target):
            out_dir = os.path.abspath(args.target)
        else:
            out_dir = os.path.abspath(os.path.dirname(args.target) or os.getcwd())
        os.makedirs(out_dir, exist_ok=True)

        writer = M.NNUEWriter(
            nnue.model,
            model_description,
            verbose=serialize_config.histogram,
            compression=compression,
        )
        buf = writer.buf

        size_message = f"Serialized .nnue size: {len(buf):,} bytes"
        if compression == "none":
            counting = CountingExporter()
            M.NNUEWriter(nnue.model, model_description, exporter=counting)
            assert len(buf) == counting.size, (
                f"Serialized size ({len(buf):,}) does not match the estimate "
                f"({counting.size:,}); the writer and CountingExporter have diverged."
            )
            size_message += f" (estimated {counting.size:,})"
        print(size_message)

        if serialize_config.out_sha:
            sha = hashlib.sha256(buf).hexdigest()
            final_path = os.path.join(out_dir, f"nn-{sha[:12]}.nnue")
            with open(final_path, "wb") as f:
                f.write(buf)
            print(f"Wrote {final_path}")
        else:
            with open(args.target, "wb") as f:
                f.write(buf)
            print(f"Wrote {args.target}")
    else:
        raise ValueError("Invalid network output format.")


if __name__ == "__main__":
    main()
