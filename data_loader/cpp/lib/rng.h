#pragma once

#include <cstdint>
#include <random>

namespace rng
{
    template <typename RNG = std::mt19937_64>
    auto& get_thread_local_rng(typename RNG::result_type seed = RNG::default_seed)
    {
        static thread_local RNG s_rng(seed);
        return s_rng;
    }

    // Much cheaper than a Mersenne Twister, for decisions made on every position.
    struct SplitMix64
    {
        std::uint64_t state = 0;

        std::uint64_t operator()()
        {
            std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        }
    };
}
