#pragma once
#include "matrix.hpp"
#include "typedef.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <type_traits>

namespace todd {
namespace detail {
inline index_t binom_bounded(index_t n, index_t k, index_t limit) {
    if (limit == 0 || k > n)
        return 0;
    k = std::min(k, n - k);
    if (k == 0)
        return 1;

    unsigned __int128 c = 1;
    for (index_t i = 1; i <= k; ++i) {
        c = (c * static_cast<unsigned __int128>(n - k + i)) / i;
        if (c >= limit)
            return limit;
    }
    return static_cast<index_t>(c);
}

inline index_t sparse_space_bounded(index_t dim, index_t lo, index_t hi, index_t limit) {
    index_t total = 0;
    for (index_t w = lo; w <= hi && total < limit; ++w) {
        total += binom_bounded(dim, w, limit - total);
    }
    return total;
}

inline index_t checked_add_count(index_t a, index_t b, const char* what) {
    if (b > std::numeric_limits<index_t>::max() - a)
        throw std::overflow_error(what);
    return a + b;
}

inline std::size_t reserve_twice(index_t n, const char* what) {
    const auto N = static_cast<std::size_t>(n);
    if (N > std::numeric_limits<std::size_t>::max() / 2)
        throw std::overflow_error(what);
    return N * 2;
}

inline index_t capped_add_count(index_t a, index_t b, index_t cap) noexcept {
    if (a >= cap || b > cap - a)
        return cap;
    return a + b;
}

inline std::minstd_rand::result_type normalize_minstd_seed(index_t seed) noexcept {
    return static_cast<std::minstd_rand::result_type>(
        seed % static_cast<index_t>(std::minstd_rand::modulus));
}
} // namespace detail

class PyRNG {
  public:
    PyRNG(index_t seed = std::random_device{}()) : rng(detail::normalize_minstd_seed(seed)) {}
    std::vector<Row>      sample_special_bitvec(const Matrix& basis, index_t i, index_t j, index_t num_samples);
    Row                   sample_bitvector(index_t dim);
    void                  sample_bitvector_inplace(Row& r);
    std::vector<std::uint32_t> floyd_sample_0n(std::uint32_t n, index_t k);
    std::vector<std::uint32_t> floyd_sample_1n(std::uint32_t n, index_t k);
    template <class Fn>
    void for_each_capped_bitvector(index_t dim, std::array<index_t, 3> sample_caps, index_t sparse_max_weight,
                                   Fn&& fn);
    index_t  rand_int(index_t low, index_t high);
    uint64_t rand_u64();
    double   rand_double(double low, double high);
    index_t  random_raw();
    void     seed(index_t seed_val);
    template <class T> void shuffle(std::vector<T>& values) {
        for (std::size_t i = values.size(); i > 1; --i)
            std::swap(values[i - 1], values[static_cast<std::size_t>(rand_int(0, i - 1))]);
    }
    std::minstd_rand& get_engine();

  private:
    unsigned __int128 bounded_raw_(unsigned __int128 bound);
    std::minstd_rand rng;
};

template <class Fn>
void PyRNG::for_each_capped_bitvector(index_t dim, std::array<index_t, 3> sample_caps, index_t sparse_max_weight,
                                      Fn&& fn) {
    std::unordered_set<Row, RowHash, RowEq> seen;
    if (dim == 0)
        return;
    if (dim > std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("for_each_capped_bitvector: dimension exceeds 32-bit sampler range");

    const index_t one_hot_count = std::min(sample_caps[0], dim);
    const index_t sparse_high   = std::min(dim, std::max<index_t>(2, sparse_max_weight));
    const index_t sparse_count =
        (dim >= 2) ? detail::sparse_space_bounded(dim, 2, sparse_high, sample_caps[1]) : 0;
    const bool    finite_universe = dim < std::numeric_limits<index_t>::digits;
    const index_t universe        = finite_universe ? (index_t{1} << dim) - 1 : 0;
    // Test the requested budget before clamping the sparse weight classes.
    // Saturation means exhaustive search, even if sparse_max_weight excludes
    // part of the space. The dense phase emits the remaining vectors.
    const bool cover_universe = finite_universe &&
        detail::capped_add_count(detail::capped_add_count(one_hot_count, sample_caps[1], universe),
                                 sample_caps[2], universe) == universe;
    const index_t dense_count = cover_universe ? universe : sample_caps[2];
    const index_t reserve_count =
        finite_universe
            ? detail::capped_add_count(detail::capped_add_count(one_hot_count, sparse_count, universe), dense_count,
                                       universe)
            : detail::checked_add_count(detail::checked_add_count(one_hot_count, sparse_count,
                                                                  "for_each_capped_bitvector sample count overflow"),
                                        dense_count, "for_each_capped_bitvector sample count overflow");

    Row scratch_bitvec(dim);
    seen.reserve(detail::reserve_twice(std::max<index_t>(16, reserve_count),
                                       "for_each_capped_bitvector reserve overflow"));

    const char* sampling_source = "oh";
    auto emit_unique = [&](RowCView coefs) -> bool {
        if (coefs.none())
            return false;
        auto [it, inserted] = seen.emplace(coefs);
        if (!inserted)
            return false;
        if constexpr (std::is_invocable_v<Fn&, RowCView, const char*>)
            fn(it->cview(), sampling_source);
        else
            fn(it->cview());
        return true;
    };

    auto fill_weight = [&](index_t weight) {
        scratch_bitvec.reset();
        auto bits = floyd_sample_0n(static_cast<std::uint32_t>(dim), weight);
        for (auto b : bits)
            scratch_bitvec.set(b);
    };

    auto random_attempts = [](index_t target) {
        const index_t max_value = std::numeric_limits<index_t>::max();
        const index_t by_trials = (target > max_value / 8) ? max_value : target * 8;
        const index_t by_slack  = (target > max_value - 16) ? max_value : target + 16;
        return std::max(by_trials, by_slack);
    };

    auto exhaustive_sparse = [&](index_t target) {
        index_t emitted = 0;
        // Enumerate combinations, not 2^dim masks: small weight classes remain
        // tractable even when the basis spans multiple machine words.
        for (index_t weight = 2; weight <= sparse_high && emitted < target; ++weight) {
            std::vector<index_t> bits(weight);
            for (index_t i = 0; i < weight; ++i)
                bits[i] = i;
            while (emitted < target) {
                scratch_bitvec.reset();
                for (auto bit : bits)
                    scratch_bitvec.set(bit);
                emitted += emit_unique(scratch_bitvec.cview()) ? 1 : 0;
                index_t pos = weight;
                while (pos > 0 && bits[pos - 1] == dim - weight + pos - 1)
                    --pos;
                if (pos == 0)
                    break;
                ++bits[pos - 1];
                for (index_t i = pos; i < weight; ++i)
                    bits[i] = bits[i - 1] + 1;
            }
        }
        return emitted;
    };

    auto exhaustive_dense = [&](index_t target) {
        index_t emitted = 0;
        scratch_bitvec.reset();
        while (emitted < target) {
            // Binary counter with no native-integer dimension limit.
            index_t bit = 0;
            while (bit < dim && scratch_bitvec.test(bit)) {
                scratch_bitvec.reset(bit);
                ++bit;
            }
            if (bit == dim)
                break;
            scratch_bitvec.set(bit);
            emitted += emit_unique(scratch_bitvec.cview()) ? 1 : 0;
        }
        return emitted;
    };

    if (one_hot_count > 0) {
        for (auto bit : floyd_sample_0n(static_cast<std::uint32_t>(dim), one_hot_count)) {
            scratch_bitvec.reset();
            scratch_bitvec.set(bit);
            emit_unique(scratch_bitvec.cview());
        }
    }

    sampling_source = "sparse";
    if (sparse_count > 0) {
        index_t emitted = 0;
        for (index_t i = 0; emitted < sparse_count && i < random_attempts(sparse_count); ++i) {
            fill_weight(rand_int(2, sparse_high));
            emitted += emit_unique(scratch_bitvec.cview()) ? 1 : 0;
        }
        if (emitted < sparse_count)
            exhaustive_sparse(sparse_count - emitted);
    }

    sampling_source = "dense";
    index_t dense_target = dense_count;
    if (finite_universe)
        dense_target = std::min<index_t>(dense_target, universe - seen.size());
    index_t emitted = 0;
    for (index_t i = 0; !cover_universe && emitted < dense_target && i < random_attempts(dense_target); ++i) {
        sample_bitvector_inplace(scratch_bitvec);
        emitted += emit_unique(scratch_bitvec.cview()) ? 1 : 0;
    }
    if (emitted < dense_target)
        exhaustive_dense(dense_target - emitted);
}

} // namespace todd
