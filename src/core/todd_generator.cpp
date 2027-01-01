#include "todd_generator.hpp"

#include "nullspace.hpp"
#include "random.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace todd {

bool candidate_tie_preferred(const Candidate& a, const Candidate& b) noexcept {
    if (a.source != b.source)
        return a.source < b.source;
    if (a.tie_key != b.tie_key)
        return a.tie_key < b.tie_key;
    if (a.k != b.k)
        return a.k < b.k;
    if (a.l != b.l)
        return a.l < b.l;
    if (a.bucket_id != b.bucket_id)
        return a.bucket_id < b.bucket_id;
    if (!(a.z == b.z))
        return a.z < b.z;
    return a.vec < b.vec;
}

namespace {

bool scored_candidate_preferred(const Candidate& a, float a_score, const Candidate& b, float b_score) noexcept {
    if (a_score != b_score)
        return a_score > b_score;
    if (a.reduction != b.reduction)
        return a.reduction > b.reduction;
    return candidate_tie_preferred(a, b);
}

} // namespace

template <class Score> class TopKPool {
  public:
    explicit TopKPool(std::size_t limit, Score keyfn = Score{}) : limit_(limit), keyfn_(std::move(keyfn)) {}

    float push(Candidate&& c, Stats& stats) {
        if (limit_ == 0)
            return 0;
        auto [key, unused] = keyfn_(c);
        if (!std::isfinite(key)) {
            ++stats.nonfinite_score_count;
            key = c.pool_score = std::numeric_limits<float>::lowest();
        }
        if (heap_.size() < limit_) {
            heap_.push_back(Node{key, std::move(c)});
            std::push_heap(heap_.begin(), heap_.end(), worse_node_);
            return key;
        }
        if (worse_than(heap_.front(), key, c))
            return key;
        std::pop_heap(heap_.begin(), heap_.end(), worse_node_);
        heap_.back() = Node{key, std::move(c)};
        std::push_heap(heap_.begin(), heap_.end(), worse_node_);
        return key;
    }

    template <class Consume>
    void drain(Consume&& consume) {
        for (auto& n : heap_) consume(std::move(n.cand));
        heap_.clear();
    }

    std::vector<Candidate> release_unsorted() {
        std::vector<Candidate> out;
        out.reserve(heap_.size());
        drain([&](Candidate&& c) { out.push_back(std::move(c)); });
        return out;
    }

  private:
    struct Node {
        float     key;
        Candidate cand;
    };

    std::size_t       limit_;
    Score             keyfn_;
    std::vector<Node> heap_;
    static bool       worse_candidate_(float a_key, Candidate const& a, float b_key, Candidate const& b) noexcept {
        return scored_candidate_preferred(a, a_key, b, b_key);
    }
    static bool worse_node_(Node const& a, Node const& b) noexcept {
        return worse_candidate_(a.key, a.cand, b.key, b.cand);
    }
    static bool worse_than(Node const& a, float b_key, Candidate const& b) noexcept {
        return worse_candidate_(a.key, a.cand, b_key, b);
    }
};

std::uint64_t splitmix64_step(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

index_t mixed_seed(std::uint64_t base_seed, std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t d) {
    std::uint64_t x = splitmix64_step(base_seed);
    x ^= splitmix64_step(a + 0x632be59bd9b4e019ULL);
    x ^= splitmix64_step(b + 0x85157af5ULL);
    x ^= splitmix64_step(c + 0x9e3779b97f4a7c15ULL);
    x ^= splitmix64_step(d + 0xbf58476d1ce4e5b9ULL);
    return static_cast<index_t>((x >> 32) ^ x);
}

template <class Mean, class Value, class Count> void update_mean_value(Mean& mean, Value value, Count n) {
    const auto denom = n > Count{0} ? n : Count{1};
    // The sentinel for invalid scores is the lowest finite float.
    // Widen before subtraction so mixing it with a positive score stays finite.
    mean += (static_cast<double>(value) - mean) / denom;
}

struct FinalizedAction {
    Candidate candidate;
    Matrix    state;
};

using FinalizedActions = std::vector<FinalizedAction>;

struct NormalizedSamplingBudget {
    std::array<index_t, 3> vector_samples{};
    Int                   sparse_max_weight = 2;
};

struct NormalizedSourcePool {
    Int keep    = 0;
    Int reserve = 0;
};

struct NormalizedZBucketSearch {
    Int   min_buckets     = 0;
    Int   max_buckets     = 0;
    float temperature     = 0.0f;
    float random_fraction = 0.0f;
    Int   limit_bucket    = -1;
};

struct NormalizedTohpeSearch {
    NormalizedSamplingBudget sampling{};
    NormalizedSourcePool     pool{};
    Int                      z_choices = 1;
    TohpeRedTarget           red_target{};
    bool                     randomize_ties = false;
};

struct NormalizedToddSearch {
    NormalizedSamplingBudget sampling{};
    NormalizedSourcePool     pool{};
    Int                      actions_per_bucket = 1;
    NormalizedZBucketSearch  buckets{};
    bool                     skip_tohpe_only = false;
};

struct NormalizedPolicyConfig {
    PolicyProgram         exploration{};
    PolicyProgram         final{};
    std::vector<float>    exploration_params{};
    std::vector<float>    final_params{};
    KnobFrame             frame{}; // per-iteration normalizers, filled in make_policy_context

    ExplorationScorer escore() const noexcept {
        return ExplorationScorer{{&exploration, exploration_params, &frame}};
    }
    FinalizationScorer fscore() const noexcept {
        return FinalizationScorer{{&final, final_params, &frame}};
    }

    ActionSelection       selection{};
    ActionPool            pool{};
    NormalizedTohpeSearch tohpe{};
    NormalizedToddSearch  todd{};
};

NormalizedSamplingBudget normalize_sampling_budget(SamplingBudget sampling) {
    auto one_hot_count = static_cast<index_t>(std::numeric_limits<index_t>::max());
    if (sampling.one_hot >= 0)
        one_hot_count = static_cast<index_t>(sampling.one_hot);

    return {
        .vector_samples =
            {
                one_hot_count,
                static_cast<index_t>(std::max<Int>(sampling.sparse, 0)),
                static_cast<index_t>(std::max<Int>(sampling.dense, 0)),
            },
        .sparse_max_weight = std::max(sampling.sparse_max_weight, static_cast<Int>(2)),
    };
}

// A reduction of 0 is not a usable action -- the engine discards those before
// they can be scored -- so the band always starts at 1 or above. An inverted
// band is treated as the single value at its lower edge rather than rejected,
// so an optimizer sweeping the two knobs independently cannot produce a
// configuration that fails.
TohpeRedTarget normalize_red_target(Int min_red, Int max_red) {
    const auto lower = static_cast<index_t>(std::max(min_red, static_cast<Int>(1)));
    const auto upper = max_red <= 0 ? std::numeric_limits<index_t>::max()
                                    : static_cast<index_t>(max_red);
    return TohpeRedTarget{.min = lower, .max = std::max(lower, upper)};
}

NormalizedSourcePool normalize_source_pool(SourcePool pool) {
    return {
        .keep    = std::max(pool.keep, static_cast<Int>(0)),
        .reserve = std::max(pool.reserve, static_cast<Int>(0)),
    };
}

NormalizedZBucketSearch normalize_bucket_search(ZBucketSearch search) {
    return {
        .min_buckets     = std::max(search.min_buckets, static_cast<Int>(0)),
        .max_buckets     = std::max(search.max_buckets, static_cast<Int>(0)),
        .temperature     = std::isfinite(search.temperature) ? std::max(search.temperature, 0.0f) : 0.0f,
        .random_fraction = std::isfinite(search.random_fraction) ? std::clamp(search.random_fraction, 0.0f, 1.0f) : 0.0f,
        .limit_bucket    = search.limit_bucket < 0 ? static_cast<Int>(-1)
                                                    : std::max(search.limit_bucket, static_cast<Int>(0)),
    };
}

NormalizedPolicyConfig normalize_policy_config(PolicyConfig config) {
    NormalizedPolicyConfig out{
        .exploration = std::move(config.scores.exploration),
        .final       = std::move(config.scores.final),
        .exploration_params = std::move(config.scores.exploration_params),
        .final_params       = std::move(config.scores.final_params),
        .selection = std::move(config.selection),
        .pool      = std::move(config.pool),
        .tohpe =
            {
                .sampling  = normalize_sampling_budget(config.tohpe.sampling),
                .pool      = normalize_source_pool(config.tohpe.pool),
                .z_choices = std::max(config.tohpe.z_choices, static_cast<Int>(1)),
                .red_target = normalize_red_target(config.tohpe.target_min_red, config.tohpe.target_max_red),
                .randomize_ties = config.tohpe.randomize_ties,
            },
        .todd =
            {
                .sampling           = normalize_sampling_budget(config.todd.sampling),
                .pool               = normalize_source_pool(config.todd.pool),
                .actions_per_bucket = std::max(config.todd.actions_per_bucket, static_cast<Int>(1)),
                .buckets            = normalize_bucket_search(config.todd.buckets),
                .skip_tohpe_only    = config.todd.skip_tohpe_only,
            },
    };
    if (out.pool.neutral_trials < 0) throw std::invalid_argument("neutral_trials must be nonnegative");
    if (out.pool.neutral_pool < -1) throw std::invalid_argument("neutral_pool must be -1 or nonnegative");
    if (!config.todd.enabled())
        out.todd.pool = {};
    out.selection.count = std::max(out.selection.count, static_cast<Int>(1));
    const Int reserved_sources = detail::checked_int_sum(out.tohpe.pool.reserve, out.todd.pool.reserve,
                                                         "policy pool reserve overflow");
    out.pool.final_size = std::max({out.selection.count, out.pool.final_size, reserved_sources});
    return out;
}

struct PolicyIterationContext {
    std::shared_ptr<MatrixWithData>  data;
    std::uint64_t                    base_seed{};
    index_t                          tohpe_dim{};
    std::optional<TohpeGenerator>    tohpe_gen;
    std::optional<FullToddGenerator> full_gen;

    PolicyIterationContext(std::shared_ptr<MatrixWithData> d, std::uint64_t seed)
        : data(std::move(d)), base_seed(seed), tohpe_dim(data->tohpe_basis().rows()) {}

    FullToddGenerator& get_full_gen() {
        if (!full_gen)
            full_gen.emplace(data);
        return *full_gen;
    }

    TohpeGenerator& get_tohpe_gen() {
        if (!tohpe_gen)
            tohpe_gen.emplace(data);
        return *tohpe_gen;
    }
};

PolicyIterationContext make_policy_context(const std::shared_ptr<MatrixWithData>& data, NormalizedPolicyConfig& config,
                                           index_t seed, index_t add_seed) {
    PolicyIterationContext ctx(data, matrix_seed(data->P(), seed, add_seed));
    const auto             wvw_normalization    = data->P().rows();
    const auto             dim_normalization    = ctx.tohpe_dim + 5;
    config.frame.wvwn                        = static_cast<float>(wvw_normalization);
    config.frame.dn                          = static_cast<float>(dim_normalization);
    return ctx;
}

bool pool_preferred(Candidate const& a, Candidate const& b) {
    return scored_candidate_preferred(a, a.pool_score, b, b.pool_score);
}

// Source retention is over canonical successors. Bucket-local TopKPool still
// limits raw actions per Z. The worst retained representative is at the root.
class DistinctSourcePool {
  public:
    explicit DistinctSourcePool(std::size_t limit) : limit_(limit) {}

    // Traversal historically stops on raw supply after the per-bucket cap.
    // Keep this independent of how many successors turn out to be equivalent.
    std::size_t raw_size() const { return raw_size_; }

    template <class MakeState>
    void offer(Candidate&& candidate, MakeState&& make_state) {
        if (!limit_)
            return;
        if (raw_size_ < limit_)
            ++raw_size_;
        // A candidate below the cutoff cannot improve any representative.
        if (heap_.size() == limit_ && !pool_preferred(candidate, heap_.front().candidate))
            return;

        auto state = canonical_parity_matrix(make_state(scratch_));
        auto same = std::find_if(heap_.begin(), heap_.end(),
                                 [&](const FinalizedAction& action) { return action.state == state; });
        if (same != heap_.end()) {
            if (pool_preferred(candidate, same->candidate)) {
                same->candidate = std::move(candidate);
                std::make_heap(heap_.begin(), heap_.end(), preferred);
            }
            return;
        }
        if (heap_.size() == limit_) {
            std::pop_heap(heap_.begin(), heap_.end(), preferred);
            heap_.pop_back();
        }
        heap_.push_back({std::move(candidate), std::move(state)});
        std::push_heap(heap_.begin(), heap_.end(), preferred);
    }

    void merge_bucket(TopKPool<ExplorationScorer>& bucket, const NullSpace& ns) {
        bucket.drain([&](Candidate&& c) {
            offer(std::move(c), [&](auto& scratch) { return ns.apply(c.vec, scratch); });
        });
    }

    FinalizedActions release() { return std::move(heap_); }

  private:
    static bool preferred(const FinalizedAction& a, const FinalizedAction& b) {
        return pool_preferred(a.candidate, b.candidate);
    }

    std::size_t limit_;
    std::size_t raw_size_ = 0;
    FinalizedActions heap_;
    std::vector<std::uint8_t> scratch_;
};

struct CandidatePools {
    TopKPool<ExplorationScorer> tohpe_pool;
    DistinctSourcePool todd_pool;

    explicit CandidatePools(const NormalizedPolicyConfig& config)
        : tohpe_pool(config.tohpe.pool.keep, config.escore()),
          todd_pool(config.todd.pool.keep) {}
};

// Reservoir sampling bounds storage independently of the bucket scan. Keep
// witnesses only, so productive searches never materialize a neutral state.
struct NeutralReservoir {
    PyRNG rng;
    index_t limit;
    index_t seen = 0;
    std::vector<Candidate> moves;

    void offer(RowCView y, RowCView z, Int dim, index_t bucket_size, Int source,
               Int k, Int l, std::uint32_t id, const char* src) {
        const auto i = seen < limit ? seen : rng.rand_int(0, seen);
        ++seen;
        if (i >= limit) return;
        Candidate move(0, 0, k, l, Row(y), Row(z), dim,
                       detail::checked_int_from_index(bucket_size, "neutral bucket"), id, source);
        move.src = src;
        if (i == moves.size()) moves.push_back(std::move(move));
        else moves[i] = std::move(move);
    }
};

struct GenerationOutput {
    CandidatePools pools;
    SeenValues     svs;
    Stats          stats;

    std::optional<NeutralReservoir> neutral;

    GenerationOutput(const NormalizedPolicyConfig& config, index_t seed) : pools(config) {
        const auto& pool = config.pool;
        const auto limit = pool.neutral_pool < 0 ? pool.neutral_trials : pool.neutral_pool;
        if (pool.neutral_trials && limit)
            neutral.emplace(NeutralReservoir{PyRNG(splitmix64_step(seed)), index_t(limit), 0, {}});
    }
};

FinalizedActions limit_unique_actions(FinalizedActions all, std::size_t final_size, std::size_t tohpe_reserve,
                                      std::size_t todd_reserve) {
    // Resolve quotas and order the remaining states by exploration score.
    std::vector<bool> selected(all.size(), false);
    std::vector<std::size_t> order;
    order.reserve(std::min(final_size, all.size()));

    auto take_source_quota = [&](Int source, std::size_t desired) {
        if (desired == 0 || order.size() >= final_size)
            return;
        std::vector<std::size_t> candidates;
        for (std::size_t i = 0; i < all.size(); ++i) {
            if (!selected[i] && all[i].candidate.source == source)
                candidates.push_back(i);
        }
        std::ranges::sort(candidates, [&](std::size_t a, std::size_t b) {
            return pool_preferred(all[a].candidate, all[b].candidate);
        });
        const auto n = std::min({desired, final_size - order.size(), candidates.size()});
        for (std::size_t i = 0; i < n; ++i) {
            selected[candidates[i]] = true;
            order.push_back(candidates[i]);
        }
    };

    take_source_quota(CandidateSourceTohpe, tohpe_reserve);
    take_source_quota(CandidateSourceTodd, todd_reserve);

    std::vector<std::size_t> rest;
    rest.reserve(all.size() - order.size());
    for (std::size_t i = 0; i < all.size(); ++i) {
        if (!selected[i])
            rest.push_back(i);
    }
    std::ranges::sort(rest, [&](std::size_t a, std::size_t b) {
        return pool_preferred(all[a].candidate, all[b].candidate);
    });
    const auto remaining = std::min(final_size - order.size(), rest.size());
    for (std::size_t i = 0; i < remaining; ++i)
        order.push_back(rest[i]);

    FinalizedActions out;
    out.reserve(order.size());
    for (const auto i : order)
        out.push_back(std::move(all[i]));
    return out;
}

Row linear_combination_from_basis(const Matrix& basis, RowCView coefs) {
    if (coefs.size() > basis.rows()) {
        throw std::runtime_error("Number of coefs more than basis size");
    }
    Row out(basis.cols());
    for (auto i = coefs.find_first(); i != Row::npos; i = coefs.find_next(i)) {
        if (static_cast<index_t>(i) >= basis.rows())
            break;
        out ^= basis[static_cast<index_t>(i)];
    }
    return out;
}

FinalizedActions pick_best_view(FinalizedActions& actions, std::size_t n) {
    auto all = std::move(actions);
    if (all.empty() || n == 0)
        return {};
    if (n > all.size())
        n = all.size();
    auto better = [&](const FinalizedAction& a, const FinalizedAction& b) {
        return scored_candidate_preferred(a.candidate, a.candidate.final_score, b.candidate,
                                          b.candidate.final_score);
    };
    if (n < all.size()) {
        std::ranges::nth_element(all, all.begin() + n, better);
        all.resize(n);
    }
    std::ranges::sort(all, better);
    return all;
}

FinalizedActions pick_softmax_view(FinalizedActions& actions, std::size_t n, float temperature, PyRNG& rng) {
    auto all = std::move(actions);
    if (all.empty() || n == 0)
        return {};
    if (n > all.size())
        n = all.size();
    auto better = [&](const FinalizedAction& a, const FinalizedAction& b) {
        return scored_candidate_preferred(a.candidate, a.candidate.final_score, b.candidate,
                                          b.candidate.final_score);
    };
    if (!(temperature > 0.0f) || !std::isfinite(temperature)) {
        if (n < all.size()) {
            std::ranges::nth_element(all, all.begin() + n, better);
            all.resize(n);
        }
        std::ranges::sort(all, better);
        return all;
    }

    const std::size_t        N = all.size();
    std::vector<double>      key(N);
    std::vector<std::size_t> idx(N);

    // Preserve the historical candidate-to-random-draw order for softmax selection.
    std::ranges::sort(all, better);
    const double max_score = all.front().candidate.final_score;
    for (std::size_t i = 0; i < N; ++i) {
        double u = rng.rand_double(0.0, 1.0);
        if (u <= 0.0)
            u = 1e-12;
        if (u >= 1.0)
            u = 1.0 - 1e-12;
        const double g = -std::log(-std::log(u));
        key[i] = (static_cast<double>(all[i].candidate.final_score) - max_score) / temperature + g;
        idx[i] = i;
    }

    if (n < N) {
        std::nth_element(idx.begin(), idx.begin() + n, idx.end(),
                         [&](std::size_t a, std::size_t b) {
                             return key[a] != key[b] ? key[a] > key[b] : better(all[a], all[b]);
                         });
        idx.resize(n);
    }

    std::ranges::sort(idx, [&](std::size_t a, std::size_t b) {
        if (key[a] != key[b])
            return key[a] > key[b];
        return better(all[a], all[b]);
    });

    FinalizedActions chosen;
    chosen.reserve(n);
    for (auto i : idx)
        chosen.push_back(std::move(all[i]));

    std::ranges::sort(chosen, better);
    return chosen;
}

Result build_result(FinalizedActions& actions, bool is_best, std::size_t action_count, float temperature,
                    PyRNG& pick_rng, SeenValues const& svs, Stats const& global_stats, std::uint64_t base_seed) {
    auto chosen_view =
        is_best ? pick_best_view(actions, action_count)
                : pick_softmax_view(actions, action_count, temperature, pick_rng);

    Result out;
    out.stats = global_stats;
    out.seed  = base_seed;

    out.chosen.reserve(chosen_view.size());
    out.states.reserve(chosen_view.size());

    for (FinalizedAction& action : chosen_view) {
        Candidate& c = action.candidate;
        // num_better_* are filled during finalization so the policy can score
        // on them; they are already set here.
        (void)svs;

        out.chosen.push_back(export_candidate(c));
        out.states.push_back(std::move(action.state));
    }

    return out;
}

void generate_tohpe_candidates(PolicyIterationContext& ctx, const NormalizedPolicyConfig& config,
                               GenerationOutput& out) {
    if (config.tohpe.pool.keep <= 0)
        return;

    const index_t dim                 = ctx.tohpe_dim;
    const Int     dim_int             = detail::checked_int_from_index(dim, "TOHPE basis dimension overflow");
    out.stats.max_basis               = std::max(out.stats.max_basis, dim_int);

    PyRNG local_rng(mixed_seed(ctx.base_seed, 0, 0, 0, CandidateSourceTohpe));
    std::vector<TohpeZInfo> scratch_best_z;
    local_rng.for_each_capped_bitvector(dim, config.tohpe.sampling.vector_samples,
                                        config.tohpe.sampling.sparse_max_weight, [&](RowCView coefs, const char* src) {
        assert(coefs.count() != 0);
        out.stats.evaluated++;
        auto vec = linear_combination_from_basis(ctx.data->tohpe_basis(), coefs);
        // The inner z search ranks by distance to the target reduction band
        // alone -- never by the exploration score. Only the z-dependent knobs
        // vary here, so a score-based ranking would have to be evaluated on
        // every touched bucket; the band answers the same question ("which
        // size of reduction do we want from this y") for the cost of a
        // comparison. The exploration score still decides what enters the
        // pool, below.
        auto target = config.tohpe.red_target;
        if (config.tohpe.randomize_ties)
            target.tie_seed = splitmix64_step(ctx.base_seed + out.stats.evaluated) | 1ULL;
        ctx.get_tohpe_gen().best_z_n_details_into(vec, config.tohpe.z_choices, scratch_best_z, target);
        if (out.neutral && !out.stats.accepted && scratch_best_z.empty() && !vec.none()) {
            // TOHPE y is valid for arbitrary z. Odd parity requires a selected
            // singleton to offset the appended row. Verify the exact delta.
            auto& reservoir = *out.neutral;
            const auto& p = ctx.data->P();
            const bool odd = vec.count() & 1;
            for (index_t trial = 0; trial < reservoir.limit; ++trial) {
                Row z = reservoir.rng.sample_bitvector(p.cols());
                if (odd) {
                    auto i = vec.cview().find_first();
                    for (auto k = reservoir.rng.rand_int(0, vec.count() - 1); k; --k)
                        i = vec.cview().find_next(i);
                    assign(z, p[i]);
                }
                if (z.none()) continue;
                auto ns = ctx.get_tohpe_gen().make(z);
                if (ns.rank_divergence(vec) == 0)
                    reservoir.offer(vec, z, dim_int, ns.bucket_size(), CandidateSourceTohpe, k_single_sentinel<Int>(),
                                    k_single_sentinel<Int>(), Candidate::no_bucket_id, src);
            }
        }
        for (std::size_t zi = 0; zi < scratch_best_z.size(); ++zi) {
            auto&      info = scratch_best_z[zi];
            const auto red  = info.reduction;
            assert(red > 0);
            Row cand_vec = (zi + 1 == scratch_best_z.size()) ? std::move(vec) : Row(vec);
            Candidate candidate(0, detail::checked_int_from_index(red, "Candidate reduction overflow"),
                                k_single_sentinel<Int>(), k_single_sentinel<Int>(), std::move(cand_vec),
                                std::move(info.z), dim_int,
                                detail::checked_int_from_index(info.bucket_size, "Candidate bucket size overflow"),
                                info.bucket_id, CandidateSourceTohpe);
            if (target.tie_seed)
                candidate.tie_key = target.tie_key(RowHash{}(candidate.z));
            candidate.src = src;
            out.stats.nonzero++;
            out.stats.accepted++;
            out.stats.accepted_tohpe++;
            const auto score = out.pools.tohpe_pool.push(std::move(candidate), out.stats);
            out.svs.observe(detail::checked_int_from_index(red, "SeenValues reduction overflow"), dim_int, score);
            out.stats.max_pool_score = std::max(out.stats.max_pool_score, score);
            out.stats.max_reduction =
                std::max(out.stats.max_reduction, detail::checked_int_from_index(red, "Stats reduction overflow"));
            out.stats.max_bucket = std::max(
                out.stats.max_bucket, detail::checked_int_from_index(info.bucket_size, "Stats bucket size overflow"));
            update_mean_value(out.stats.mean_score, score, out.stats.nonzero);
            update_mean_value(out.stats.mean_reduction, red, out.stats.nonzero);
        }
    });
}

void generate_bucket_candidates(PolicyIterationContext& ctx, const NormalizedPolicyConfig& config,
                                GenerationOutput& out) {
    const auto& search = config.todd;
    if (search.pool.keep <= 0)
        return;

    const ToddIndex& index = ctx.data->index();
    const auto& b = search.buckets;
    const auto bucket_count = static_cast<std::size_t>(index.buckets_num());
    const auto limit = b.limit_bucket < 0 ? bucket_count : std::min(bucket_count, std::size_t(b.limit_bucket));
    const auto reserve = static_cast<std::size_t>(std::min(search.pool.keep, std::max(search.pool.reserve, 1)));
    PyRNG order_rng(mixed_seed(ctx.base_seed, bucket_count, 0, 0, CandidateSourceTodd));
    ToddIndex::BucketOrder order(index, b.temperature, b.random_fraction, order_rng);
    auto& pool = out.pools.todd_pool;
    auto& stats = out.stats;
    auto& generator = ctx.get_full_gen();
    TopKPool<ExplorationScorer> bucket_pool(search.actions_per_bucket, config.escore());

    for (std::size_t i = 0; i < limit; ++i) {
        // max_buckets is a soft cap. Keep looking for the first positive action
        // until the hard limit, even if the soft cap has been reached.
        if (i >= static_cast<std::size_t>(b.min_buckets) &&
            (pool.raw_size() >= reserve || (b.max_buckets > 0 && i >= std::size_t(b.max_buckets) && pool.raw_size())))
            break;

        const auto [bucket_id, bucket_size] = order.next();
        stats.total += 1;
        stats.z_researched += 1;
        auto bucket = generator.make_bucket(bucket_id, search.skip_tohpe_only);
        stats.todd_screened += bucket.screened;
        stats.todd_skipped += bucket.skipped;
        const index_t full_dim = bucket.dim;
        const auto    n          = stats.total;
        update_mean_value(stats.mean_basis, full_dim, n);
        update_mean_value(stats.mean_mr, bucket_size, n);
        stats.max_basis =
            std::max(stats.max_basis, detail::checked_int_from_index(full_dim, "Stats basis dimension overflow"));
        stats.max_bucket =
            std::max(stats.max_bucket, detail::checked_int_from_index(bucket_size, "Stats bucket size overflow"));
        if (!bucket.space) continue;
        const auto& ns = *bucket.space;
        const auto& key = ns.vector_ref();
        const index_t k = bucket.first.a;
        const bool is_single = !bucket.first.is_pair();
        const index_t l = is_single ? k_single_sentinel<index_t>() : index_t(bucket.first.b);

        PyRNG local_rng(mixed_seed(ctx.base_seed, k, is_single ? 0 : l, i, CandidateSourceTodd));
        const Int basis_dim = detail::checked_int_from_index(full_dim, "Todd basis dimension overflow");
        const Int z_weight = detail::checked_int_from_index(key.count(), "Candidate z weight overflow");
        const Int z_size = detail::checked_int_from_index(key.size(), "Candidate z size overflow");
        const Int cand_l =
            is_single ? k_single_sentinel<Int>() : detail::checked_int_from_index(l, "Candidate l overflow");

        local_rng.for_each_capped_bitvector(full_dim, search.sampling.vector_samples,
                                             search.sampling.sparse_max_weight, [&](RowCView coefs, const char* src) {
            stats.evaluated++;
            auto       vec = ns.linear_combination(coefs);
            const auto red = ns.rank_divergence(vec);
            if (red <= 0) {
                if (!red && out.neutral && !stats.accepted)
                    out.neutral->offer(vec, key, basis_dim, bucket_size, CandidateSourceTodd,
                                       detail::checked_int_from_index(k, "neutral k"), cand_l,
                                       bucket_id, src);
                stats.rejected++;
                return;
            }
            Candidate candidate(0, red, detail::checked_int_from_index(k, "Candidate k overflow"), cand_l,
                                std::move(vec), basis_dim,
                                detail::checked_int_from_index(bucket_size, "Candidate bucket size overflow"),
                                z_weight, z_size, CandidateSourceTodd);
            candidate.bucket_id = bucket_id;
            candidate.src = src;
            stats.accepted++;
            stats.nonzero++;
            stats.accepted_todd++;
            const auto score = bucket_pool.push(std::move(candidate), stats);
            out.svs.observe(red, basis_dim, score);
            stats.max_pool_score = std::max(stats.max_pool_score, score);
            stats.max_reduction  = std::max(stats.max_reduction, red);
            update_mean_value(stats.mean_score, score, stats.nonzero);
            update_mean_value(stats.mean_reduction, red, stats.nonzero);
        });
        pool.merge_bucket(bucket_pool, ns);
    }
}

static void score_finalists(FinalizedActions& finalized, const NormalizedPolicyConfig& config,
                            const SeenValues& svs, Stats& stats) {
    // Ranks and their denominator refer to the same complete generated
    // population, irrespective of source quotas, final_size or deduplication.
    KnobFrame final_frame = config.frame;
    final_frame.population_size = static_cast<float>(svs.pool_scores_sorted.size());
    auto score_fn = config.fscore();
    score_fn.frame = &final_frame;
    const bool need_tohpe_dim = score_fn.needs_tohpe_dim();
    for (auto& [cand, state] : finalized) {
        if (need_tohpe_dim) {
            cand.tohpe_dim = detail::checked_int_from_index(get_tohpe_dim(state), "Candidate TOHPE dimension overflow");
        }
        cand.num_better_dim        = svs.better_dim(cand.basis_dim);
        cand.num_better_red        = svs.better_red(cand.reduction);
        cand.num_better_pool_score = svs.better_score(cand.pool_score);
    }

    const Int pool_size = detail::checked_int_from_index(finalized.size(), "Candidate pool size overflow");
    Int       pool_tohpe_size       = 0;
    Int       pool_todd_size        = 0;
    for (const auto& action : finalized) {
        if (action.candidate.source == CandidateSourceTohpe)
            ++pool_tohpe_size;
        else if (action.candidate.source == CandidateSourceTodd)
            ++pool_todd_size;
    }

    auto score_member = [&](Candidate& cand) {
        cand.pool_size              = pool_size;
        cand.pool_tohpe_size        = pool_tohpe_size;
        cand.pool_todd_size         = pool_todd_size;

        score_fn(cand);
        if (!std::isfinite(cand.final_score)) {
            // A non-finite score sorts unpredictably, so it would silently
            // corrupt the ordering rather than fail. Count it, and neutralize
            // it so selection stays deterministic.
            ++stats.nonfinite_score_count;
            cand.final_score = -std::numeric_limits<float>::max();
        }
        return static_cast<double>(cand.final_score);
    };

    index_t n = 0;
    for (auto& action : finalized) {
        Candidate& cand = action.candidate;
        cand.final_score = score_member(cand);
        ++n;
        const float tohpe = static_cast<float>(cand.tohpe_dim);
        stats.max_final_tohpe_dim = std::max(stats.max_final_tohpe_dim, tohpe);
        stats.max_final_score     = std::max(stats.max_final_score, cand.final_score);
        update_mean_value(stats.mean_final_tohpe_dim, tohpe, n);
        update_mean_value(stats.mean_final_score, cand.final_score, n);
    }
}

FinalizedActions merge_and_finalize_candidates(PolicyIterationContext& ctx, const NormalizedPolicyConfig& config,
                                               GenerationOutput& out) {
    // TOHPE is cheap to generate. Only materialize its raw top K, then resolve
    // duplicates within that set and across sources before applying quotas.
    auto tohpe = out.pools.tohpe_pool.release_unsorted();
    if (!tohpe.empty() && !ctx.data->has_index()) {
        std::vector<Row> keys;
        keys.reserve(tohpe.size());
        for (const auto& c : tohpe)
            keys.push_back(c.z);
        ctx.get_tohpe_gen().cache_topk(keys);
    }

    FinalizedActions unique;
    unique.reserve(tohpe.size());
    auto merge = [&](FinalizedAction&& action) {
        auto same = std::find_if(unique.begin(), unique.end(),
                                 [&](const FinalizedAction& a) { return a.state == action.state; });
        if (same == unique.end())
            unique.push_back(std::move(action));
        else if (pool_preferred(action.candidate, same->candidate))
            same->candidate = std::move(action.candidate);
    };
    std::vector<std::uint8_t> scratch;
    for (auto& c : tohpe) {
        auto ns = ctx.get_tohpe_gen().make(c.z, c.bucket_id);
        auto state = canonical_parity_matrix(ns.apply(c.vec, scratch));
        merge({std::move(c), std::move(state)});
    }
    for (auto& action : out.pools.todd_pool.release())
        merge(std::move(action));

    // Quotas depend only on exploration scores. Compute successor dimensions and
    // ranks only for survivors, using the complete population for comparisons.
    auto finalized = limit_unique_actions(std::move(unique), config.pool.final_size, config.tohpe.pool.reserve,
                                          config.todd.pool.reserve);

    score_finalists(finalized, config, out.svs, out.stats);
    return finalized;
}

Result select_and_apply_candidates(PolicyIterationContext& ctx, const NormalizedPolicyConfig& config,
                                   FinalizedActions& finalized, const SeenValues& svs, const Stats& stats) {
    // Distinct parent matrices need distinct softmax draws even at equal scores.
    PyRNG pick_rng(ctx.base_seed);
    bool  is_best = (config.selection.mode == "greedy" || config.selection.mode == "best");

    return build_result(finalized, is_best, config.selection.count, config.selection.temperature, pick_rng, svs,
                        stats, ctx.base_seed);
}
// One ordinary expansion. Only the outer walk controls neutral depth.
static FinalizedActions expand(PolicyIterationContext& ctx, const NormalizedPolicyConfig& config,
                               GenerationOutput& generated) {
    generate_tohpe_candidates(ctx, config, generated);
    generate_bucket_candidates(ctx, config, generated);
    generated.svs.finalize();
    return merge_and_finalize_candidates(ctx, config, generated);
}

// Include the cost of failed probes in the same counters that GigaEvo
// records for a direct expansion. Each mean uses its own population.
static void merge_probe_stats(Stats& total, const Stats& part, index_t previous_final, index_t added_final) {
    auto merge_mean = [](float& mean, float value, index_t n, index_t m) {
        if (m) mean += (double(value) - mean) * double(m) / (double(n) + m);
    };
    merge_mean(total.mean_mr, part.mean_mr, total.total, part.total);
    merge_mean(total.mean_basis, part.mean_basis, total.total, part.total);
    merge_mean(total.mean_score, part.mean_score, total.nonzero, part.nonzero);
    merge_mean(total.mean_reduction, part.mean_reduction, total.nonzero, part.nonzero);
    merge_mean(total.mean_final_score, part.mean_final_score, previous_final, added_final);
    merge_mean(total.mean_final_tohpe_dim, part.mean_final_tohpe_dim, previous_final, added_final);
    total.total += part.total;
    total.z_researched += part.z_researched;
    total.todd_screened += part.todd_screened;
    total.todd_skipped += part.todd_skipped;
    total.evaluated += part.evaluated;
    total.nonzero += part.nonzero;
    total.accepted += part.accepted;
    total.accepted_tohpe += part.accepted_tohpe;
    total.accepted_todd += part.accepted_todd;
    total.rejected += part.rejected;
    total.nonfinite_score_count += part.nonfinite_score_count;
    total.max_basis = std::max(total.max_basis, part.max_basis);
    total.max_bucket = std::max(total.max_bucket, part.max_bucket);
    total.max_reduction = std::max(total.max_reduction, part.max_reduction);
    total.max_pool_score = std::max(total.max_pool_score, part.max_pool_score);
    total.max_final_score = std::max(total.max_final_score, part.max_final_score);
    total.max_final_tohpe_dim = std::max(total.max_final_tohpe_dim, part.max_final_tohpe_dim);
}

// Rank neutral proposals separately so zero reductions never affect a
// productive search.
static std::optional<FinalizedAction> best_neutral(PolicyIterationContext& parent,
                                                    const NormalizedPolicyConfig& config,
                                                    GenerationOutput& generated, const Matrix& original,
                                                    Result& result) {
    auto& stats = result.stats;
    FinalizedActions proposals;
    SeenValues seen;
    auto offer = [&](Candidate&& move, Matrix state) {
        if (state.rows() != original.rows()) return;
        // Compare canonical matrices, not witnesses. Different (y,z) pairs can
        // undo an earlier move or reach the same state in a different row order.
        const auto& path = result.neutral_states;
        if (state == original || std::find(path.rbegin(), path.rend(), state) != path.rend()) {
            ++result.neutral_revisits;
            return;
        }
        config.escore()(move);
        if (!std::isfinite(move.pool_score)) {
            ++stats.nonfinite_score_count;
            move.pool_score = std::numeric_limits<float>::lowest();
        }
        seen.observe(0, move.basis_dim, move.pool_score);
        for (auto& prev : proposals) {
            if (prev.state == state) {
                if (pool_preferred(move, prev.candidate)) prev.candidate = std::move(move);
                return;
            }
        }
        proposals.push_back({std::move(move), std::move(state)});
    };
    if (generated.neutral) {
        for (auto& move : generated.neutral->moves) {
            auto ns = parent.get_tohpe_gen().make(move.z);
            auto state = canonical_parity_matrix(ns.apply(move.vec));
            offer(std::move(move), std::move(state));
        }
    }
    seen.finalize();
    Stats scoring;
    score_finalists(proposals, config, seen, scoring);
    stats.nonfinite_score_count += scoring.nonfinite_score_count;
    // Equal neutral scores should not systematically exclude one source.
    PyRNG tie_rng(splitmix64_step(parent.base_seed + 1));
    for (auto& proposal : proposals) proposal.candidate.tie_key = tie_rng.rand_u64();
    if (proposals.empty()) return std::nullopt;
    auto best = std::ranges::min_element(proposals, [](const auto& a, const auto& b) {
        const auto& x = a.candidate;
        const auto& y = b.candidate;
        if (x.final_score != y.final_score) return x.final_score > y.final_score;
        if (x.pool_score != y.pool_score) return x.pool_score > y.pool_score;
        return x.tie_key < y.tie_key;
    });
    return std::move(*best);
}

static void walk_plateau(PolicyIterationContext& parent, NormalizedPolicyConfig& config,
                         GenerationOutput& generated, index_t seed, index_t add_seed, Result& result) {
    const auto original = canonical_parity_matrix(parent.data->P());
    const auto depth = static_cast<index_t>(config.pool.neutral_trials);
    const bool full = config.todd.pool.keep > 0;
    const int mode = parent.data->lazy_mode();
    auto next = best_neutral(parent, config, generated, original, result);
    while (next) {
        result.neutral_actions.push_back(export_candidate(next->candidate));
        result.neutral_states.push_back(std::move(next->state));
        ++result.neutral_trials;
        const auto& state = result.neutral_states.back();
        auto data = full && !mode ? MatrixWithData::for_full_todd(state)
                                  : std::make_shared<MatrixWithData>(state, full, mode);
        if (full) (void)data->index();
        auto ctx = make_policy_context(data, config, seed, add_seed);
        // The last permitted neutral step still gets its positive search.
        if (result.neutral_trials == depth) config.pool.neutral_trials = 0;
        GenerationOutput step(config, ctx.base_seed);
        auto actions = expand(ctx, config, step);
        result.neutral_z_researched += step.stats.z_researched;
        // Earlier steps necessarily had no positive finalists.
        merge_probe_stats(result.stats, step.stats, 0, actions.size());
        if (!actions.empty()) {
            std::ranges::sort(actions, [](const auto& a, const auto& b) {
                if (a.state.rows() != b.state.rows()) return a.state.rows() < b.state.rows();
                const auto& x = a.candidate;
                const auto& y = b.candidate;
                return scored_candidate_preferred(x, x.final_score, y, y.final_score);
            });
            for (auto& action : actions) {
                if (action.state.rows() >= original.rows()) continue;
                result.states.push_back(std::move(action.state));
                result.chosen.push_back(export_candidate(action.candidate));
                if (result.states.size() == std::size_t(config.selection.count)) break;
            }
            if (!result.states.empty()) return;
            break;
        }
        if (!step.neutral || step.neutral->moves.empty()) break;
        next = best_neutral(ctx, config, step, original, result);
    }
    // An unsuccessful walk contributes effort counters but no path.
    result.neutral_states.clear();
    result.neutral_actions.clear();
}

auto policy_iteration_impl(const std::shared_ptr<MatrixWithData>& data, PolicyConfig config, index_t seed,
                           index_t add_seed) -> Result {
    if (!data)
        throw std::runtime_error("data is null");

    auto normalized = normalize_policy_config(std::move(config));
    // Mixed searches always need the index before TOHPE for repeatable ties.
    if (normalized.todd.pool.keep > 0) (void)data->index();
    auto ctx = make_policy_context(data, normalized, seed, add_seed);
    GenerationOutput generated(normalized, ctx.base_seed);
    auto finalized = expand(ctx, normalized, generated);
    auto result = select_and_apply_candidates(ctx, normalized, finalized, generated.svs, generated.stats);
    ctx.full_gen.reset();
    if (result.states.empty() && generated.neutral && !generated.neutral->moves.empty())
        walk_plateau(ctx, normalized, generated, seed, add_seed, result);
    return result;
}

bool Candidate::at_least_single() const { return (k != k_single_sentinel<decltype(l)>()); }
bool Candidate::is_tohpe() const {
    return (k == k_single_sentinel<decltype(k)>()) && (l == k_single_sentinel<decltype(l)>());
}

void SeenValues::reserve(std::size_t n) { pool_scores_sorted.reserve(n); }

void SeenValues::observe(Int red, Int dim, float score) {
    red     = std::max<Int>(red, -1);
    dim     = std::max<Int>(dim, 0);
    max_red = std::max(max_red, red);
    max_dim = std::max(max_dim, dim);

    if (max_red > std::numeric_limits<Int>::max() - 2)
        throw std::overflow_error("SeenValues reduction frequency overflow");
    if (max_dim == std::numeric_limits<Int>::max())
        throw std::overflow_error("SeenValues dimension frequency overflow");

    if (red_freq.size() <= static_cast<std::size_t>(max_red) + 1)
        red_freq.resize(static_cast<std::size_t>(max_red) + 2, 0);
    if (dim_freq.size() <= static_cast<std::size_t>(max_dim))
        dim_freq.resize(static_cast<std::size_t>(max_dim) + 1, 0);
    ++red_freq[static_cast<std::size_t>(red + 1)];
    ++dim_freq[static_cast<std::size_t>(dim)];

    pool_scores_sorted.push_back(score);
    finalized = false;
}

void SeenValues::finalize() {
    if (finalized)
        return;

    auto build_suffix = [](const auto& freq, auto& suf) {
        using T = typename std::remove_reference_t<decltype(suf)>::value_type;
        suf.assign(freq.size() + 1, T{});
        for (std::size_t i = freq.size(); i-- > 0;)
            suf[i] = suf[i + 1] + freq[i];
    };

    std::ranges::sort(pool_scores_sorted);
    build_suffix(red_freq, red_suf);
    build_suffix(dim_freq, dim_suf);

    finalized = true;
}

Int SeenValues::better_red(Int r) const {
    assert(finalized);
    const auto signed_idx = static_cast<std::int64_t>(r) + 2;
    if (signed_idx < 0)
        return red_suf.empty() ? 0 : detail::checked_int_from_index(red_suf[0], "SeenValues red count overflow");
    const auto idx = static_cast<std::size_t>(signed_idx);
    if (idx >= red_freq.size())
        return 0;
    return detail::checked_int_from_index(red_suf[idx], "SeenValues red count overflow"); // > r
}

Int SeenValues::better_dim(Int d) const {
    assert(finalized);
    if (d < 0)
        return dim_suf.empty() ? 0 : detail::checked_int_from_index(dim_suf[0], "SeenValues dim count overflow");
    const auto idx = static_cast<std::size_t>(d) + 1;
    if (idx >= dim_freq.size())
        return 0;
    return detail::checked_int_from_index(dim_suf[idx], "SeenValues dim count overflow"); // > d
}

Int SeenValues::better_score(float s) const {
    assert(finalized);
    auto it = std::upper_bound(pool_scores_sorted.begin(), pool_scores_sorted.end(), s);
    return detail::checked_int_from_index(static_cast<index_t>(pool_scores_sorted.end() - it),
                                          "SeenValues score count overflow"); // > s
}

void SeenValues::merge_from(const SeenValues& other) {
    finalized            = false;
    max_red              = std::max(max_red, other.max_red);
    max_dim              = std::max(max_dim, other.max_dim);
    if (max_red > std::numeric_limits<Int>::max() - 2)
        throw std::overflow_error("SeenValues reduction frequency overflow");
    if (max_dim == std::numeric_limits<Int>::max())
        throw std::overflow_error("SeenValues dimension frequency overflow");
    auto add_vector_data = [](auto& init, const auto& other) {
        std::transform(other.begin(), other.end(), init.begin(), init.begin(), std::plus<>{});
    };
    dim_freq.resize(static_cast<std::size_t>(max_dim) + 1, 0);
    red_freq.resize(static_cast<std::size_t>(max_red) + 2, 0);
    add_vector_data(dim_freq, other.dim_freq);
    add_vector_data(red_freq, other.red_freq);

    pool_scores_sorted.insert(pool_scores_sorted.end(), other.pool_scores_sorted.begin(),
                              other.pool_scores_sorted.end());

    red_suf.clear();
    dim_suf.clear();
}

} // namespace todd
