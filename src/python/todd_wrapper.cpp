#include "matrix.hpp"
#include "nullspace.hpp"
#include "policy_expr.hpp"
#include "random.hpp"
#include "todd_generator.hpp"
#include "typedef.hpp"

#include <array>
#include <algorithm>
#include <cstddef>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sstream>
#include <string>
#include <utility>
#include <vector>


namespace py = pybind11;
using namespace todd;

template <class T> static std::string to_string_stream(const T& x) {
    std::ostringstream oss;
    oss << x;
    return oss.str();
}

static Row bitvec_from_list(std::size_t n, const std::vector<bool>& bits) {
    Row        bv(n);
    const auto k = std::min(n, bits.size());
    for (std::size_t i = 0; i < k; ++i)
        if (bits[i])
            bv.set(i);
    return bv;
}

// Older saved paths and frozen policies carry a disabled third source.
// Keep the pickle layout at the Python boundary only.
struct LegacyPrefixSearch {
    SamplingBudget sampling;
    SourcePool pool;
    Int actions_per_bucket;
    ZBucketSearch buckets;
};

static void check_legacy_source(const LegacyPrefixSearch& legacy) {
    if (legacy.pool.keep > 0 || legacy.pool.reserve > 0)
        throw py::value_error("TOHPEprefix has been removed. Use TohpeSearch or ToddSearch.");
}

// Lazy TOHPE is useful for a small number of non-one-hot probes, but repeated
// dense vectors eventually make its per-vector quadratic fingerprint work more
// expensive than building ToddIndex.  Measurements on the optimized extension
// (GF32: 1701 rows, GF64: 5103 rows) showed lazy winning through dense=2 and
// indexed search winning at dense=4.  Sparse-only lazy search remained faster
// through roughly rows/32 probes.  Keep the sparse threshold matrix-scaled.
static int default_tohpe_mode(const PolicyConfig& config, index_t rows) {
    if (config.todd.enabled())
        return 0;

    const auto sparse = std::max(config.tohpe.sampling.sparse, static_cast<Int>(0));
    const auto dense  = std::max(config.tohpe.sampling.dense, static_cast<Int>(0));
    const auto sparse_limit = std::max<Int>(32, static_cast<Int>(rows / 32));
    return dense <= 2 && sparse <= sparse_limit ? 20 : 0;
}

// Convert and canonicalize a C-style bool NumPy matrix into the compact core format.
static Matrix matrix_from_numpy(py::array_t<bool, py::array::c_style | py::array::forcecast> A) {
    if (A.ndim() != 2)
        throw py::value_error("Matrix.from_numpy expects 2D array");

    struct RowEntry {
        Row         row;
        std::size_t order;
    };

    const auto n_rows = A.shape(0);
    const auto n_cols = A.shape(1);

    std::vector<RowEntry> entries;
    entries.reserve(static_cast<std::size_t>(n_rows));
    auto buf = A.unchecked<2>();

    for (py::ssize_t i = 0; i < n_rows; ++i) {
        Row row(static_cast<index_t>(n_cols));
        for (py::ssize_t j = 0; j < n_cols; ++j) {
            if (buf(i, j))
                row.set(static_cast<index_t>(j));
        }
        if (!row.none())
            entries.push_back({std::move(row), static_cast<std::size_t>(i)});
    }

    if (entries.empty())
        return Matrix(0, 0);

    std::ranges::sort(entries, [](const RowEntry& lhs, const RowEntry& rhs) { return (lhs.row <=> rhs.row) < 0; });

    std::vector<RowEntry> kept;
    kept.reserve(entries.size());
    index_t active_cols = 0;
    for (std::size_t i = 0; i < entries.size();) {
        std::size_t j = i + 1;
        while (j < entries.size() && entries[i].row == entries[j].row)
            ++j;
        if (((j - i) & 1u) != 0) {
            auto first = entries.begin() + static_cast<std::ptrdiff_t>(i);
            auto last  = entries.begin() + static_cast<std::ptrdiff_t>(j);
            auto best  = std::min_element(first, last, [](const RowEntry& lhs, const RowEntry& rhs) {
                return lhs.order < rhs.order;
            });
            RowCView row = best->row.cview();
            for (auto p = row.find_first(); p != RowCView::npos; p = row.find_next(p))
                active_cols = std::max(active_cols, static_cast<index_t>(p + 1));
            kept.push_back({std::move(best->row), best->order});
        }
        i = j;
    }

    if (kept.empty())
        return Matrix(0, 0);

    std::ranges::sort(kept, [](const RowEntry& lhs, const RowEntry& rhs) { return lhs.order < rhs.order; });

    Matrix M(0, active_cols);
    M.reserve_rows(static_cast<index_t>(kept.size()));
    for (const RowEntry& entry : kept) {
        if (active_cols == entry.row.size()) {
            M.push_back(entry.row.cview());
            continue;
        }
        Row cropped(active_cols);
        RowCView row = entry.row.cview();
        for (auto p = row.find_first(); p != RowCView::npos && static_cast<index_t>(p) < active_cols;
             p = row.find_next(p)) {
            cropped.set(static_cast<index_t>(p));
        }
        M.push_back(cropped);
    }
    return M;
}

static py::array_t<bool> row_to_numpy(const Row& row) {
    py::array_t<bool> out(row.size());
    auto*             data = out.mutable_data();
    if (out.size() != 0)
        std::fill_n(data, static_cast<std::size_t>(out.size()), false);

    RowCView view = row.cview();
    for (auto p = view.find_first(); p != RowCView::npos && p < row.size(); p = view.find_next(p))
        data[static_cast<std::size_t>(p)] = true;
    return out;
}

static py::array_t<bool> matrix_to_numpy(const Matrix& M) {
    py::array_t<bool> out({M.rows(), M.cols()});
    auto*             data = out.mutable_data();
    if (out.size() != 0)
        std::fill_n(data, static_cast<std::size_t>(out.size()), false);

    const auto cols = static_cast<std::size_t>(M.cols());
    for (index_t i = 0; i < M.rows(); ++i) {
        RowCView row = M[i];
        const auto row_offset = static_cast<std::size_t>(i) * cols;
        for (auto p = row.find_first(); p != RowCView::npos && p < M.cols(); p = row.find_next(p))
            data[row_offset + static_cast<std::size_t>(p)] = true;
    }
    return out;
}

static Int parse_one_hot_budget(py::handle value) {
    if (py::isinstance<py::str>(value)) {
        const auto text = py::cast<std::string>(value);
        if (text == "all")
            return k_all_one_hot_samples;
        throw py::value_error("SamplingBudget.one_hot string value must be 'all'");
    }
    return value.cast<Int>();
}

static py::object one_hot_budget_to_python(Int value) {
    if (value < 0)
        return py::str("all");
    return py::int_(value);
}

static std::string int_repr(Int value) { return std::to_string(static_cast<long long>(value)); }

static std::string one_hot_budget_repr(Int value) {
    if (value < 0)
        return "'all'";
    return int_repr(value);
}

static std::string sampling_budget_repr(const SamplingBudget& s) {
    return "SamplingBudget(one_hot=" + one_hot_budget_repr(s.one_hot) +
           ", sparse=" + int_repr(s.sparse) +
           ", dense=" + int_repr(s.dense) +
           ", sparse_max_weight=" + int_repr(s.sparse_max_weight) + ")";
}

static std::string source_pool_repr(const SourcePool& p) {
    return "SourcePool(keep=" + int_repr(p.keep) +
           ", reserve=" + int_repr(p.reserve) + ")";
}

static py::tuple candidate_to_tuple(const CandidateExport& c) {
    py::object tD = (c.tohpe_dim == -1) ? py::none() : py::object(py::int_(c.tohpe_dim));
    py::object k  = (c.k == k_single_sentinel<Int>()) ? py::none() : py::object(py::int_(c.k));
    py::object l  = (c.l == k_single_sentinel<Int>()) ? py::none() : py::object(py::int_(c.l));
    return py::make_tuple(c.pool_score, c.final_score, c.reduction, k, l, c.basis_dim, c.bucket_size, tD,
                          c.num_better_dim, c.num_better_red, c.num_better_pool_score, c.pool_size,
                          c.pool_tohpe_size, 0, c.pool_todd_size, c.source);
}

struct PyTohpeGenerator {
    std::shared_ptr<MatrixWithData> data;
    TohpeGenerator                  gen;

    explicit PyTohpeGenerator(std::shared_ptr<MatrixWithData> d) : data(std::move(d)), gen(data) {}

    NullSpace     make(const Row& z) const { return gen.make(z); }
    NullSpace     make1(index_t row) const { return gen.make(row); }
    NullSpace     make2(index_t row1, index_t row2) const { return gen.make(row1, row2); }
    Row           best_z(const Row& y) const { return gen.best_z(y); }
    const Matrix& P() const noexcept { return data->P(); }
};

struct PyToddGenerator {
    std::shared_ptr<MatrixWithData> data;
    FullToddGenerator               gen;

    explicit PyToddGenerator(std::shared_ptr<MatrixWithData> d) : data(std::move(d)), gen(data) {}

    NullSpace     make(const Row& z) const { return gen.make(z); }
    NullSpace     make1(index_t row) const { return gen.make(row); }
    NullSpace     make2(index_t row1, index_t row2) const { return gen.make(row1, row2); }
    const Matrix& P() const noexcept { return data->P(); }
};

PYBIND11_MODULE(pyvartodd, m) {
py::class_<Row>(m, "BitVec")
    .def(py::init<std::size_t>(), py::arg("n"))
    .def(py::init(&bitvec_from_list), py::arg("n"), py::arg("bits"))
    .def_static(
        "from_numpy",
        [](py::array_t<bool, py::array::forcecast> a) {
            if (a.ndim() != 1)
                throw py::value_error("BitVec.from_numpy expects 1D array");

            const auto n = a.shape(0);
            Row        bv(static_cast<index_t>(n));
            auto r = a.unchecked<1>();
            for (py::ssize_t i = 0; i < n; ++i)
                if (r(i))
                    bv.set(static_cast<std::size_t>(i));
            return bv;
        },
        py::arg("a"))
    .def("to_numpy", &row_to_numpy)
    .def("__len__", &Row::size)
    .def("size", &Row::size)
    .def("count", &Row::count)
    .def("__getitem__",
            [](const Row& b, std::size_t i) {
                if (i >= b.size())
                    throw py::index_error();
                return b.test(i);
            })
    .def("__setitem__",
            [](Row& b, std::size_t i, bool v) {
                if (i >= b.size())
                    throw py::index_error();
                if (v)
                    b.set(i);
                else
                    b.reset(i);
            })
    .def(
        "__xor__",
        [](const Row& a, const Row& b) {
            if (a.size() != b.size())
                throw py::value_error("size mismatch");
            auto r = a;
            r ^= b;
            return r;
        },
        py::is_operator())
    .def(
        "__ixor__",
        [](Row& a, const Row& b) {
            if (a.size() != b.size())
                throw py::value_error("size mismatch");
            a ^= b;
            return std::ref(a);
        },
        py::is_operator())
    .def("to_list",
            [](const Row& b) {
                std::vector<bool> out(b.size());
                RowCView view = b.cview();
                for (auto p = view.find_first(); p != RowCView::npos && p < b.size(); p = view.find_next(p))
                    out[static_cast<std::size_t>(p)] = true;
                return out;
            })
    .def("__repr__", [](const Row& b) { return to_string_stream(b); });

py::class_<Matrix>(m, "Matrix")
    .def(py::init<index_t, index_t>(), py::arg("rows"), py::arg("cols"))
    .def_static("zeros", &Matrix::zeros, py::arg("rows"), py::arg("cols"))
    .def_static("identity", &Matrix::identity, py::arg("n"))
    .def_static("from_rows", &Matrix::from_rows, py::arg("rows"))
    .def_static("from_numpy", &matrix_from_numpy)
    .def("to_numpy",
            [](const Matrix& M) { return matrix_to_numpy(M); })
    .def_property_readonly("rows", &Matrix::rows)
    .def_property_readonly("cols", &Matrix::cols)
    .def("__len__", &Matrix::rows)
    .def("transpose", &Matrix::transpose)
    .def("append_right_inplace", &Matrix::append_right_inplace, py::return_value_policy::reference_internal)
    .def("append_down_inplace", &Matrix::append_down_inplace, py::return_value_policy::reference_internal)
    .def("__getitem__",
            [](const Matrix& M, index_t i) {
                if (i >= M.rows())
                    throw py::index_error();
                return Row(M[i]);
            })
    .def("__setitem__",
            [](Matrix& M, index_t i, const Row& r) {
                if (i >= M.rows())
                    throw py::index_error();
                if (M.cols() != r.size())
                    throw py::value_error("row size mismatch");
                assign(M[i], r);
            })
    .def("__eq__", &Matrix::operator==, py::is_operator())
    .def("__ne__", &Matrix::operator!=, py::is_operator())
    .def(
        "__add__", [](const Matrix& A, const Matrix& B) { return A + B; }, py::is_operator())
    .def(
        "__iadd__",
        [](Matrix& A, const Matrix& B) {
            A += B;
            return std::ref(A);
        },
        py::is_operator())
    .def(
        "__mul__", [](const Matrix& A, const Matrix& B) { return A * B; }, py::is_operator())
    .def(
        "__matmul__", [](const Matrix& A, const Row& v) { return A * v; }, py::is_operator())
    .def(
        "seed",
        [](const Matrix& mat, std::uint32_t base_seed, std::uint32_t step) {
            return matrix_seed(mat, base_seed, step);
        },
        py::arg("base_seed") = 0U, py::arg("add_seed") = 0U)
    .def("__repr__", [](const Matrix& M) { return to_string_stream(M); })
    .def(py::pickle(
        [](const Matrix& M) { return matrix_to_numpy(M); },
        [](py::array_t<bool> arr) {
            py::array_t<bool, py::array::c_style | py::array::forcecast> compact(arr);
            return matrix_from_numpy(compact);
        }));
py::class_<Tensor3D>(m, "Tensor3D")
    .def(py::init<index_t>())
    .def(py::init<const Matrix&>())
    .def_property_readonly("n", &Tensor3D::n)
    .def("get", &Tensor3D::get)
    .def("to_numpy",
            [](const Tensor3D& T) {
                py::array_t<bool> out({T.n(), T.n(), T.n()});
                auto*             data = out.mutable_data();
                if (out.size() != 0)
                    std::fill_n(data, static_cast<std::size_t>(out.size()), false);

                const auto n = static_cast<std::size_t>(T.n());
                const auto n2 = n * n;
                RowCView bits = T.data().cview();
                for (auto p = bits.find_first(); p != RowCView::npos; p = bits.find_next(p)) {
                    const auto lin = static_cast<std::size_t>(p);
                    const auto i   = lin % n;
                    const auto j   = (lin / n) % n;
                    const auto k   = lin / n2;
                    data[(i * n + j) * n + k] = true;
                }
                return out;
            })
    .def("__eq__", &Tensor3D::operator==, py::is_operator())
    .def("__ne__", &Tensor3D::operator!=, py::is_operator());

py::class_<MatrixWithData, std::shared_ptr<MatrixWithData>>(m, "MatrixWithData")
    .def(py::init([](Matrix P, bool build_full_todd, int tohpe_mode) {
             return std::make_shared<MatrixWithData>(std::move(P), build_full_todd, tohpe_mode);
         }),
         py::arg("P"), py::arg("build_full_todd") = true, py::arg("tohpe_mode") = 0)
    .def_property_readonly("P", &MatrixWithData::P, py::return_value_policy::reference_internal)
    .def_property_readonly("tohpe_basis", &MatrixWithData::tohpe_basis, py::return_value_policy::reference_internal)
    .def_property_readonly("tohpe_mode", &MatrixWithData::lazy_mode)
    .def("tohpe_dim", [](const MatrixWithData& M) { return M.tohpe_basis().rows(); });

py::class_<NullSpace>(m, "NullSpace")
    .def("apply", [](const NullSpace& self, const Row& row) { return self.apply(row); })
    .def("rank_divergence", [](const NullSpace& self, const Row& row) { return self.rank_divergence(row); })
    .def("linear_combination", [](const NullSpace& self, const Row& row) { return self.linear_combination(row); })
    .def_property_readonly("basis", &NullSpace::basis, py::return_value_policy::reference_internal)
    .def_property_readonly("P", &NullSpace::P, py::return_value_policy::reference_internal)
    .def_property_readonly("z", &NullSpace::vector, py::return_value_policy::reference_internal);

py::class_<PyTohpeGenerator>(m, "TohpeGenerator")
    .def(py::init<std::shared_ptr<MatrixWithData>>(), py::arg("data"))
    .def("make", &PyTohpeGenerator::make, py::arg("z"), py::return_value_policy::move, py::keep_alive<0, 1>())
    .def("make1", &PyTohpeGenerator::make1, py::arg("row"), py::return_value_policy::move, py::keep_alive<0, 1>())
    .def("make2", &PyTohpeGenerator::make2, py::arg("row1"), py::arg("row2"), py::return_value_policy::move,
            py::keep_alive<0, 1>())
    .def("best_z", &PyTohpeGenerator::best_z)
    .def_property_readonly("P", &PyTohpeGenerator::P, py::return_value_policy::reference_internal);

py::class_<PyToddGenerator>(m, "ToddGenerator")
    .def(py::init<std::shared_ptr<MatrixWithData>>(), py::arg("data"))
    .def("make", &PyToddGenerator::make, py::arg("z"), py::return_value_policy::move, py::keep_alive<0, 1>())
    .def("make1", &PyToddGenerator::make1, py::arg("row"), py::return_value_policy::move, py::keep_alive<0, 1>())
    .def("make2", &PyToddGenerator::make2, py::arg("row1"), py::arg("row2"), py::return_value_policy::move,
            py::keep_alive<0, 1>())
    .def_property_readonly("P", &PyToddGenerator::P, py::return_value_policy::reference_internal);

py::class_<PyRNG>(m, "RNG")
    .def(py::init<>())
    .def(py::init<std::uint32_t>(), py::arg("seed"))
    .def("rand_int", &PyRNG::rand_int)
    .def("rand_double", &PyRNG::rand_double, py::arg("low") = 0.0, py::arg("high") = 1.0)
    .def("random", &PyRNG::random_raw)
    .def("seed", &PyRNG::seed)
    .def("sample_bitvec", &PyRNG::sample_bitvector);

py::class_<CandidateExport>(m, "CandidateExport")
    .def(py::init<>())
    .def_readwrite("pool_score", &CandidateExport::pool_score)
    .def_readwrite("final_score", &CandidateExport::final_score)
    .def_readwrite("reduction", &CandidateExport::reduction)
    .def_readwrite("k", &CandidateExport::k)
    .def_readwrite("l", &CandidateExport::l)
    .def_readwrite("basis_dim", &CandidateExport::basis_dim)
    .def_readwrite("tohpe_dim", &CandidateExport::tohpe_dim)
    .def_readwrite("bucket_size", &CandidateExport::bucket_size)
    .def_readwrite("num_better_dim", &CandidateExport::num_better_dim)
    .def_readwrite("num_better_red", &CandidateExport::num_better_red)
    .def_readwrite("num_better_pool_score", &CandidateExport::num_better_pool_score)
    .def_readwrite("pool_size", &CandidateExport::pool_size)
    .def_readwrite("pool_tohpe_size", &CandidateExport::pool_tohpe_size)
    .def_property_readonly("pool_tohpeprefix_size", [](const CandidateExport&) { return 0; })
    .def_readwrite("pool_todd_size", &CandidateExport::pool_todd_size)
    .def_readwrite("src", &CandidateExport::src)
    .def_readwrite("source", &CandidateExport::source)
    .def("__repr__", [](const CandidateExport& c) {
        return "CandidateExport(score=" + std::to_string(c.pool_score) +
                ", reduction=" + int_repr(c.reduction) + ", k=" + int_repr(c.k) +
                ", l=" + int_repr(c.l) + ", basis_dim=" + int_repr(c.basis_dim) +
                ", tohpe_dim=" + int_repr(c.tohpe_dim) +
                ", bucket_size=" + int_repr(c.bucket_size) +
                ", pool_size=" + int_repr(c.pool_size) +
                ", pool_tohpe_size=" + int_repr(c.pool_tohpe_size) +
                ", pool_todd_size=" + int_repr(c.pool_todd_size) +
                ", source=" + int_repr(c.source) + ")";
    })
    .def(py::pickle(
        [](const CandidateExport& c) {
            return py::make_tuple(
                c.pool_score,
                c.final_score,
                c.reduction,
                c.k,
                c.l,
                c.basis_dim,
                c.tohpe_dim,
                c.bucket_size,
                c.num_better_dim,
                c.num_better_red,
                c.num_better_pool_score,
                c.pool_size,
                c.pool_tohpe_size,
                0,
                c.pool_todd_size,
                c.source,
                c.src
            );
        },
        [](py::tuple t) { 
            if (t.size() != 11 && t.size() != 14 && t.size() != 16 && t.size() != 17)
                throw std::runtime_error("Invalid state!");

            CandidateExport c;
            
            c.pool_score = t[0].cast<decltype(c.pool_score)>();
            c.final_score = t[1].cast<decltype(c.final_score)>();
            c.reduction = t[2].cast<decltype(c.reduction)>();
            c.k = t[3].cast<decltype(c.k)>();
            c.l = t[4].cast<decltype(c.l)>();
            c.basis_dim = t[5].cast<decltype(c.basis_dim)>();
            c.tohpe_dim = t[6].cast<decltype(c.tohpe_dim)>();
            c.bucket_size = t[7].cast<decltype(c.bucket_size)>();
            c.num_better_dim = t[8].cast<decltype(c.num_better_dim)>();
            c.num_better_red = t[9].cast<decltype(c.num_better_red)>();
            c.num_better_pool_score = t[10].cast<decltype(c.num_better_pool_score)>();
            if (t.size() == 14 || t.size() >= 16) {
                c.pool_size = t[11].cast<decltype(c.pool_size)>();
                c.pool_tohpe_size = t[12].cast<decltype(c.pool_tohpe_size)>();
                if (t.size() >= 16) {
                    c.pool_todd_size = t[14].cast<decltype(c.pool_todd_size)>();
                    c.source = t[15].cast<decltype(c.source)>();
                } else {
                    c.pool_todd_size = t[13].cast<decltype(c.pool_todd_size)>();
                }
            }
            
            if (t.size() == 17) c.src = t[16].cast<std::string>();
            return c;
        }
    ));

// ---------------- Stats ----------------
py::class_<Stats>(m, "Stats")
    .def(py::init<>())
    .def_readwrite("total", &Stats::total)
    .def_readwrite("z_researched", &Stats::z_researched)
    .def_readonly("todd_screened", &Stats::todd_screened)
    .def_readonly("todd_skipped", &Stats::todd_skipped)
    .def_readwrite("nonzero", &Stats::nonzero)
    .def_readwrite("evaluated", &Stats::evaluated)
    .def_readwrite("rejected", &Stats::rejected)
    .def_readwrite("mean_mr", &Stats::mean_mr)
    .def_readwrite("mean_basis", &Stats::mean_basis)
    .def_readwrite("mean_reduction", &Stats::mean_reduction)
    .def_readwrite("mean_score", &Stats::mean_score)
    .def_readwrite("accepted", &Stats::accepted)
    .def_readwrite("accepted_tohpe", &Stats::accepted_tohpe)
    .def_property_readonly("accepted_tohpeprefix", [](const Stats&) { return 0; })
    .def_readwrite("accepted_todd", &Stats::accepted_todd)
    .def_readwrite("max_tohpe_dim", &Stats::max_final_tohpe_dim)
    .def_readwrite("mean_tohpe_dim", &Stats::mean_final_tohpe_dim)
    .def_readwrite("max_score", &Stats::max_pool_score)
    .def_readwrite("max_basis", &Stats::max_basis)
    .def_readwrite("max_reduction", &Stats::max_reduction)
    .def_readwrite("max_bucket", &Stats::max_bucket)
    // Candidates whose policy score came out NaN or infinite. Non-zero means
    // the policy is producing meaningless orderings, not that the run failed --
    // such scores are neutralized so selection stays deterministic.
    .def_readwrite("nonfinite_score_count", &Stats::nonfinite_score_count)
    .def("__repr__", [](const Stats& s) {
        return "Stats(total=" + std::to_string(s.total) +
                ", z_researched=" + std::to_string(s.z_researched) +
                ", nonzero=" + std::to_string(s.nonzero) +
                ", accepted=" + std::to_string(s.accepted) +
                ", accepted_tohpe=" + std::to_string(s.accepted_tohpe) +
                ", accepted_todd=" + std::to_string(s.accepted_todd) +
                ", mean_score=" + std::to_string(s.mean_score) + ", max_score=" + std::to_string(s.max_pool_score) +
                ", max_basis=" + int_repr(s.max_basis) +
                ", max_reduction=" + int_repr(s.max_reduction) + ")";
    })
    .def(py::pickle(
        [](const Stats& s) {
            return py::make_tuple(
                s.total,
                s.z_researched,
                s.nonzero,
                s.mean_mr,
                s.mean_basis,
                s.mean_reduction,
                s.mean_score,
                s.accepted,
                s.accepted_todd,
                s.accepted_tohpe,
                s.max_final_tohpe_dim,
                s.mean_final_tohpe_dim,
                s.max_pool_score,
                s.max_basis,
                s.max_reduction,
                s.max_bucket,
                0, // legacy third source
                s.nonfinite_score_count,
                s.todd_screened,
                s.todd_skipped
            );
        },
        [](py::tuple t) {
            if (t.size() < 14 || (t.size() > 18 && t.size() != 20))
                throw std::runtime_error("Invalid state!");

            Stats s;
            s.total = t[0].cast<decltype(s.total)>();
            if (t.size() >= 16) {
                s.z_researched = t[1].cast<decltype(s.z_researched)>();
                s.nonzero = t[2].cast<decltype(s.nonzero)>();
                s.mean_mr = t[3].cast<decltype(s.mean_mr)>();
                s.mean_basis = t[4].cast<decltype(s.mean_basis)>();
                s.mean_reduction = t[5].cast<decltype(s.mean_reduction)>();
                s.mean_score = t[6].cast<decltype(s.mean_score)>();
                s.accepted = t[7].cast<decltype(s.accepted)>();
                s.accepted_todd = t[8].cast<decltype(s.accepted_todd)>();
                s.accepted_tohpe = t[9].cast<decltype(s.accepted_tohpe)>();
                s.max_final_tohpe_dim = t[10].cast<decltype(s.max_final_tohpe_dim)>();
                s.mean_final_tohpe_dim = t[11].cast<decltype(s.mean_final_tohpe_dim)>();
                s.max_pool_score = t[12].cast<decltype(s.max_pool_score)>();
                s.max_basis = t[13].cast<decltype(s.max_basis)>();
                s.max_reduction = t[14].cast<decltype(s.max_reduction)>();
                s.max_bucket = t[15].cast<decltype(s.max_bucket)>();
                if (t.size() >= 18)
                    s.nonfinite_score_count = t[17].cast<index_t>();
                if (t.size() == 20) {
                    s.todd_screened = t[18].cast<index_t>();
                    s.todd_skipped = t[19].cast<index_t>();
                }
            } else if (t.size() == 15 && py::isinstance<py::int_>(t[2])) {
                s.z_researched = t[1].cast<decltype(s.z_researched)>();
                s.nonzero = t[2].cast<decltype(s.nonzero)>();
                s.mean_mr = t[3].cast<decltype(s.mean_mr)>();
                s.mean_basis = t[4].cast<decltype(s.mean_basis)>();
                s.mean_reduction = t[5].cast<decltype(s.mean_reduction)>();
                s.mean_score = t[6].cast<decltype(s.mean_score)>();
                s.accepted = t[7].cast<decltype(s.accepted)>();
                s.accepted_tohpe = t[8].cast<decltype(s.accepted_tohpe)>();
                if (s.accepted + s.accepted_tohpe == s.nonzero) {
                    s.accepted_todd = s.accepted;
                    s.accepted = s.nonzero;
                } else if (s.accepted >= s.accepted_tohpe) {
                    s.accepted_todd = s.accepted - s.accepted_tohpe;
                }
                s.max_final_tohpe_dim = t[9].cast<decltype(s.max_final_tohpe_dim)>();
                s.mean_final_tohpe_dim = t[10].cast<decltype(s.mean_final_tohpe_dim)>();
                s.max_pool_score = t[11].cast<decltype(s.max_pool_score)>();
                s.max_basis = t[12].cast<decltype(s.max_basis)>();
                s.max_reduction = t[13].cast<decltype(s.max_reduction)>();
                s.max_bucket = t[14].cast<decltype(s.max_bucket)>();
            } else {
                const bool legacy_extra_counter = t.size() == 15;
                const std::size_t skip = legacy_extra_counter ? 1 : 0;
                s.z_researched = s.total;
                s.nonzero = t[1].cast<decltype(s.nonzero)>();
                s.mean_mr = t[2].cast<decltype(s.mean_mr)>();
                s.mean_basis = t[3].cast<decltype(s.mean_basis)>();
                s.mean_reduction = t[4].cast<decltype(s.mean_reduction)>();
                s.mean_score = t[5].cast<decltype(s.mean_score)>();
                s.accepted = t[6].cast<decltype(s.accepted)>();
                s.accepted_tohpe = t[7 + skip].cast<decltype(s.accepted_tohpe)>();
                if (s.accepted + s.accepted_tohpe == s.nonzero) {
                    s.accepted_todd = s.accepted;
                    s.accepted = s.nonzero;
                } else if (s.accepted >= s.accepted_tohpe) {
                    s.accepted_todd = s.accepted - s.accepted_tohpe;
                }
                s.max_final_tohpe_dim = t[8 + skip].cast<decltype(s.max_final_tohpe_dim)>();
                s.mean_final_tohpe_dim = t[9 + skip].cast<decltype(s.mean_final_tohpe_dim)>();
                s.max_pool_score = t[10 + skip].cast<decltype(s.max_pool_score)>();
                s.max_basis = t[11 + skip].cast<decltype(s.max_basis)>();
                s.max_reduction = t[12 + skip].cast<decltype(s.max_reduction)>();
                s.max_bucket = t[13 + skip].cast<decltype(s.max_bucket)>();
            }
            
            return s;
        }
    ));
    // ---------------- Result ----------------
    py::class_<Result>(m, "Result")
        .def(py::init<>())
        .def_readwrite("chosen", &Result::chosen)
        .def_readwrite("states", &Result::states)
        .def_readonly("neutral_actions", &Result::neutral_actions)
        .def_readonly("neutral_states", &Result::neutral_states)
        .def_readonly("neutral_trials", &Result::neutral_trials)
        .def_readonly("neutral_revisits", &Result::neutral_revisits)
        .def_readonly("neutral_z_researched", &Result::neutral_z_researched)
        .def_readwrite("stats", &Result::stats)
        .def_readwrite("seed", &Result::seed)
        .def("__repr__", [](const Result& r) {
            return "Result(chosen=" + std::to_string(r.chosen.size()) + ", states=" + std::to_string(r.states.size()) +
                   ", seed=" + std::to_string(static_cast<unsigned long long>(r.seed)) + ")";
        });

    // Compiled policy expression. Constructed from the flat program the Python
    // authoring layer emits: parallel opcode/argument arrays, the literal pool,
    // the free-scalar count, and the site whose knob set it is validated
    // against. Structural validation happens in the constructor, so an
    // instance that exists is safe to evaluate.
    py::class_<PolicyProgram>(m, "PolicyProgram")
        .def(py::init([](const std::vector<int>& ops, const std::vector<int>& args,
                         const std::vector<float>& consts, std::size_t n_params, int site) {
                 if (ops.size() != args.size())
                     throw std::runtime_error("PolicyProgram: ops and args must have equal length");
                 std::vector<Instr> code;
                 code.reserve(ops.size());
                 for (std::size_t i = 0; i < ops.size(); ++i) {
                     if (ops[i] < 0 || args[i] < 0 || args[i] > 0xFFFF)
                         throw std::runtime_error("PolicyProgram: opcode or argument out of range");
                     code.push_back(Instr{static_cast<Op>(ops[i]), static_cast<std::uint16_t>(args[i])});
                 }
                 return PolicyProgram(std::move(code), consts, n_params, static_cast<PolicySite>(site));
             }),
             py::arg("ops"), py::arg("args"), py::arg("consts"), py::arg("n_params") = 0,
             py::arg("site") = static_cast<int>(PolicySite::Finalization))
        .def_property_readonly("n_params", &PolicyProgram::n_params)
        .def_property_readonly("site", [](const PolicyProgram& p) { return static_cast<int>(p.site()); })
        .def_property_readonly("used_knobs",
                               [](const PolicyProgram& p) {
                                   std::vector<std::string> names;
                                   for (std::size_t i = 0; i < k_knob_count; ++i)
                                       if (p.uses(static_cast<Knob>(i)))
                                           names.emplace_back(knob_name(static_cast<Knob>(i)));
                                   return names;
                               })
        .def_property_readonly("ops",
                               [](const PolicyProgram& p) {
                                   std::vector<int> ops;
                                   for (const Instr& in : p.code())
                                       ops.push_back(static_cast<int>(in.op));
                                   return ops;
                               })
        .def_property_readonly("args",
                               [](const PolicyProgram& p) {
                                   std::vector<int> args;
                                   for (const Instr& in : p.code())
                                       args.push_back(static_cast<int>(in.arg));
                                   return args;
                               })
        .def_property_readonly("consts",
                               [](const PolicyProgram& p) {
                                   return std::vector<float>(p.consts().begin(), p.consts().end());
                               })
        // Evaluate on explicit knob values -- used by tests and by the
        // load-time probe pass to check a policy stays finite.
        .def(
            "evaluate",
            [](const PolicyProgram& p, const py::kwargs& kwargs) {
                for (const auto& item : kwargs) {
                    const auto name = py::cast<std::string>(item.first);
                    bool known = name == "params";
                    for (std::size_t i = 0; i < k_knob_count; ++i)
                        known |= name == knob_name(static_cast<Knob>(i));
                    if (!known) throw py::value_error("Unknown knob value: " + name);
                }
                KnobFrame f{};
                const auto get = [&](const char* name, float fallback) {
                    return kwargs.contains(name) ? kwargs[name].cast<float>() : fallback;
                };
                f.red = get("red", 0.0f);
                f.dim = get("dim", 0.0f);
                f.bucket = get("bucket", 0.0f);
                f.yw = get("yw", 0.0f);
                f.zw = get("zw", 0.0f);
                f.zsize = get("zsize", 1.0f);
                f.max_red = get("max_red", 0.0f);
                f.tohpe = get("tohpe", 0.0f);
                f.rank_red = get("rank_red", 0.0f);
                f.rank_dim = get("rank_dim", 0.0f);
                f.rank_score = get("rank_score", 0.0f);
                f.pool_size = get("pool_size", 0.0f);
                f.population_size = get("population_size", 0.0f);
                f.pool_tohpe = get("pool_tohpe", 0.0f);
                f.pool_todd = get("pool_todd", 0.0f);
                f.source = get("source", 0.0f);
                f.bucket_id = get("bucket_id", 0.0f);
                f.k_idx = get("k_idx", 0.0f);
                f.l_idx = get("l_idx", 0.0f);
                f.dn = get("dn", 1.0f);
                f.wvwn = get("ysize", get("wvwn", 1.0f));
                if (kwargs.contains("ysize") && kwargs.contains("wvwn") &&
                    get("ysize", 1.0f) != get("wvwn", 1.0f))
                    throw py::value_error("ysize and wvwn must agree");
                std::vector<float> params;
                if (kwargs.contains("params"))
                    params = kwargs["params"].cast<std::vector<float>>();
                // Explicit overrides are for this Python probe only. Substitute
                // constants without adding branches to per-candidate evaluation.
                std::vector<Instr> code(p.code().begin(), p.code().end());
                std::vector<float> consts(p.consts().begin(), p.consts().end());
                for (auto& in : code) {
                    if (in.op != Op::LoadKnob) continue;
                    const char* name = knob_name(static_cast<Knob>(in.arg));
                    if (!kwargs.contains(name)) continue;
                    if (consts.size() > std::numeric_limits<std::uint16_t>::max())
                        throw py::value_error("Too many constants for explicit knob overrides");
                    in.op = Op::LoadConst;
                    in.arg = static_cast<std::uint16_t>(consts.size());
                    consts.push_back(get(name, 0.0f));
                }
                return PolicyProgram(std::move(code), std::move(consts), p.n_params(), p.site()).eval(f, params);
            })
        .def("__repr__",
             [](const PolicyProgram& p) {
                 return "PolicyProgram(len=" + std::to_string(p.code().size()) +
                        ", n_params=" + std::to_string(p.n_params()) + ")";
             })
        .def(py::pickle(
            [](const PolicyProgram& p) {
                std::vector<int> ops, args;
                for (const Instr& in : p.code()) {
                    ops.push_back(static_cast<int>(in.op));
                    args.push_back(static_cast<int>(in.arg));
                }
                return py::make_tuple(ops, args, std::vector<float>(p.consts().begin(), p.consts().end()),
                                      p.n_params(), static_cast<int>(p.site()));
            },
            [](py::tuple t) {
                if (t.size() != 5)
                    throw std::runtime_error("Invalid state for PolicyProgram");
                const auto ops    = t[0].cast<std::vector<int>>();
                const auto args   = t[1].cast<std::vector<int>>();
                auto consts = t[2].cast<std::vector<float>>();
                if (ops.size() != args.size())
                    throw std::runtime_error("Invalid instruction arrays for PolicyProgram");
                std::vector<Instr> code;
                code.reserve(ops.size());
                for (std::size_t i = 0; i < ops.size(); ++i) {
                    Instr instr{static_cast<Op>(ops[i]), static_cast<std::uint16_t>(args[i])};
                    // Disabled-source counts/fractions in archived GF programs were zero.
                    if (instr.op == Op::LoadKnob && (instr.arg == static_cast<unsigned>(Knob::pool_prefix) ||
                                                     instr.arg == static_cast<unsigned>(Knob::f_prefix))) {
                        if (consts.size() > std::numeric_limits<std::uint16_t>::max())
                            throw std::runtime_error("Too many constants in legacy PolicyProgram");
                        instr = Instr{Op::LoadConst, static_cast<std::uint16_t>(consts.size())};
                        consts.push_back(0);
                    }
                    code.push_back(instr);
                }
                return PolicyProgram(std::move(code), std::move(consts), t[3].cast<std::size_t>(),
                                     static_cast<PolicySite>(t[4].cast<int>()));
            }));

    // Knob metadata, so the Python layer and any generated documentation read
    // the availability table from the engine rather than a second copy.
    m.def("policy_knob_names", []() {
        std::vector<std::string> names;
        for (std::size_t i = 0; i < k_knob_count; ++i)
            names.emplace_back(knob_name(static_cast<Knob>(i)));
        return names;
    });
    m.def(
        "policy_site_knobs",
        [](int site) {
            const KnobMask           mask = site_available_knobs(static_cast<PolicySite>(site));
            std::vector<std::string> names;
            for (std::size_t i = 0; i < k_knob_count; ++i)
                if (mask.test(i))
                    names.emplace_back(knob_name(static_cast<Knob>(i)));
            return names;
        },
        py::arg("site"));

    // The two compiled expressions, each with its own free scalars, so p.w(0)
    // means "this expression's first parameter" in both and the scores can be
    // written and tuned independently.
    py::class_<PolicyScores>(m, "PolicyScores")
        .def(py::init([](PolicyProgram exploration, PolicyProgram final,
                         std::vector<float> exploration_params, std::vector<float> final_params) {
                 return PolicyScores{std::move(exploration), std::move(final),
                                     std::move(exploration_params), std::move(final_params)};
             }),
             py::arg("exploration")        = greedy_reduction_program(PolicySite::ExplorationZ),
             py::arg("final")              = greedy_reduction_program(PolicySite::Finalization),
             py::arg("exploration_params") = std::vector<float>{},
             py::arg("final_params")       = std::vector<float>{})
        .def_readwrite("exploration", &PolicyScores::exploration)
        .def_readwrite("final", &PolicyScores::final)
        .def_readwrite("exploration_params", &PolicyScores::exploration_params)
        .def_readwrite("final_params", &PolicyScores::final_params)
        .def("__repr__",
             [](const PolicyScores& s) {
                 return "PolicyScores(exploration_params=" + std::to_string(s.exploration_params.size()) +
                        ", final_params=" + std::to_string(s.final_params.size()) + ")";
             })
        .def(py::pickle(
            [](const PolicyScores& s) {
                return py::make_tuple(s.exploration, s.final, s.exploration_params, s.final_params);
            },
            [](py::tuple t) {
                if (t.size() != 4)
                    throw std::runtime_error("Invalid state for PolicyScores");
                return PolicyScores{t[0].cast<PolicyProgram>(), t[1].cast<PolicyProgram>(),
                                    t[2].cast<std::vector<float>>(), t[3].cast<std::vector<float>>()};
            }));

    py::class_<ActionSelection>(m, "ActionSelection")
        .def(py::init([](Int count, std::string mode, float temperature) {
                 return ActionSelection{count, std::move(mode), temperature};
             }),
             py::arg("count") = 1, py::arg("mode") = "best", py::arg("temperature") = 0.0f)
        .def_readwrite("count", &ActionSelection::count)
        .def_readwrite("mode", &ActionSelection::mode)
        .def_readwrite("temperature", &ActionSelection::temperature)
        .def("__repr__", [](const ActionSelection& s) {
            return "ActionSelection(count=" + int_repr(s.count) + ", mode='" + s.mode +
                   "', temperature=" + std::to_string(s.temperature) + ")";
        })
        .def(py::pickle(
            [](const ActionSelection& s) { return py::make_tuple(s.count, s.mode, s.temperature); },
            [](py::tuple t) {
                if (t.size() != 3)
                    throw std::runtime_error("Invalid state for ActionSelection");
                return ActionSelection{t[0].cast<Int>(), t[1].cast<std::string>(), t[2].cast<float>()};
            }));

    py::class_<ActionPool>(m, "ActionPool")
        .def(py::init([](Int final_size, Int neutral_trials, Int neutral_pool) {
            if (neutral_trials < 0) throw py::value_error("neutral_trials must be nonnegative");
            if (neutral_pool < -1) throw py::value_error("neutral_pool must be -1 or nonnegative");
            return ActionPool{final_size, neutral_trials, neutral_pool};
        }), py::arg("final_size") = 16, py::arg("neutral_trials") = 0,
            py::arg("neutral_pool") = -1)
        .def_readwrite("neutral_pool", &ActionPool::neutral_pool)
        .def_readwrite("neutral_trials", &ActionPool::neutral_trials)
        .def_readwrite("final_size", &ActionPool::final_size)
        .def("__repr__", [](const ActionPool& p) {
            return "ActionPool(final_size=" + int_repr(p.final_size) + ", neutral_trials=" + int_repr(p.neutral_trials) +
                   ", neutral_pool=" + int_repr(p.neutral_pool) + ")";
        })
        .def(py::pickle(
            [](const ActionPool& p) -> py::tuple {
                if (!p.neutral_trials && p.neutral_pool == -1)
                    return py::make_tuple(p.final_size);
                return py::make_tuple(p.final_size, p.neutral_trials, p.neutral_pool);
            },
            [](py::tuple t) {
                if (t.size() == 3)
                    return ActionPool{t[0].cast<Int>(), t[1].cast<Int>(), t[2].cast<Int>()};
                // The short-lived four-field format can be read if the removed option was unused.
                if (t.size() == 4 && py::len(t[3]) == 0)
                    return ActionPool{t[0].cast<Int>(), t[1].cast<Int>(), t[2].cast<Int>()};
                if (t.size() != 1 && t.size() != 2)
                    throw std::runtime_error("Invalid state for ActionPool");
                return ActionPool{t[0].cast<Int>(), t.size() == 2 ? t[1].cast<Int>() : 0};
            }));

    py::class_<SamplingBudget>(m, "SamplingBudget")
        .def(py::init([](py::object one_hot, Int sparse, Int dense, Int sparse_max_weight) {
                 return SamplingBudget{parse_one_hot_budget(one_hot), sparse, dense, sparse_max_weight};
             }),
             py::arg("one_hot") = py::str("all"), py::arg("sparse") = 0, py::arg("dense") = 32,
             py::arg("sparse_max_weight") = 2)
        .def_property("one_hot", [](const SamplingBudget& s) { return one_hot_budget_to_python(s.one_hot); },
                      [](SamplingBudget& s, py::object value) { s.one_hot = parse_one_hot_budget(value); })
        .def_readwrite("sparse", &SamplingBudget::sparse)
        .def_readwrite("dense", &SamplingBudget::dense)
        .def_readwrite("sparse_max_weight", &SamplingBudget::sparse_max_weight)
        .def("__repr__", &sampling_budget_repr)
        .def(py::pickle(
            [](const SamplingBudget& s) {
                return py::make_tuple(one_hot_budget_to_python(s.one_hot), s.sparse, s.dense, s.sparse_max_weight);
            },
            [](py::tuple t) {
                if (t.size() != 4)
                    throw std::runtime_error("Invalid state for SamplingBudget");
                return SamplingBudget{parse_one_hot_budget(t[0]), t[1].cast<Int>(), t[2].cast<Int>(),
                                      t[3].cast<Int>()};
            }));

    py::class_<SourcePool>(m, "SourcePool")
        .def(py::init([](Int keep, Int reserve) { return SourcePool{keep, reserve}; }),
             py::arg("keep") = 1, py::arg("reserve") = 0)
        .def_readwrite("keep", &SourcePool::keep)
        .def_readwrite("reserve", &SourcePool::reserve)
        .def("__repr__", &source_pool_repr)
        .def(py::pickle(
            [](const SourcePool& p) { return py::make_tuple(p.keep, p.reserve); },
            [](py::tuple t) {
                if (t.size() != 2)
                    throw std::runtime_error("Invalid state for SourcePool");
                return SourcePool{t[0].cast<Int>(), t[1].cast<Int>()};
            }));

    py::class_<ZBucketSearch>(m, "ZBucketSearch")
        .def(py::init([](Int min_buckets, Int max_buckets, float temperature, float random_fraction,
                         Int limit_bucket) {
                 return ZBucketSearch{min_buckets, max_buckets, temperature, random_fraction, limit_bucket};
             }),
             py::arg("min_buckets") = 32, py::arg("max_buckets") = 0, py::arg("temperature") = 0.0f,
             py::arg("random_fraction") = 0.0f, py::arg("limit_bucket") = -1)
        .def_readwrite("min_buckets", &ZBucketSearch::min_buckets)
        .def_readwrite("max_buckets", &ZBucketSearch::max_buckets)
        .def_readwrite("temperature", &ZBucketSearch::temperature)
        .def_readwrite("random_fraction", &ZBucketSearch::random_fraction)
        .def_readwrite("limit_bucket", &ZBucketSearch::limit_bucket)
        .def("__repr__", [](const ZBucketSearch& b) {
            return "ZBucketSearch(min_buckets=" + int_repr(b.min_buckets) +
                   ", max_buckets=" + int_repr(b.max_buckets) +
                   ", temperature=" + std::to_string(b.temperature) +
                   ", random_fraction=" + std::to_string(b.random_fraction) +
                   ", limit_bucket=" + int_repr(b.limit_bucket) + ")";
        })
        .def(py::pickle(
            [](const ZBucketSearch& b) {
                return py::make_tuple(b.min_buckets, b.max_buckets, b.temperature, b.random_fraction,
                                      b.limit_bucket);
            },
            [](py::tuple t) {
                if (t.size() != 4 && t.size() != 5)
                    throw std::runtime_error("Invalid state for ZBucketSearch");
                return ZBucketSearch{t[0].cast<Int>(), t[1].cast<Int>(), t[2].cast<float>(), t[3].cast<float>(),
                                     t.size() >= 5 ? t[4].cast<Int>() : static_cast<Int>(-1)};
            }));

    py::class_<TohpeSearch>(m, "TohpeSearch")
        .def(py::init([](SamplingBudget sampling, SourcePool pool, Int z_choices, Int target_min_red,
                         Int target_max_red, bool randomize_ties) {
                 if (target_min_red <= 0)
                     throw py::value_error(
                         "TohpeSearch.target_min_red must be > 0: a zero reduction is not a usable "
                         "action, so a band starting at 0 cannot be targeted");
                 if (target_max_red < target_min_red)
                     throw py::value_error(
                         "TohpeSearch.target_max_red must be >= target_min_red; got [" +
                         int_repr(target_min_red) + ", " + int_repr(target_max_red) + "]");
                 return TohpeSearch{std::move(sampling), pool, z_choices, target_min_red, target_max_red, randomize_ties};
             }),
             py::arg("sampling") = SamplingBudget(), py::arg("pool") = SourcePool{2, 0},
             py::arg("z_choices") = 8, py::arg("target_min_red") = 1,
             py::arg("target_max_red") = std::numeric_limits<Int>::max(), py::arg("randomize_ties") = false)
        .def_readwrite("randomize_ties", &TohpeSearch::randomize_ties)
        .def_readwrite("sampling", &TohpeSearch::sampling)
        .def_readwrite("pool", &TohpeSearch::pool)
        .def_readwrite("z_choices", &TohpeSearch::z_choices)
        .def_readwrite("target_min_red", &TohpeSearch::target_min_red)
        .def_readwrite("target_max_red", &TohpeSearch::target_max_red)
        .def("__repr__",
             [](const TohpeSearch& s) {
                 const std::string band =
                     s.target_max_red == std::numeric_limits<Int>::max()
                         ? int_repr(s.target_min_red) + "..any"
                         : int_repr(s.target_min_red) + ".." + int_repr(s.target_max_red);
                 return "TohpeSearch(sampling=" + sampling_budget_repr(s.sampling) + ", pool=" +
                        source_pool_repr(s.pool) + ", z_choices=" + int_repr(s.z_choices) +
                        ", target_red=" + band + ", randomize_ties=" + (s.randomize_ties ? "True)" : "False)");
             })
        .def(py::pickle(
            [](const TohpeSearch& s) -> py::tuple {
                if (!s.randomize_ties)
                    return py::make_tuple(s.sampling, s.pool, s.z_choices, s.target_min_red, s.target_max_red);
                return py::make_tuple(s.sampling, s.pool, s.z_choices, s.target_min_red, s.target_max_red, s.randomize_ties);
            },
            [](py::tuple t) {
                // Older pickles predate the reduction band; they load with the
                // unbounded default, which reproduces their original ordering.
                if (t.size() != 3 && t.size() != 5 && t.size() != 6)
                    throw std::runtime_error("Invalid state for TohpeSearch");
                TohpeSearch s{t[0].cast<SamplingBudget>(), t[1].cast<SourcePool>(), t[2].cast<Int>()};
                if (t.size() == 6) s.randomize_ties = t[5].cast<bool>();
                if (t.size() >= 5) {
                    s.target_min_red = t[3].cast<Int>();
                    s.target_max_red = t[4].cast<Int>();
                }
                return s;
            }));

    py::class_<LegacyPrefixSearch>(m, "TohpePrefixSearch")
        .def(py::init<SamplingBudget, SourcePool, Int, ZBucketSearch>(),
             py::arg("sampling") = SamplingBudget(), py::arg("pool") = SourcePool{0, 0},
             py::arg("actions_per_bucket") = 4, py::arg("buckets") = ZBucketSearch())
        .def_readonly("pool", &LegacyPrefixSearch::pool)
        .def_readonly("sampling", &LegacyPrefixSearch::sampling)
        .def_readonly("actions_per_bucket", &LegacyPrefixSearch::actions_per_bucket)
        .def_readonly("buckets", &LegacyPrefixSearch::buckets)
        .def(py::pickle(
            [](const LegacyPrefixSearch& s) {
                return py::make_tuple(s.sampling, s.pool, s.actions_per_bucket, s.buckets);
            },
            [](py::tuple t) {
                if (t.size() != 4)
                    throw std::runtime_error("Invalid legacy source");
                return LegacyPrefixSearch{t[0].cast<SamplingBudget>(), t[1].cast<SourcePool>(),
                                          t[2].cast<Int>(), t[3].cast<ZBucketSearch>()};
            }));

    py::class_<ToddSearch>(m, "ToddSearch")
        .def(py::init([](SamplingBudget sampling, SourcePool pool, Int actions_per_bucket,
                         ZBucketSearch buckets, bool skip_tohpe_only) {
                 return ToddSearch{std::move(sampling), pool, actions_per_bucket, buckets, skip_tohpe_only};
             }),
             py::arg("sampling") = SamplingBudget(), py::arg("pool") = SourcePool{16, 0},
             py::arg("actions_per_bucket") = 4, py::arg("buckets") = ZBucketSearch(),
             py::arg("skip_tohpe_only") = false)
        .def_readwrite("skip_tohpe_only", &ToddSearch::skip_tohpe_only)
        .def_readwrite("sampling", &ToddSearch::sampling)
        .def_readwrite("pool", &ToddSearch::pool)
        .def_readwrite("actions_per_bucket", &ToddSearch::actions_per_bucket)
        .def_readwrite("buckets", &ToddSearch::buckets)
        .def("__repr__", [](const ToddSearch& s) {
            return "ToddSearch(sampling=" + sampling_budget_repr(s.sampling) + ", pool=" +
                   source_pool_repr(s.pool) + ", actions_per_bucket=" +
                   int_repr(s.actions_per_bucket) + ", buckets=ZBucketSearch(...), skip_tohpe_only=" +
                   (s.skip_tohpe_only ? "True)" : "False)");
        })
        .def(py::pickle(
            [](const ToddSearch& s) -> py::tuple {
                if (!s.skip_tohpe_only)
                    return py::make_tuple(s.sampling, s.pool, s.actions_per_bucket, s.buckets);
                return py::make_tuple(s.sampling, s.pool, s.actions_per_bucket, s.buckets, true);
            },
            [](py::tuple t) {
                if (t.size() != 4 && t.size() != 5)
                    throw std::runtime_error("Invalid state for ToddSearch");
                return ToddSearch{t[0].cast<SamplingBudget>(), t[1].cast<SourcePool>(), t[2].cast<Int>(),
                                  t[3].cast<ZBucketSearch>(),
                                  // Legacy fifth fields held a sampling budget.
                                  t.size() == 5 && py::isinstance<py::bool_>(t[4]) && t[4].cast<bool>()};
            }));

    py::class_<PolicyConfig>(m, "PolicyConfig")
        .def(py::init([](PolicyScores scores, ActionSelection selection, ActionPool pool, TohpeSearch tohpe,
                         ToddSearch todd, const LegacyPrefixSearch* tohpeprefix) {
                 if (tohpeprefix) check_legacy_source(*tohpeprefix);
                 return PolicyConfig{std::move(scores), std::move(selection), std::move(pool), std::move(tohpe),
                                     std::move(todd)};
             }),
             py::arg("scores") = PolicyScores(), py::arg("selection") = ActionSelection(),
             py::arg("pool") = ActionPool(), py::arg("tohpe") = TohpeSearch(), py::arg("todd") = ToddSearch(),
             py::arg("tohpeprefix") = nullptr)
        .def_readwrite("scores", &PolicyConfig::scores)
        .def_readwrite("selection", &PolicyConfig::selection)
        .def_readwrite("pool", &PolicyConfig::pool)
        .def_readwrite("tohpe", &PolicyConfig::tohpe)
        .def_readwrite("todd", &PolicyConfig::todd)
        .def("__repr__", [](const PolicyConfig& c) {
            return "PolicyConfig(selection=ActionSelection(count=" + int_repr(c.selection.count) +
                   ", mode='" + c.selection.mode + "'), pool=ActionPool(final_size=" +
                   int_repr(c.pool.final_size) + "), tohpe=" + source_pool_repr(c.tohpe.pool) +
                   ", todd=" + source_pool_repr(c.todd.pool) + ")";
        })
        .def(py::pickle(
            [](const PolicyConfig& c) {
                return py::make_tuple(c.scores, c.selection, c.pool, c.tohpe, c.todd);
            },
            [](py::tuple t) {
                if (t.size() != 5 && t.size() != 6)
                    throw std::runtime_error("Invalid state for PolicyConfig");
                if (t.size() == 6) check_legacy_source(t[5].cast<LegacyPrefixSearch>());
                return PolicyConfig{t[0].cast<PolicyScores>(), t[1].cast<ActionSelection>(),
                                    t[2].cast<ActionPool>(), t[3].cast<TohpeSearch>(),
                                    t[4].cast<ToddSearch>()};
            }));

    m.def(
        "policy_iteration",
        [](Matrix cur_mat, PolicyConfig pcfg, index_t seed, index_t add_seed, int tohpe_mode) {
            const bool build_full_todd = pcfg.todd.enabled();
            if (tohpe_mode < 0) {
                tohpe_mode = default_tohpe_mode(pcfg, cur_mat.rows());
            }
            auto data = build_full_todd && tohpe_mode == 0 && pcfg.todd.pool.keep > 0
                            ? MatrixWithData::for_full_todd(cur_mat)
                            : std::make_shared<MatrixWithData>(std::move(cur_mat), build_full_todd, tohpe_mode);
            return policy_iteration_impl(data, std::move(pcfg), seed, add_seed);
        },
        py::arg("cur_mat"), py::arg("policy_cfg") = PolicyConfig{}, py::arg("seed") = 21, py::arg("add_seed") = 0,
        py::arg("tohpe_mode") = -1,
        py::call_guard<py::gil_scoped_release>());
    m.def(
        "policy_iteration",
        [](std::shared_ptr<MatrixWithData> data, PolicyConfig pcfg, index_t seed, index_t add_seed, int tohpe_mode) {
            if (!data) throw std::invalid_argument("data is null");
            if (tohpe_mode < 0) {
                tohpe_mode = default_tohpe_mode(pcfg, data->P().rows());
            }
            if (tohpe_mode >= 0 && tohpe_mode != data->lazy_mode()) {
                data = std::make_shared<MatrixWithData>(
                    Matrix(data->P()), data->can_build_full_todd(), tohpe_mode);
            }
            return policy_iteration_impl(data, std::move(pcfg), seed, add_seed);
        },
        py::arg("data"), py::arg("policy_cfg") = PolicyConfig{}, py::arg("seed") = 21, py::arg("add_seed") = 0,
        py::arg("tohpe_mode") = -1,
        py::call_guard<py::gil_scoped_release>());
}
