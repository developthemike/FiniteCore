#include "sparse.h"

#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fc {

int threadCount() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void CsrMatrix::multiply(const double* x, double* y) const {
    const int64_t n = static_cast<int64_t>(rows);
    FC_OMP(parallel for schedule(static))
    for (int64_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (uint64_t k = ptr[i]; k < ptr[i + 1]; ++k) s += val[k] * x[col[k]];
        y[i] = s;
    }
}

double CsrMatrix::diagonal(size_t row) const {
    const auto first = col.begin() + static_cast<std::ptrdiff_t>(ptr[row]);
    const auto last = col.begin() + static_cast<std::ptrdiff_t>(ptr[row + 1]);
    const auto it = std::lower_bound(first, last, static_cast<uint32_t>(row));
    return (it != last && *it == row) ? val[static_cast<size_t>(it - col.begin())] : 0.0;
}

CsrMatrix transpose(const CsrMatrix& A) {
    CsrMatrix T;
    T.rows = A.cols;
    T.cols = A.rows;
    T.ptr.assign(T.rows + 1, 0);
    for (uint32_t c : A.col) T.ptr[c + 1]++;
    for (size_t i = 0; i < T.rows; ++i) T.ptr[i + 1] += T.ptr[i];
    T.col.resize(A.nnz());
    T.val.resize(A.nnz());
    std::vector<uint64_t> fill(T.ptr.begin(), T.ptr.end() - 1);
    for (size_t i = 0; i < A.rows; ++i)  // rows in order, so the columns of T come out sorted
        for (uint64_t k = A.ptr[i]; k < A.ptr[i + 1]; ++k) {
            const uint64_t d = fill[A.col[k]]++;
            T.col[d] = static_cast<uint32_t>(i);
            T.val[d] = A.val[k];
        }
    return T;
}

// Row-by-row (Gustavson) product. Each thread builds a contiguous block of
// rows with its own dense accumulator; the blocks are concatenated in order,
// so the result does not depend on the number of threads.
CsrMatrix multiply(const CsrMatrix& A, const CsrMatrix& B) {
    CsrMatrix C;
    C.rows = A.rows;
    C.cols = B.cols;
    C.ptr.assign(C.rows + 1, 0);
    const int nt = std::max(1, std::min(threadCount(), static_cast<int>(A.rows / 256 + 1)));
    std::vector<std::vector<uint32_t>> cols(nt);
    std::vector<std::vector<double>> vals(nt);
    FC_OMP(parallel for num_threads(nt) schedule(static, 1))
    for (int t = 0; t < nt; ++t) {
        const size_t r0 = A.rows * t / nt, r1 = A.rows * (t + 1) / nt;
        std::vector<int64_t> mark(B.cols, -1);
        std::vector<double> acc(B.cols, 0.0);
        std::vector<uint32_t> idx;
        for (size_t i = r0; i < r1; ++i) {
            idx.clear();
            for (uint64_t ka = A.ptr[i]; ka < A.ptr[i + 1]; ++ka) {
                const uint32_t j = A.col[ka];
                const double a = A.val[ka];
                for (uint64_t kb = B.ptr[j]; kb < B.ptr[j + 1]; ++kb) {
                    const uint32_t c = B.col[kb];
                    if (mark[c] != static_cast<int64_t>(i)) {
                        mark[c] = static_cast<int64_t>(i);
                        acc[c] = 0.0;
                        idx.push_back(c);
                    }
                    acc[c] += a * B.val[kb];
                }
            }
            std::sort(idx.begin(), idx.end());
            for (uint32_t c : idx) {
                cols[t].push_back(c);
                vals[t].push_back(acc[c]);
            }
            C.ptr[i + 1] = idx.size();  // row length for now
        }
    }
    for (size_t i = 0; i < C.rows; ++i) C.ptr[i + 1] += C.ptr[i];
    C.col.reserve(C.ptr[C.rows]);
    C.val.reserve(C.ptr[C.rows]);
    for (int t = 0; t < nt; ++t) {
        C.col.insert(C.col.end(), cols[t].begin(), cols[t].end());
        C.val.insert(C.val.end(), vals[t].begin(), vals[t].end());
    }
    return C;
}

// Sums fixed blocks in parallel and the block sums in order: the result is
// the same on every run and for any number of threads (an OpenMP reduction
// adds the threads' partial sums in whatever order they finish).
double dot(const std::vector<double>& a, const std::vector<double>& b) {
    constexpr int64_t kBlock = 4096;
    const int64_t n = static_cast<int64_t>(a.size());
    const int64_t blocks = (n + kBlock - 1) / kBlock;
    std::vector<double> partial(static_cast<size_t>(blocks), 0.0);
    FC_OMP(parallel for schedule(static))
    for (int64_t k = 0; k < blocks; ++k) {
        const int64_t i1 = std::min(n, (k + 1) * kBlock);
        double s = 0.0;
        for (int64_t i = k * kBlock; i < i1; ++i) s += a[i] * b[i];
        partial[k] = s;
    }
    double s = 0.0;
    for (double v : partial) s += v;
    return s;
}

}  // namespace fc
