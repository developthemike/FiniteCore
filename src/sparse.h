#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// Double-precision sparse matrices and vector kernels for the CPU solvers,
// parallelised with OpenMP when it is available (serial otherwise).

#ifdef _OPENMP
#define FC_PRAGMA(x) _Pragma(#x)
#define FC_OMP(x) FC_PRAGMA(omp x)
#else
#define FC_OMP(x)
#endif

namespace fc {

// Compressed sparse rows; the columns of each row are sorted.
struct CsrMatrix {
    size_t rows = 0, cols = 0;
    std::vector<uint64_t> ptr;  // rows + 1
    std::vector<uint32_t> col;
    std::vector<double> val;

    size_t nnz() const { return col.size(); }
    void multiply(const double* x, double* y) const;  // y = A x
    double diagonal(size_t row) const;                // 0 if not stored
};

CsrMatrix transpose(const CsrMatrix& A);
CsrMatrix multiply(const CsrMatrix& A, const CsrMatrix& B);  // A * B

double dot(const std::vector<double>& a, const std::vector<double>& b);
int threadCount();

}  // namespace fc
