#pragma once

#include <memory>
#include <string>
#include <vector>

#include "sparse.h"

namespace fc {

// Smoothed-aggregation algebraic multigrid (Vanek, Mandel & Brezina 1996) for
// symmetric positive definite systems with a known near-null space, here 3D
// elasticity with its six rigid-body modes. Double precision, on the CPU.
//
// Setup, per level: nodes (blocks of `blockSize` unknowns) with strong
// couplings are grouped into aggregates of about one element patch; the
// near-null space restricted to each aggregate is orthonormalised (QR) into a
// tentative prolongator T; one damped-Jacobi step smooths it,
// P = (I - 4/3 D^-1 A / lambda_max) T; the coarse matrix is P^T A P and the R
// factors of the QRs are the next level's near-null space. Coarsening stops
// at about a thousand unknowns, which are factorised densely.
//
// apply() is one symmetric V-cycle with Chebyshev smoothing (a polynomial in
// D^-1 A, so the preconditioner stays symmetric for CG).
//
// Optionally the first coarsening is given instead of aggregated, e.g. the
// interpolation from linear to quadratic elements (p-multigrid): aggregation
// works much better on the linear-element level below it.
class Amg {
public:
    struct Options {
        double strength = 0.08;  // strength-of-connection threshold on the first aggregated level (halved per level)
        int smoothDegree = 3;    // Chebyshev degree of the pre- and post-smoother
        size_t coarseSize = 1000;
    };
    struct FirstLevel {
        CsrMatrix P;                    // prolongation, fine x coarse; empty rows for fixed fine unknowns
        std::vector<double> nullspace;  // near-null space on the coarse level (coarse rows x nullDim)
        std::vector<uint8_t> fixed;     // fixed coarse unknowns
        int blockSize = 3;
    };

    // A: SPD, with identity rows and columns for the fixed (Dirichlet) unknowns.
    // nullspace: A.rows x nullDim, row-major. A must outlive the preconditioner.
    Amg(const CsrMatrix& A, int blockSize, const std::vector<double>& nullspace, int nullDim,
        const std::vector<uint8_t>& fixed, const Options& options, const FirstLevel* first = nullptr);
    ~Amg();

    void apply(const double* r, double* z) const;  // z = M^-1 r (one V-cycle)

    size_t levels() const;
    size_t coarsestSize() const;
    double operatorComplexity() const;  // total nonzeros over all levels / nonzeros of A
    std::string describe() const;       // "3 levels: 193563 -> 20406 -> 2088 unknowns"

private:
    struct Level;
    void vcycle(size_t level, const double* b, double* x) const;
    void smooth(const Level& lv, const double* b, double* x, bool zeroGuess) const;
    std::vector<std::unique_ptr<Level>> levels_;
    std::vector<double> chol_;      // coarsest level: dense Cholesky factor (row-major, lower)
    std::vector<uint8_t> nullPivot_;
    size_t nCoarse_ = 0;
    Options opt_;
};

struct SolveStats {
    int iterations = 0;
    double relResidual = 0.0;   // |r| / |b| of the recursively updated residual at exit
    double trueResidual = 0.0;  // |b - A x| / |b| recomputed at exit
    bool converged = false;
};

// Preconditioned conjugate gradients from the initial guess in x; stops when
// |r| <= tolerance |b|. An initial guess is also accepted as it is when its
// residual is at most acceptInitial |b|: in floating point the true residual
// of an ill-conditioned system stalls at a floor that may lie above the
// tolerance (while the recursively updated one keeps shrinking), so a guess
// as good as an earlier converged solve cannot be improved by iterating.
SolveStats solvePcg(const CsrMatrix& A, const Amg& M, const std::vector<double>& b, std::vector<double>& x,
                    double tolerance, int maxIterations, double acceptInitial = 0.0);

}  // namespace fc
