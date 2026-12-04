#include "amg.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace fc {

struct Amg::Level {
    const CsrMatrix* A = nullptr;  // the caller's matrix on level 0, `own` below
    CsrMatrix own;
    CsrMatrix P, R;  // prolongation from / restriction to the next coarser level
    std::vector<double> invDiag;
    double lmax = 1.0;  // upper bound of the spectrum of D^-1 A
    mutable std::vector<double> x, b, r, d;
};

namespace {

// Largest eigenvalue of D^-1 A by power iteration, padded by 10% so that the
// Chebyshev smoother never amplifies the top of the spectrum.
double estimateLambdaMax(const CsrMatrix& A, const std::vector<double>& invDiag) {
    const int64_t n = static_cast<int64_t>(A.rows);
    std::vector<double> v(n), w(n);
    uint64_t s = 0x9E3779B97F4A7C15ull;  // deterministic pseudo-random start
    for (int64_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v[i] = static_cast<double>(s >> 11) / 9007199254740992.0 - 0.5;
    }
    double lambda = 1.0;
    for (int it = 0; it < 25; ++it) {
        const double norm = std::sqrt(dot(v, v));
        if (!(norm > 0)) break;
        FC_OMP(parallel for schedule(static))
        for (int64_t i = 0; i < n; ++i) v[i] /= norm;
        A.multiply(v.data(), w.data());
        FC_OMP(parallel for schedule(static))
        for (int64_t i = 0; i < n; ++i) w[i] *= invDiag[i];
        lambda = dot(v, w);
        v.swap(w);
    }
    return 1.1 * lambda;
}

// Inserts an explicit (zero) diagonal entry into every row that lacks one.
void ensureDiagonal(CsrMatrix& A) {
    auto has = [&A](size_t i) {
        const auto first = A.col.begin() + static_cast<std::ptrdiff_t>(A.ptr[i]);
        const auto last = A.col.begin() + static_cast<std::ptrdiff_t>(A.ptr[i + 1]);
        return std::binary_search(first, last, static_cast<uint32_t>(i));
    };
    size_t missing = 0;
    for (size_t i = 0; i < A.rows; ++i) missing += has(i) ? 0 : 1;
    if (missing == 0) return;
    CsrMatrix B;
    B.rows = A.rows;
    B.cols = A.cols;
    B.ptr.assign(A.rows + 1, 0);
    B.col.reserve(A.nnz() + missing);
    B.val.reserve(A.nnz() + missing);
    for (size_t i = 0; i < A.rows; ++i) {
        bool placed = has(i);
        for (uint64_t k = A.ptr[i]; k < A.ptr[i + 1]; ++k) {
            if (!placed && A.col[k] > i) {
                B.col.push_back(static_cast<uint32_t>(i));
                B.val.push_back(0.0);
                placed = true;
            }
            B.col.push_back(A.col[k]);
            B.val.push_back(A.val[k]);
        }
        if (!placed) {
            B.col.push_back(static_cast<uint32_t>(i));
            B.val.push_back(0.0);
        }
        B.ptr[i + 1] = B.col.size();
    }
    A = std::move(B);
}

void prepareLevel(const CsrMatrix& A, std::vector<double>& invDiag, double& lmax) {
    invDiag.assign(A.rows, 0.0);
    for (size_t i = 0; i < A.rows; ++i) {
        const double d = A.diagonal(i);
        if (!(d > 0)) throw std::runtime_error("AMG: non-positive diagonal entry " + std::to_string(i));
        invDiag[i] = 1.0 / d;
    }
    lmax = estimateLambdaMax(A, invDiag);
}

// Aggregates of strongly coupled nodes (Vanek's three passes). Node b is a
// strong neighbour of node a if |A_ab|_F >= theta sqrt(|A_aa|_F |A_bb|_F)
// for the bs x bs blocks. Nodes whose unknowns are all fixed stay out (-1).
int aggregate(const CsrMatrix& A, int bs, const std::vector<uint8_t>& fixed, double theta, std::vector<int>& agg) {
    const size_t nn = A.rows / bs;
    std::vector<uint8_t> nodeFixed(nn, 1);
    for (size_t a = 0; a < nn; ++a)
        for (int i = 0; i < bs; ++i)
            if (!fixed[a * bs + i]) nodeFixed[a] = 0;
    std::vector<double> self(nn, 0.0);  // |A_aa|_F^2
    for (size_t a = 0; a < nn; ++a)
        for (int i = 0; i < bs; ++i) {
            const size_t row = a * bs + i;
            for (uint64_t k = A.ptr[row]; k < A.ptr[row + 1]; ++k)
                if (A.col[k] / bs == a) self[a] += A.val[k] * A.val[k];
        }
    std::vector<std::vector<uint32_t>> strong(nn);
    FC_OMP(parallel)
    {
        std::vector<double> s(nn, 0.0);
        std::vector<uint32_t> touched;
        FC_OMP(for schedule(dynamic, 512))
        for (int64_t ai = 0; ai < static_cast<int64_t>(nn); ++ai) {
            const size_t a = static_cast<size_t>(ai);
            if (nodeFixed[a]) continue;
            touched.clear();
            for (int i = 0; i < bs; ++i) {
                const size_t row = a * bs + i;
                for (uint64_t k = A.ptr[row]; k < A.ptr[row + 1]; ++k) {
                    const uint32_t b = A.col[k] / bs;
                    if (b == a || nodeFixed[b]) continue;
                    if (s[b] == 0.0) touched.push_back(b);
                    s[b] += A.val[k] * A.val[k] + 1e-300;  // stays > 0 once touched
                }
            }
            std::sort(touched.begin(), touched.end());
            for (uint32_t b : touched) {
                if (s[b] >= theta * theta * std::sqrt(self[a] * self[b])) strong[a].push_back(b);
                s[b] = 0.0;
            }
        }
    }
    agg.assign(nn, -1);
    int count = 0;
    // 1: a node and all its strong neighbours, if none of them is taken yet.
    for (size_t a = 0; a < nn; ++a) {
        if (nodeFixed[a] || agg[a] >= 0) continue;
        bool free = true;
        for (uint32_t b : strong[a])
            if (agg[b] >= 0) {
                free = false;
                break;
            }
        if (!free) continue;
        agg[a] = count;
        for (uint32_t b : strong[a]) agg[b] = count;
        ++count;
    }
    // 2: leftover nodes join an aggregate of a strong neighbour from pass 1.
    const std::vector<int> first = agg;
    for (size_t a = 0; a < nn; ++a) {
        if (nodeFixed[a] || agg[a] >= 0) continue;
        for (uint32_t b : strong[a])
            if (first[b] >= 0) {
                agg[a] = first[b];
                break;
            }
    }
    // 3: whatever is left forms aggregates with its still-free neighbours.
    for (size_t a = 0; a < nn; ++a) {
        if (nodeFixed[a] || agg[a] >= 0) continue;
        agg[a] = count;
        for (uint32_t b : strong[a])
            if (agg[b] < 0 && !nodeFixed[b]) agg[b] = count;
        ++count;
    }
    return count;
}

}  // namespace

Amg::Amg(const CsrMatrix& A0, int blockSize, const std::vector<double>& nullspace, int nb,
         const std::vector<uint8_t>& fixed0, const Options& options, const FirstLevel* first)
    : opt_(options) {
    if (A0.rows != A0.cols || A0.rows % blockSize != 0) throw std::runtime_error("AMG: bad matrix shape");
    if (nullspace.size() != A0.rows * nb) throw std::runtime_error("AMG: bad near-null space");
    auto level0 = std::make_unique<Level>();
    level0->A = &A0;
    levels_.push_back(std::move(level0));
    std::vector<double> B = nullspace;
    std::vector<uint8_t> fixed = fixed0;
    int bs = blockSize;
    double theta = opt_.strength;

    while (true) {
        Level& lv = *levels_.back();
        const CsrMatrix& A = *lv.A;
        const size_t n = A.rows;
        prepareLevel(A, lv.invDiag, lv.lmax);
        lv.r.assign(n, 0.0);
        lv.d.assign(n, 0.0);
        if (n <= opt_.coarseSize || levels_.size() >= 12) break;

        if (first && levels_.size() == 1) {  // the given first coarsening
            if (first->P.rows != n || first->nullspace.size() != first->P.cols * nb || first->fixed.size() != first->P.cols)
                throw std::runtime_error("AMG: bad first level");
            lv.P = first->P;
            lv.R = transpose(lv.P);
            CsrMatrix Ac = multiply(lv.R, multiply(A, lv.P));
            ensureDiagonal(Ac);
            std::vector<uint8_t> fixedC = first->fixed;
            double dmax = 0.0;
            for (size_t i = 0; i < Ac.rows; ++i) dmax = std::max(dmax, std::fabs(Ac.diagonal(i)));
            for (size_t i = 0; i < Ac.rows; ++i) {
                if (!fixedC[i] && Ac.diagonal(i) > 1e-13 * dmax) continue;
                fixedC[i] = 1;
                for (uint64_t k = Ac.ptr[i]; k < Ac.ptr[i + 1]; ++k) Ac.val[k] = Ac.col[k] == i ? 1.0 : 0.0;
            }
            const size_t nc = Ac.rows;
            auto next = std::make_unique<Level>();
            next->own = std::move(Ac);
            next->A = &next->own;
            next->x.assign(nc, 0.0);
            next->b.assign(nc, 0.0);
            levels_.push_back(std::move(next));
            B = first->nullspace;
            for (size_t i = 0; i < nc; ++i)
                if (fixedC[i]) std::fill(&B[i * nb], &B[i * nb] + nb, 0.0);
            fixed = std::move(fixedC);
            bs = first->blockSize;
            continue;
        }

        std::vector<int> agg;
        int na = aggregate(A, bs, fixed, theta, agg);
        if (static_cast<size_t>(na) * nb > n / 2 && theta > 0)  // too few couplings count as strong: take all
            na = aggregate(A, bs, fixed, 0.0, agg);
        if (na == 0) break;

        // ---- tentative prolongator: QR of the near-null space on each aggregate ----
        const size_t nn = n / bs;
        std::vector<std::vector<uint32_t>> members(na);
        for (size_t a = 0; a < nn; ++a)
            if (agg[a] >= 0) members[agg[a]].push_back(static_cast<uint32_t>(a));
        std::vector<double> Q(n * nb, 0.0);                       // row i: the values of T in its aggregate's columns
        std::vector<double> Bc(static_cast<size_t>(na) * nb * nb);  // R factors = next near-null space
        const size_t k = static_cast<size_t>(nb);
        FC_OMP(parallel for schedule(dynamic, 64))
        for (int g = 0; g < na; ++g) {
            std::vector<size_t> rows;  // the aggregate's unknowns
            for (uint32_t node : members[g])
                for (int i = 0; i < bs; ++i) rows.push_back(static_cast<size_t>(node) * bs + i);
            double* R = &Bc[static_cast<size_t>(g) * k * k];
            std::fill(R, R + k * k, 0.0);
            for (size_t r : rows)
                for (size_t c = 0; c < k; ++c) Q[r * k + c] = fixed[r] ? 0.0 : B[r * k + c];
            // Modified Gram-Schmidt; a column that depends on the previous ones
            // (e.g. rotations on a tiny aggregate) is dropped.
            for (size_t c = 0; c < k; ++c) {
                double before = 0.0;
                for (size_t r : rows) before += Q[r * k + c] * Q[r * k + c];
                for (size_t p = 0; p < c; ++p) {
                    double proj = 0.0;
                    for (size_t r : rows) proj += Q[r * k + p] * Q[r * k + c];
                    R[p * k + c] = proj;
                    for (size_t r : rows) Q[r * k + c] -= proj * Q[r * k + p];
                }
                double after = 0.0;
                for (size_t r : rows) after += Q[r * k + c] * Q[r * k + c];
                if (!(after > 1e-16 * before) || !(after > 0)) {
                    for (size_t r : rows) Q[r * k + c] = 0.0;
                    continue;
                }
                const double norm = std::sqrt(after);
                R[c * k + c] = norm;
                for (size_t r : rows) Q[r * k + c] /= norm;
            }
        }
        CsrMatrix T;
        T.rows = n;
        T.cols = static_cast<size_t>(na) * nb;
        T.ptr.assign(n + 1, 0);
        for (size_t i = 0; i < n; ++i) {
            const int g = agg[i / bs];
            if (g >= 0)
                for (int c = 0; c < nb; ++c)
                    if (Q[i * nb + c] != 0.0) {
                        T.col.push_back(static_cast<uint32_t>(g * nb + c));
                        T.val.push_back(Q[i * nb + c]);
                    }
            T.ptr[i + 1] = T.col.size();
        }

        // ---- smoothed prolongator P = (I - w D^-1 A) T, w = 4 / (3 lambda_max) ----
        CsrMatrix AT = multiply(A, T);
        const double w = (4.0 / 3.0) / lv.lmax;
        CsrMatrix P;
        P.rows = n;
        P.cols = T.cols;
        P.ptr.assign(n + 1, 0);
        P.col.reserve(AT.nnz());
        P.val.reserve(AT.nnz());
        for (size_t i = 0; i < n; ++i) {
            if (!fixed[i]) {  // fixed unknowns never receive coarse corrections
                const double s = -w * lv.invDiag[i];
                uint64_t a = T.ptr[i], b = AT.ptr[i];
                while (a < T.ptr[i + 1] || b < AT.ptr[i + 1]) {
                    const uint32_t ca = a < T.ptr[i + 1] ? T.col[a] : UINT32_MAX;
                    const uint32_t cb = b < AT.ptr[i + 1] ? AT.col[b] : UINT32_MAX;
                    if (ca == cb) {
                        P.col.push_back(ca);
                        P.val.push_back(T.val[a++] + s * AT.val[b++]);
                    } else if (ca < cb) {
                        P.col.push_back(ca);
                        P.val.push_back(T.val[a++]);
                    } else {
                        P.col.push_back(cb);
                        P.val.push_back(s * AT.val[b++]);
                    }
                }
            }
            P.ptr[i + 1] = P.col.size();
        }
        AT = CsrMatrix{};
        CsrMatrix R = transpose(P);
        CsrMatrix Ac = multiply(R, multiply(A, P));

        // Coarse unknowns of dropped near-null-space columns have empty rows:
        // make them identity rows and treat them as fixed further down.
        ensureDiagonal(Ac);
        const size_t nc = Ac.rows;
        std::vector<uint8_t> fixedC(nc, 0);
        double dmax = 0.0;
        for (size_t i = 0; i < nc; ++i) dmax = std::max(dmax, std::fabs(Ac.diagonal(i)));
        for (size_t i = 0; i < nc; ++i) {
            if (Ac.diagonal(i) > 1e-13 * dmax) continue;
            fixedC[i] = 1;
            for (uint64_t k = Ac.ptr[i]; k < Ac.ptr[i + 1]; ++k) Ac.val[k] = Ac.col[k] == i ? 1.0 : 0.0;
        }

        lv.P = std::move(P);
        lv.R = std::move(R);
        auto next = std::make_unique<Level>();
        next->own = std::move(Ac);
        next->A = &next->own;
        next->x.assign(nc, 0.0);
        next->b.assign(nc, 0.0);
        levels_.push_back(std::move(next));
        B = std::move(Bc);
        fixed = std::move(fixedC);
        bs = nb;
        theta *= 0.5;
        if (nc > n / 2) {  // coarsening stalled: solve this level directly
            Level& last = *levels_.back();
            prepareLevel(*last.A, last.invDiag, last.lmax);
            last.r.assign(nc, 0.0);
            last.d.assign(nc, 0.0);
            break;
        }
    }

    // ---- coarsest level: dense Cholesky, skipping (near-)zero pivots ----
    const CsrMatrix& Ac = *levels_.back()->A;
    const size_t n = Ac.rows;
    if (n > 8000) throw std::runtime_error("AMG: coarsening stalled at " + std::to_string(n) + " unknowns");
    nCoarse_ = n;
    chol_.assign(n * n, 0.0);
    nullPivot_.assign(n, 0);
    for (size_t i = 0; i < n; ++i)
        for (uint64_t k = Ac.ptr[i]; k < Ac.ptr[i + 1]; ++k) chol_[i * n + Ac.col[k]] = Ac.val[k];
    std::vector<double> diag(n);
    for (size_t i = 0; i < n; ++i) diag[i] = chol_[i * n + i];
    for (size_t j = 0; j < n; ++j) {
        double d = chol_[j * n + j];
        for (size_t k = 0; k < j; ++k) d -= chol_[j * n + k] * chol_[j * n + k];
        if (!(d > 1e-12 * diag[j])) {  // semidefinite direction: leave it out of the solve
            nullPivot_[j] = 1;
            for (size_t i = j; i < n; ++i) chol_[i * n + j] = 0.0;
            chol_[j * n + j] = 1.0;
            continue;
        }
        d = std::sqrt(d);
        chol_[j * n + j] = d;
        FC_OMP(parallel for schedule(static) if (n - j > 256))
        for (int64_t i = static_cast<int64_t>(j) + 1; i < static_cast<int64_t>(n); ++i) {
            double v = chol_[i * n + j];
            const double* li = &chol_[i * n];
            const double* lj = &chol_[j * n];
            for (size_t k = 0; k < j; ++k) v -= li[k] * lj[k];
            chol_[i * n + j] = v / d;
        }
    }
}

Amg::~Amg() = default;

size_t Amg::levels() const { return levels_.size(); }
size_t Amg::coarsestSize() const { return nCoarse_; }

double Amg::operatorComplexity() const {
    double total = 0.0;
    for (const auto& l : levels_) total += static_cast<double>(l->A->nnz());
    return total / static_cast<double>(levels_.front()->A->nnz());
}

std::string Amg::describe() const {
    std::string s = std::to_string(levels_.size()) + (levels_.size() == 1 ? " level (" : " levels (");
    for (size_t l = 0; l < levels_.size(); ++l) s += (l ? " -> " : "") + std::to_string(levels_[l]->A->rows);
    char buf[64];
    std::snprintf(buf, sizeof(buf), " unknowns), operator complexity %.2f", operatorComplexity());
    return s + buf;
}

// Chebyshev polynomial in D^-1 A targeting [lmax / 30, lmax]: damps the upper
// part of the spectrum; the coarse levels take care of the rest.
void Amg::smooth(const Level& lv, const double* b, double* x, bool zeroGuess) const {
    const CsrMatrix& A = *lv.A;
    const int64_t n = static_cast<int64_t>(A.rows);
    const double hi = lv.lmax, lo = lv.lmax / 30.0;
    const double theta = 0.5 * (hi + lo), delta = 0.5 * (hi - lo), sigma = theta / delta;
    double rho = 1.0 / sigma;
    double* r = lv.r.data();
    double* d = lv.d.data();
    const double* invD = lv.invDiag.data();
    if (!zeroGuess) A.multiply(x, r);
    FC_OMP(parallel for schedule(static))
    for (int64_t i = 0; i < n; ++i) {
        const double res = zeroGuess ? b[i] : b[i] - r[i];
        d[i] = invD[i] * res / theta;
        x[i] = (zeroGuess ? 0.0 : x[i]) + d[i];
    }
    for (int k = 1; k < opt_.smoothDegree; ++k) {
        A.multiply(x, r);
        const double rhoNew = 1.0 / (2.0 * sigma - rho);
        const double c1 = rhoNew * rho, c2 = 2.0 * rhoNew / delta;
        FC_OMP(parallel for schedule(static))
        for (int64_t i = 0; i < n; ++i) {
            d[i] = c1 * d[i] + c2 * invD[i] * (b[i] - r[i]);
            x[i] += d[i];
        }
        rho = rhoNew;
    }
}

void Amg::vcycle(size_t l, const double* b, double* x) const {
    const Level& lv = *levels_[l];
    if (l + 1 == levels_.size()) {
        const size_t n = nCoarse_;
        for (size_t i = 0; i < n; ++i) {
            if (nullPivot_[i]) {
                x[i] = 0.0;
                continue;
            }
            double v = b[i];
            for (size_t k = 0; k < i; ++k) v -= chol_[i * n + k] * x[k];
            x[i] = v / chol_[i * n + i];
        }
        for (size_t ii = n; ii-- > 0;) {
            if (nullPivot_[ii]) continue;
            double v = x[ii];
            for (size_t k = ii + 1; k < n; ++k) v -= chol_[k * n + ii] * x[k];
            x[ii] = v / chol_[ii * n + ii];
        }
        return;
    }
    const CsrMatrix& A = *lv.A;
    const int64_t n = static_cast<int64_t>(A.rows);
    smooth(lv, b, x, true);
    double* r = lv.r.data();
    A.multiply(x, r);
    FC_OMP(parallel for schedule(static))
    for (int64_t i = 0; i < n; ++i) r[i] = b[i] - r[i];
    const Level& c = *levels_[l + 1];
    lv.R.multiply(r, c.b.data());
    vcycle(l + 1, c.b.data(), c.x.data());
    lv.P.multiply(c.x.data(), r);
    FC_OMP(parallel for schedule(static))
    for (int64_t i = 0; i < n; ++i) x[i] += r[i];
    smooth(lv, b, x, false);
}

void Amg::apply(const double* r, double* z) const { vcycle(0, r, z); }

SolveStats solvePcg(const CsrMatrix& A, const Amg& M, const std::vector<double>& b, std::vector<double>& x,
                    double tolerance, int maxIterations, double acceptInitial) {
    const int64_t n = static_cast<int64_t>(A.rows);
    SolveStats st;
    std::vector<double> r(n), z(n), p(n), q(n);
    A.multiply(x.data(), r.data());
    FC_OMP(parallel for schedule(static))
    for (int64_t i = 0; i < n; ++i) r[i] = b[i] - r[i];
    const double bnorm = std::sqrt(dot(b, b));
    if (!(bnorm > 0)) {  // no load at all: the solution is zero
        std::fill(x.begin(), x.end(), 0.0);
        st.converged = true;
        return st;
    }
    const double limit = tolerance * bnorm;
    double rnorm = std::sqrt(dot(r, r));
    st.relResidual = st.trueResidual = rnorm / bnorm;
    if (rnorm <= std::max(limit, acceptInitial * bnorm)) {
        st.converged = true;
        return st;
    }
    M.apply(r.data(), z.data());
    p = z;
    double rz = dot(r, z);
    while (st.iterations < maxIterations) {
        A.multiply(p.data(), q.data());
        const double pq = dot(p, q);
        if (!(pq > 0) || !(rz > 0)) break;  // lost positive definiteness (or NaN)
        const double alpha = rz / pq;
        FC_OMP(parallel for schedule(static))
        for (int64_t i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * q[i];
        }
        ++st.iterations;
        rnorm = std::sqrt(dot(r, r));
        st.relResidual = rnorm / bnorm;
        if (rnorm <= limit) {
            st.converged = true;
            break;
        }
        M.apply(r.data(), z.data());
        const double rzNew = dot(r, z);
        const double beta = rzNew / rz;
        rz = rzNew;
        FC_OMP(parallel for schedule(static))
        for (int64_t i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
    }
    A.multiply(x.data(), q.data());
    FC_OMP(parallel for schedule(static))
    for (int64_t i = 0; i < n; ++i) q[i] = b[i] - q[i];
    st.trueResidual = std::sqrt(dot(q, q)) / bnorm;
    return st;
}

}  // namespace fc
