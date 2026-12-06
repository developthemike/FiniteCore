#include "antenna.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "sparse.h"  // FC_OMP

namespace fc {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kC0 = 299792458.0;
constexpr double kMu0 = 4e-7 * kPi;
constexpr double kEps0 = 1.0 / (kMu0 * kC0 * kC0);
constexpr double kEta0 = kMu0 * kC0;  // 376.73 ohm
const Complex kJ(0.0, 1.0);

enum Side { Axis, Wire, Gap, Tip, Outer, Source };
const std::vector<std::string> kSideNames = {"axis", "wire", "gap", "tip", "outer", "source"};

// 7-point rule on the triangle, exact for degree 5 (Dunavant); weights sum to 1.
constexpr double kTriL[7][3] = {{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0},
                                {0.059715871789770, 0.470142064105115, 0.470142064105115},
                                {0.470142064105115, 0.059715871789770, 0.470142064105115},
                                {0.470142064105115, 0.470142064105115, 0.059715871789770},
                                {0.797426985353087, 0.101286507323456, 0.101286507323456},
                                {0.101286507323456, 0.797426985353087, 0.101286507323456},
                                {0.101286507323456, 0.101286507323456, 0.797426985353087}};
constexpr double kTriW[7] = {0.225,
                             0.132394152788506, 0.132394152788506, 0.132394152788506,
                             0.125939180544827, 0.125939180544827, 0.125939180544827};
constexpr int kEdge[3][2] = {{0, 1}, {1, 2}, {0, 2}};

std::string fmt(const char* f, double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), f, v);
    return buf;
}

// Grid lines from a to b: cells of size ha next to a and hb next to b,
// growing by the factor q towards the middle, at most hmax.
std::vector<double> gradedLine(double a, double b, double ha, double hb, double hmax, double q) {
    const double L = b - a;
    std::vector<double> left, right;
    for (double h = std::min(ha, hmax); h < hmax * (1.0 - 1e-9); h *= q) left.push_back(h);
    for (double h = std::min(hb, hmax); h < hmax * (1.0 - 1e-9); h *= q) right.push_back(h);
    auto sum = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double h : v) s += h;
        return s;
    };
    while (sum(left) + sum(right) > L && !(left.empty() && right.empty())) {
        if (right.empty() || (!left.empty() && left.back() >= right.back())) {
            left.pop_back();
        } else {
            right.pop_back();
        }
    }
    std::vector<double> sizes = left;
    const double rest = L - sum(left) - sum(right);
    const double neighbour = std::max(left.empty() ? 0.0 : left.back(), right.empty() ? 0.0 : right.back());
    const int middle = static_cast<int>(std::ceil(rest / hmax - 1e-9));
    if (middle > 1 || rest > 0.5 * neighbour)  // a middle part of cells of at most hmax
        for (int i = 0; i < std::max(middle, 1); ++i) sizes.push_back(rest / std::max(middle, 1));
    sizes.insert(sizes.end(), right.rbegin(), right.rend());
    double total = sum(sizes);  // a sliver left over is spread over all cells instead
    std::vector<double> pts{a};
    double x = a;
    for (double h : sizes) pts.push_back(x += h * L / total);
    pts.back() = b;
    return pts;
}

// The perfectly matched layer: rho -> rho~ = rho - (j/k) int sigma, likewise
// z, with sigma = sigma_max t^2 over the layer (t = 0..1 across it).
struct Stretch {
    double R = 0, Z = 0, d = 1, sigmaMax = 0, k = 1;
    double t(double v, double edge) const { return std::max(0.0, (v - edge) / d); }
    Complex sRho(double rho) const { return {1.0, -sigmaMax * t(rho, R) * t(rho, R) / k}; }
    Complex sZ(double z) const { return {1.0, -sigmaMax * t(std::fabs(z), Z) * t(std::fabs(z), Z) / k}; }
    Complex rho(double rho) const {
        const double tr = t(rho, R);
        return {rho, -sigmaMax * d * tr * tr * tr / (3.0 * k)};
    }
};

// Shape functions of the quadratic triangle (vertices 0-2, then edges 01 12 02)
// and their gradients at the barycentric point L.
void shape(const double L[3], const double g[3][2], double N[6], double dN[6][2]) {
    for (int i = 0; i < 3; ++i) {
        N[i] = L[i] * (2.0 * L[i] - 1.0);
        for (int c = 0; c < 2; ++c) dN[i][c] = (4.0 * L[i] - 1.0) * g[i][c];
    }
    for (int e = 0; e < 3; ++e) {
        const int i = kEdge[e][0], j = kEdge[e][1];
        N[3 + e] = 4.0 * L[i] * L[j];
        for (int c = 0; c < 2; ++c) dN[3 + e][c] = 4.0 * (L[i] * g[j][c] + L[j] * g[i][c]);
    }
}

// Quadrature points (barycentric coordinates, weights summing to 1) for a
// triangle. With exactly one vertex on the axis the 1/rho of the weak form is
// nearly singular there, so the rule is a Duffy one collapsed at that vertex:
// L_c = 1 - s, L_a = s (1 - t), L_b = s t with dA ~ s ds dt, whose s cancels
// the 1/rho and leaves a polynomial for 4 x 4 Gauss-Legendre points.
struct QuadPoint {
    double L[3];
    double w;
};
std::vector<QuadPoint> triangleRule(int axisVertex) {
    std::vector<QuadPoint> rule;
    if (axisVertex < 0) {
        for (int q = 0; q < 7; ++q) rule.push_back({{kTriL[q][0], kTriL[q][1], kTriL[q][2]}, kTriW[q]});
        return rule;
    }
    const double gx[4] = {0.0694318442029737, 0.3300094782075719, 0.6699905217924281, 0.9305681557970263};
    const double gw[4] = {0.1739274225687269, 0.3260725774312731, 0.3260725774312731, 0.1739274225687269};
    const int c = axisVertex, va = (c + 1) % 3, vb = (c + 2) % 3;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            const double s = gx[i], t = gx[j];
            QuadPoint p{};
            p.L[c] = 1.0 - s;
            p.L[va] = s * (1.0 - t);
            p.L[vb] = s * t;
            p.w = 2.0 * s * gw[i] * gw[j];
            rule.push_back(p);
        }
    return rule;
}

// Area and barycentric gradients of triangle t.
double triangleGradients(const Mesh& m, size_t t, double g[3][2]) {
    const uint32_t* v = &m.cells[3 * t];
    const double xa = m.x[v[0]], ya = m.y[v[0]], xb = m.x[v[1]], yb = m.y[v[1]], xc = m.x[v[2]], yc = m.y[v[2]];
    const double det = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya);
    g[0][0] = (yb - yc) / det;
    g[1][0] = (yc - ya) / det;
    g[2][0] = (ya - yb) / det;
    g[0][1] = (xc - xb) / det;
    g[1][1] = (xa - xc) / det;
    g[2][1] = (xb - xa) / det;
    return 0.5 * det;
}

// Symmetric (not Hermitian) complex band matrix, factorised as L D L^T
// without pivoting: fine here, the absorbing layer leaves no real resonance.
class BandedLdlt {
public:
    BandedLdlt(size_t n, size_t band) : n_(n), b_(band), v_(n * (band + 1)) {}
    // Lower triangle only: j <= i, i - j <= band.
    Complex& at(size_t i, size_t j) { return v_[i * (b_ + 1) + (b_ - (i - j))]; }
    const Complex& at(size_t i, size_t j) const { return v_[i * (b_ + 1) + (b_ - (i - j))]; }

    // Returns the smallest |pivot| relative to the largest |diagonal entry|.
    double factor() {
        double dmax = 0.0, pmin = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n_; ++i) dmax = std::max(dmax, std::abs(at(i, i)));
        std::vector<Complex> col(b_ + 1);
        for (size_t k = 0; k < n_; ++k) {
            const Complex dk = at(k, k);
            pmin = std::min(pmin, std::abs(dk));
            if (!(std::abs(dk) > 0.0)) throw std::runtime_error("antenna: the system matrix is singular");
            const size_t m = std::min(n_ - 1, k + b_) - k;
            for (size_t r = 1; r <= m; ++r) col[r] = at(k + r, k);
            const Complex inv = 1.0 / dk;
            // Rows below: a(k+r, k+c) -= col_r col_c / d_k, c = 1..r (written out
            // in real arithmetic: std::complex products are slow outside -ffast-math).
            FC_OMP(parallel for schedule(static) if (m > 128))
            for (int64_t r = 1; r <= static_cast<int64_t>(m); ++r) {
                const Complex ci = col[r] * inv;
                const double cr = ci.real(), cim = ci.imag();
                double* row = reinterpret_cast<double*>(&at(k + r, k + 1));
                const double* cc = reinterpret_cast<const double*>(&col[1]);
                for (int64_t c = 0; c < r; ++c) {
                    const double br = cc[2 * c], bi = cc[2 * c + 1];
                    row[2 * c] -= cr * br - cim * bi;
                    row[2 * c + 1] -= cr * bi + cim * br;
                }
            }
            for (size_t r = 1; r <= m; ++r) at(k + r, k) = col[r] * inv;
        }
        return dmax > 0 ? pmin / dmax : 0.0;
    }

    void solve(std::vector<Complex>& x) const {
        for (size_t i = 0; i < n_; ++i)
            for (size_t j = i > b_ ? i - b_ : 0; j < i; ++j) x[i] -= at(i, j) * x[j];
        for (size_t i = 0; i < n_; ++i) x[i] /= at(i, i);
        for (size_t i = n_; i-- > 0;)
            for (size_t j = i + 1; j <= std::min(n_ - 1, i + b_); ++j) x[i] -= at(j, i) * x[j];
    }

private:
    size_t n_, b_;
    std::vector<Complex> v_;
};

// The field of a point dipole p = I dl along z at the origin.
Complex hertzianH(double rho, double z, double k, double moment) {
    const double r = std::hypot(rho, z);
    if (!(r > 0)) return 0.0;
    return kJ * k * moment / (4.0 * kPi * r) * (1.0 + 1.0 / (kJ * k * r)) * (rho / r) * std::exp(-kJ * k * r);
}

}  // namespace

double AntennaSolution::strength(size_t v) const {
    return std::sqrt(0.5 * (std::norm(Erho[v]) + std::norm(Ez[v])));
}

bool AntennaSolution::locate(double rho, double z, size_t& t, double* L) const {
    const double eps = -1e-9;
    for (size_t c = 0; c < mesh.numCells(); ++c) {
        double g[3][2];
        triangleGradients(mesh, c, g);
        const uint32_t v0 = mesh.cells[3 * c];
        const double dx = rho - mesh.x[v0], dy = z - mesh.y[v0];
        L[1] = g[1][0] * dx + g[1][1] * dy;
        L[2] = g[2][0] * dx + g[2][1] * dy;
        L[0] = 1.0 - L[1] - L[2];
        if (L[0] >= eps && L[1] >= eps && L[2] >= eps) {
            t = c;
            return true;
        }
    }
    return false;
}

AntennaSolution solveAntenna(const AntennaDef& a) {
    AntennaSolution sol;
    const bool gapFed = a.source == "gap";
    sol.frequency = a.frequency;
    sol.omega = 2.0 * kPi * a.frequency;
    sol.lambda = kC0 / a.frequency;
    sol.k = sol.omega / kC0;
    // cells_per_wavelength refines the whole mesh: relative to its default 12
    // the cells next to the wire shrink likewise, and the growth ratio goes as
    // growth^(12 / cells_per_wavelength) - as if every graded cell were split.
    const double refine = a.cellsPerWavelength / 12.0;
    const double k = sol.k, lam = sol.lambda, hfar = lam / a.cellsPerWavelength, q = std::pow(a.growth, 1.0 / refine);
    const double R = a.extent[0], Z = a.extent[1], d = a.pml;
    sol.region[0] = R;
    sol.region[1] = Z;
    const double rw = a.radius;                           // wire radius / half-size of the point dipole's box
    const double half = gapFed ? 0.5 * a.length : rw;     // half-length of the cut-out along z
    const double g2 = gapFed ? 0.5 * a.gap : 0.0;
    // The finest cells, next to the wire (or the dipole's box); like the far
    // cells they shrink with cells_per_wavelength, which so refines everywhere.
    const double h0 = (gapFed ? std::min(rw, g2) : 0.25 * rw) / refine;

    // ---- grid: lines on the wire's surface, the gap and the tips, graded away from them ----
    // Radially: right at a wire the lines are log-uniform, every cell the same
    // small ratio out to ten radii - the field there goes as 1/rho, and a first
    // cell as wide as the radius locks the current (the impedance comes out
    // wildly capacitive) - then the cells grow by q up to the far-field size,
    // then they are uniform.
    std::vector<double> xs{0.0};  // between the axis and the wire's radius (used beyond its tips)
    {
        const int inner = std::max(2, static_cast<int>(std::ceil(rw / h0 - 1e-9)));
        for (int i = 1; i <= inner; ++i) xs.push_back(rw * i / inner);
        double r = rw, h = h0;
        if (gapFed) {
            const double qNear = 1.0 + (q - 1.0) / 4.0;
            while (r < 10.0 * rw && r * qNear < R) {
                h = r * (qNear - 1.0);
                xs.push_back(r += h);
            }
        } else {
            h /= q;
        }
        while (r + h * q < R && h * q < hfar) {
            h *= q;
            xs.push_back(r += h);
        }
        const int uniform = static_cast<int>(std::ceil((R - r) / hfar - 1e-9));
        if (uniform >= 1) {
            for (int i = 1; i <= uniform; ++i) xs.push_back(r + (R - r) * i / uniform);
        } else {
            xs.back() = R;
        }
    }
    const int npml = std::max(8, static_cast<int>(std::ceil(d / hfar)));
    for (int i = 1; i <= npml; ++i) xs.push_back(R + d * i / npml);
    std::vector<double> ys{0.0};  // z >= 0, mirrored below
    auto append = [&ys](const std::vector<double>& line) { ys.insert(ys.end(), line.begin() + 1, line.end()); };
    if (gapFed) {
        const int inner = std::max(2, static_cast<int>(std::ceil(g2 / h0 - 1e-9)));
        for (int i = 1; i <= inner; ++i) ys.push_back(g2 * i / inner);
        append(gradedLine(g2, half, h0, h0, 0.5 * hfar, q));
    } else {
        const int inner = std::max(2, static_cast<int>(std::ceil(rw / h0 - 1e-9)));
        for (int i = 1; i <= inner; ++i) ys.push_back(rw * i / inner);
    }
    append(gradedLine(half, Z, h0, hfar, hfar, q));
    for (int i = 1; i <= npml; ++i) ys.push_back(Z + d * i / npml);
    std::vector<double> yAll;
    for (size_t i = ys.size(); i-- > 1;) yAll.push_back(-ys[i]);
    yAll.insert(yAll.end(), ys.begin(), ys.end());

    const double tol = 1e-9 * (R + d + Z);
    auto solid = [&](int i, int j) {
        const double xc = 0.5 * (xs[i] + xs[i + 1]), yc = 0.5 * (yAll[j] + yAll[j + 1]);
        return !(xc < rw && std::fabs(yc) < half);
    };
    auto sideOf = [&](double xm, double ym, double nx, double) -> int {
        if (std::fabs(xm - (R + d)) < tol || std::fabs(std::fabs(ym) - (Z + d)) < tol) return Outer;
        if (nx < -0.5 && xm < tol) return Axis;
        if (!gapFed) return Source;
        if (nx < -0.5) return std::fabs(ym) < g2 ? Gap : Wire;  // the wire's surface
        return Tip;                                              // its end caps
    };
    sol.mesh = makeGridMesh2D(xs, yAll, solid, 0.0, kSideNames, sideOf);
    const Mesh& m = sol.mesh;
    const size_t nt = m.numCells(), nv = m.numNodes();

    // ---- quadratic nodes: one per edge ----
    std::vector<uint64_t> edges;
    auto key = [](uint32_t p, uint32_t r) {
        return p < r ? (static_cast<uint64_t>(p) << 32) | r : (static_cast<uint64_t>(r) << 32) | p;
    };
    for (size_t t = 0; t < nt; ++t)
        for (const auto& e : kEdge) edges.push_back(key(m.cells[3 * t + e[0]], m.cells[3 * t + e[1]]));
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    auto edgeNode = [&](uint32_t p, uint32_t r) {
        return static_cast<uint32_t>(nv + (std::lower_bound(edges.begin(), edges.end(), key(p, r)) - edges.begin()));
    };
    sol.numVertices = nv;
    sol.numNodes = nv + edges.size();
    sol.nodeX = m.x;
    sol.nodeY = m.y;
    for (uint64_t e : edges) {
        const uint32_t p = static_cast<uint32_t>(e >> 32), r = static_cast<uint32_t>(e & 0xffffffffu);
        sol.nodeX.push_back(0.5 * (m.x[p] + m.x[r]));
        sol.nodeY.push_back(0.5 * (m.y[p] + m.y[r]));
    }
    sol.tri.resize(nt * 6);
    for (size_t t = 0; t < nt; ++t) {
        const uint32_t* v = &m.cells[3 * t];
        for (int i = 0; i < 3; ++i) sol.tri[6 * t + i] = v[i];
        for (int e = 0; e < 3; ++e) sol.tri[6 * t + 3 + e] = edgeNode(v[kEdge[e][0]], v[kEdge[e][1]]);
    }
    const size_t nn = sol.numNodes;
    const std::vector<double>& X = sol.nodeX;
    const std::vector<double>& Y = sol.nodeY;

    // ---- fixed values: H = 0 on the axis and behind the layer, the exact field on a point dipole's box ----
    std::vector<uint8_t> fixed(nn, 0);
    std::vector<Complex> value(nn, 0.0);
    for (const Mesh::Face& f : m.boundary) {
        if (f.side != Axis && f.side != Outer && f.side != Source) continue;
        for (uint32_t node : {f.n[0], f.n[1], edgeNode(f.n[0], f.n[1])}) {
            if (f.side == Source && fixed[node]) continue;  // keep H = 0 where the box meets the axis
            fixed[node] = 1;
            value[node] = f.side == Source ? hertzianH(X[node], Y[node], k, a.moment) : 0.0;
        }
    }
    for (size_t node = 0; node < nn; ++node)  // the axis wins at shared corners
        if (fixed[node] && X[node] < tol) value[node] = 0.0;

    // ---- unknowns, numbered row by row along the shorter side of the grid (a narrow band) ----
    std::vector<uint32_t> order;
    for (size_t node = 0; node < nn; ++node)
        if (!fixed[node]) order.push_back(static_cast<uint32_t>(node));
    const bool rows = xs.size() <= yAll.size();
    std::sort(order.begin(), order.end(), [&](uint32_t p, uint32_t r) {
        if (rows) return Y[p] != Y[r] ? Y[p] < Y[r] : X[p] < X[r];
        return X[p] != X[r] ? X[p] < X[r] : Y[p] < Y[r];
    });
    std::vector<int64_t> dof(nn, -1);
    for (size_t i = 0; i < order.size(); ++i) dof[order[i]] = static_cast<int64_t>(i);
    const size_t n = order.size();
    size_t band = 0;
    for (size_t t = 0; t < nt; ++t) {
        int64_t lo = std::numeric_limits<int64_t>::max(), hi = -1;
        for (int i = 0; i < 6; ++i) {
            const int64_t di = dof[sol.tri[6 * t + i]];
            if (di < 0) continue;
            lo = std::min(lo, di);
            hi = std::max(hi, di);
        }
        if (hi >= 0) band = std::max(band, static_cast<size_t>(hi - lo));
    }
    sol.unknowns = n;
    sol.band = band;
    const double bytes = 16.0 * static_cast<double>(n) * static_cast<double>(band + 1);
    if (bytes > 6e9) throw std::runtime_error("antenna: the mesh is too fine (" + fmt("%.1f", bytes / 1e9) +
                                              " GB for the band matrix); lower cells_per_wavelength or the size");

    // ---- assembly ----
    Stretch st;
    st.R = R;
    st.Z = Z;
    st.d = d;
    st.k = k;
    st.sigmaMax = 3.0 * std::log(1e6) / (2.0 * d);  // round-trip reflection 1e-6 at normal incidence
    const double k2 = k * k;
    BandedLdlt A(n, band);
    std::vector<Complex> rhs(n, 0.0);
    const std::vector<QuadPoint> standard = triangleRule(-1);
    const std::vector<QuadPoint> duffy[3] = {triangleRule(0), triangleRule(1), triangleRule(2)};
    for (size_t t = 0; t < nt; ++t) {
        double g[3][2];
        const double area = triangleGradients(m, t, g);
        const uint32_t* v = &m.cells[3 * t];
        Complex K[6][6] = {};
        int onAxis = 0, axisVertex = -1;
        for (int i = 0; i < 3; ++i)
            if (m.x[v[i]] < tol) {
                ++onAxis;
                axisVertex = i;
            }
        for (const QuadPoint& qpt : (onAxis == 1 ? duffy[axisVertex] : standard)) {
            const double* L = qpt.L;
            const double rho = L[0] * m.x[v[0]] + L[1] * m.x[v[1]] + L[2] * m.x[v[2]];
            const double z = L[0] * m.y[v[0]] + L[1] * m.y[v[1]] + L[2] * m.y[v[2]];
            double N[6], dN[6][2];
            shape(L, g, N, dN);
            const Complex sr = st.sRho(rho), sz = st.sZ(z), rt = st.rho(rho);
            const double w = qpt.w * area;
            const Complex c1 = w * sr * sz / rt, c2 = w * sz, c3 = w * sz * rt / sr, c4 = w * rt * sr / sz,
                          c5 = w * k2 * rt * sr * sz;
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j <= i; ++j)
                    K[i][j] += (c1 - c5) * (N[i] * N[j]) + c2 * (N[i] * dN[j][0] + dN[i][0] * N[j]) +
                               c3 * (dN[i][0] * dN[j][0]) + c4 * (dN[i][1] * dN[j][1]);
        }
        for (int i = 0; i < 6; ++i)
            for (int j = i + 1; j < 6; ++j) K[i][j] = K[j][i];
        const uint32_t* nodes = &sol.tri[6 * t];
        for (int i = 0; i < 6; ++i) {
            const int64_t di = dof[nodes[i]];
            if (di < 0) continue;
            for (int j = 0; j < 6; ++j) {
                const int64_t dj = dof[nodes[j]];
                if (dj < 0) {
                    rhs[di] -= K[i][j] * value[nodes[j]];
                } else if (dj <= di) {
                    A.at(static_cast<size_t>(di), static_cast<size_t>(dj)) += K[i][j];
                }
            }
        }
    }
    // Delta-gap feed (1 V for now): int rho v jw eps E_t ds over the gap, E_t = V / gap.
    const Complex feed = gapFed ? rw * kJ * sol.omega * kEps0 / a.gap : 0.0;
    for (const Mesh::Face& f : m.boundary) {
        if (f.side != Gap) continue;
        const double len = std::fabs(m.y[f.n[1]] - m.y[f.n[0]]);
        const uint32_t nodes[3] = {f.n[0], f.n[1], edgeNode(f.n[0], f.n[1])};
        const double weight[3] = {len / 6.0, len / 6.0, 2.0 * len / 3.0};
        for (int i = 0; i < 3; ++i)
            if (dof[nodes[i]] >= 0) rhs[dof[nodes[i]]] += feed * weight[i];
    }

    const auto t0 = std::chrono::steady_clock::now();
    sol.smallestPivot = A.factor();
    A.solve(rhs);
    sol.solveSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (sol.smallestPivot < 1e-13) sol.warnings.push_back("tiny pivot in the direct solver (" +
                                                          fmt("%.2g", sol.smallestPivot) + "): results may be inaccurate");
    sol.H.resize(nn);
    for (size_t node = 0; node < nn; ++node) sol.H[node] = dof[node] >= 0 ? rhs[dof[node]] : value[node];

    // ---- feed: impedance, power, and scaling to the transmitter power ----
    double scale = 1.0;
    if (gapFed) {
        int64_t feedNode = -1;
        for (size_t node = 0; node < nv; ++node)
            if (std::fabs(X[node] - rw) < tol && std::fabs(Y[node]) < tol) feedNode = static_cast<int64_t>(node);
        if (feedNode < 0) throw std::runtime_error("antenna: no mesh node at the feed");
        const Complex V = 1.0, I = 2.0 * kPi * rw * sol.H[feedNode];
        const double P = 0.5 * std::real(V * std::conj(I));
        if (!(P > 0)) throw std::runtime_error("antenna: the feed delivers no power (check the geometry)");
        scale = std::sqrt(a.power / P);
        sol.impedance = V / I;
        sol.voltage = V * scale;
        sol.current = I * scale;
        sol.inputPower = a.power;
        for (Complex& h : sol.H) h *= scale;
    }

    // ---- E at the vertices (area-weighted average of every triangle's value there) ----
    const Complex toE = 1.0 / (kJ * sol.omega * kEps0);
    sol.Erho.assign(nv, 0.0);
    sol.Ez.assign(nv, 0.0);
    std::vector<double> weight(nv, 0.0);
    for (size_t t = 0; t < nt; ++t) {
        double g[3][2];
        const double area = triangleGradients(m, t, g);
        const uint32_t* nodes = &sol.tri[6 * t];
        for (int vtx = 0; vtx < 3; ++vtx) {
            double L[3] = {0.0, 0.0, 0.0}, N[6], dN[6][2];
            L[vtx] = 1.0;
            shape(L, g, N, dN);
            Complex dHr = 0.0, dHz = 0.0;
            for (int i = 0; i < 6; ++i) {
                dHr += sol.H[nodes[i]] * dN[i][0];
                dHz += sol.H[nodes[i]] * dN[i][1];
            }
            const uint32_t node = nodes[vtx];
            const double rho = X[node];
            const Complex sr = st.sRho(rho), sz = st.sZ(Y[node]), rt = st.rho(rho);
            // On the axis H = 0 and H / rho tends to dH/drho.
            const Complex hOverRho = rho > tol ? sol.H[node] / rt : dHr / sr;
            sol.Erho[node] += area * (-toE * dHz / sz);
            sol.Ez[node] += area * (toE * (hOverRho + dHr / sr));
            weight[node] += area;
        }
    }
    for (size_t node = 0; node < nv; ++node) {
        sol.Erho[node] /= weight[node];
        sol.Ez[node] /= weight[node];
    }

    // ---- current along the wire and the far field it radiates ----
    const double dTheta = 0.5;
    std::vector<double> U;  // radiation intensity [W/sr]
    if (gapFed) {
        std::vector<std::pair<double, Complex>> samples;
        std::vector<uint8_t> seen(nn, 0);
        for (const Mesh::Face& f : m.boundary) {
            if (f.side != Wire && f.side != Gap) continue;
            for (uint32_t node : {f.n[0], f.n[1], edgeNode(f.n[0], f.n[1])})
                if (!seen[node]) {
                    seen[node] = 1;
                    samples.push_back({Y[node], 2.0 * kPi * rw * sol.H[node]});
                }
        }
        std::sort(samples.begin(), samples.end(), [](const auto& p, const auto& r) { return p.first < r.first; });
        for (const auto& s : samples) {
            sol.wireZ.push_back(s.first);
            sol.wireCurrent.push_back(s.second);
        }
        // N(theta) = int I(z) e^{jkz cos theta} dz over the wire, edge by edge (quadratic I, 3-point Gauss).
        const double gx[3] = {0.5 - 0.5 * std::sqrt(0.6), 0.5, 0.5 + 0.5 * std::sqrt(0.6)};
        const double gw[3] = {5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0};
        struct Segment {
            double z0, z1;
            Complex i0, i1, im;
        };
        std::vector<Segment> segs;
        for (const Mesh::Face& f : m.boundary)
            if (f.side == Wire || f.side == Gap)
                segs.push_back({Y[f.n[0]], Y[f.n[1]], 2.0 * kPi * rw * sol.H[f.n[0]], 2.0 * kPi * rw * sol.H[f.n[1]],
                                2.0 * kPi * rw * sol.H[edgeNode(f.n[0], f.n[1])]});
        for (double deg = 0.0; deg <= 180.0 + 1e-9; deg += dTheta) {
            const double th = deg * kPi / 180.0, ct = std::cos(th), s = std::sin(th);
            Complex Nth = 0.0;
            for (const Segment& sg : segs)
                for (int i = 0; i < 3; ++i) {
                    const double u = gx[i], z = sg.z0 + u * (sg.z1 - sg.z0);
                    const Complex I =
                        sg.i0 * ((1 - u) * (1 - 2 * u)) + sg.i1 * (u * (2 * u - 1)) + sg.im * (4 * u * (1 - u));
                    Nth += gw[i] * (sg.z1 - sg.z0) * I * std::exp(kJ * k * z * ct);
                }
            U.push_back(kEta0 * k * k * s * s * std::norm(Nth) / (32.0 * kPi * kPi));
            sol.patternDeg.push_back(deg);
        }
    } else {
        for (double deg = 0.0; deg <= 180.0 + 1e-9; deg += dTheta) {
            const double s = std::sin(deg * kPi / 180.0);
            U.push_back(kEta0 * k * k * a.moment * a.moment * s * s / (32.0 * kPi * kPi));
            sol.patternDeg.push_back(deg);
        }
        sol.exactPower = kEta0 * k * k * a.moment * a.moment / (12.0 * kPi);
    }
    {  // P = 2 pi int U sin theta dtheta (Simpson)
        const size_t nth = U.size();
        double sum = 0.0;
        for (size_t i = 0; i < nth; ++i) {
            const double w = (i == 0 || i + 1 == nth) ? 1.0 : (i % 2 ? 4.0 : 2.0);
            sum += w * U[i] * std::sin(sol.patternDeg[i] * kPi / 180.0);
        }
        sol.radiatedPower = 2.0 * kPi * sum * (dTheta * kPi / 180.0) / 3.0;
        for (double u : U) {
            sol.patternGain.push_back(4.0 * kPi * u / sol.radiatedPower);
            sol.directivity = std::max(sol.directivity, sol.patternGain.back());
        }
    }

    // ---- Poynting flux out of the region: S = 1/2 Re(E x H*), over the surface of revolution ----
    {
        std::vector<std::pair<double, double>> side, top, bottom;  // (position, flux density x 2 pi rho)
        for (size_t node = 0; node < nv; ++node) {
            const double x = X[node], y = Y[node];
            const Complex Hc = std::conj(sol.H[node]);
            if (std::fabs(x - R) < tol && std::fabs(y) <= Z + tol)
                side.push_back({y, 0.5 * std::real(-sol.Ez[node] * Hc) * 2.0 * kPi * R});
            if (std::fabs(y - Z) < tol && x <= R + tol)
                top.push_back({x, 0.5 * std::real(sol.Erho[node] * Hc) * 2.0 * kPi * x});
            if (std::fabs(y + Z) < tol && x <= R + tol)
                bottom.push_back({x, -0.5 * std::real(sol.Erho[node] * Hc) * 2.0 * kPi * x});
        }
        auto trapezoid = [](std::vector<std::pair<double, double>>& v) {
            std::sort(v.begin(), v.end());
            double s = 0.0;
            for (size_t i = 1; i < v.size(); ++i) s += 0.5 * (v[i].second + v[i - 1].second) * (v[i].first - v[i - 1].first);
            return s;
        };
        sol.fluxPower = trapezoid(side) + trapezoid(top) + trapezoid(bottom);
    }

    // ---- point dipole: compare with the exact field ----
    if (!gapFed) {
        double sum = 0.0;
        size_t count = 0;
        for (size_t node = 0; node < nn; ++node) {
            if (fixed[node] || X[node] > R + tol || std::fabs(Y[node]) > Z + tol) continue;
            const Complex ex = hertzianH(X[node], Y[node], k, a.moment);
            if (!(std::abs(ex) > 0)) continue;
            const double e = std::abs(sol.H[node] - ex) / std::abs(ex);
            sol.errMax = std::max(sol.errMax, e);
            sum += e * e;
            ++count;
        }
        sol.errRms = count ? std::sqrt(sum / count) : 0.0;
    }

    size_t layerCells = 0;
    for (size_t t = 0; t < nt; ++t) {
        const uint32_t* v = &m.cells[3 * t];
        const double xc = (m.x[v[0]] + m.x[v[1]] + m.x[v[2]]) / 3.0, yc = (m.y[v[0]] + m.y[v[1]] + m.y[v[2]]) / 3.0;
        if (xc > R || std::fabs(yc) > Z) ++layerCells;
    }
    sol.mesh.description = "graded grid " + std::to_string(xs.size() - 1) + " x " + std::to_string(yAll.size() - 1) +
                           " cells around the " + (gapFed ? "wire" : "point dipole") + ", " + std::to_string(nt) +
                           " triangles (" + std::to_string(layerCells) + " in the absorbing layer)";
    sol.notes.push_back("cells: " + fmt("%.3g", 1e3 * h0) + " mm next to the " + (gapFed ? "wire" : "dipole") +
                        ", growing by " + fmt("%.3g", q) + " to " + fmt("%.3g", 1e3 * hfar) + " mm (lambda/" +
                        fmt("%g", a.cellsPerWavelength) + "); absorbing layer " + fmt("%.3g", d) + " m (" +
                        std::to_string(npml) + " cells)");
    return sol;
}

}  // namespace fc
