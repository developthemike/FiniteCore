#include "yagi.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mesh.h"  // gradedLine

namespace fc {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kC0 = 299792458.0;
constexpr double kMu0 = 4e-7 * kPi;
constexpr double kEta0 = kMu0 * kC0;  // 376.73 ohm
const Complex kJ(0.0, 1.0);

// Gauss-Legendre rule with n points on [0, 1].
struct Rule {
    std::vector<double> x, w;
};
Rule gaussLegendre(int n) {
    Rule r{std::vector<double>(n), std::vector<double>(n)};
    for (int i = 0; i < n; ++i) {
        double t = std::cos(kPi * (i + 0.75) / (n + 0.5)), dp = 1.0;  // a root of the Legendre polynomial P_n
        for (int it = 0; it < 50; ++it) {
            double p0 = 1.0, p1 = t;
            for (int m = 2; m <= n; ++m) {
                const double p2 = ((2.0 * m - 1.0) * t * p1 - (m - 1.0) * p0) / m;
                p0 = p1;
                p1 = p2;
            }
            dp = n * (t * p1 - p0) / (t * t - 1.0);
            const double step = p1 / dp;
            t -= step;
            if (std::fabs(step) < 1e-15) break;
        }
        r.x[i] = 0.5 * (1.0 - t);
        r.w[i] = 1.0 / ((1.0 - t * t) * dp * dp);
    }
    return r;
}
const Rule kGauss3 = gaussLegendre(3), kGauss4 = gaussLegendre(4), kGauss8 = gaussLegendre(8);

// Quadratic shape functions of a cell at t = 0..1 across it (nodes at 0, 1/2
// and 1) and their derivatives with respect to t; int N dt and int N N dt.
void shape(double t, double N[3], double dN[3]) {
    N[0] = (1.0 - t) * (1.0 - 2.0 * t);
    N[1] = 4.0 * t * (1.0 - t);
    N[2] = t * (2.0 * t - 1.0);
    dN[0] = 4.0 * t - 3.0;
    dN[1] = 4.0 - 8.0 * t;
    dN[2] = 4.0 * t - 1.0;
}
constexpr double kShapeSum[3] = {1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0};
constexpr double kShapeMass[3][3] = {{4.0 / 30.0, 2.0 / 30.0, -1.0 / 30.0},
                                     {2.0 / 30.0, 16.0 / 30.0, 2.0 / 30.0},
                                     {-1.0 / 30.0, 2.0 / 30.0, 4.0 / 30.0}};

// G = e^{-jkR} / R.
Complex green(double R, double k) { return {std::cos(k * R) / R, -std::sin(k * R) / R}; }

// G between two rings on the same rod of radius a, u apart, averaged around
// it. The mean of 1/R is exactly 1 / agm(R_max, R_min), an elliptic integral
// (it grows like log |u| as the rings meet); the rest, (e^{-jkR} - 1) / R,
// hardly varies around a thin rod and is taken at the rms distance.
Complex greenOnRod(double u, double a, double k) {
    double p = std::sqrt(u * u + 4.0 * a * a), q = std::fabs(u);
    while (p - q > 1e-8 * p) {  // each step squares the relative difference
        const double mean = 0.5 * (p + q);
        q = std::sqrt(p * q);
        p = mean;
    }
    const double R = std::sqrt(u * u + 2.0 * a * a), s = std::sin(0.5 * k * R);
    return {2.0 / (p + q) - 2.0 * s * s / R, -std::sin(k * R) / R};
}

// int int v I G and int int v' I' G over a pair of cells, for every pair of
// shape functions; d is the distance between their rods (0: the same rod, of
// radius a). G depends on the positions only through u = s - t, so this is
//   int G(u) [ int v(s) I(s - u) ds ] du.
// The bracket is a polynomial in s, exact with 3 Gauss points. The integral
// over u is cut where the bracket changes its formula, and into ever shorter
// panels towards u = 0, where G peaks.
struct PairIntegrals {
    Complex vI[3][3], dvdI[3][3];
};
PairIntegrals integratePair(const WireCell& e, const WireCell& f, double d, double a, double k) {
    PairIntegrals out{};
    const double he = e.y1 - e.y0, hf = f.y1 - f.y0;
    auto panel = [&](double ua, double ub) {
        for (int q = 0; q < 8; ++q) {
            const double u = ua + (ub - ua) * kGauss8.x[q];
            const double s0 = std::max(e.y0, f.y0 + u), s1 = std::min(e.y1, f.y1 + u);
            double vI[3][3] = {}, dvdI[3][3] = {};
            for (int p = 0; p < 3; ++p) {
                const double s = s0 + (s1 - s0) * kGauss3.x[p];
                double N[3], dN[3], M[3], dM[3];
                shape((s - e.y0) / he, N, dN);
                shape((s - u - f.y0) / hf, M, dM);
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) {
                        vI[i][j] += kGauss3.w[p] * N[i] * M[j];
                        dvdI[i][j] += kGauss3.w[p] * dN[i] * dM[j];
                    }
            }
            const double w = kGauss8.w[q] * (ub - ua) * (s1 - s0);
            const Complex G = w * (d > 0 ? green(std::hypot(u, d), k) : greenOnRod(u, a, k));
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    out.vI[i][j] += vI[i][j] * G;
                    out.dvdI[i][j] += dvdI[i][j] / (he * hf) * G;
                }
        }
    };
    const double first = e.y0 - f.y1, last = e.y1 - f.y0;
    double cut[5] = {first, e.y0 - f.y0, e.y1 - f.y1, last, std::clamp(0.0, first, last)};
    std::sort(cut, cut + 5);
    for (int c = 0; c < 4; ++c) {
        const double sign = cut[c] + cut[c + 1] < 0 ? -1.0 : 1.0;
        const double nearest = std::min(std::fabs(cut[c]), std::fabs(cut[c + 1]));
        double outer = std::max(std::fabs(cut[c]), std::fabs(cut[c + 1]));
        while (outer > nearest) {
            // A panel no longer than its distance from the peak is smooth; so
            // little is left below 1e-7 a that it needs no further care.
            const bool done = outer - nearest <= 1.5 * std::hypot(nearest, d) || outer < 1e-7 * a;
            const double inner = done ? nearest : std::max(nearest, outer / 3.0);
            panel(sign > 0 ? inner : -outer, sign > 0 ? outer : -inner);
            outer = inner;
        }
    }
    return out;
}

// Solves A x = b for several right-hand sides, in place, by Gaussian
// elimination with partial pivoting (the products written out in real
// arithmetic: std::complex's are slow outside -ffast-math).
void solveDense(std::vector<Complex>& A, size_t n, std::vector<std::vector<Complex>>& rhs) {
    for (size_t c = 0; c < n; ++c) {
        size_t pivot = c;
        for (size_t r = c + 1; r < n; ++r)
            if (std::norm(A[r * n + c]) > std::norm(A[pivot * n + c])) pivot = r;
        if (!(std::norm(A[pivot * n + c]) > 0)) throw std::runtime_error("yagi: the system matrix is singular");
        if (pivot != c) {
            std::swap_ranges(A.begin() + static_cast<std::ptrdiff_t>(c * n),
                             A.begin() + static_cast<std::ptrdiff_t>((c + 1) * n),
                             A.begin() + static_cast<std::ptrdiff_t>(pivot * n));
            for (auto& b : rhs) std::swap(b[c], b[pivot]);
        }
        const Complex inverse = 1.0 / A[c * n + c];
        const double* top = reinterpret_cast<const double*>(&A[c * n]);
        for (size_t r = c + 1; r < n; ++r) {
            const Complex m = A[r * n + c] * inverse;
            const double mr = m.real(), mi = m.imag();
            double* row = reinterpret_cast<double*>(&A[r * n]);
            for (size_t j = 2 * (c + 1); j < 2 * n; j += 2) {
                row[j] -= mr * top[j] - mi * top[j + 1];
                row[j + 1] -= mr * top[j + 1] + mi * top[j];
            }
            for (auto& b : rhs) b[r] -= m * b[c];
        }
    }
    for (auto& b : rhs)
        for (size_t r = n; r-- > 0;) {
            for (size_t j = r + 1; j < n; ++j) b[r] -= A[r * n + j] * b[j];
            b[r] /= A[r * n + r];
        }
}

Complex dot(const std::vector<double>& a, const std::vector<Complex>& b) {
    Complex s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

}  // namespace

double WireField::strength() const { return std::sqrt(0.5 * (std::norm(Ex) + std::norm(Ey) + std::norm(Ez))); }

YagiModel::YagiModel(const AntennaDef& a) : a_(a) {
    // Cells of at most lambda / cellsPerWavelength, shorter towards the tips
    // and the edges of the feed gap, where the charge piles up on the scale of
    // the radius. Refining shrinks those too, and evens out the growth.
    constexpr double kDefaultCells = 20.0;
    const double refine = a_.cellsPerWavelength / kDefaultCells;
    const double hmax = kC0 / a_.frequency / a_.cellsPerWavelength, growth = std::pow(2.0, 1.0 / refine);
    for (size_t w = 0; w < a_.elements.size(); ++w) {
        const ElementDef& el = a_.elements[w];
        const double half = 0.5 * el.length, h0 = el.radius / refine;
        std::vector<double> ys;  // y >= 0, mirrored below
        if (el.feed) {
            const double g2 = 0.5 * a_.gap, hg = std::min(h0, g2 / refine);
            ys = gradedLine(0.0, g2, g2, hg, g2, growth);
            const std::vector<double> arm = gradedLine(g2, half, hg, h0, hmax, growth);
            ys.insert(ys.end(), arm.begin() + 1, arm.end());
        } else {
            ys = gradedLine(0.0, half, hmax, h0, hmax, growth);
        }
        std::vector<double> line;
        for (size_t i = ys.size(); i-- > 1;) line.push_back(-ys[i]);
        line.insert(line.end(), ys.begin(), ys.end());
        auto unknown = [&](double y) {
            nodeY_.push_back(y);
            nodeWire_.push_back(static_cast<int>(w));
            return static_cast<int>(unknowns_++);
        };
        int left = -1;  // no current at the tips
        for (size_t i = 0; i + 1 < line.size(); ++i) {
            WireCell c;
            c.wire = static_cast<int>(w);
            c.y0 = line[i];
            c.y1 = line[i + 1];
            c.node[0] = left;
            c.node[1] = unknown(0.5 * (c.y0 + c.y1));
            c.node[2] = i + 2 < line.size() ? unknown(c.y1) : -1;
            left = c.node[2];
            cells_.push_back(c);
        }
    }
    if (unknowns_ > 3000)
        throw std::runtime_error("yagi: " + std::to_string(unknowns_) + " unknowns are too many for the dense solver " +
                                 "(at most 3000): lower cells_per_wavelength");
    feed_.assign(unknowns_, 0.0);
    for (const WireCell& c : cells_)
        if (a_.elements[c.wire].feed && std::fabs(0.5 * (c.y0 + c.y1)) < 0.5 * a_.gap)
            for (int i = 0; i < 3; ++i)
                if (c.node[i] >= 0) feed_[c.node[i]] += kShapeSum[i] * (c.y1 - c.y0) / a_.gap;
}

std::string YagiModel::description() const {
    return std::to_string(a_.elements.size()) + (a_.elements.size() == 1 ? " element" : " elements") + " in " +
           std::to_string(cells_.size()) + " quadratic cells";
}

YagiSolution YagiModel::solve(double frequency) const {
    YagiSolution s;
    s.frequency = frequency;
    s.lambda = kC0 / frequency;
    s.k = 2.0 * kPi / s.lambda;
    const double k = s.k, omega = 2.0 * kPi * frequency;
    // Surface resistance: the current flows in a skin much thinner than the rod.
    const double Rs = a_.conductivity > 0 ? std::sqrt(0.5 * omega * kMu0 / a_.conductivity) : 0.0;

    const size_t n = unknowns_;
    std::vector<Complex> A(n * n);
    const Complex scale = kJ * kEta0 / (4.0 * kPi);
    for (size_t ei = 0; ei < cells_.size(); ++ei) {
        const WireCell& e = cells_[ei];
        const ElementDef& el = a_.elements[e.wire];
        for (size_t fi = 0; fi <= ei; ++fi) {
            const WireCell& f = cells_[fi];
            const double d = std::fabs(el.position - a_.elements[f.wire].position);
            const PairIntegrals P = integratePair(e, f, d, el.radius, k);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    if (e.node[i] < 0 || f.node[j] < 0) continue;
                    const size_t r = static_cast<size_t>(e.node[i]), c = static_cast<size_t>(f.node[j]);
                    const Complex z = scale * (k * P.vI[i][j] - P.dvdI[i][j] / k);
                    A[r * n + c] += z;
                    if (fi != ei) A[c * n + r] += z;
                }
        }
        const Complex loss = Complex(Rs, Rs) * (e.y1 - e.y0) / (2.0 * kPi * el.radius);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                if (e.node[i] >= 0 && e.node[j] >= 0)
                    A[static_cast<size_t>(e.node[i]) * n + static_cast<size_t>(e.node[j])] += loss * kShapeMass[i][j];
    }

    // Two excitations: 1 V across the feed gap (E = 1 V / gap in it), and the
    // plane wave E_y = e^{jkx} V/m coming from the front.
    std::vector<std::vector<Complex>> x(2, std::vector<Complex>(n, 0.0));
    for (size_t i = 0; i < n; ++i) x[0][i] = feed_[i];
    for (const WireCell& c : cells_)
        for (int i = 0; i < 3; ++i)
            if (c.node[i] >= 0)
                x[1][c.node[i]] += std::polar(kShapeSum[i] * (c.y1 - c.y0), k * a_.elements[c.wire].position);
    solveDense(A, n, x);

    const Complex Y = dot(feed_, x[0]);  // admittance: the current in the gap at 1 V
    const double P1 = 0.5 * Y.real();
    if (!(P1 > 0)) throw std::runtime_error("yagi: the feed delivers no power (check the elements)");
    const double volts = std::sqrt(a_.power / P1);
    s.impedance = 1.0 / Y;
    s.voltage = volts;
    s.current = volts * Y;
    s.inputPower = a_.power;
    s.transmit.resize(n);
    for (size_t i = 0; i < n; ++i) s.transmit[i] = volts * x[0][i];
    for (const WireCell& c : cells_)
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                if (c.node[i] >= 0 && c.node[j] >= 0)
                    s.lossPower += 0.5 * Rs * (c.y1 - c.y0) / (2.0 * kPi * a_.elements[c.wire].radius) *
                                   kShapeMass[i][j] *
                                   std::real(std::conj(s.transmit[c.node[i]]) * s.transmit[c.node[j]]);

    // The load in the gap adds the voltage -Z I to it: the solution with the gap
    // shorted, corrected by that much of the first one.
    s.loadCurrent = dot(feed_, x[1]) / (1.0 + a_.impedance * Y);
    s.receive.resize(n);
    for (size_t i = 0; i < n; ++i) s.receive[i] = x[1][i] - a_.impedance * s.loadCurrent * x[0][i];
    return s;
}

// int I e^{jk r.direction} over all elements, transmitting; direction = (x, y, any z).
Complex YagiModel::farField(const YagiSolution& s, double x, double y) const {
    Complex sum = 0.0;
    for (const WireCell& c : cells_) {
        const double h = c.y1 - c.y0, phase = s.k * x * a_.elements[c.wire].position;
        for (int q = 0; q < 4; ++q) {
            double N[3], dN[3];
            shape(kGauss4.x[q], N, dN);
            Complex I = 0.0;
            for (int i = 0; i < 3; ++i)
                if (c.node[i] >= 0) I += N[i] * s.transmit[c.node[i]];
            sum += I * std::polar(kGauss4.w[q] * h, phase + s.k * y * (c.y0 + h * kGauss4.x[q]));
        }
    }
    return sum;
}

double YagiModel::gain(const YagiSolution& s, double x, double y, double) const {
    // Radiation intensity [W/sr] of the current; only its part across the direction radiates.
    const double U = kEta0 * s.k * s.k * (1.0 - y * y) * std::norm(farField(s, x, y)) / (32.0 * kPi * kPi);
    return 4.0 * kPi * U / s.inputPower;
}

double YagiModel::radiatedPower(const YagiSolution& s) const {
    // Gauss points in y (the cosine of the angle from the elements) times
    // evenly spaced ones around y: exact once they resolve the pattern of an
    // antenna this many wavelengths long.
    double x0 = 1e300, x1 = -1e300, longest = 0.0;
    for (const ElementDef& el : a_.elements) {
        x0 = std::min(x0, el.position);
        x1 = std::max(x1, el.position);
        longest = std::max(longest, el.length);
    }
    const int around = 24 + 2 * static_cast<int>(std::ceil(s.k * (x1 - x0)));
    const Rule rule = gaussLegendre(16 + static_cast<int>(std::ceil(s.k * std::max(longest, x1 - x0))));
    double mean = 0.0;  // of the gain over the sphere
    for (size_t i = 0; i < rule.x.size(); ++i) {
        const double y = 2.0 * rule.x[i] - 1.0, across = std::sqrt(1.0 - y * y);
        for (int j = 0; j < around; ++j) {
            const double phi = 2.0 * kPi * j / around;
            mean += rule.w[i] / around * gain(s, across * std::cos(phi), y, across * std::sin(phi));
        }
    }
    return mean * s.inputPower;
}

double YagiModel::reflection(const YagiSolution& s) const {
    return std::abs((s.impedance - a_.impedance) / (s.impedance + a_.impedance));
}

double YagiModel::swr(const YagiSolution& s) const {
    const double g = reflection(s);
    return (1.0 + g) / (1.0 - g);
}

double YagiModel::receivedPower(const YagiSolution& s, double E) const {
    return std::norm(s.loadCurrent) * a_.impedance * E * E;  // rms values: the load current is per 1 V/m
}

WireField YagiModel::field(const YagiSolution& s, const std::vector<Complex>& I, double x, double y, double z) const {
    // E = -jw A - grad(phi) with the potentials of the current and its charge
    // on the axis of each rod: E_y from both, E_rho from the charge, H_phi from A.
    const double k = s.k;
    WireField out;
    for (const WireCell& c : cells_) {
        const ElementDef& el = a_.elements[c.wire];
        double dx = x - el.position, dz = z, rho = std::hypot(dx, dz);
        if (rho < el.radius && std::fabs(y) <= 0.5 * el.length) {  // inside the rod
            dx = rho > 0 ? dx * el.radius / rho : el.radius;
            dz = rho > 0 ? dz * el.radius / rho : 0.0;
            rho = el.radius;
        }
        const double h = c.y1 - c.y0;
        const double beyond = std::max({c.y0 - y, y - c.y1, 0.0});
        // Panels no longer than their distance from the point.
        const int panels = std::clamp(static_cast<int>(std::ceil(h / std::hypot(rho, beyond))), 1, 64);
        Complex vector = 0.0, alongY = 0.0, across = 0.0, magnetic = 0.0;
        for (int p = 0; p < panels; ++p)
            for (int q = 0; q < 4; ++q) {
                const double t = (p + kGauss4.x[q]) / panels, w = kGauss4.w[q] * h / panels;
                double N[3], dN[3];
                shape(t, N, dN);
                Complex cur = 0.0, slope = 0.0;
                for (int i = 0; i < 3; ++i)
                    if (c.node[i] >= 0) {
                        cur += N[i] * I[c.node[i]];
                        slope += dN[i] / h * I[c.node[i]];
                    }
                const double dy = y - (c.y0 + t * h), R = std::hypot(rho, dy);
                const Complex G = w * green(R, k), dG = G * Complex(1.0, k * R) / (R * R);  // grad G = -dG (dx, dy, dz)
                vector += cur * G;
                alongY += slope * dG * dy;
                across += slope * dG;
                magnetic += cur * dG;
            }
        const Complex e = kJ * kEta0 / (4.0 * kPi * k);
        out.Ey += e * (alongY - k * k * vector);
        out.Ex += e * across * dx;
        out.Ez += e * across * dz;
        out.Hx += magnetic * dz / (4.0 * kPi);
        out.Hz -= magnetic * dx / (4.0 * kPi);
    }
    return out;
}

}  // namespace fc
