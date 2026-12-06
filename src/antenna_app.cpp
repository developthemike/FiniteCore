// FiniteCore antenna front end (physics = antenna): solves the time-harmonic
// field of a rotationally symmetric antenna once (a direct solve on the CPU),
// reports the feed impedance, the power balance, the pattern and the field
// strength, and draws the (rho, z) half-plane mirrored about the antenna axis:
// a field-strength map and an animation of one RF period.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "antenna.h"
#include "app.h"
#include "chart.h"
#include "image_io.h"
#include "renderer.h"
#include "theme.h"
#include "vk_context.h"

#ifdef FC_HAVE_GLFW
#include "presenter.h"
#endif

namespace fc {

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
constexpr double kPi = 3.14159265358979323846;

// Colour fields, in antennaFieldNames() order.
enum Field { StrengthDb, Strength, FieldLines, Ez, Erho, Hphi };
struct FieldInfo {
    const char* caption;
    const char* name;
    bool animated;
};
const FieldInfo kFields[] = {{"E [dBuV/m]", "field strength (rms)", false},
                             {"E [V/m]", "field strength (rms)", false},
                             {"rho H [A]", "E field lines", true},
                             {"Ez [V/m]", "E along the antenna", true},
                             {"Erho [V/m]", "E away from the antenna", true},
                             {"H [A/m]", "magnetic field", true}};
constexpr int kFieldCount = 6;

// The physical region mirrored about the axis, for drawing: the left half is
// the right half reflected (the fields are the same at -rho).
struct Display {
    Mesh mesh;
    std::vector<uint32_t> source;  // display vertex -> solution vertex
};

Display buildDisplay(const AntennaSolution& sol) {
    const Mesh& m = sol.mesh;
    const double R = sol.region[0], Z = sol.region[1], tol = 1e-9 * (R + Z);
    Display d;
    Mesh& out = d.mesh;
    out.dim = 2;
    std::vector<int64_t> right(m.numNodes(), -1), left(m.numNodes(), -1);
    auto add = [&](uint32_t v, bool mirrored) -> uint32_t {
        const bool onAxis = m.x[v] < tol;
        std::vector<int64_t>& map = (mirrored && !onAxis) ? left : right;
        if (map[v] < 0) {
            map[v] = static_cast<int64_t>(out.x.size());
            out.x.push_back(mirrored ? -m.x[v] : m.x[v]);
            out.y.push_back(m.y[v]);
            out.z.push_back(0.0);
            d.source.push_back(v);
        }
        return static_cast<uint32_t>(map[v]);
    };
    for (size_t t = 0; t < m.numCells(); ++t) {
        const uint32_t* v = &m.cells[3 * t];
        const double xc = (m.x[v[0]] + m.x[v[1]] + m.x[v[2]]) / 3.0, yc = (m.y[v[0]] + m.y[v[1]] + m.y[v[2]]) / 3.0;
        if (xc > R || std::fabs(yc) > Z) continue;  // the absorbing layer is not shown
        const uint32_t a = add(v[0], false), b = add(v[1], false), c = add(v[2], false);
        out.cells.insert(out.cells.end(), {a, b, c});
        const uint32_t ma = add(v[0], true), mb = add(v[1], true), mc = add(v[2], true);
        out.cells.insert(out.cells.end(), {ma, mc, mb});  // reflection reverses the orientation
    }
    // Outline: edges of only one triangle (the region's frame and the antenna).
    std::vector<uint64_t> keys;
    for (size_t t = 0; t < out.numCells(); ++t)
        for (int e = 0; e < 3; ++e) {
            uint32_t p = out.cells[3 * t + e], r = out.cells[3 * t + (e + 1) % 3];
            if (p > r) std::swap(p, r);
            keys.push_back((static_cast<uint64_t>(p) << 32) | r);
        }
    std::sort(keys.begin(), keys.end());
    for (size_t i = 0; i < keys.size();) {
        size_t j = i + 1;
        while (j < keys.size() && keys[j] == keys[i]) ++j;
        if (j - i == 1)
            out.boundary.push_back(
                {{static_cast<uint32_t>(keys[i] >> 32), static_cast<uint32_t>(keys[i] & 0xffffffffu), 0}, 0});
        i = j;
    }
    out.sideNames = {"outline"};
    out.xmin = -R;
    out.xmax = R;
    out.ymin = -Z;
    out.ymax = Z;
    out.description = "mirrored half-plane";
    return d;
}

// Field value at a solution vertex at RF phase phi (display units).
double fieldValue(const AntennaSolution& sol, int f, uint32_t v, double phi) {
    const Complex rot = std::polar(1.0, phi);
    switch (f) {
        case StrengthDb: return 20.0 * std::log10(std::max(sol.strength(v), 1e-12) / 1e-6);
        case Strength: return sol.strength(v);
        case FieldLines: return sol.mesh.x[v] * std::real(sol.H[v] * rot);
        case Ez: return std::real(sol.Ez[v] * rot);
        case Erho: return std::real(sol.Erho[v] * rot);
        default: return std::real(sol.H[v] * rot);
    }
}

// Largest value an animated field reaches at a vertex over the period.
double amplitude(const AntennaSolution& sol, int f, uint32_t v) {
    switch (f) {
        case FieldLines: return sol.mesh.x[v] * std::abs(sol.H[v]);
        case Ez: return std::abs(sol.Ez[v]);
        case Erho: return std::abs(sol.Erho[v]);
        default: return std::abs(sol.H[v]);
    }
}

constexpr double kMile = 1609.344;  // m

// Field strength with a fitting prefix: 12.3 V/m, 45.6 mV/m, 7.8 uV/m.
std::string fieldText(double E) {
    char buf[48];
    if (E >= 1.0) {
        std::snprintf(buf, sizeof(buf), "%.3g V/m", E);
    } else if (E >= 1e-3) {
        std::snprintf(buf, sizeof(buf), "%.3g mV/m", 1e3 * E);
    } else {
        std::snprintf(buf, sizeof(buf), "%.3g uV/m", 1e6 * E);
    }
    return buf;
}

struct RangePoint {
    double miles, E;  // distance, field strength (rms) [V/m]
    bool simulated;   // from the solution (inside its region) or the far-field formula
};

// Field strength against distance on log-log axes, in miles, with the edge of
// the simulated region, the reference level and a few marked distances.
void drawRangeChart(const std::string& path, int W, int H, const std::string& title,
                    const std::vector<std::string>& subtitle, const std::vector<RangePoint>& pts, double edgeMiles,
                    double limit, double xmin, double xmax) {
    const int ts = std::max(1, static_cast<int>(std::lround(H / 360.0)));
    const double pad = 8.0 * ts, th = Canvas::textHeight(ts), lineH = 11.0 * ts;
    Canvas cv(W, H, theme::kBackground);
    cv.text(2 * pad, pad, title, ts + 1, theme::kTitle);
    const double sub0 = pad + 9.0 * (ts + 1) + 3 * ts;
    for (size_t i = 0; i < subtitle.size(); ++i) cv.text(2 * pad, sub0 + i * lineH, subtitle[i], ts, theme::kText);
    double emin = 1e300, emax = 0.0;
    for (const RangePoint& p : pts) {
        emin = std::min(emin, p.E);
        emax = std::max(emax, p.E);
    }
    const double ymin = std::pow(10.0, std::floor(std::log10(emin))), ymax = std::pow(10.0, std::ceil(std::log10(emax)));
    const double left = 3 * pad + Canvas::textWidth("100 mV/m", ts), right = W - 3 * pad - Canvas::textWidth("160", ts);
    const double top = sub0 + subtitle.size() * lineH + th + 3 * pad, bottom = H - 3 * pad - 2 * th - pad;
    auto X = [&](double mi) { return left + (right - left) * std::log10(mi / xmin) / std::log10(xmax / xmin); };
    auto Y = [&](double e) { return bottom - (bottom - top) * std::log10(e / ymin) / std::log10(ymax / ymin); };
    const uint8_t sim[3] = {255, 176, 59}, far[3] = {96, 170, 255}, red[3] = {235, 87, 87};

    // Grid (decades and their 2..9 steps), frame and labels.
    auto xLabel = [&](double d) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%g", d);
        cv.text(X(d) - 0.5 * Canvas::textWidth(buf, ts), bottom + pad, buf, ts, theme::kLabel);
    };
    double lastDecade = xmin;
    for (double d = xmin; d <= xmax * 1.0001; d *= 10.0) {
        cv.line(X(d), top, X(d), bottom, 1.0, theme::kText, 0.3);
        for (int k = 2; k <= 9 && k * d < xmax * 0.9999; ++k)
            cv.line(X(k * d), top, X(k * d), bottom, 1.0, theme::kText, 0.1);
        xLabel(d);
        lastDecade = d;
    }
    if (xmax > lastDecade * 1.0001 && X(xmax) - X(lastDecade) > Canvas::textWidth("100000", ts)) xLabel(xmax);
    for (double d = ymin; d <= ymax * 1.0001; d *= 10.0) {
        cv.line(left, Y(d), right, Y(d), 1.0, theme::kText, 0.3);
        if (d < ymax * 0.999)
            for (int k = 2; k <= 9; ++k) cv.line(left, Y(k * d), right, Y(k * d), 1.0, theme::kText, 0.1);
        const std::string e = fieldText(d);
        cv.text(left - pad - Canvas::textWidth(e, ts), Y(d) - 0.5 * th, e, ts, theme::kLabel);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.0f", 20.0 * std::log10(d / 1e-6));
        cv.text(right + pad, Y(d) - 0.5 * th, buf, ts, theme::kLabel);
    }
    cv.line(left, top, right, top, 1.0, theme::kLabel, 0.8);
    cv.line(right, top, right, bottom, 1.0, theme::kLabel, 0.8);
    cv.line(right, bottom, left, bottom, 1.0, theme::kLabel, 0.8);
    cv.line(left, bottom, left, top, 1.0, theme::kLabel, 0.8);
    const std::string xcap = "distance, broadside [miles]   (1 mi = 1609 m)";
    cv.text(0.5 * (left + right - Canvas::textWidth(xcap, ts)), bottom + 2 * pad + th, xcap, ts, theme::kLabel);
    cv.text(left - pad - Canvas::textWidth("E (rms)", ts), top - th - pad, "E (rms)", ts, theme::kLabel);
    cv.text(right + pad - Canvas::textWidth("dBuV/m", ts) + Canvas::textWidth("160", ts), top - th - pad, "dBuV/m", ts,
            theme::kLabel);

    // Labels placed so far, as x0, y0, x1, y1: later labels move up to clear them.
    std::vector<std::array<double, 4>> placed;
    auto clear = [&](double x, double y, const std::string& t) {
        const double w = Canvas::textWidth(t, ts);
        for (int tries = 0; tries < 8; ++tries) {
            bool hit = false;
            for (const auto& r : placed)
                hit |= x < r[2] + pad && x + w + pad > r[0] && y < r[3] && y + th > r[1];  // keep a gap
            if (!hit) break;
            y -= th + pad;
        }
        placed.push_back({x, y, x + w, y + th});
        return y;
    };
    // The edge of the simulated region and the reference level.
    if (edgeMiles > xmin && edgeMiles < xmax) {
        cv.line(X(edgeMiles), top, X(edgeMiles), bottom, 1.0, theme::kLabel, 0.7, 4.0 * ts);
        const std::string l = "simulated", r = "free-space far field";
        const double xl = X(edgeMiles) - pad - Canvas::textWidth(l, ts), xr = X(edgeMiles) + pad;
        cv.text(xl, clear(xl, bottom - th - pad, l), l, ts, sim);  // under the curve, which starts top left
        cv.text(xr, clear(xr, top + pad, r), r, ts, far);
    }
    if (limit > ymin && limit < ymax) {
        cv.line(left, Y(limit), right, Y(limit), 1.5, red, 0.8, 5.0 * ts);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.3g V/m reference level", limit);
        const double x = right - pad - Canvas::textWidth(buf, ts);
        cv.text(x, clear(x, Y(limit) + 0.5 * pad, buf), buf, ts, red);  // below the line: the curve is far lower there
    }
    // The curve, then labelled points at whole miles.
    for (size_t i = 1; i < pts.size(); ++i)
        cv.line(X(pts[i - 1].miles), Y(pts[i - 1].E), X(pts[i].miles), Y(pts[i].E), 2.0 * ts,
                pts[i].simulated ? sim : far);
    std::vector<double> marks;
    for (double m : {1.0, 10.0, 100.0, 1000.0, xmax})
        if (m > edgeMiles && m <= xmax * 1.0001 && (marks.empty() || m > marks.back() * 1.0001)) marks.push_back(m);
    for (double m : marks)
            for (size_t i = 1; i < pts.size(); ++i)
                if (pts[i].miles >= m * 0.9999) {
                    const double e = pts[i].E;
                    cv.line(X(m), Y(e), X(m), Y(e), 4.0 * ts, theme::kTitle);
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%s at %g mi", fieldText(e).c_str(), m);
                    const double x = X(m) - Canvas::textWidth(buf, ts) - pad;
                    cv.text(x, clear(x, Y(e) - th - pad, buf), buf, ts, theme::kTitle);
                    break;
                }
    if (!writePNG(path, cv.rgba().data(), W, H)) throw std::runtime_error("cannot write " + path);
}

std::string complexText(Complex z, const char* unit, int digits = 4) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%.*g %s j%.*g %s", digits, z.real(), z.imag() < 0 ? "-" : "+", digits,
                  std::fabs(z.imag()), unit);
    return buf;
}

}  // namespace

int runAntenna(const Options& opt, const ProblemDef& prob) {
    const AntennaDef& a = prob.antenna;
    const bool gapFed = a.source == "gap";
    std::printf("FiniteCore - antenna: time-harmonic Maxwell equations, axisymmetric, quadratic triangles\n");
    std::printf("  config    : %s  \"%s\"\n", opt.config.c_str(), prob.title.c_str());
    const double lambda = 299792458.0 / a.frequency;
    if (gapFed)
        std::printf("  antenna   : centre-fed wire dipole, %.4g m long (%.3f lambda), %.3g mm radius, %.3g mm feed gap; "
                    "%.4g W at %.6g MHz (lambda = %.4g m)\n",
                    a.length, a.length / lambda, 1e3 * a.radius, 1e3 * a.gap, a.power, a.frequency / 1e6, lambda);
    else
        std::printf("  antenna   : ideal point dipole, I dl = %g A m, at %.6g MHz (lambda = %.4g m)\n", a.moment,
                    a.frequency / 1e6, lambda);
    const auto t0 = Clock::now();
    const AntennaSolution sol = solveAntenna(a);
    const double total = since(t0);
    std::printf("  mesh      : %s, region %.3g m x %.3g m (rho x |z|)\n", sol.mesh.description.c_str(), sol.region[0],
                sol.region[1]);
    for (const std::string& n : sol.notes) std::printf("  %s\n", n.c_str());
    std::printf("  solver    : direct, banded complex L D L^T: %zu unknowns, band %zu, factorised in %.2f s (%.2f s in "
                "all)\n",
                sol.unknowns, sol.band, sol.solveSeconds, total);
    for (const std::string& w : sol.warnings) std::fprintf(stderr, "warning: %s\n", w.c_str());
    std::printf("\n");

    // ---- summary ----------------------------------------------------------------------
    const double R = sol.region[0], Z = sol.region[1];
    const double dBi = 10.0 * std::log10(sol.directivity);
    if (gapFed) {
        std::printf("feed      : Z_in = %s, %.4g V and %.4g A (rms) for %.4g W\n",
                    complexText(sol.impedance, "ohm").c_str(), std::abs(sol.voltage) / std::sqrt(2.0),
                    std::abs(sol.current) / std::sqrt(2.0), sol.inputPower);
        std::printf("power     : fed %.4g W, radiated %.4g W (far field of the wire current), %.4g W through the "
                    "region's boundary\n",
                    sol.inputPower, sol.radiatedPower, sol.fluxPower);
    } else {
        std::printf("power     : radiated %.5g W exact, %.5g W through the region's boundary (%+.2f%%)\n",
                    sol.exactPower, sol.fluxPower, 100.0 * (sol.fluxPower / sol.exactPower - 1.0));
        std::printf("exact     : |H - H_exact| / |H_exact| over the region: max %.3e, rms %.3e\n", sol.errMax,
                    sol.errRms);
    }
    std::printf("pattern   : directivity %.4g (%.2f dBi) broadside", sol.directivity, dBi);
    {
        double half = 0.0;  // half-power beamwidth from the pattern (symmetric about 90 deg)
        for (size_t i = 0; i < sol.patternDeg.size(); ++i)
            if (sol.patternDeg[i] <= 90.0 && sol.patternGain[i] >= 0.5 * sol.directivity) {
                half = 2.0 * (90.0 - sol.patternDeg[i]);
                break;
            }
        std::printf(", half-power beamwidth %.1f deg\n", half);
    }
    // Field strength along the broadside line z = 0, against the far-field estimate sqrt(30 P D) / r.
    struct Sample {
        double rho, E;
    };
    std::vector<Sample> broadside;
    const double tol = 1e-9 * (R + Z);
    for (size_t v = 0; v < sol.numVertices; ++v)
        if (std::fabs(sol.mesh.y[v]) < tol && sol.mesh.x[v] <= R + tol && sol.mesh.x[v] > 0)
            broadside.push_back({sol.mesh.x[v], sol.strength(v)});
    std::sort(broadside.begin(), broadside.end(), [](const Sample& p, const Sample& q) { return p.rho < q.rho; });
    const double P = gapFed ? sol.inputPower : sol.exactPower;
    auto farField = [&](double r) { return std::sqrt(30.0 * P * sol.directivity) / r; };
    auto at = [&](double rho) {
        for (size_t i = 1; i < broadside.size(); ++i)
            if (broadside[i].rho >= rho) {
                const double w = (rho - broadside[i - 1].rho) / (broadside[i].rho - broadside[i - 1].rho);
                return (1 - w) * broadside[i - 1].E + w * broadside[i].E;
            }
        return broadside.back().E;
    };
    std::printf("broadside : E (rms)");
    for (double r : {0.25 * lambda, 0.5 * lambda, lambda, 2.0 * lambda, R})
        if (r <= R + tol && (r == R || r < 0.95 * R))
            std::printf("  %.3g V/m at %.3g m", at(r), r);
    std::printf("\n            far-field estimate sqrt(30 P D) / r at %.3g m: %.3g V/m\n", R, farField(R));
    double limitBroadside = 0.0, limitReach = 0.0;
    if (a.limit > 0) {
        for (size_t i = 0; i < broadside.size(); ++i)
            if (broadside[i].E >= a.limit) {
                limitBroadside = broadside[i].rho;
                if (i + 1 < broadside.size()) {  // interpolate the crossing
                    const double e0 = broadside[i].E, e1 = broadside[i + 1].E;
                    limitBroadside += (broadside[i + 1].rho - broadside[i].rho) * (e0 - a.limit) / (e0 - e1);
                }
            }
        // The farthest point from the feed where E reaches the limit: the
        // crossing interpolated along every edge of the region's triangles.
        const Mesh& mm = sol.mesh;
        for (size_t t = 0; t < mm.numCells(); ++t)
            for (int e = 0; e < 3; ++e) {
                const uint32_t p = mm.cells[3 * t + e], r = mm.cells[3 * t + (e + 1) % 3];
                if (std::max(mm.x[p], mm.x[r]) > R + tol || std::max(std::fabs(mm.y[p]), std::fabs(mm.y[r])) > Z + tol)
                    continue;
                const double ep = sol.strength(p), er = sol.strength(r);
                if (ep >= a.limit) limitReach = std::max(limitReach, std::hypot(mm.x[p], mm.y[p]));
                if ((ep >= a.limit) != (er >= a.limit)) {
                    const double w = (ep - a.limit) / (ep - er);
                    limitReach = std::max(limitReach, std::hypot(mm.x[p] + w * (mm.x[r] - mm.x[p]),
                                                                 mm.y[p] + w * (mm.y[r] - mm.y[p])));
                }
            }
        std::printf("limit     : E > %.3g V/m (rms) out to %.3g m broadside, nowhere farther than %.3g m from the "
                    "feed%s\n",
                    a.limit, limitBroadside, limitReach,
                    limitReach > 0.98 * std::min(R, Z) ? " (reaches the edge of the region: make it larger)" : "");
    }
    // Field strength against distance in miles: the solution out to the edge of
    // its region, beyond it the free-space far field broadside, sqrt(30 P D) / r.
    std::vector<RangePoint> rangeCurve;
    double xmin = 0.0, xmax = 0.0;
    if (prob.output.chartMiles > 0) {
        xmin = std::pow(10.0, std::ceil(std::log10(std::max(0.1, 0.1 * lambda) / kMile)));
        xmax = std::max(prob.output.chartMiles, 10.0 * xmin);
        const int perDecade = 60;
        const int n = static_cast<int>(std::lround(std::log10(xmax / xmin) * perDecade));
        for (int i = 0; i <= n; ++i) {
            const double mi = xmin * std::pow(xmax / xmin, static_cast<double>(i) / n), r = mi * kMile;
            rangeCurve.push_back({mi, r <= R ? at(r) : farField(r), r <= R});
        }
        std::printf("range     : E (rms) broadside in free space:");
        double shown = 0.0;
        for (double mi : {0.1, 1.0, xmax})
            if (mi * kMile > R && mi <= xmax * 1.0001 && mi > shown * 1.0001) {
                std::printf("  %s (%.1f dBuV/m) at %g mi", fieldText(farField(mi * kMile)).c_str(),
                            20.0 * std::log10(farField(mi * kMile) / 1e-6), mi);
                shown = mi;
            }
        std::printf("\n");
    }
    for (const ProbeDef& pd : prob.output.probes) {
        size_t t;
        double L[3];
        if (!sol.locate(pd.x, pd.y, t, L))
            throw std::runtime_error("probe '" + pd.name + "' lies outside the mesh (or inside the antenna)");
        double E = 0.0, H = 0.0;
        for (int i = 0; i < 3; ++i) {
            const uint32_t v = sol.mesh.cells[3 * t + i];
            E += L[i] * sol.strength(v);
            H += L[i] * std::abs(sol.H[v]) / std::sqrt(2.0);
        }
        std::printf("probe %-10s: (rho %g, z %g) m  E = %.4g V/m rms (%.1f dBuV/m), H = %.4g A/m rms\n", pd.name.c_str(),
                    pd.x, pd.y, E, 20.0 * std::log10(E / 1e-6), H);
    }

    // ---- files ------------------------------------------------------------------------------
    namespace fs = std::filesystem;
    const fs::path dir = prob.output.directory;
    std::vector<std::string> written;
    if (prob.output.csv || prob.output.vtk || prob.output.png || prob.output.gif) fs::create_directories(dir);
    if (prob.output.csv) {
        std::ofstream pat(dir / "pattern.csv");
        pat << "theta_deg,directivity,directivity_dBi,E_rms_at_10m_V_per_m\n";
        for (size_t i = 0; i < sol.patternDeg.size(); ++i) {
            const double D = sol.patternGain[i];
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%.2f,%.6g,%.4f,%.6g\n", sol.patternDeg[i], D,
                          10.0 * std::log10(std::max(D, 1e-30)), std::sqrt(30.0 * P * D) / 10.0);
            pat << buf;
        }
        std::ofstream prof(dir / "profile.csv");
        prof << "rho_m,E_rms_V_per_m,E_dBuV_per_m,far_field_estimate_V_per_m\n";
        for (const Sample& s : broadside) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%.6g,%.6g,%.3f,%.6g\n", s.rho, s.E, 20.0 * std::log10(s.E / 1e-6),
                          farField(s.rho));
            prof << buf;
        }
        written.push_back("pattern.csv");
        written.push_back("profile.csv");
        if (!rangeCurve.empty()) {
            std::ofstream rc(dir / "range.csv");
            rc << "distance_mi,distance_m,E_rms_V_per_m,E_dBuV_per_m,source\n";
            for (const RangePoint& p : rangeCurve) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "%.6g,%.6g,%.6g,%.3f,%s\n", p.miles, p.miles * kMile, p.E,
                              20.0 * std::log10(p.E / 1e-6), p.simulated ? "simulation" : "far field");
                rc << buf;
            }
            written.push_back("range.csv");
        }
        if (gapFed) {
            std::ofstream cur(dir / "current.csv");
            cur << "z_m,I_rms_A,I_phase_deg\n";
            for (size_t i = 0; i < sol.wireZ.size(); ++i) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "%.6g,%.6g,%.3f\n", sol.wireZ[i],
                              std::abs(sol.wireCurrent[i]) / std::sqrt(2.0), std::arg(sol.wireCurrent[i]) * 180.0 / kPi);
                cur << buf;
            }
            written.push_back("current.csv");
        }
    }
    if (prob.output.vtk) {
        const std::string path = (dir / "field.vtu").string();
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) throw std::runtime_error("cannot write " + path);
        const Mesh& m = sol.mesh;
        const size_t n = m.numNodes(), ne = m.numCells();
        std::fprintf(f, "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
                        "byte_order=\"LittleEndian\">\n  <UnstructuredGrid>\n");
        std::fprintf(f, "    <Piece NumberOfPoints=\"%zu\" NumberOfCells=\"%zu\">\n", n, ne);
        std::fprintf(f, "      <PointData Scalars=\"E_rms\">\n");
        auto array = [&](const char* name, auto value) {
            std::fprintf(f, "        <DataArray type=\"Float32\" Name=\"%s\" format=\"ascii\">\n", name);
            for (size_t v = 0; v < n; ++v) std::fprintf(f, "%.7g\n", value(v));
            std::fprintf(f, "        </DataArray>\n");
        };
        array("E_rms", [&](size_t v) { return sol.strength(v); });
        array("H_phi_re", [&](size_t v) { return sol.H[v].real(); });
        array("H_phi_im", [&](size_t v) { return sol.H[v].imag(); });
        array("E_rho_re", [&](size_t v) { return sol.Erho[v].real(); });
        array("E_rho_im", [&](size_t v) { return sol.Erho[v].imag(); });
        array("E_z_re", [&](size_t v) { return sol.Ez[v].real(); });
        array("E_z_im", [&](size_t v) { return sol.Ez[v].imag(); });
        std::fprintf(f, "      </PointData>\n      <Points>\n        <DataArray type=\"Float64\" NumberOfComponents=\"3\" "
                        "format=\"ascii\">\n");
        for (size_t v = 0; v < n; ++v) std::fprintf(f, "%.12g %.12g 0\n", m.x[v], m.y[v]);
        std::fprintf(f, "        </DataArray>\n      </Points>\n      <Cells>\n        <DataArray type=\"Int32\" "
                        "Name=\"connectivity\" format=\"ascii\">\n");
        for (size_t t = 0; t < ne; ++t)
            std::fprintf(f, "%u %u %u\n", m.cells[3 * t], m.cells[3 * t + 1], m.cells[3 * t + 2]);
        std::fprintf(f, "        </DataArray>\n        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n");
        for (size_t t = 0; t < ne; ++t) std::fprintf(f, "%zu\n", 3 * (t + 1));
        std::fprintf(f, "        </DataArray>\n        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n");
        for (size_t t = 0; t < ne; ++t) std::fprintf(f, "5\n");
        std::fprintf(f, "        </DataArray>\n      </Cells>\n    </Piece>\n  </UnstructuredGrid>\n</VTKFile>\n");
        std::fclose(f);
        written.push_back("field.vtu");
    }

    if (prob.output.png && !rangeCurve.empty()) {
        const int H = prob.output.height, W = prob.output.width > 0 ? prob.output.width : (H * 3) / 2;
        char sub[160];
        std::snprintf(sub, sizeof(sub), "field strength vs distance: %.3g W, %.2f dBi", P, dBi);
        drawRangeChart((dir / "range.png").string(), W, H, prob.title,
                       {sub, "in free space: no ground, terrain or Earth curvature"}, rangeCurve, R / kMile, a.limit,
                       xmin, xmax);
        written.push_back("range.png");
    }

    // ---- pictures ------------------------------------------------------------------------
    bool wantWindow = prob.view.window && !opt.headless;
#ifndef FC_HAVE_GLFW
    if (wantWindow) std::fprintf(stderr, "note: built without GLFW, running headless\n");
    wantWindow = false;
#endif
    const bool wantImages = prob.output.png || prob.output.gif;
    auto finish = [&]() {
        if (!written.empty()) {
            std::printf("  wrote to %s/:", dir.string().c_str());
            for (const std::string& f : written) std::printf(" %s", f.c_str());
            std::printf("\n");
        }
    };
    if (!wantImages && !wantWindow) {
        finish();
        return 0;
    }
    const Display disp = buildDisplay(sol);
    const size_t nd = disp.mesh.numNodes();
    const std::vector<std::string>& names = antennaFieldNames();
    const int field0 = static_cast<int>(std::find(names.begin(), names.end(), prob.view.field) - names.begin());

    // Colour ranges over the region (and the whole period for the animated fields).
    auto percentile = [](std::vector<double> v, double p) {
        if (v.empty()) return 0.0;
        const size_t i = std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1)));
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(i), v.end());
        return v[i];
    };
    struct Range {
        float lo = 0, hi = 1;
        int contours = 0;
    };
    auto rangeOf = [&](int f) {
        Range r;
        std::vector<double> vals;
        for (size_t i = 0; i < nd; ++i) {
            const uint32_t v = disp.source[i];
            if (kFields[f].animated) {
                vals.push_back(amplitude(sol, f, v));
            } else {
                vals.push_back(fieldValue(sol, f, v, 0.0));
            }
        }
        if (f == StrengthDb) {
            r.lo = static_cast<float>(10.0 * std::floor(percentile(vals, 0.0) / 10.0));
            r.hi = static_cast<float>(10.0 * std::ceil(percentile(vals, 0.995) / 10.0));
            r.contours = static_cast<int>(std::lround((r.hi - r.lo) / 10.0));
        } else if (f == Strength) {
            r.lo = 0.0f;
            r.hi = static_cast<float>(a.limit > 0 ? 2.0 * a.limit : percentile(vals, 0.95));
            r.contours = a.limit > 0 ? 2 : 10;  // with a limit, the one isoline is the limit
        } else {
            const double m = f == FieldLines ? percentile(vals, 1.0) : percentile(vals, 0.98);
            r.lo = static_cast<float>(-m);
            r.hi = static_cast<float>(m);
            r.contours = f == FieldLines ? 24 : 10;
        }
        if (prob.view.range == "fixed" && f == field0) {
            r.lo = static_cast<float>(prob.view.rangeMin);
            r.hi = static_cast<float>(prob.view.rangeMax);
        }
        if (prob.view.contours >= 0) r.contours = prob.view.contours;
        if (!(r.hi > r.lo)) r.hi = r.lo + 1.0f;
        return r;
    };
    std::vector<Range> ranges(kFieldCount);
    std::vector<bool> rangeDone(kFieldCount, false);
    auto range = [&](int f) -> const Range& {
        if (!rangeDone[f]) {
            ranges[f] = rangeOf(f);
            rangeDone[f] = true;
        }
        return ranges[f];
    };

    VulkanContext::Options vopt;
    vopt.deviceIndex = opt.device;
    vopt.validation = opt.validation;
    const double plotAspect = R / Z;
#ifdef FC_HAVE_GLFW
    GLFWwindow* window = wantWindow ? openWindow(prob, plotAspect, vopt) : nullptr;
    wantWindow = window != nullptr;
#endif
    {
        VulkanContext ctx(vopt);
        std::printf("  device    : %s (%s)\n", ctx.deviceName().c_str(), ctx.deviceTypeName().c_str());
        Buffer fieldBuf = ctx.createBuffer(sizeof(float) * nd,
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                           MemoryKind::Upload);
        {
            Renderer renderer(ctx, disp.mesh, fieldBuf.buffer);
            std::vector<float> values(nd);
            char line1[256];
            if (gapFed)
                std::snprintf(line1, sizeof(line1), "%.3g W   Z = %s   D = %.2f dBi", a.power,
                              complexText(sol.impedance, "ohm", 3).c_str(), dBi);
            else
                std::snprintf(line1, sizeof(line1), "%.6g MHz  point dipole  P = %.4g W", a.frequency / 1e6, sol.exactPower);
            auto frame = [&](int f, double phi, int colormap, bool showMesh, const char* tag) {
                for (size_t i = 0; i < nd; ++i) values[i] = static_cast<float>(fieldValue(sol, f, disp.source[i], phi));
                std::memcpy(fieldBuf.mapped, values.data(), sizeof(float) * nd);
                FrameInfo fi;
                fi.title = prob.title;
                fi.lines.push_back(line1);
                char buf[256];
                if (kFields[f].animated) {
                    std::snprintf(buf, sizeof(buf), "%s, phase %3.0f deg%s", kFields[f].name,
                                  std::fmod(phi * 180.0 / kPi, 360.0), tag);
                } else if (a.limit > 0) {
                    std::snprintf(buf, sizeof(buf), "E (rms) > %.3g V/m within %.2f m%s", a.limit, limitReach, tag);
                } else {
                    std::snprintf(buf, sizeof(buf), "%s%s", kFields[f].name, tag);
                }
                fi.lines.push_back(buf);
                fi.unit = kFields[f].caption;
                const Range& r = range(f);
                fi.rangeMin = r.lo;
                fi.rangeMax = r.hi;
                fi.contours = r.contours;
                fi.colormap = colormap;
                fi.showMesh = showMesh;
                return fi;
            };

            if (wantImages) {
                const uint32_t outH = static_cast<uint32_t>(prob.output.height);
                const uint32_t outW = prob.output.width > 0 ? static_cast<uint32_t>(prob.output.width)
                                                            : Renderer::preferredWidth(outH, plotAspect);
                RenderTarget target = renderer.createTarget(outW, outH, true);
                std::vector<uint8_t> rgba;
                if (prob.output.png) {  // the field strength, in V/m and in dBuV/m
                    for (int f : {Strength, StrengthDb}) {
                        renderer.renderToMemory(target, frame(f, 0.0, prob.view.colormap, prob.view.mesh, ""), rgba);
                        const std::string name = f == Strength ? "field_strength.png" : "field_strength_db.png";
                        const std::string path = (dir / name).string();
                        if (!writePNG(path, rgba.data(), static_cast<int>(outW), static_cast<int>(outH)))
                            throw std::runtime_error("cannot write " + path);
                        written.push_back(name);
                    }
                }
                if (prob.output.gif) {  // one RF period of the field lines (or the animated field the config shows)
                    const int f = kFields[field0].animated ? field0 : FieldLines;
                    GifWriter gif;
                    const std::string path = (dir / "animation.gif").string();
                    if (!gif.open(path, static_cast<int>(outW), static_cast<int>(outH), prob.output.gifFps,
                                  {{theme::kBackground[0], theme::kBackground[1], theme::kBackground[2]},
                                   {theme::kTitle[0], theme::kTitle[1], theme::kTitle[2]},
                                   {theme::kText[0], theme::kText[1], theme::kText[2]},
                                   {theme::kLabel[0], theme::kLabel[1], theme::kLabel[2]}}))
                        throw std::runtime_error("cannot write " + path);
                    const int frames = 30;
                    for (int i = 0; i < frames; ++i) {
                        const FrameInfo fi = frame(f, 2.0 * kPi * i / frames, prob.view.colormap, prob.view.mesh, "");
                        renderer.renderToMemory(target, fi, rgba);
                        gif.addFrame(rgba.data());
                    }
                    gif.close();
                    written.push_back("animation.gif");
                }
                renderer.destroyTarget(target);
            }
            finish();

#ifdef FC_HAVE_GLFW
            if (wantWindow) {
                std::printf("window: space pause | r restart | +/- speed | f field | c colormap | m mesh | s screenshot | "
                            "q quit\n");
                Presenter presenter(ctx, renderer, window);
                WindowInput input;
                attachInput(window, &input);
                int f = field0, colormap = prob.view.colormap;
                bool showMesh = prob.view.mesh;
                double phi = 0.0, shown = 0.0;
                auto last = Clock::now();
                std::vector<uint8_t> rgba;
                while (!glfwWindowShouldClose(window)) {
                    glfwPollEvents();
                    if (input.reset) {
                        input.reset = false;
                        phi = 0.0;
                    }
                    if (input.toggleMesh) {
                        showMesh = !showMesh;
                        input.toggleMesh = false;
                    }
                    if (input.colormapStep) {
                        colormap = (colormap + input.colormapStep) % 4;
                        input.colormapStep = 0;
                    }
                    if (input.fieldStep) {
                        f = (f + input.fieldStep) % kFieldCount;
                        input.fieldStep = 0;
                    }
                    View3D unused;
                    applyNavigation(input, unused, unused, disp.mesh);
                    const auto now = Clock::now();
                    const double dt = std::min(0.1, std::chrono::duration<double>(now - last).count());
                    last = now;
                    if (!input.paused) phi += 2.0 * kPi * dt * input.speed / prob.view.playback;
                    const FrameInfo fi = frame(f, phi, colormap, showMesh, input.paused ? "   [paused]" : "");
                    if (input.screenshot) {
                        input.screenshot = false;
                        const VkExtent2D ext = presenter.extent();
                        RenderTarget shot = renderer.createTarget(ext.width, ext.height, true);
                        renderer.renderToMemory(shot, fi, rgba);
                        renderer.destroyTarget(shot);
                        fs::create_directories(dir);
                        const std::string name = "screenshot_" + std::to_string(static_cast<int>(shown++)) + ".png";
                        const std::string path = (dir / name).string();
                        if (writePNG(path, rgba.data(), static_cast<int>(ext.width), static_cast<int>(ext.height)))
                            std::printf("saved %s\n", path.c_str());
                    }
                    if (!presenter.present(fi)) glfwWaitEventsTimeout(0.05);
                    if (opt.exitWhenDone && phi >= 2.0 * kPi) break;  // one period
                }
            }
#endif
        }
        ctx.destroy(fieldBuf);
    }
#ifdef FC_HAVE_GLFW
    closeWindow(window);
#endif
    return 0;
}

}  // namespace fc
