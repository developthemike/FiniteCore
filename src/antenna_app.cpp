// FiniteCore antenna front end (physics = antenna): solves the time-harmonic
// field of a rotationally symmetric antenna once (a direct solve on the CPU),
// reports the feed impedance, the power balance, the pattern and the field
// strength, and draws the (rho, z) half-plane mirrored about the antenna axis:
// a field-strength map and an animation of one RF period.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "antenna.h"
#include "antenna_view.h"
#include "app.h"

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
    RangeChart range;
    if (prob.output.chartMiles > 0) {
        sampleRange(range, std::max(0.1, 0.1 * lambda), prob.output.chartMiles, R,
                    [&](double r) { return r <= R ? at(r) : farField(r); });
        std::printf("range     : E (rms) broadside in free space:");
        double shown = 0.0;
        for (double mi : {0.1, 1.0, range.xmax})
            if (mi * kMile > R && mi <= range.xmax * 1.0001 && mi > shown * 1.0001) {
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
        if (!range.points.empty()) {
            writeRangeCsv((dir / "range.csv").string(), range);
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
        writeFieldVtu((dir / "field.vtu").string(), sol.mesh,
                      {{"E_rms", [&](size_t v) { return sol.strength(v); }},
                       {"H_phi_re", [&](size_t v) { return sol.H[v].real(); }},
                       {"H_phi_im", [&](size_t v) { return sol.H[v].imag(); }},
                       {"E_rho_re", [&](size_t v) { return sol.Erho[v].real(); }},
                       {"E_rho_im", [&](size_t v) { return sol.Erho[v].imag(); }},
                       {"E_z_re", [&](size_t v) { return sol.Ez[v].real(); }},
                       {"E_z_im", [&](size_t v) { return sol.Ez[v].imag(); }}});
        written.push_back("field.vtu");
    }

    if (prob.output.png && !range.points.empty()) {
        const int H = prob.output.height, W = prob.output.width > 0 ? prob.output.width : (H * 3) / 2;
        char sub[160];
        std::snprintf(sub, sizeof(sub), "field strength vs distance: %.3g W, %.2f dBi", P, dBi);
        range.title = prob.title;
        range.subtitle = {sub, "in free space: no ground, terrain or Earth curvature"};
        range.direction = "broadside";
        range.limit = a.limit;
        drawRangeChart((dir / "range.png").string(), W, H, range);
        written.push_back("range.png");
    }

    // ---- pictures ------------------------------------------------------------------------
    const std::vector<std::string>& names = antennaFieldNames();
    const int field0 = static_cast<int>(std::find(names.begin(), names.end(), prob.view.field) - names.begin());
    auto buildMap = [&]() {
        const Display disp = buildDisplay(sol);
        char heading[256], within[256];
        if (gapFed)
            std::snprintf(heading, sizeof(heading), "%.3g W   Z = %s   D = %.2f dBi", a.power,
                          complexText(sol.impedance, "ohm", 3).c_str(), dBi);
        else
            std::snprintf(heading, sizeof(heading), "%.6g MHz  point dipole  P = %.4g W", a.frequency / 1e6,
                          sol.exactPower);
        std::snprintf(within, sizeof(within), "E (rms) > %.3g V/m within %.2f m", a.limit, limitReach);
        FieldMap map;
        map.mesh = disp.mesh;
        map.first = static_cast<size_t>(field0);
        // The animation shows the field lines, or the animated field the config asks for.
        map.pictures = {{"field_strength.png", Strength},
                        {"field_strength_db.png", StrengthDb},
                        {"animation.gif", kFields[field0].animated ? field0 : FieldLines}};
        for (int f = 0; f < kFieldCount; ++f) {
            PlotField pf;
            pf.caption = kFields[f].caption;
            pf.heading = heading;
            pf.animated = kFields[f].animated;
            pf.status = !pf.animated && a.limit > 0 ? within : kFields[f].name;
            pf.value = [&sol, f, source = disp.source](uint32_t v, double phi) {
                return fieldValue(sol, f, source[v], phi);
            };
            // Colour range over the region (and the whole period for an animated field).
            std::vector<double> vals;
            for (uint32_t v : disp.source)
                vals.push_back(pf.animated ? amplitude(sol, f, v) : fieldValue(sol, f, v, 0.0));
            if (f == StrengthDb) {
                pf.lo = static_cast<float>(10.0 * std::floor(percentile(vals, 0.0) / 10.0));
                pf.hi = static_cast<float>(10.0 * std::ceil(percentile(vals, 0.995) / 10.0));
                pf.contours = static_cast<int>(std::lround((pf.hi - pf.lo) / 10.0));
            } else if (f == Strength) {
                pf.lo = 0.0f;
                pf.hi = static_cast<float>(a.limit > 0 ? 2.0 * a.limit : percentile(vals, 0.95));
                pf.contours = a.limit > 0 ? 2 : 10;  // with a limit, the one isoline is the limit
            } else {
                const double m = f == FieldLines ? percentile(vals, 1.0) : percentile(vals, 0.98);
                pf.lo = static_cast<float>(-m);
                pf.hi = static_cast<float>(m);
                pf.contours = f == FieldLines ? 24 : 10;
            }
            map.fields.push_back(std::move(pf));
        }
        return map;
    };
    showFieldMap(opt, prob, R / Z, buildMap, written);
    return 0;
}

}  // namespace fc
