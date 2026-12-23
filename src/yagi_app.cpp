// FiniteCore Yagi front end (physics = antenna, source = yagi): solves the
// currents on the elements at the transmit and the receive frequency and over
// a sweep around them, reports what the antenna does at each, and draws its
// pattern, the sweep, the field strength in front of it and the fields in the
// plane of the elements.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "antenna_view.h"
#include "app.h"
#include "chart.h"
#include "image_io.h"
#include "sparse.h"  // FC_OMP
#include "theme.h"
#include "yagi.h"

namespace fc {

namespace {

using Clock = std::chrono::steady_clock;
using Point = std::array<double, 2>;
constexpr double kPi = 3.14159265358979323846;
constexpr double kDipoleDBi = 2.15;  // gain of a half-wave dipole

// Colours of the antenna's two jobs, the same in every chart.
constexpr uint8_t kTransmitColor[3] = {231, 102, 36}, kReceiveColor[3] = {51, 140, 237};

// Colour fields, in yagiFieldNames() order: four of the transmitted wave, one of the received.
enum Field { StrengthDb, Strength, Ey, Hz, Receive };
struct FieldInfo {
    const char* caption;
    const char* name;
    bool animated;
};
const FieldInfo kFields[] = {{"E [dBuV/m]", "field strength (rms), transmitting", false},
                             {"E [V/m]", "field strength (rms), transmitting", false},
                             {"Ey [V/m]", "transmitting: E along the elements", true},
                             {"Hz [A/m]", "transmitting: H across the picture", true},
                             {"Ey / E0", "receiving: E along the elements", true}};
constexpr int kFieldCount = 5;

double dB(double ratio) { return 10.0 * std::log10(std::max(ratio, 1e-30)); }

struct SweepPoint {
    double frequency = 0;  // [Hz]
    Complex impedance;     // [ohm]
    double swr = 0, gain = 0, frontToBack = 0;  // -, to the front [dBi], [dB]
};

// What the antenna does at one frequency.
struct Performance {
    YagiSolution sol;
    double swr = 0;
    double front = 0, back = 0;          // power gain that way (linear)
    std::vector<double> planeE, planeH;  // the gain 0, 1 .. 359 degrees from the front, in the plane of the
                                         // elements and in the one across them
    double beamE = 0, beamH = 0;         // half-power beamwidths there [deg]
    SweepPoint point() const { return {sol.frequency, sol.impedance, swr, dB(front), dB(front) - dB(back)}; }
};

Performance evaluate(const YagiModel& model, double frequency) {
    Performance p;
    p.sol = model.solve(frequency);
    p.swr = model.swr(p.sol);
    for (int deg = 0; deg < 360; ++deg) {
        const double c = std::cos(deg * kPi / 180.0), s = std::sin(deg * kPi / 180.0);
        p.planeE.push_back(model.gain(p.sol, c, s, 0.0));
        p.planeH.push_back(model.gain(p.sol, c, 0.0, s));
    }
    p.front = p.planeE[0];
    p.back = p.planeE[180];
    // The pattern is symmetric about the boom: twice the angle at which the gain has halved.
    auto beamwidth = [](const std::vector<double>& g) {
        for (int deg = 1; deg <= 180; ++deg)
            if (g[deg] < 0.5 * g[0]) return 2.0 * (deg - (0.5 * g[0] - g[deg]) / (g[deg - 1] - g[deg]));
        return 360.0;
    };
    p.beamE = beamwidth(p.planeE);
    p.beamH = beamwidth(p.planeH);
    return p;
}

// The sweep: 100 even steps, and the frequencies in use between them.
std::vector<SweepPoint> sweep(const YagiModel& model, const AntennaDef& a) {
    std::vector<double> f;
    for (int i = 0; i <= 100; ++i) f.push_back(a.sweep[0] + (a.sweep[1] - a.sweep[0]) * i / 100.0);
    for (double use : {a.frequency, a.receive})
        if (use > a.sweep[0] && use < a.sweep[1]) f.push_back(use);
    std::sort(f.begin(), f.end());
    f.erase(std::unique(f.begin(), f.end(), [](double p, double q) { return q - p < 1e-6 * q; }), f.end());
    const int count = static_cast<int>(f.size());
    std::vector<SweepPoint> points(count);
    std::vector<std::string> errors(count);  // an exception must not leave the parallel loop
    FC_OMP(parallel for schedule(dynamic))
    for (int i = 0; i < count; ++i) {
        try {
            const YagiSolution s = model.solve(f[i]);
            const double front = dB(model.gain(s, 1, 0, 0)), back = dB(model.gain(s, -1, 0, 0));
            points[i] = {s.frequency, s.impedance, model.swr(s), front, front - back};
        } catch (const std::exception& e) {
            errors[i] = e.what();
        }
    }
    for (const std::string& e : errors)
        if (!e.empty()) throw std::runtime_error(e);
    return points;
}

// The strongest field at distance d from the elements [V/m rms]: the largest
// of samples all over the surface made of the points that far from the nearest
// element. (A quarter of it: the antenna is symmetric about two planes.)
double strongestAt(const YagiModel& model, const AntennaDef& a, const YagiSolution& s, double d) {
    std::vector<std::array<double, 3>> points;
    auto add = [&](const ElementDef& own, double x, double y, double z) {
        for (const ElementDef& el : a.elements)
            if (&el != &own &&
                std::hypot(x - el.position, std::max(y - 0.5 * el.length, 0.0), z) < d * (1.0 - 1e-9))
                return;  // inside the surface
        points.push_back({x, y, z});
    };
    constexpr int kSteps = 12;
    for (const ElementDef& el : a.elements)
        for (int i = 0; i <= 2 * kSteps; ++i) {  // around the element
            const double around = 0.5 * kPi * i / kSteps, dx = d * std::cos(around), dz = d * std::sin(around);
            for (int j = 0; j < kSteps; ++j)  // along it
                add(el, el.position + dx, 0.5 * el.length * j / kSteps, dz);
            for (int j = 0; j <= kSteps; ++j) {  // and over its tip
                const double up = 0.5 * kPi * j / kSteps;
                add(el, el.position + dx * std::cos(up), 0.5 * el.length + d * std::sin(up), dz * std::cos(up));
            }
        }
    std::vector<double> E(points.size());
    FC_OMP(parallel for schedule(static))
    for (int64_t i = 0; i < static_cast<int64_t>(points.size()); ++i)
        E[i] = model.field(s, s.transmit, points[i][0], points[i][1], points[i][2]).strength();
    return *std::max_element(E.begin(), E.end());
}

// The largest distance at which E(d), which falls off with d, still reaches `level`.
double reach(const std::function<double(double)>& E, double level, double guess) {
    double outside = guess;
    while (E(outside) >= level) outside *= 1.5;
    double inside = outside;
    while (E(inside) < level) {
        outside = inside;
        inside *= 0.8;
        if (inside < 1e-4) return 0.0;
    }
    for (int i = 0; i < 16; ++i) {
        const double mid = 0.5 * (inside + outside);
        (E(mid) >= level ? inside : outside) = mid;
    }
    return inside;
}

// ---- the plane of the elements --------------------------------------------------------

struct PlaneFields {
    Mesh mesh;
    std::vector<WireField> transmit;  // at every node
    std::vector<Complex> receive;     // Ey of the received wave, with what the antenna makes of it; the wave alone = 1
};

// The region shown, with the elements cut out: a grid refined towards them.
Mesh planeMesh(const AntennaDef& a, double lambda) {
    const double* r = a.region;
    const double hmax = std::min(lambda / 40.0, std::max(r[2] - r[0], r[3] - r[1]) / 250.0);
    struct Line {
        double at, size;  // of the cells next to it
    };
    auto grid = [&](std::vector<Line> lines) {
        std::sort(lines.begin(), lines.end(), [](const Line& p, const Line& q) { return p.at < q.at; });
        std::vector<double> out{lines.front().at};
        for (size_t i = 1; i < lines.size(); ++i) {
            if (lines[i].at - lines[i - 1].at < 1e-9) continue;  // tips of equally long elements
            const std::vector<double> part =
                gradedLine(lines[i - 1].at, lines[i].at, lines[i - 1].size, lines[i].size, hmax, 1.4);
            out.insert(out.end(), part.begin() + 1, part.end());
        }
        return out;
    };
    std::vector<Line> xl{{r[0], hmax}, {r[2], hmax}}, yl{{r[1], hmax}, {r[3], hmax}, {0.0, hmax}};
    for (const ElementDef& el : a.elements) {
        xl.push_back({el.position - el.radius, 2.0 * el.radius});
        xl.push_back({el.position + el.radius, 2.0 * el.radius});
        yl.push_back({-0.5 * el.length, 2.0 * el.radius});
        yl.push_back({0.5 * el.length, 2.0 * el.radius});
    }
    const std::vector<double> xs = grid(xl), ys = grid(yl);
    auto outside = [&](int i, int j) {
        const double x = 0.5 * (xs[i] + xs[i + 1]), y = 0.5 * (ys[j] + ys[j + 1]);
        for (const ElementDef& el : a.elements)
            if (std::fabs(x - el.position) < el.radius && std::fabs(y) < 0.5 * el.length) return false;
        return true;
    };
    Mesh m = makeGridMesh2D(xs, ys, outside, 0.0, {"outline"}, [](double, double, double, double) { return 0; });
    // The boom, only drawn: the model leaves it out.
    m.sideNames.push_back("boom");
    int64_t last = -1;
    for (size_t v = 0; v < m.numNodes(); ++v) {  // row by row, each from left to right
        if (std::fabs(m.y[v]) > 1e-9 || m.x[v] < a.elements.front().position || m.x[v] > a.elements.back().position)
            continue;
        if (last >= 0) m.boundary.push_back({{static_cast<uint32_t>(last), static_cast<uint32_t>(v), 0}, 1});
        last = static_cast<int64_t>(v);
    }
    return m;
}

PlaneFields planeFields(const YagiModel& model, const AntennaDef& a, const YagiSolution& tx, const YagiSolution& rx) {
    PlaneFields f;
    f.mesh = planeMesh(a, std::min(tx.lambda, rx.lambda));
    const int64_t n = static_cast<int64_t>(f.mesh.numNodes());
    f.transmit.resize(n);
    f.receive.resize(n);
    FC_OMP(parallel for schedule(static))
    for (int64_t v = 0; v < n; ++v) {
        const double x = f.mesh.x[v], y = f.mesh.y[v];
        f.transmit[v] = model.field(tx, tx.transmit, x, y, 0.0);
        f.receive[v] = std::polar(1.0, rx.k * x) + model.field(rx, rx.receive, x, y, 0.0).Ey;
    }
    return f;
}

// Field value at a node at RF phase phi (display units).
double fieldValue(const PlaneFields& p, int f, uint32_t v, double phi) {
    const Complex rot = std::polar(1.0, phi);
    switch (f) {
        case StrengthDb: return dBuV(std::max(p.transmit[v].strength(), 1e-12));
        case Strength: return p.transmit[v].strength();
        case Ey: return std::real(p.transmit[v].Ey * rot);
        case Hz: return std::real(p.transmit[v].Hz * rot);
        default: return std::real(p.receive[v] * rot);
    }
}

// Largest value an animated field reaches at a node over the period.
double amplitude(const PlaneFields& p, int f, uint32_t v) {
    return std::abs(f == Ey ? p.transmit[v].Ey : f == Hz ? p.transmit[v].Hz : p.receive[v]);
}

// ---- charts -----------------------------------------------------------------------------

// Text sizes and margins that go with an image height, like the rendered frames'.
struct ChartStyle {
    int ts;
    double pad, th, lineH;
    explicit ChartStyle(int height)
        : ts(std::max(1, static_cast<int>(std::lround(height / 360.0)))),
          pad(8.0 * ts), th(Canvas::textHeight(ts)), lineH(11.0 * ts) {}
};

// A colour mixed into the background: grid lines that may cross without darker spots.
std::array<uint8_t, 3> faint(const uint8_t c[3], double alpha) {
    std::array<uint8_t, 3> out;
    for (int i = 0; i < 3; ++i)
        out[i] = static_cast<uint8_t>(std::lround(theme::kBackground[i] * (1.0 - alpha) + c[i] * alpha));
    return out;
}

// A round step (1, 2 or 5 times a power of ten) that cuts `span` into at most `most` parts.
double roundStep(double span, int most) {
    const double least = span / most, power = std::pow(10.0, std::floor(std::log10(least)));
    for (double m : {1.0, 2.0, 5.0})
        if (m * power >= least * (1.0 - 1e-9)) return m * power;
    return 10.0 * power;
}

// Text with the background cleared behind it.
void label(Canvas& cv, double x, double y, const std::string& text, int ts, const uint8_t color[3]) {
    cv.fill(x - ts, y - ts, x + Canvas::textWidth(text, ts), y + Canvas::textHeight(ts) - ts, theme::kBackground);
    cv.text(x, y, text, ts, color);
}

// A frequency the antenna is used at, as the charts show it.
struct Use {
    std::string name;
    const uint8_t* color;
    const Performance* at;
    std::string text() const {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s%.6g MHz", name.c_str(), at->sol.frequency / 1e6);
        return buf;
    }
};

// The gain in the two planes through the boom as polar plots, the front to the right.
void drawPatternChart(const std::string& path, int W, int H, const std::string& title, const std::vector<Use>& uses) {
    const ChartStyle st(H);
    const double pad = st.pad;
    Canvas cv(W, H, theme::kBackground);
    cv.text(2 * pad, pad, title, st.ts + 1, theme::kTitle);
    double top = pad + 9.0 * (st.ts + 1) + 3 * st.ts, most = 0.0;
    char buf[160];
    for (const Use& u : uses) {  // the legend, with the figures of each
        const Performance& p = *u.at;
        cv.line(2 * pad, top + 0.5 * st.th, 4.5 * pad, top + 0.5 * st.th, 2.0 * st.ts, u.color);
        std::snprintf(buf, sizeof(buf), "%s: %.2f dBi, front-to-back %.1f dB, beam %.0f\xC2\xB0 x %.0f\xC2\xB0",
                      u.text().c_str(), dB(p.front), dB(p.front) - dB(p.back), p.beamE, p.beamH);
        cv.text(5.5 * pad, top, buf, st.ts, theme::kText);
        top += st.lineH;
        for (int deg = 0; deg < 360; ++deg) most = std::max({most, p.planeE[deg], p.planeH[deg]});
    }
    // Rings every 10 dB, down to 40 dB below the outer one, the first multiple of 5 dBi past the pattern.
    const double outer = 5.0 * std::ceil(dB(most) / 5.0 - 1e-9), span = 40.0;
    top += pad;
    const double foot = H - pad - st.th, sideways = Canvas::textWidth("180\xC2\xB0", st.ts) + pad;
    const double yc = 0.5 * (top + st.th + foot);
    const double R = std::min(0.25 * W - sideways - 0.5 * pad, 0.5 * (foot - top - st.th) - st.th - pad);
    const std::array<uint8_t, 3> grid = faint(theme::kText, 0.3);
    for (int plane = 0; plane < 2; ++plane) {
        const double xc = (plane == 0 ? 0.25 : 0.75) * W;
        auto at = [&](double deg, double radius) {
            return Point{xc + radius * std::cos(deg * kPi / 180.0), yc - radius * std::sin(deg * kPi / 180.0)};
        };
        const std::string name = plane == 0 ? "E-plane: along the elements" : "H-plane: across the elements";
        cv.text(xc - 0.5 * Canvas::textWidth(name, st.ts), top, name, st.ts, theme::kLabel);
        for (int deg = 0; deg < 360; deg += 30) {
            const Point rim = at(deg, R);
            cv.line(xc, yc, rim[0], rim[1], 1.0, grid.data());
            const std::string angle = std::to_string(deg) + "\xC2\xB0";
            const double w = Canvas::textWidth(angle, st.ts), c = std::fabs(std::cos(deg * kPi / 180.0)),
                         s = std::fabs(std::sin(deg * kPi / 180.0));
            const Point p = at(deg, R + 0.75 * pad + 0.5 * w * c + 0.5 * st.th * s);
            cv.text(p[0] - 0.5 * w, p[1] - 0.5 * st.th, angle, st.ts, theme::kLabel);
        }
        for (int ring = 0; ring < 4; ++ring) {
            std::vector<Point> circle;
            for (int deg = 0; deg <= 360; deg += 2) circle.push_back(at(deg, R * (1.0 - 10.0 * ring / span)));
            cv.curve(circle, 1.0, ring == 0 ? theme::kText : grid.data());
        }
        std::vector<Point> drawn;
        for (const Use& u : uses) {
            const std::vector<double>& g = plane == 0 ? u.at->planeE : u.at->planeH;
            std::vector<Point> curve;
            for (int deg = 0; deg <= 360; ++deg)
                curve.push_back(at(deg, R * std::max(0.0, 1.0 - (outer - dB(g[deg % 360])) / span)));
            // The last curve is thinner: where two coincide, it runs inside the first.
            cv.curve(curve, (&u == &uses.back() ? 1.0 : 2.5) * st.ts, u.color);
            drawn.insert(drawn.end(), curve.begin(), curve.end());
        }
        // The rings' labels, along the direction between two spokes that keeps them farthest from the curves.
        auto ringLabel = [&](double deg, int ring) {
            std::snprintf(buf, sizeof(buf), "%g", outer - 10.0 * ring);
            return at(deg, R * (1.0 - 10.0 * ring / span));
        };
        double direction = 0.0, freest = -1.0;
        for (double deg = 15.0; deg < 360.0; deg += 30.0) {
            double room = 1e300;
            for (int ring = 1; ring < 4; ++ring) {
                const Point p = ringLabel(deg, ring);
                const double halfWidth = 0.5 * Canvas::textWidth(buf, st.ts);
                for (const Point& q : drawn)
                    room = std::min(room, std::hypot(std::max(std::fabs(q[0] - p[0]) - halfWidth, 0.0),
                                                     std::max(std::fabs(q[1] - p[1]) - 0.5 * st.th, 0.0)));
            }
            if (room > freest + 1e-6) {
                freest = room;
                direction = deg;
            }
        }
        for (int ring = 1; ring < 4; ++ring) {
            const Point p = ringLabel(direction, ring);
            label(cv, p[0] - 0.5 * Canvas::textWidth(buf, st.ts), p[1] - 0.5 * st.th, buf, st.ts, theme::kText);
        }
    }
    std::snprintf(buf, sizeof(buf), "0\xC2\xB0 = front of the antenna     rings: power gain in dBi, %g at the rim",
                  outer);
    cv.text(0.5 * (W - Canvas::textWidth(buf, st.ts)), foot, buf, st.ts, theme::kText);
    if (!writePNG(path, cv.rgba().data(), W, H)) throw std::runtime_error("cannot write " + path);
}

// SWR, gain and front-to-back ratio against frequency, one panel each.
void drawSweepChart(const std::string& path, int W, int H, const std::string& title, double impedance,
                    const std::vector<SweepPoint>& points, std::vector<Use> uses) {
    const double f0 = points.front().frequency, f1 = points.back().frequency;
    std::erase_if(uses, [&](const Use& u) { return u.at->sol.frequency < f0 || u.at->sol.frequency > f1; });
    const ChartStyle st(H);
    const double pad = st.pad;
    Canvas cv(W, H, theme::kBackground);
    cv.text(2 * pad, pad, title, st.ts + 1, theme::kTitle);
    const double legend = pad + 9.0 * (st.ts + 1) + 3 * st.ts;
    double along = 2 * pad;
    for (const Use& u : uses) {
        cv.line(along + 0.5 * pad, legend + 0.5 * st.th, along + 0.5 * pad, legend + 0.5 * st.th, 4.0 * st.ts, u.color);
        cv.text(along + 1.5 * pad, legend, u.text(), st.ts, theme::kText);
        along += 4.5 * pad + Canvas::textWidth(u.text(), st.ts);
    }

    char buf[48];
    std::snprintf(buf, sizeof(buf), "SWR on %g ohm", impedance);
    struct Panel {
        std::string caption;
        const char* format;  // of the values at the frequencies in use
        double (*value)(const SweepPoint&);
    };
    const std::vector<Panel> panels = {
        {buf, "%.2f", [](const SweepPoint& p) { return p.swr; }},
        {"gain to the front [dBi]", "%.2f", [](const SweepPoint& p) { return p.gain; }},
        {"front-to-back ratio [dB]", "%.1f", [](const SweepPoint& p) { return p.frontToBack; }}};
    const double left = 3 * pad + Canvas::textWidth("00.0", st.ts), right = W - 3 * pad;
    const double first = legend + st.lineH + pad, last = H - 3 * pad - 2 * st.th;
    const double band = (last - first) / panels.size(), caption = st.th + 0.75 * pad;
    auto X = [&](double f) { return left + (right - left) * (f - f0) / (f1 - f0); };
    const double tick = 1e6 * roundStep((f1 - f0) / 1e6, 10);
    const std::array<uint8_t, 3> grid = faint(theme::kText, 0.22), frame = faint(theme::kText, 0.6);
    for (size_t i = 0; i < panels.size(); ++i) {
        const Panel& pn = panels[i];
        double lo = 1e300, hi = -1e300, step;
        for (const SweepPoint& p : points) {
            lo = std::min(lo, pn.value(p));
            hi = std::max(hi, pn.value(p));
        }
        if (i == 0) {  // from a perfect match; an SWR above 5 is no match at all and may leave the panel
            step = hi <= 2.0 ? 0.25 : hi <= 3.0 ? 0.5 : 1.0;
            lo = 1.0;
            hi = std::min(5.0, 1.0 + step * std::max(2.0, std::ceil((hi - 1.0) / step)));
        } else {
            step = std::max(roundStep(std::max(hi - lo, 0.1), 4), i == 1 ? 0.2 : 5.0);
            lo = step * std::floor(lo / step);
            hi = std::max(step * std::ceil(hi / step), lo + step);
        }
        const double top = first + i * band + caption, bottom = first + (i + 1) * band - 0.75 * pad;
        auto Y = [&](double v) { return bottom - (bottom - top) * (v - lo) / (hi - lo); };
        cv.text(left, top - caption, pn.caption, st.ts, theme::kLabel);
        for (double f = tick * std::ceil(f0 / tick - 1e-9); f <= f1 * (1.0 + 1e-9); f += tick) {
            cv.line(X(f), top, X(f), bottom, 1.0, grid.data());
            if (i + 1 < panels.size()) continue;
            std::snprintf(buf, sizeof(buf), "%.6g", f / 1e6);
            cv.text(X(f) - 0.5 * Canvas::textWidth(buf, st.ts), bottom + pad, buf, st.ts, theme::kLabel);
        }
        for (double v = lo; v <= hi + 1e-6; v += step) {
            cv.line(left, Y(v), right, Y(v), 1.0, grid.data());
            std::snprintf(buf, sizeof(buf), "%.4g", std::fabs(v) < 1e-9 ? 0.0 : v);
            cv.text(left - pad - Canvas::textWidth(buf, st.ts), Y(v) - 0.5 * st.th, buf, st.ts, theme::kLabel);
        }
        cv.line(left, top, left, bottom, 1.0, frame.data());
        cv.line(left, bottom, right, bottom, 1.0, frame.data());
        // The curve, cut where it leaves the panel at the top.
        std::vector<Point> run, drawn;
        auto flush = [&]() {
            if (run.size() > 1) cv.curve(run, 1.0 * st.ts, theme::kTitle);
            drawn.insert(drawn.end(), run.begin(), run.end());
            run.clear();
        };
        for (size_t k = 0; k < points.size(); ++k) {
            const double v = pn.value(points[k]);
            if (k > 0 && (v > hi) != (pn.value(points[k - 1]) > hi)) {
                const double before = pn.value(points[k - 1]), w = (hi - before) / (v - before);
                run.push_back({X(points[k - 1].frequency + w * (points[k].frequency - points[k - 1].frequency)), top});
            }
            if (v > hi) {
                flush();
            } else {
                run.push_back({X(points[k].frequency), Y(v)});
            }
        }
        flush();
        // The frequencies in use, the lower one labelled to its left, the other to its right: over or
        // under the curve, whichever is nearer to the point and inside the panel.
        for (const Use& u : uses) {
            const SweepPoint p = u.at->point();
            const double v = pn.value(p), x = X(p.frequency);
            cv.line(x, top, x, bottom, 1.0, theme::kLabel, 0.6, 4.0 * st.ts);
            if (v > hi) continue;
            cv.line(x, Y(v), x, Y(v), 6.0 * st.ts, theme::kBackground);
            cv.line(x, Y(v), x, Y(v), 4.0 * st.ts, u.color);
            bool lower = false;
            for (const Use& other : uses) lower |= p.frequency < other.at->sol.frequency;
            std::snprintf(buf, sizeof(buf), pn.format, v);
            const double w = Canvas::textWidth(buf, st.ts), x0 = lower ? x - pad - w : x + pad;
            double highest = Y(v), lowest = Y(v);  // point of the curve along the label
            for (const Point& q : drawn)
                if (q[0] > x0 - pad && q[0] < x0 + w + pad) {
                    highest = std::min(highest, q[1]);
                    lowest = std::max(lowest, q[1]);
                }
            const double over = highest - st.th - 0.5 * pad, under = lowest + 0.75 * pad;
            const bool overFits = over >= top, underFits = under + st.th <= bottom;
            double y0 = std::clamp(Y(v) - 0.5 * st.th, top, bottom - st.th);  // neither: beside the point
            if (overFits && (!underFits || Y(v) - over - st.th <= under - Y(v))) {
                y0 = over;
            } else if (underFits) {
                y0 = under;
            }
            label(cv, x0, y0, buf, st.ts, theme::kTitle);
        }
    }
    const std::string xcap = "frequency [MHz]";
    cv.text(0.5 * (left + right - Canvas::textWidth(xcap, st.ts)), H - pad - st.th, xcap, st.ts, theme::kLabel);
    if (!writePNG(path, cv.rgba().data(), W, H)) throw std::runtime_error("cannot write " + path);
}

}  // namespace

int runYagi(const Options& opt, const ProblemDef& prob) {
    const AntennaDef& a = prob.antenna;
    const ElementDef& rear = a.elements.front();
    const ElementDef& front = a.elements.back();
    std::printf("FiniteCore - antenna: Yagi in free space, integral equation for the currents on its elements, "
                "quadratic finite elements\n");
    std::printf("  config    : %s  \"%s\"\n", opt.config.c_str(), prob.title.c_str());
    const auto t0 = Clock::now();
    const YagiModel model(a);
    const Performance tx = evaluate(model, a.frequency), rx = evaluate(model, a.receive);
    const std::vector<SweepPoint> curve = sweep(model, a);
    const double seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    const double lambda = tx.sol.lambda;
    char metal[64] = "perfect conductor";
    if (a.conductivity > 0) std::snprintf(metal, sizeof(metal), "conductivity %.3g S/m", a.conductivity);
    char boom[80] = "1 element";
    if (a.elements.size() > 1)
        std::snprintf(boom, sizeof(boom), "%zu elements on a boom of %.4g m (%.3f lambda)", a.elements.size(),
                      front.position - rear.position, (front.position - rear.position) / lambda);
    std::printf("  antenna   : %s, %s; transmit %.6g MHz (lambda = %.4g m), receive %.6g MHz\n", boom, metal,
                a.frequency / 1e6, lambda, a.receive / 1e6);
    for (const ElementDef& el : a.elements) {
        char fed[64] = "";
        if (el.feed) std::snprintf(fed, sizeof(fed), ", fed across a %.3g mm gap", 1e3 * a.gap);
        std::printf("    %-10s: at %.4g m, %.4g m long (%.3f lambda), %.4g mm radius%s\n", el.name.c_str(), el.position,
                    el.length, el.length / lambda, 1e3 * el.radius, fed);
    }
    std::printf("  solver    : direct, dense: %s, %zu unknowns, solved at %zu frequencies in %.2f s\n\n",
                model.description().c_str(), model.unknowns(), curve.size() + 2, seconds);

    // ---- summary ----------------------------------------------------------------------
    auto row = [&](const char* name, const std::function<std::string(const Performance&)>& value, const char* note) {
        std::printf(*note ? "%-10s: %-24s %-24s %s\n" : "%-10s: %-24s %s\n", name, value(tx).c_str(), value(rx).c_str(),
                    note);
    };
    auto text = [](const char* format, auto... values) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), format, values...);
        return std::string(buf);
    };
    std::printf("%-10s  %-24s %s\n", "", "transmit", "receive");
    row("frequency", [&](const Performance& p) { return text("%.6g MHz", p.sol.frequency / 1e6); }, "");
    row("feed", [&](const Performance& p) { return complexText(p.sol.impedance, "ohm"); }, "");
    row("SWR", [&](const Performance& p) { return text("%.2f", p.swr); }, text("on %g ohm", a.impedance).c_str());
    row("gain",
        [&](const Performance& p) { return text("%.2f dBi = %.2f dBd", dB(p.front), dB(p.front) - kDipoleDBi); },
        "to the front");
    row("front/back", [&](const Performance& p) { return text("%.1f dB", dB(p.front) - dB(p.back)); }, "");
    row("beamwidth", [&](const Performance& p) { return text("%.0f x %.0f deg", p.beamE, p.beamH); },
        "half power, along x across the elements");

    const double eirp = a.power * tx.front;
    const double radiated = model.radiatedPower(tx.sol);
    std::printf("\npower     : %.4g W fed, %.4g W radiated (far field), %.3g W lost in the elements; EIRP %.4g W "
                "to the front\n",
                a.power, radiated, tx.sol.lossPower, eirp);
    // Field strength on the axis, r in front of the foremost element.
    auto ahead = [&](double r) {
        return model.field(tx.sol, tx.sol.transmit, front.position + r, 0.0, 0.0).strength();
    };
    std::printf("front     : E (rms)");
    for (double r : {0.25 * lambda, 0.5 * lambda, lambda, 2.0 * lambda, 10.0 * lambda})
        std::printf("  %s at %.3g m", fieldText(ahead(r)).c_str(), r);
    std::printf("  (from the foremost element)\n");
    double limitAnywhere = 0.0;
    if (a.limit > 0) {
        const double guess = std::sqrt(30.0 * eirp) / a.limit + 0.25 * lambda;
        limitAnywhere = reach([&](double d) { return strongestAt(model, a, tx.sol, d); }, a.limit, guess);
        std::printf("limit     : E > %.3g V/m (rms) out to %.3g m in front of the antenna, nowhere farther than %.3g m "
                    "from its elements\n",
                    a.limit, reach(ahead, a.limit, guess), limitAnywhere);
    }
    RangeChart range;
    if (prob.output.chartMiles > 0) {
        sampleRange(range, std::max(0.1, 0.1 * lambda), prob.output.chartMiles, 0.0, ahead);
        std::printf("range     : E (rms) in front in free space:");
        double shown = 0.0;
        for (double mi : {1.0, 100.0, range.xmax})
            if (mi <= range.xmax * 1.0001 && mi > shown * 1.0001) {
                const double E = ahead(mi * kMile);
                std::printf("  %s (%.1f dBuV/m) at %g mi", fieldText(E).c_str(), dBuV(E), mi);
                shown = mi;
            }
        std::printf("\n");
    }
    // What a wave from the front delivers into the feed line. By reciprocity the gain must give the
    // same: the power through an area of gain lambda^2 / (4 pi), less the reflection at the feed.
    const double received = model.receivedPower(rx.sol, a.signal);
    const double g = model.reflection(rx.sol), eta = 376.730313668;
    const double area = rx.front * rx.sol.lambda * rx.sol.lambda / (4.0 * kPi);
    const double expected = a.signal * a.signal / eta * area * (1.0 - g * g);
    char signal[160];
    std::snprintf(signal, sizeof(signal), "%.1f dBm (%.3g uV)", dB(received / 1e-3),
                  1e6 * std::sqrt(received * a.impedance));
    std::printf("receive   : a wave of %s (rms) from the front delivers %s into %g ohm; %.1f dBm expected from the "
                "gain\n",
                fieldText(a.signal).c_str(), signal, a.impedance, dB(expected / 1e-3));
    for (const ProbeDef& pd : prob.output.probes) {
        for (const ElementDef& el : a.elements)
            if (std::hypot(pd.x - el.position, pd.z) < el.radius && std::fabs(pd.y) < 0.5 * el.length)
                throw std::runtime_error("probe '" + pd.name + "' lies inside the element '" + el.name + "'");
        const WireField f = model.field(tx.sol, tx.sol.transmit, pd.x, pd.y, pd.z);
        std::printf("probe %-10s: (%g, %g, %g) m  E = %.4g V/m rms (%.1f dBuV/m), H = %.4g A/m rms\n", pd.name.c_str(),
                    pd.x, pd.y, pd.z, f.strength(), dBuV(f.strength()),
                    std::sqrt(0.5 * (std::norm(f.Hx) + std::norm(f.Hz))));
    }

    // ---- files ------------------------------------------------------------------------------
    namespace fs = std::filesystem;
    const fs::path dir = prob.output.directory;
    std::vector<std::string> written;
    if (prob.output.csv || prob.output.vtk || prob.output.png || prob.output.gif) fs::create_directories(dir);
    if (prob.output.csv) {
        std::ofstream pattern(dir / "pattern.csv");
        pattern << "angle_deg,transmit_E_plane_dBi,transmit_H_plane_dBi,receive_E_plane_dBi,receive_H_plane_dBi\n";
        for (int deg = 0; deg < 360; ++deg)
            pattern << text("%d,%.4f,%.4f,%.4f,%.4f\n", deg, dB(tx.planeE[deg]), dB(tx.planeH[deg]), dB(rx.planeE[deg]),
                            dB(rx.planeH[deg]));
        std::ofstream sw(dir / "sweep.csv");
        sw << "frequency_MHz,R_ohm,X_ohm,SWR,gain_dBi,front_to_back_dB\n";
        for (const SweepPoint& p : curve)
            sw << text("%.6f,%.4f,%.4f,%.4f,%.4f,%.3f\n", p.frequency / 1e6, p.impedance.real(), p.impedance.imag(),
                       p.swr, p.gain, p.frontToBack);
        std::ofstream current(dir / "current.csv");
        current << "element,y_m,transmit_I_rms_A,transmit_phase_deg,receive_I_rms_A,receive_phase_deg\n";
        for (size_t i = 0; i < model.unknowns(); ++i) {
            const Complex It = tx.sol.transmit[i], Ir = rx.sol.receive[i];
            current << a.elements[model.nodeWire(i)].name
                    << text(",%.6g,%.6g,%.3f,%.6g,%.3f\n", model.nodeY(i), std::abs(It) / std::sqrt(2.0),
                            std::arg(It) * 180.0 / kPi, std::abs(Ir) * a.signal, std::arg(Ir) * 180.0 / kPi);
        }
        for (const char* name : {"pattern.csv", "sweep.csv", "current.csv"}) written.push_back(name);
        if (!range.points.empty()) {
            writeRangeCsv((dir / "range.csv").string(), range);
            written.push_back("range.csv");
        }
    }

    std::optional<PlaneFields> plane;  // evaluated when something needs it
    auto fields = [&]() -> const PlaneFields& {
        if (!plane) plane = planeFields(model, a, tx.sol, rx.sol);
        return *plane;
    };
    if (prob.output.vtk) {
        const PlaneFields& p = fields();
        writeFieldVtu((dir / "field.vtu").string(), p.mesh,
                      {{"E_rms", [&](size_t v) { return p.transmit[v].strength(); }},
                       {"Ex_re", [&](size_t v) { return p.transmit[v].Ex.real(); }},
                       {"Ex_im", [&](size_t v) { return p.transmit[v].Ex.imag(); }},
                       {"Ey_re", [&](size_t v) { return p.transmit[v].Ey.real(); }},
                       {"Ey_im", [&](size_t v) { return p.transmit[v].Ey.imag(); }},
                       {"Hz_re", [&](size_t v) { return p.transmit[v].Hz.real(); }},
                       {"Hz_im", [&](size_t v) { return p.transmit[v].Hz.imag(); }},
                       {"receive_Ey_re", [&](size_t v) { return p.receive[v].real(); }},
                       {"receive_Ey_im", [&](size_t v) { return p.receive[v].imag(); }}});
        written.push_back("field.vtu");
    }
    if (prob.output.png) {
        const int H = prob.output.height, W = prob.output.width > 0 ? prob.output.width : (H * 3) / 2;
        std::vector<Use> uses{{"transmit ", kTransmitColor, &tx}, {"receive ", kReceiveColor, &rx}};
        if (a.receive == a.frequency) uses = {{"", kTransmitColor, &tx}};
        drawPatternChart((dir / "pattern.png").string(), W, H, prob.title, uses);
        drawSweepChart((dir / "sweep.png").string(), W, H, prob.title, a.impedance, curve, uses);
        written.push_back("pattern.png");
        written.push_back("sweep.png");
        if (!range.points.empty()) {
            range.title = prob.title;
            range.subtitle = {text("field strength vs distance: %.3g W, %.2f dBi at %.6g MHz", a.power, dB(tx.front),
                                   a.frequency / 1e6),
                              "in free space: no ground, terrain or Earth curvature"};
            range.direction = "in front of the antenna";
            range.limit = a.limit;
            drawRangeChart((dir / "range.png").string(), W, H, range);
            written.push_back("range.png");
        }
    }

    // ---- pictures ------------------------------------------------------------------------
    const std::vector<std::string>& names = yagiFieldNames();
    const int field0 = static_cast<int>(std::find(names.begin(), names.end(), prob.view.field) - names.begin());
    auto buildMap = [&]() {
        const PlaneFields& p = fields();
        FieldMap map;
        map.mesh = p.mesh;
        map.first = static_cast<size_t>(field0);
        map.pictures = {{"field_strength.png", Strength},
                        {"field_strength_db.png", StrengthDb},
                        {"animation_transmit.gif", field0 == Hz ? Hz : Ey},
                        {"animation_receive.gif", Receive}};
        for (int f = 0; f < kFieldCount; ++f) {
            PlotField pf;
            pf.caption = kFields[f].caption;
            if (f == Receive)
                pf.heading =
                    text("%.6g MHz   %s from the front: ", a.receive / 1e6, fieldText(a.signal).c_str()) + signal;
            else
                pf.heading = text("%.6g MHz   %.3g W   %.2f dBi   SWR %.2f", a.frequency / 1e6, a.power, dB(tx.front),
                                  tx.swr);
            pf.animated = kFields[f].animated;
            pf.status = !pf.animated && a.limit > 0
                            ? text("E (rms) > %.3g V/m within %.2f m of the elements", a.limit, limitAnywhere)
                            : kFields[f].name;
            pf.value = [&p, f](uint32_t v, double phi) { return fieldValue(p, f, v, phi); };
            // Colour range over the region (and the whole period for an animated field).
            std::vector<double> vals;
            for (uint32_t v = 0; v < p.mesh.numNodes(); ++v)
                vals.push_back(pf.animated ? amplitude(p, f, v) : fieldValue(p, f, v, 0.0));
            if (f == StrengthDb) {
                pf.lo = static_cast<float>(10.0 * std::floor(percentile(vals, 0.005) / 10.0));
                pf.hi = static_cast<float>(10.0 * std::ceil(percentile(vals, 0.995) / 10.0));
                pf.contours = static_cast<int>(std::lround((pf.hi - pf.lo) / 10.0));
            } else if (f == Strength) {
                pf.lo = 0.0f;
                pf.hi = static_cast<float>(a.limit > 0 ? 2.0 * a.limit : percentile(vals, 0.95));
                pf.contours = a.limit > 0 ? 2 : 10;  // with a limit, the one isoline is the limit
            } else {
                const double m = f == Receive ? 1.25 : percentile(vals, 0.9);  // a little more than the wave alone
                pf.lo = static_cast<float>(-m);
                pf.hi = static_cast<float>(m);
                pf.contours = 0;
            }
            map.fields.push_back(std::move(pf));
        }
        return map;
    };
    showFieldMap(opt, prob, (a.region[2] - a.region[0]) / (a.region[3] - a.region[1]), buildMap, written);
    return 0;
}

}  // namespace fc
