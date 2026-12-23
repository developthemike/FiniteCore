#include "antenna_view.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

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
constexpr double kPi = 3.14159265358979323846;

}  // namespace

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

std::string complexText(std::complex<double> z, const char* unit, int digits) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%.*g %s j%.*g %s", digits, z.real(), z.imag() < 0 ? "-" : "+", digits,
                  std::fabs(z.imag()), unit);
    return buf;
}

double dBuV(double E) { return 20.0 * std::log10(E / 1e-6); }

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    const size_t i = std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1)));
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(i), v.end());
    return v[i];
}

void sampleRange(RangeChart& chart, double nearest, double miles, double edge,
                 const std::function<double(double r)>& E) {
    chart.xmin = std::pow(10.0, std::ceil(std::log10(nearest / kMile)));
    chart.xmax = std::max(miles, 10.0 * chart.xmin);
    chart.edgeMiles = edge / kMile;
    const int perDecade = 60;
    const int n = static_cast<int>(std::lround(std::log10(chart.xmax / chart.xmin) * perDecade));
    for (int i = 0; i <= n; ++i) {
        const double mi = chart.xmin * std::pow(chart.xmax / chart.xmin, static_cast<double>(i) / n), r = mi * kMile;
        chart.points.push_back({mi, E(r), edge <= 0 || r <= edge});
    }
}

void writeRangeCsv(const std::string& path, const RangeChart& chart) {
    std::ofstream out(path);
    out << "distance_mi,distance_m,E_rms_V_per_m,E_dBuV_per_m,source\n";
    for (const RangePoint& p : chart.points) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%.6g,%.6g,%.6g,%.3f,%s\n", p.miles, p.miles * kMile, p.E, dBuV(p.E),
                      p.simulated ? "simulation" : "far field");
        out << buf;
    }
}

void drawRangeChart(const std::string& path, int W, int H, const RangeChart& chart) {
    const std::vector<RangePoint>& pts = chart.points;
    const double edgeMiles = chart.edgeMiles, limit = chart.limit, xmin = chart.xmin, xmax = chart.xmax;
    const int ts = std::max(1, static_cast<int>(std::lround(H / 360.0)));
    const double pad = 8.0 * ts, th = Canvas::textHeight(ts), lineH = 11.0 * ts;
    Canvas cv(W, H, theme::kBackground);
    cv.text(2 * pad, pad, chart.title, ts + 1, theme::kTitle);
    const double sub0 = pad + 9.0 * (ts + 1) + 3 * ts;
    for (size_t i = 0; i < chart.subtitle.size(); ++i)
        cv.text(2 * pad, sub0 + i * lineH, chart.subtitle[i], ts, theme::kText);
    double emin = 1e300, emax = 0.0;
    for (const RangePoint& p : pts) {
        emin = std::min(emin, p.E);
        emax = std::max(emax, p.E);
    }
    double ymin = std::pow(10.0, std::floor(std::log10(emin)));
    if (emin < 5.0 * ymin) ymin *= 0.1;  // room for labels under the end of the curve
    const double ymax = std::pow(10.0, std::ceil(std::log10(emax)));
    const double left = 3 * pad + Canvas::textWidth("100 mV/m", ts), right = W - 3 * pad - Canvas::textWidth("160", ts);
    const double top = sub0 + chart.subtitle.size() * lineH + th + 3 * pad, bottom = H - 3 * pad - 2 * th - pad;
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
        std::snprintf(buf, sizeof(buf), "%.0f", dBuV(d));
        cv.text(right + pad, Y(d) - 0.5 * th, buf, ts, theme::kLabel);
    }
    cv.line(left, top, right, top, 1.0, theme::kLabel, 0.8);
    cv.line(right, top, right, bottom, 1.0, theme::kLabel, 0.8);
    cv.line(right, bottom, left, bottom, 1.0, theme::kLabel, 0.8);
    cv.line(left, bottom, left, top, 1.0, theme::kLabel, 0.8);
    const std::string xcap = "distance, " + chart.direction + " [miles]   (1 mi = 1609 m)";
    cv.text(0.5 * (left + right - Canvas::textWidth(xcap, ts)), bottom + 2 * pad + th, xcap, ts, theme::kLabel);
    cv.text(left - pad - Canvas::textWidth("E (rms)", ts), top - th - pad, "E (rms)", ts, theme::kLabel);
    cv.text(right + pad - Canvas::textWidth("dBuV/m", ts) + Canvas::textWidth("160", ts), top - th - pad, "dBuV/m", ts,
            theme::kLabel);

    // Labels placed so far, as x0, y0, x1, y1: later labels move up (or down) to clear them.
    std::vector<std::array<double, 4>> placed;
    auto clear = [&](double x, double y, const std::string& t, bool down = false) {
        const double w = Canvas::textWidth(t, ts);
        for (int tries = 0; tries < 12; ++tries) {
            bool hit = false;
            for (const auto& r : placed)
                hit |= x < r[2] + pad && x + w + pad > r[0] && y < r[3] && y + th > r[1];  // keep a gap
            if (!hit) break;
            y += down ? 0.5 * pad : -(th + pad);
        }
        placed.push_back({x, y, x + w, y + th});
        return y;
    };
    // The edge of the simulated region and the reference level.
    if (edgeMiles > xmin && edgeMiles < xmax) {
        cv.line(X(edgeMiles), top, X(edgeMiles), bottom, 1.0, theme::kLabel, 0.7, 4.0 * ts);
        const std::string l = "simulated", r = "free-space far field";
        const double w = Canvas::textWidth(l, ts), xr = X(edgeMiles) + pad;
        const double xl = std::max(X(edgeMiles) - pad - w, 0.5 * (left + X(edgeMiles) - w));  // off the left axis
        cv.text(xl, clear(xl, bottom - th - pad, l), l, ts, sim);  // under the curve, which starts top left
        cv.text(xr, clear(xr, bottom - th - pad, r), r, ts, far);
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
                const RangePoint &p = pts[i - 1], &q = pts[i];
                const double e = p.E * std::pow(q.E / p.E, std::log(m / p.miles) / std::log(q.miles / p.miles));
                cv.line(X(m), Y(e), X(m), Y(e), 4.0 * ts, theme::kTitle);
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%s at %g mi", fieldText(e).c_str(), m);
                // The curve falls to the right: below it on the left the label is clear of it.
                const double x = X(m) - Canvas::textWidth(buf, ts) - pad;
                cv.text(x, clear(x, Y(e) + 0.5 * pad, buf, true), buf, ts, theme::kTitle);
                break;
            }
    if (!writePNG(path, cv.rgba().data(), W, H)) throw std::runtime_error("cannot write " + path);
}

void writeFieldVtu(const std::string& path, const Mesh& m, const std::vector<VtuField>& fields) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    const size_t n = m.numNodes(), ne = m.numCells();
    std::fprintf(f, "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
                    "byte_order=\"LittleEndian\">\n  <UnstructuredGrid>\n");
    std::fprintf(f, "    <Piece NumberOfPoints=\"%zu\" NumberOfCells=\"%zu\">\n", n, ne);
    std::fprintf(f, "      <PointData Scalars=\"%s\">\n", fields.empty() ? "" : fields.front().first);
    for (const auto& [name, value] : fields) {
        std::fprintf(f, "        <DataArray type=\"Float32\" Name=\"%s\" format=\"ascii\">\n", name);
        for (size_t v = 0; v < n; ++v) std::fprintf(f, "%.7g\n", value(v));
        std::fprintf(f, "        </DataArray>\n");
    }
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
}

void showFieldMap(const Options& opt, const ProblemDef& prob, double plotAspect,
                  const std::function<FieldMap()>& build, std::vector<std::string> written) {
    namespace fs = std::filesystem;
    const fs::path dir = prob.output.directory;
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
        return;
    }
    FieldMap map = build();
    for (size_t i = 0; i < map.fields.size(); ++i) {
        PlotField& f = map.fields[i];
        if (prob.view.range == "fixed" && i == map.first) {
            f.lo = static_cast<float>(prob.view.rangeMin);
            f.hi = static_cast<float>(prob.view.rangeMax);
        }
        if (prob.view.contours >= 0) f.contours = prob.view.contours;
        if (!(f.hi > f.lo)) f.hi = f.lo + 1.0f;
    }

    VulkanContext::Options vopt;
    vopt.deviceIndex = opt.device;
    vopt.validation = opt.validation;
#ifdef FC_HAVE_GLFW
    GLFWwindow* window = wantWindow ? openWindow(prob, plotAspect, vopt) : nullptr;
    wantWindow = window != nullptr;
#endif
    {
        const size_t n = map.mesh.numNodes();
        VulkanContext ctx(vopt);
        std::printf("  device    : %s (%s)\n", ctx.deviceName().c_str(), ctx.deviceTypeName().c_str());
        Buffer fieldBuf = ctx.createBuffer(sizeof(float) * n,
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                           MemoryKind::Upload);
        {
            Renderer renderer(ctx, map.mesh, fieldBuf.buffer);
            std::vector<float> values(n);
            auto frame = [&](const PlotField& f, double phi, int colormap, bool showMesh, const char* tag) {
                for (size_t i = 0; i < n; ++i) values[i] = static_cast<float>(f.value(static_cast<uint32_t>(i), phi));
                std::memcpy(fieldBuf.mapped, values.data(), sizeof(float) * n);
                FrameInfo fi;
                fi.title = prob.title;
                fi.lines.push_back(f.heading);
                char buf[256];
                if (f.animated) {
                    std::snprintf(buf, sizeof(buf), "%s, phase %3.0f deg%s", f.status.c_str(),
                                  std::fmod(phi * 180.0 / kPi, 360.0), tag);
                } else {
                    std::snprintf(buf, sizeof(buf), "%s%s", f.status.c_str(), tag);
                }
                fi.lines.push_back(buf);
                fi.unit = f.caption;
                fi.rangeMin = f.lo;
                fi.rangeMax = f.hi;
                fi.contours = f.contours;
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
                for (const auto& [name, index] : map.pictures) {
                    const PlotField& f = map.fields[index];
                    const std::string path = (dir / name).string();
                    const bool animation = name.ends_with(".gif");
                    if (!(animation ? prob.output.gif : prob.output.png)) continue;
                    if (!animation) {
                        renderer.renderToMemory(target, frame(f, 0.0, prob.view.colormap, prob.view.mesh, ""), rgba);
                        if (!writePNG(path, rgba.data(), static_cast<int>(outW), static_cast<int>(outH)))
                            throw std::runtime_error("cannot write " + path);
                    } else {
                        GifWriter gif;
                        if (!gif.open(path, static_cast<int>(outW), static_cast<int>(outH), prob.output.gifFps,
                                      {{theme::kBackground[0], theme::kBackground[1], theme::kBackground[2]},
                                       {theme::kTitle[0], theme::kTitle[1], theme::kTitle[2]},
                                       {theme::kText[0], theme::kText[1], theme::kText[2]},
                                       {theme::kLabel[0], theme::kLabel[1], theme::kLabel[2]}}))
                            throw std::runtime_error("cannot write " + path);
                        const int frames = 30;
                        for (int i = 0; i < frames; ++i) {
                            const double phi = 2.0 * kPi * i / frames;
                            renderer.renderToMemory(target, frame(f, phi, prob.view.colormap, prob.view.mesh, ""),
                                                    rgba);
                            gif.addFrame(rgba.data());
                        }
                        gif.close();
                    }
                    written.push_back(name);
                }
                renderer.destroyTarget(target);
            }
            finish();

#ifdef FC_HAVE_GLFW
            if (wantWindow) {
                std::printf("window: space pause | r restart | +/- speed | f field | c colormap | m mesh | "
                            "s screenshot | q quit\n");
                Presenter presenter(ctx, renderer, window);
                WindowInput input;
                attachInput(window, &input);
                size_t f = map.first;
                int colormap = prob.view.colormap;
                bool showMesh = prob.view.mesh;
                double phi = 0.0;
                int shots = 0;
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
                        f = (f + static_cast<size_t>(input.fieldStep)) % map.fields.size();
                        input.fieldStep = 0;
                    }
                    View3D unused;
                    applyNavigation(input, unused, unused, map.mesh);
                    const auto now = Clock::now();
                    const double dt = std::min(0.1, std::chrono::duration<double>(now - last).count());
                    last = now;
                    if (!input.paused) phi += 2.0 * kPi * dt * input.speed / prob.view.playback;
                    const FrameInfo fi =
                        frame(map.fields[f], phi, colormap, showMesh, input.paused ? "   [paused]" : "");
                    if (input.screenshot) {
                        input.screenshot = false;
                        const VkExtent2D ext = presenter.extent();
                        RenderTarget shot = renderer.createTarget(ext.width, ext.height, true);
                        renderer.renderToMemory(shot, fi, rgba);
                        renderer.destroyTarget(shot);
                        fs::create_directories(dir);
                        const std::string name = "screenshot_" + std::to_string(shots++) + ".png";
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
}

}  // namespace fc
