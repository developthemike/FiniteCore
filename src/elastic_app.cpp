// FiniteCore elasticity front end (physics = elasticity).
//
// Every (pseudo-)time step is a static equilibrium K u = F(t), solved on the
// CPU in double precision with conjugate gradients and a smoothed-aggregation
// AMG preconditioner. (A slender beam's stiffness matrix has a condition
// number around 1e9: single precision cannot even resolve its bending mode,
// so the GPU's fp32 heat solver is not used here.) The solved steps are kept
// at the mesh vertices; the GPU then draws them deformed - live in the
// window, as GIF / PNG frames, or both.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "amg.h"
#include "app.h"
#include "elastic_output.h"
#include "elasticity.h"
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

// Colour fields (in elasticFieldNames() order): caption, long name, signed?
struct FieldInfo {
    const char* caption;
    const char* name;
    bool isSigned;
    bool stress;
};
const FieldInfo kFields[] = {{"vM [MPa]", "von Mises stress", false, true}, {"|u| [mm]", "displacement", false, false},
                             {"ux [mm]", "displacement x", true, false},    {"uy [mm]", "displacement y", true, false},
                             {"uz [mm]", "displacement z", true, false},    {"sxx [MPa]", "stress xx", true, true},
                             {"syy [MPa]", "stress yy", true, true},        {"szz [MPa]", "stress zz", true, true},
                             {"sxy [MPa]", "stress xy", true, true},        {"syz [MPa]", "stress yz", true, true},
                             {"sxz [MPa]", "stress xz", true, true}};
constexpr int kFieldCount = static_cast<int>(sizeof(kFields) / sizeof(kFields[0]));

// Field value at a vertex in display units (mm, MPa).
double fieldValue(int field, const float* u, const float* s) {
    switch (field) {
        case 0: {
            const double d[6] = {s[0], s[1], s[2], s[3], s[4], s[5]};
            return 1e-6 * vonMises(d);
        }
        case 1: return 1e3 * std::sqrt(double(u[0]) * u[0] + double(u[1]) * u[1] + double(u[2]) * u[2]);
        case 2:
        case 3:
        case 4: return 1e3 * u[field - 2];
        default: return 1e-6 * s[field - 5];
    }
}

// Largest of 1, 2, 5 x 10^k not above v.
double niceFloor(double v) {
    if (!(v > 0)) return 0.0;
    const double mag = std::pow(10.0, std::floor(std::log10(v)));
    const double f = v / mag;
    return (f >= 5.0 ? 5.0 : f >= 2.0 ? 2.0 : 1.0) * mag;
}

std::string force(const double* f) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "(%.5g, %.5g, %.5g) kN", 1e-3 * f[0], 1e-3 * f[1], 1e-3 * f[2]);
    return buf;
}

std::string point(const ElementNodes& en, uint32_t node) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "(%.4g, %.4g, %.4g)", en.x[node], en.y[node], en.z[node]);
    return buf;
}

// Initial guesses from earlier solutions (P. F. Fischer, "Projection techniques
// for iterative solution of Ax = b with successive right-hand sides", 1998):
// with a K-orthonormal basis W of the previous solutions, x0 = W W^T b is the
// best approximation of the new solution in their span - exact when b is a
// combination of earlier right-hand sides, e.g. loads changing linearly in t.
class SolutionSpace {
public:
    SolutionSpace(const CsrMatrix& K, size_t maxVectors) : K_(K), max_(maxVectors) {}

    void guess(const std::vector<double>& b, std::vector<double>& x) const {
        std::fill(x.begin(), x.end(), 0.0);
        for (const std::vector<double>& w : W_) {
            const double c = dot(w, b);
            for (size_t i = 0; i < x.size(); ++i) x[i] += c * w[i];
        }
    }

    void add(const std::vector<double>& u) {
        if (W_.size() >= max_) {  // restart from the newest solution
            W_.clear();
            KW_.clear();
        }
        std::vector<double> w = u, kw(u.size());
        K_.multiply(w.data(), kw.data());
        const double norm0 = std::sqrt(std::max(dot(w, kw), 0.0));
        if (!(norm0 > 0)) return;
        for (int pass = 0; pass < 2; ++pass)  // Gram-Schmidt twice, in the K inner product
            for (size_t j = 0; j < W_.size(); ++j) {
                const double c = dot(KW_[j], w);
                for (size_t i = 0; i < w.size(); ++i) {
                    w[i] -= c * W_[j][i];
                    kw[i] -= c * KW_[j][i];
                }
            }
        const double norm = std::sqrt(std::max(dot(w, kw), 0.0));
        if (!(norm > 1e-9 * norm0)) return;  // already in the span
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] /= norm;
            kw[i] /= norm;
        }
        W_.push_back(std::move(w));
        KW_.push_back(std::move(kw));
    }


private:
    const CsrMatrix& K_;
    size_t max_;
    std::vector<std::vector<double>> W_, KW_;
};

// Output steps: the first step at or after every multiple of the interval, and the last.
std::vector<int> outputSteps(double interval, double dt, double end, int nSteps) {
    std::vector<int> out;
    for (int k = 0; k <= 10'000'000; ++k) {
        const double t = k * interval;
        if (t > end * (1.0 + 1e-12)) break;
        const int s = std::min(static_cast<int>(std::ceil(t / dt - 1e-6)), nSteps);
        if (out.empty() || s > out.back()) out.push_back(s);
    }
    if (out.empty() || out.back() != nSteps) out.push_back(nSteps);
    return out;
}

}  // namespace

int runElasticity(const Options& opt, const ProblemDef& prob, const Mesh& mesh) {
    const auto tSetup = Clock::now();
    const ElasticModel em = assembleElastic(prob, mesh);
    const double assembleSeconds = since(tSetup);
    const ElementNodes& en = em.nodes;
    const size_t nv = en.numVertices;

    std::printf("FiniteCore - static linear elasticity, %s tetrahedra, AMG-preconditioned CG (CPU, double precision)\n",
                en.order == 2 ? "quadratic" : "linear");
    std::printf("  config    : %s  \"%s\"\n", opt.config.c_str(), prob.title.c_str());
    std::printf("  mesh      : %s -> %zu nodes, %zu tetrahedra (%d-node), %zu unknowns, %zu nonzeros "
                "(assembled in %.0f ms)\n",
                mesh.description.c_str(), en.numNodes, mesh.numCells(), en.perCell, em.n, em.K.nnz(),
                assembleSeconds * 1e3);
    for (const std::string& n : em.notes) std::printf("  %s\n", n.c_str());
    const double tEnd = prob.time.end, dt = prob.time.dt;
    const int nSteps = std::max(1, static_cast<int>(std::ceil(tEnd / dt - 1e-9)));
    // One step: a single static solve at t = end. More steps also solve t = 0,
    // so a load ramped up with t starts from the undeformed shape.
    const int firstStep = nSteps == 1 ? 1 : 0;
    if (nSteps == 1)
        std::printf("  load      : static, one solve at t = %g\n", tEnd);
    else
        std::printf("  load      : %d steps from t = 0 to %g (dt = %g), a static equilibrium at every step\n", nSteps,
                    tEnd, dt);

    const auto tAmg = Clock::now();
    // Quadratic elements: p-multigrid to the linear elements first, then aggregation.
    const Amg::FirstLevel linear = en.order == 2 ? linearElementLevel(em) : Amg::FirstLevel{};
    const Amg amg(em.K, 3, em.nullspace, 6, em.fixed, Amg::Options{}, en.order == 2 ? &linear : nullptr);
    std::printf("  solver    : CG + smoothed-aggregation AMG on the CPU (double precision, %d thread%s), tol=%g, max %d "
                "iterations\n",
                threadCount(), threadCount() == 1 ? "" : "s", prob.solver.tolerance, prob.solver.maxIterations);
    std::printf("  multigrid : %s (set up in %.0f ms)\n", amg.describe().c_str(), since(tAmg) * 1e3);
    for (const std::string& w : em.warnings) std::fprintf(stderr, "warning: %s\n", w.c_str());
    if (opt.compareCpu)
        std::fprintf(stderr, "note: --compare-cpu does not apply: elasticity is solved in double precision on the CPU\n");

    std::vector<PointSampler> probes(prob.output.probes.size());
    for (size_t i = 0; i < probes.size(); ++i) {
        const ProbeDef& pd = prob.output.probes[i];
        if (!locatePoint(mesh, pd.x, pd.y, pd.z, probes[i]))
            throw std::runtime_error("probe '" + pd.name + "' at (" + std::to_string(pd.x) + ", " + std::to_string(pd.y) +
                                     ", " + std::to_string(pd.z) + ") lies outside the mesh");
    }
    ElasticOutput output(prob, mesh, em);
    const bool wantImages = prob.output.gif || prob.output.png;
    std::printf("  output    : %s\n\n", output.enabled() || wantImages ? prob.output.directory.c_str() : "(none)");
    std::fflush(stdout);

    // ---- load steps ---------------------------------------------------------------
    const std::vector<int> outSteps = outputSteps(prob.output.interval, dt, tEnd, nSteps);
    size_t nextOut = outSteps.front() < firstStep ? 1 : 0;
    std::vector<ElasticState> states;
    std::vector<double> u(em.n, 0.0), b, ud, F, sigma;
    SolutionSpace space(em.K, 12);
    double attained = 0.0;       // largest true residual |b - K u| / |b| a converged solve ended with
    double worstResidual = 0.0;  // ... over all steps
    long long totalIterations = 0;
    int maxIterations = 0, unconverged = 0;
    const auto tRun = Clock::now();
    auto lastPrint = Clock::now();
    bool progressShown = false;
    for (int k = firstStep; k <= nSteps; ++k) {
        const double t = k == nSteps ? tEnd : std::min(k * dt, tEnd);
        em.rightHandSide(t, b, ud);
        space.guess(b, u);  // the best combination of the earlier solutions
        for (size_t q = 0; q < em.prescribed.size(); ++q) u[em.prescribed[q].dof] = ud[q];
        // A guess as good as converged solves got (their true residual stalls at
        // the floor of double precision) is kept as it is.
        const double accept = std::min(2.0 * attained, 100.0 * prob.solver.tolerance);
        const SolveStats st = solvePcg(em.K, amg, b, u, prob.solver.tolerance, prob.solver.maxIterations, accept);
        if (st.iterations > 0 && st.converged) attained = std::max(attained, st.trueResidual);
        worstResidual = std::max(worstResidual, st.trueResidual);
        totalIterations += st.iterations;
        maxIterations = std::max(maxIterations, st.iterations);
        if (!st.converged) {
            if (unconverged < 5)
                std::fprintf(stderr, "warning: step %d (t = %g): CG did not converge in %d iterations (|r|/|b| = %.2e)\n",
                             k, t, st.iterations, st.relResidual);
            ++unconverged;
        }
        for (double v : u)
            if (!std::isfinite(v)) throw std::runtime_error("the solution is not finite at t = " + std::to_string(t));
        if (k < nSteps) space.add(u);

        if (nextOut < outSteps.size() && outSteps[nextOut] == k) {
            ++nextOut;
            ElasticState s;
            s.t = t;
            s.step = k;
            s.iterations = st.iterations;
            const auto toFloat = [](double v) { return static_cast<float>(v); };
            s.u.resize(3 * nv);
            std::transform(u.begin(), u.begin() + 3 * nv, s.u.begin(), toFloat);
            vertexStresses(em, mesh, u, sigma);
            s.stress.resize(sigma.size());
            std::transform(sigma.begin(), sigma.end(), s.stress.begin(), toFloat);
            for (int c = 0; c < 3; ++c) {
                s.umin[c] = s.umax[c] = u[c];
                for (size_t a = 0; a < en.numNodes; ++a) {
                    s.umin[c] = std::min(s.umin[c], u[3 * a + c]);
                    s.umax[c] = std::max(s.umax[c], u[3 * a + c]);
                }
            }
            for (size_t a = 0; a < nv; ++a) {
                const double* ua = &u[3 * a];
                const double mag = std::sqrt(ua[0] * ua[0] + ua[1] * ua[1] + ua[2] * ua[2]);
                if (mag > s.umag) {
                    s.umag = mag;
                    s.umagNode = static_cast<uint32_t>(a);
                }
                const double vm = vonMises(&sigma[6 * a]);
                if (vm > s.vonMises) {
                    s.vonMises = vm;
                    s.vonMisesNode = static_cast<uint32_t>(a);
                }
            }
            em.loads.evaluate(t, F);
            for (size_t i = 0; i < em.n; ++i) {
                s.load[i % 3] += F[i];
                s.loadAbs += std::fabs(F[i]);
            }
            s.reactions = em.reactions(u, F, prob.boundaries.size());
            for (const auto& r : s.reactions)
                for (int c = 0; c < 3; ++c) s.reaction[c] += r[c];
            for (const PointSampler& ps : probes) {
                std::array<double, 4> v{};
                sampleDisplacement(em, ps, u, v.data());
                for (int q = 0; q < 4; ++q) v[3] += ps.lambda[q] * vonMises(&sigma[6 * mesh.cells[4 * ps.cell + q]]);
                s.probes.push_back(v);
            }
            if (prob.hasExact) {
                for (size_t a = 0; a < en.numNodes; ++a) {
                    double e2 = 0.0, x2 = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        if (!prob.exactU[c].valid()) continue;
                        const double ex = prob.exactU[c].eval(en.x[a], en.y[a], en.z[a], t);
                        e2 += (u[3 * a + c] - ex) * (u[3 * a + c] - ex);
                        x2 += ex * ex;
                    }
                    s.errMax = std::max(s.errMax, std::sqrt(e2));
                    s.exactMax = std::max(s.exactMax, std::sqrt(x2));
                }
            }
            output.write(s);
            states.push_back(std::move(s));
        }
        if (!opt.quiet && since(lastPrint) > 1.0) {
            std::printf("\r  step %d / %d  t = %s  CG %d it  ", k, nSteps, formatTime(t, dt).c_str(), st.iterations);
            std::fflush(stdout);
            lastPrint = Clock::now();
            progressShown = true;
        }
    }
    if (progressShown) std::printf("\r%100s\r", "");
    output.finish();
    const double runSeconds = since(tRun);

    // ---- summary ----------------------------------------------------------------------
    const ElasticState& last = states.back();
    const int solves = nSteps + 1 - firstStep;
    std::printf("done: %d static solve%s to t = %g in %.2f s (CG iterations per solve: avg %.1f, max %d%s; "
                "|b - K u| / |b| <= %.1e)\n",
                solves, solves == 1 ? "" : "s", tEnd, runSeconds, double(totalIterations) / solves, maxIterations,
                unconverged ? (", " + std::to_string(unconverged) + " not converged").c_str() : "", worstResidual);
    std::printf("  displacement   : max |u| = %.6g mm at %s;  uz from %.6g to %.6g mm\n", 1e3 * last.umag,
                point(en, last.umagNode).c_str(), 1e3 * last.umin[2], 1e3 * last.umax[2]);
    std::printf("  von Mises      : max %.5g MPa at %s\n", 1e-6 * last.vonMises, point(en, last.vonMisesNode).c_str());
    double sum[3];
    for (int c = 0; c < 3; ++c) sum[c] = last.load[c] + last.reaction[c];
    const double imbalance = std::sqrt(sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]);
    std::printf("  applied load   : %s   support reactions %s\n", force(last.load).c_str(), force(last.reaction).c_str());
    if (last.loadAbs > 0)
        std::printf("  equilibrium    : |loads + reactions| = %.3g N (%.2g of the summed nodal loads)\n", imbalance,
                    imbalance / last.loadAbs);
    for (size_t bi = 0; bi < prob.boundaries.size(); ++bi) {
        const SupportType ty = prob.boundaries[bi].support;
        if (ty == SupportType::Fixed || ty == SupportType::Displacement)
            std::printf("  reaction %-6s: %s\n", prob.boundaries[bi].name.c_str(), force(last.reactions[bi].data()).c_str());
    }
    for (size_t i = 0; i < probes.size(); ++i) {
        const ProbeDef& pd = prob.output.probes[i];
        const auto& v = last.probes[i];
        std::printf("  probe %-8s : (%g, %g, %g)  u = (%.6g, %.6g, %.6g) mm  von Mises %.4g MPa\n", pd.name.c_str(), pd.x,
                    pd.y, pd.z, 1e3 * v[0], 1e3 * v[1], 1e3 * v[2], 1e-6 * v[3]);
    }
    if (prob.hasExact) {
        double worst = 0.0;
        for (const ElasticState& s : states) worst = std::max(worst, s.errMax);
        std::printf("  verification vs exact solution: max |u - u_exact| = %.4e m (%.3e of max |u_exact|), worst over "
                    "time %.4e m\n",
                    last.errMax, last.exactMax > 0 ? last.errMax / last.exactMax : 0.0, worst);
    }
    const int exitCode = unconverged ? 2 : 0;

    // ---- pictures ------------------------------------------------------------------------
    bool wantWindow = prob.view.window && !opt.headless;
#ifndef FC_HAVE_GLFW
    if (wantWindow) std::fprintf(stderr, "note: built without GLFW, running headless\n");
    wantWindow = false;
#endif
    if (!wantImages && !wantWindow) {
        for (const std::string& f : output.writtenFiles())
            std::printf("  wrote %s/%s\n", output.directory().c_str(), f.c_str());
        return exitCode;
    }

    // Drawn displacement: auto keeps the largest one at ~8% of the model's size.
    double umaxAll = 0.0;
    for (const ElasticState& s : states) umaxAll = std::max(umaxAll, s.umag);
    const double size = std::max({mesh.xmax - mesh.xmin, mesh.ymax - mesh.ymin, mesh.zmax - mesh.zmin});
    const double autoScale = umaxAll > 0 ? std::max(1.0, niceFloor(0.08 * size / umaxAll)) : 1.0;
    const double scale = prob.view.scale > 0 ? prob.view.scale : autoScale;
    double lo[3] = {mesh.xmin, mesh.ymin, mesh.zmin}, hi[3] = {mesh.xmax, mesh.ymax, mesh.zmax};
    for (const ElasticState& s : states)
        for (size_t a = 0; a < nv; ++a) {
            const double p[3] = {mesh.x[a], mesh.y[a], mesh.z[a]};
            for (int c = 0; c < 3; ++c) {
                lo[c] = std::min(lo[c], p[c] + scale * s.u[3 * a + c]);
                hi[c] = std::max(hi[c], p[c] + scale * s.u[3 * a + c]);
            }
        }

    VulkanContext::Options vopt;
    vopt.deviceIndex = opt.device;
    vopt.validation = opt.validation;
    const double plotAspect = 1.3;
#ifdef FC_HAVE_GLFW
    GLFWwindow* window = wantWindow ? openWindow(prob, plotAspect, vopt) : nullptr;
    wantWindow = window != nullptr;
#endif
    {
        VulkanContext ctx(vopt);
        std::printf("  device    : %s (%s)\n", ctx.deviceName().c_str(), ctx.deviceTypeName().c_str());
        Buffer fieldBuf = ctx.createBuffer(sizeof(float) * nv,
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                           MemoryKind::Upload);
        Buffer dispBuf = ctx.createBuffer(sizeof(float) * 3 * nv, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryKind::Upload);
        {
            Renderer renderer(ctx, mesh, fieldBuf.buffer, dispBuf.buffer);
            renderer.setViewBounds(lo, hi);
            std::vector<float> disp(3 * nv), field(nv), stress(6 * nv);

            const std::vector<std::string>& names = elasticFieldNames();
            int field0 = static_cast<int>(std::find(names.begin(), names.end(), prob.view.field) - names.begin());
            // Colour range of a field over all steps (symmetric about 0 for signed fields).
            std::vector<std::array<float, 2>> rangeCache(kFieldCount, {0.0f, -1.0f});
            auto rangeOf = [&](int f, float& rlo, float& rhi) {
                if (f == field0 && prob.view.range == "fixed") {
                    rlo = static_cast<float>(prob.view.rangeMin);
                    rhi = static_cast<float>(prob.view.rangeMax);
                    return;
                }
                if (rangeCache[f][1] > rangeCache[f][0]) {
                    rlo = rangeCache[f][0];
                    rhi = rangeCache[f][1];
                    return;
                }
                double a = 0.0, b2 = 0.0;
                for (const ElasticState& s : states)
                    for (size_t i = 0; i < nv; ++i) {
                        const double v = fieldValue(f, &s.u[3 * i], &s.stress[6 * i]);
                        a = std::min(a, v);
                        b2 = std::max(b2, v);
                    }
                if (kFields[f].isSigned) {
                    const double m = std::max(std::fabs(a), std::fabs(b2));
                    a = -m;
                    b2 = m;
                }
                if (!(b2 - a > 0)) b2 = a + 1.0;
                rlo = static_cast<float>(a);
                rhi = static_cast<float>(b2);
                rangeCache[f] = {rlo, rhi};
            };
            // Loads the state at playback time tp (interpolating between steps) into the GPU buffers.
            struct Shown {
                double t = 0, umag = 0, vm = 0;
                int step = 0;
                float fmin = 0, fmax = 0;
            };
            auto show = [&](double tp, int f) {
                size_t i = 0;
                while (i + 1 < states.size() && states[i + 1].t <= tp) ++i;
                const ElasticState& s0 = states[i];
                const ElasticState& s1 = states[std::min(i + 1, states.size() - 1)];
                const double w = (s1.t > s0.t) ? std::clamp((tp - s0.t) / (s1.t - s0.t), 0.0, 1.0) : 0.0;
                for (size_t k = 0; k < 3 * nv; ++k) disp[k] = static_cast<float>((1 - w) * s0.u[k] + w * s1.u[k]);
                for (size_t k = 0; k < 6 * nv; ++k)
                    stress[k] = static_cast<float>((1 - w) * s0.stress[k] + w * s1.stress[k]);
                Shown sh;
                sh.t = w > 0 ? tp : s0.t;
                sh.step = w > 0.999 ? s1.step : s0.step;
                sh.fmin = 1e30f;
                sh.fmax = -1e30f;
                for (size_t a = 0; a < nv; ++a) {
                    field[a] = static_cast<float>(fieldValue(f, &disp[3 * a], &stress[6 * a]));
                    sh.fmin = std::min(sh.fmin, field[a]);
                    sh.fmax = std::max(sh.fmax, field[a]);
                    sh.umag = std::max(sh.umag, 1e3 * std::sqrt(double(disp[3 * a]) * disp[3 * a] +
                                                                double(disp[3 * a + 1]) * disp[3 * a + 1] +
                                                                double(disp[3 * a + 2]) * disp[3 * a + 2]));
                    sh.vm = std::max(sh.vm, fieldValue(0, &disp[3 * a], &stress[6 * a]));
                }
                std::memcpy(dispBuf.mapped, disp.data(), sizeof(float) * disp.size());
                std::memcpy(fieldBuf.mapped, field.data(), sizeof(float) * field.size());
                renderer.setDeformation(static_cast<float>(scale), disp.data());
                return sh;
            };
            auto frame = [&](const Shown& sh, int f, int colormap, bool showMesh, const View3D& view, const char* tag) {
                FrameInfo fi;
                fi.title = prob.title;
                char buf[256];
                std::snprintf(buf, sizeof(buf), "t = %s   step %d / %d   deformation x%g%s", formatTime(sh.t, dt).c_str(),
                              sh.step, nSteps, scale, tag);
                fi.lines.push_back(buf);
                std::string cut;
                if (view.mode != View3D::Surface) {
                    cut = std::string("   view: ") + viewModeName(view.mode);
                    if (view.mode == View3D::Clip) {
                        char cb[64];
                        std::snprintf(cb, sizeof(cb), " %c = %.4g", 'x' + view.axis, view.cut[view.axis]);
                        cut += cb;
                    }
                }
                std::snprintf(buf, sizeof(buf), "max |u| %.4g mm   max von Mises %.4g MPa%s", sh.umag, sh.vm, cut.c_str());
                fi.lines.push_back(buf);
                fi.unit = kFields[f].caption;
                if (prob.view.range == "dynamic") {
                    fi.rangeMin = sh.fmin;
                    fi.rangeMax = sh.fmax > sh.fmin ? sh.fmax : sh.fmin + 1.0f;
                    if (kFields[f].isSigned) {
                        const float m = std::max(std::fabs(fi.rangeMin), std::fabs(fi.rangeMax));
                        fi.rangeMin = -m;
                        fi.rangeMax = m;
                    }
                } else {
                    rangeOf(f, fi.rangeMin, fi.rangeMax);
                }
                fi.colormap = colormap;
                fi.contours = prob.view.contours;
                fi.showMesh = showMesh;
                fi.outline = true;
                fi.view = view;
                fi.view.yaw += prob.view.spin * (sh.t / tEnd) * prob.view.playback;
                return fi;
            };
            const View3D configView = initialView(prob, mesh);

            // ---- files: one frame per output step, the last held for a moment ----
            if (wantImages) {
                const uint32_t outH = static_cast<uint32_t>(prob.output.height);
                const uint32_t outW = prob.output.width > 0 ? static_cast<uint32_t>(prob.output.width)
                                                            : Renderer::preferredWidth(outH, plotAspect);
                RenderTarget target = renderer.createTarget(outW, outH, true);
                std::filesystem::create_directories(prob.output.directory);
                if (prob.output.png)
                    std::filesystem::create_directories(std::filesystem::path(prob.output.directory) / "frames");
                GifWriter gif;
                const std::string gifPath = (std::filesystem::path(prob.output.directory) / "animation.gif").string();
                if (prob.output.gif &&
                    !gif.open(gifPath, static_cast<int>(outW), static_cast<int>(outH), prob.output.gifFps,
                              {{theme::kBackground[0], theme::kBackground[1], theme::kBackground[2]},
                               {theme::kTitle[0], theme::kTitle[1], theme::kTitle[2]},
                               {theme::kText[0], theme::kText[1], theme::kText[2]},
                               {theme::kLabel[0], theme::kLabel[1], theme::kLabel[2]}}))
                    throw std::runtime_error("cannot write " + gifPath);
                std::vector<uint8_t> rgba;
                for (size_t i = 0; i < states.size(); ++i) {
                    const Shown sh = show(states[i].t, field0);
                    const FrameInfo fi = frame(sh, field0, prob.view.colormap, prob.view.mesh, configView, "");
                    renderer.renderToMemory(target, fi, rgba);
                    if (prob.output.gif) gif.addFrame(rgba.data(), i + 1 == states.size() ? 150 : 0);
                    if (prob.output.png) {
                        char name[64];
                        std::snprintf(name, sizeof(name), "frame_%05zu.png", i);
                        const std::string path = (std::filesystem::path(prob.output.directory) / "frames" / name).string();
                        if (!writePNG(path, rgba.data(), static_cast<int>(outW), static_cast<int>(outH)))
                            throw std::runtime_error("cannot write " + path);
                    }
                }
                gif.close();
                renderer.destroyTarget(target);
            }
            std::vector<std::string> files = output.writtenFiles();
            if (prob.output.gif) files.push_back("animation.gif");
            if (prob.output.png) files.push_back("frames/frame_*.png");
            if (!files.empty()) {
                std::printf("  wrote %zu step%s to %s/:", states.size(), states.size() == 1 ? "" : "s",
                            prob.output.directory.c_str());
                for (const std::string& f : files) std::printf(" %s", f.c_str());
                std::printf("\n");
            }

#ifdef FC_HAVE_GLFW
            // ---- live window: play the steps back, then hold the last one ----
            if (wantWindow) {
                std::printf("window: space pause | r replay | +/- speed | f field | c colormap | m mesh | s screenshot | "
                            "q quit\n");
                std::printf("3D:     drag rotate | scroll zoom | v view mode | x/y/z cut axis | arrows move cut | home "
                            "reset view\n");
                Presenter presenter(ctx, renderer, window);
                WindowInput input;
                attachInput(window, &input);
                View3D view = configView;
                int f = field0, colormap = prob.view.colormap;
                bool showMesh = prob.view.mesh;
                double tp = 0.0, doneSince = -1.0;
                auto lastFrame = Clock::now();
                std::vector<uint8_t> rgba;
                while (!glfwWindowShouldClose(window)) {
                    glfwPollEvents();
                    if (input.reset) {
                        input.reset = false;
                        tp = 0.0;
                        doneSince = -1.0;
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
                    applyNavigation(input, view, configView, mesh);
                    const auto now = Clock::now();
                    const double frameDt = std::min(0.1, std::chrono::duration<double>(now - lastFrame).count());
                    lastFrame = now;
                    const bool done = tp >= tEnd;
                    if (!input.paused && !done) tp = std::min(tEnd, tp + frameDt * input.speed * tEnd / prob.view.playback);
                    const Shown sh = show(tp, f);
                    const char* tag = input.paused ? "   [paused]" : tp >= tEnd ? "   [done]" : "";
                    const FrameInfo fi = frame(sh, f, colormap, showMesh, view, tag);
                    if (input.screenshot) {
                        input.screenshot = false;
                        const VkExtent2D ext = presenter.extent();
                        RenderTarget shot = renderer.createTarget(ext.width, ext.height, true);
                        renderer.renderToMemory(shot, fi, rgba);
                        renderer.destroyTarget(shot);
                        std::filesystem::create_directories(prob.output.directory);
                        const std::string path = prob.output.directory + "/screenshot_" + std::to_string(sh.step) + ".png";
                        if (writePNG(path, rgba.data(), static_cast<int>(ext.width), static_cast<int>(ext.height)))
                            std::printf("saved %s\n", path.c_str());
                    }
                    if (!presenter.present(fi)) glfwWaitEventsTimeout(0.05);
                    if (tp >= tEnd && opt.exitWhenDone) {
                        if (doneSince < 0) doneSince = 0.0;
                        doneSince += frameDt;
                        if (doneSince > 1.5) break;
                    }
                }
            }
#endif
        }
        ctx.destroy(fieldBuf);
        ctx.destroy(dispBuf);
    }
#ifdef FC_HAVE_GLFW
    closeWindow(window);
#endif
    return exitCode;
}

}  // namespace fc
