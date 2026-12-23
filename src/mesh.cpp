#include "mesh.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace fc {

namespace {

// Kuhn subdivision of the unit cube: one tetrahedron per permutation of the
// axes, following the path (0,0,0) -> +e_p0 -> +e_p1 -> (1,1,1). All six
// share the cube diagonal, and every cube face is cut along its (low, low)-
// (high, high) diagonal, so neighbouring cubes match. corner[p][v] is the
// offset of vertex v of tetrahedron p; vertices are ordered for a positive volume.
void kuhnCorners(int corner[6][4][3]) {
    static const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (int p = 0; p < 6; ++p) {
        int c[3] = {0, 0, 0};
        for (int a = 0; a < 3; ++a) corner[p][0][a] = 0;
        for (int s = 0; s < 3; ++s) {
            c[perms[p][s]] = 1;
            for (int a = 0; a < 3; ++a) corner[p][s + 1][a] = c[a];
        }
        // Orientation: det[c1, c2, c3] (c0 = origin); make it positive.
        const int(&v)[4][3] = corner[p];
        const int det = v[1][0] * (v[2][1] * v[3][2] - v[2][2] * v[3][1]) -
                        v[1][1] * (v[2][0] * v[3][2] - v[2][2] * v[3][0]) +
                        v[1][2] * (v[2][0] * v[3][1] - v[2][1] * v[3][0]);
        if (det < 0)
            for (int a = 0; a < 3; ++a) std::swap(corner[p][1][a], corner[p][2][a]);
    }
}

}  // namespace

int Mesh::sideIndex(const std::string& name) const {
    for (size_t i = 0; i < sideNames.size(); ++i)
        if (sideNames[i] == name) return static_cast<int>(i);
    for (const auto& [alias, side] : sideAliases)
        if (alias == name) return side;
    return -1;
}

std::string Mesh::sideList() const {
    std::string s;
    for (const auto& n : sideNames) s += (s.empty() ? "" : " ") + n;
    s += " all";
    if (sideAliases.empty()) return s;
    s += " (aliases:";
    for (const auto& a : sideAliases) s += " " + a.first;
    return s + ")";
}

std::vector<uint32_t> Mesh::wireframeEdges() const {
    std::vector<uint64_t> keys;
    auto addEdge = [&](uint32_t a, uint32_t b) {
        if (a > b) std::swap(a, b);
        keys.push_back((static_cast<uint64_t>(a) << 32) | b);
    };
    if (dim == 2) {
        keys.reserve(cells.size());
        for (size_t c = 0; c < numCells(); ++c)
            for (int k = 0; k < 3; ++k) addEdge(cells[3 * c + k], cells[3 * c + (k + 1) % 3]);
    } else {
        keys.reserve(boundary.size() * 3);
        for (const Face& f : boundary)
            for (int k = 0; k < 3; ++k) addEdge(f.n[k], f.n[(k + 1) % 3]);
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::vector<uint32_t> out;
    out.reserve(keys.size() * 2);
    for (uint64_t k : keys) {
        out.push_back(static_cast<uint32_t>(k >> 32));
        out.push_back(static_cast<uint32_t>(k & 0xffffffffu));
    }
    return out;
}

std::vector<uint32_t> Mesh::boundaryIndices() const {
    std::vector<uint32_t> out;
    out.reserve(boundary.size() * dim);
    for (const Face& f : boundary)
        for (int k = 0; k < dim; ++k) out.push_back(f.n[k]);
    return out;
}

std::vector<uint32_t> Mesh::featureEdges(double angleDegrees) const {
    std::vector<uint32_t> out;
    if (dim != 3) return out;
    // Every boundary edge with the (unit) normal of each of its two triangles.
    // Facet orientations are not consistent across sides, so the fold is
    // measured between the planes: |n1 . n2| < cos(angle).
    struct EdgeFace {
        uint64_t key;
        float n[3];
    };
    std::vector<EdgeFace> list;
    list.reserve(boundary.size() * 3);
    for (const Face& f : boundary) {
        const double ax = x[f.n[1]] - x[f.n[0]], ay = y[f.n[1]] - y[f.n[0]], az = z[f.n[1]] - z[f.n[0]];
        const double bx = x[f.n[2]] - x[f.n[0]], by = y[f.n[2]] - y[f.n[0]], bz = z[f.n[2]] - z[f.n[0]];
        double n[3] = {ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx};
        const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(len > 0)) continue;
        for (int k = 0; k < 3; ++k) {
            uint32_t a = f.n[k], b = f.n[(k + 1) % 3];
            if (a > b) std::swap(a, b);
            const float unit[3] = {static_cast<float>(n[0] / len), static_cast<float>(n[1] / len),
                                   static_cast<float>(n[2] / len)};
            list.push_back({(static_cast<uint64_t>(a) << 32) | b, {unit[0], unit[1], unit[2]}});
        }
    }
    std::sort(list.begin(), list.end(), [](const EdgeFace& p, const EdgeFace& q) { return p.key < q.key; });
    const double limit = std::cos(angleDegrees * 3.14159265358979323846 / 180.0);
    for (size_t i = 0; i < list.size();) {
        size_t j = i + 1;
        while (j < list.size() && list[j].key == list[i].key) ++j;
        bool feature = (j - i) != 2;  // an open edge or a non-manifold one
        if (!feature) {
            const float* p = list[i].n;
            const float* q = list[i + 1].n;
            feature = std::fabs(p[0] * q[0] + p[1] * q[1] + p[2] * q[2]) < limit;
        }
        if (feature) {
            out.push_back(static_cast<uint32_t>(list[i].key >> 32));
            out.push_back(static_cast<uint32_t>(list[i].key & 0xffffffffu));
        }
        i = j;
    }
    return out;
}

Mesh makeRectangleMesh(double x0, double y0, double sx, double sy, int nx, int ny, DiagonalPattern pattern) {
    if (nx < 1 || ny < 1) throw std::runtime_error("mesh: nx and ny must be >= 1");
    if (!(sx > 0) || !(sy > 0)) throw std::runtime_error("mesh: the size must be > 0");
    const uint64_t nodes = static_cast<uint64_t>(nx + 1) * static_cast<uint64_t>(ny + 1);
    if (nodes > 50'000'000ull) throw std::runtime_error("mesh: too many nodes");

    Mesh m;
    m.dim = 2;
    m.sideNames = {"left", "right", "bottom", "top"};
    m.sideAliases = {{"xmin", 0}, {"xmax", 1}, {"ymin", 2}, {"ymax", 3}};
    m.xmin = x0;
    m.xmax = x0 + sx;
    m.ymin = y0;
    m.ymax = y0 + sy;
    m.x.resize(nodes);
    m.y.resize(nodes);
    m.z.assign(nodes, 0.0);
    auto id = [nx](int i, int j) { return static_cast<uint32_t>(j * (nx + 1) + i); };
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            // Exact end points avoid round-off at the far edges.
            m.x[id(i, j)] = (i == nx) ? x0 + sx : x0 + sx * i / nx;
            m.y[id(i, j)] = (j == ny) ? y0 + sy : y0 + sy * j / ny;
        }
    }
    m.cells.reserve(static_cast<size_t>(nx) * ny * 6);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const uint32_t n00 = id(i, j), n10 = id(i + 1, j), n01 = id(i, j + 1), n11 = id(i + 1, j + 1);
            bool rising;  // diagonal from (i,j) to (i+1,j+1)
            switch (pattern) {
                case DiagonalPattern::Right: rising = true; break;
                case DiagonalPattern::Left: rising = false; break;
                default: rising = ((i + j) % 2) == 0; break;
            }
            if (rising) {
                m.cells.insert(m.cells.end(), {n00, n10, n11, n00, n11, n01});
            } else {
                m.cells.insert(m.cells.end(), {n00, n10, n01, n10, n11, n01});
            }
        }
    }
    for (int j = 0; j < ny; ++j) m.boundary.push_back({{id(0, j + 1), id(0, j), 0}, 0});    // left
    for (int j = 0; j < ny; ++j) m.boundary.push_back({{id(nx, j), id(nx, j + 1), 0}, 1});  // right
    for (int i = 0; i < nx; ++i) m.boundary.push_back({{id(i, 0), id(i + 1, 0), 0}, 2});    // bottom
    for (int i = 0; i < nx; ++i) m.boundary.push_back({{id(i + 1, ny), id(i, ny), 0}, 3});  // top
    m.boxShaped = true;
    m.description = "rectangle " + std::to_string(nx) + " x " + std::to_string(ny) + " cells";
    return m;
}

Mesh makeBoxMesh(double x0, double y0, double z0, double sx, double sy, double sz, int nx, int ny, int nz) {
    if (nx < 1 || ny < 1 || nz < 1) throw std::runtime_error("mesh: nx, ny and nz must be >= 1");
    if (!(sx > 0) || !(sy > 0) || !(sz > 0)) throw std::runtime_error("mesh: the size must be > 0");
    const uint64_t nodes =
        static_cast<uint64_t>(nx + 1) * static_cast<uint64_t>(ny + 1) * static_cast<uint64_t>(nz + 1);
    if (nodes > 20'000'000ull) throw std::runtime_error("mesh: too many nodes");

    Mesh m;
    m.dim = 3;
    m.sideNames = {"left", "right", "front", "back", "bottom", "top"};
    m.sideAliases = {{"xmin", 0}, {"xmax", 1}, {"ymin", 2}, {"ymax", 3}, {"zmin", 4}, {"zmax", 5}};
    m.xmin = x0;
    m.xmax = x0 + sx;
    m.ymin = y0;
    m.ymax = y0 + sy;
    m.zmin = z0;
    m.zmax = z0 + sz;
    m.x.resize(nodes);
    m.y.resize(nodes);
    m.z.resize(nodes);
    auto id = [nx, ny](int i, int j, int k) {
        return static_cast<uint32_t>((static_cast<uint64_t>(k) * (ny + 1) + j) * (nx + 1) + i);
    };
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                const uint32_t n = id(i, j, k);
                m.x[n] = (i == nx) ? x0 + sx : x0 + sx * i / nx;
                m.y[n] = (j == ny) ? y0 + sy : y0 + sy * j / ny;
                m.z[n] = (k == nz) ? z0 + sz : z0 + sz * k / nz;
            }

    // Kuhn subdivision (see kuhnCorners): conforming without alternating orientations.
    int corner[6][4][3];
    kuhnCorners(corner);
    m.cells.reserve(static_cast<size_t>(nx) * ny * nz * 24);
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                for (int p = 0; p < 6; ++p)
                    for (int v = 0; v < 4; ++v)
                        m.cells.push_back(id(i + corner[p][v][0], j + corner[p][v][1], k + corner[p][v][2]));

    // Boundary triangles, cut along the same face diagonals as the tetrahedra.
    auto quad = [&m](uint32_t c00, uint32_t c10, uint32_t c01, uint32_t c11, int side) {
        m.boundary.push_back({{c00, c10, c11}, side});
        m.boundary.push_back({{c00, c11, c01}, side});
    };
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j) {
            quad(id(0, j, k), id(0, j + 1, k), id(0, j, k + 1), id(0, j + 1, k + 1), 0);
            quad(id(nx, j, k), id(nx, j + 1, k), id(nx, j, k + 1), id(nx, j + 1, k + 1), 1);
        }
    for (int k = 0; k < nz; ++k)
        for (int i = 0; i < nx; ++i) {
            quad(id(i, 0, k), id(i + 1, 0, k), id(i, 0, k + 1), id(i + 1, 0, k + 1), 2);
            quad(id(i, ny, k), id(i + 1, ny, k), id(i, ny, k + 1), id(i + 1, ny, k + 1), 3);
        }
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            quad(id(i, j, 0), id(i + 1, j, 0), id(i, j + 1, 0), id(i + 1, j + 1, 0), 4);
            quad(id(i, j, nz), id(i + 1, j, nz), id(i, j + 1, nz), id(i + 1, j + 1, nz), 5);
        }
    m.boxShaped = true;
    m.description = "box " + std::to_string(nx) + " x " + std::to_string(ny) + " x " + std::to_string(nz) + " cells";
    return m;
}

Mesh makeTubeMesh(const TubeSpec& t) {
    constexpr double pi = 3.14159265358979323846;
    if (!(t.length > 0)) throw std::runtime_error("tube: length must be > 0");
    if (t.bend < 0) throw std::runtime_error("tube: bend must be >= 0 (0 = straight)");
    if (t.bend > 0 && t.length / t.bend > 1.9 * pi)
        throw std::runtime_error("tube: the bend closes on itself (length / bend must stay below ~6 rad)");
    if (t.cellsAlong < 1 || t.cellsAcross < 2) throw std::runtime_error("tube: needs >= 1 cell along and >= 2 across");
    if (!t.radius) throw std::runtime_error("tube: no radius profile");

    const bool hollow = static_cast<bool>(t.cavity);
    const int wallCells = std::max(2, (t.cellsAcross + 1) / 2);
    const int aroundCells = 4 * t.cellsAcross;
    Mesh m;
    if (!hollow) {
        // Reference box: u in [0, 1] along the tube, (v, w) in [-1, 1]^2 across it.
        m = makeBoxMesh(0.0, -1.0, -1.0, 1.0, 2.0, 2.0, t.cellsAlong, t.cellsAcross, t.cellsAcross);
    } else {
        // Reference box: u in [0, 1] along the tube, v in [0, 1] around it and
        // w in [0, 1] from the cavity to the skin. The nodes at v = 1 are
        // merged into v = 0 to close the ring. Kuhn subdivision cuts every
        // v = const face along the same diagonal, so the seam stays conforming.
        const int nx = t.cellsAlong, ny = aroundCells, nz = wallCells;
        Mesh box = makeBoxMesh(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, nx, ny, nz);
        auto id = [nx, ny](int i, int j, int k) {
            return static_cast<uint32_t>((static_cast<uint64_t>(k) * (ny + 1) + j) * (nx + 1) + i);
        };
        std::vector<uint32_t> remap(box.numNodes());
        m.dim = 3;
        for (int k = 0; k <= nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    const uint32_t old = id(i, j, k);
                    remap[old] = static_cast<uint32_t>(m.x.size());
                    m.x.push_back(box.x[old]);
                    m.y.push_back(box.y[old]);
                    m.z.push_back(box.z[old]);
                }
        for (int k = 0; k <= nz; ++k)
            for (int i = 0; i <= nx; ++i) remap[id(i, ny, k)] = remap[id(i, 0, k)];
        m.cells.reserve(box.cells.size());
        for (uint32_t n : box.cells) m.cells.push_back(remap[n]);
        // Box sides: 0/1 = u ends, 2/3 = the seam (now interior), 4 = cavity, 5 = skin.
        for (const Mesh::Face& f : box.boundary) {
            if (f.side == 2 || f.side == 3) continue;
            const int side = f.side <= 1 ? f.side : (f.side == 5 ? 2 : 3);
            m.boundary.push_back({{remap[f.n[0]], remap[f.n[1]], remap[f.n[2]]}, side});
        }
    }
    double inner = 0.0;  // deepest reach towards the bend centre, relative to the bend radius
    for (size_t i = 0; i < m.numNodes(); ++i) {
        const double u = m.x[i], v = m.y[i], w = m.z[i];
        double angle;               // angle around the centre line
        double px = 0.0, py = 0.0;  // solid: point in the unit disc
        double wall = 0.0;          // hollow: 0 at the cavity, 1 at the skin
        double hole = 0.0;          // hollow: cavity radius at u [m]
        if (!hollow) {
            // Concentric square-to-disc map: concentric squares become circles,
            // so the cells stay well shaped (no degenerate corners).
            if (v != 0.0 || w != 0.0) {
                double rr, th;
                if (std::fabs(v) >= std::fabs(w)) {
                    rr = v;
                    th = (pi / 4.0) * (w / v);
                } else {
                    rr = w;
                    th = pi / 2.0 - (pi / 4.0) * (v / w);
                }
                px = rr * std::cos(th);
                py = rr * std::sin(th);
            }
            angle = std::atan2(py, px);
        } else {
            angle = -pi + 2.0 * pi * v;  // the seam lies at +-pi
            wall = w;
            hole = t.cavity(u);
            if (!(hole > 0) || !std::isfinite(hole))
                throw std::runtime_error("tube: cavity(s) must be positive (the hole runs through the tube); cavity(" +
                                         std::to_string(u) + ") = " + std::to_string(hole));
        }
        const double r = t.radius(u);
        const double sec = t.section ? t.section(angle, u) : 1.0;
        if (!(r > 0) || !std::isfinite(r))
            throw std::runtime_error("tube: radius(s) must be positive; radius(" + std::to_string(u) +
                                     ") = " + std::to_string(r));
        if (!(sec > 0) || !std::isfinite(sec))
            throw std::runtime_error("tube: section(angle, s) must be positive; section(" + std::to_string(angle) +
                                     ", " + std::to_string(u) + ") = " + std::to_string(sec));
        const double outer = r * sec;
        if (hollow && !(hole < 0.98 * outer))
            throw std::runtime_error("tube: the cavity breaks through the skin at s = " + std::to_string(u) +
                                     ", angle = " + std::to_string(angle) + " (cavity " + std::to_string(hole) +
                                     " m, outer radius " + std::to_string(outer) + " m)");
        double a, b;  // offsets along N and B
        if (hollow) {
            const double dist = hole + wall * (outer - hole);
            a = dist * std::cos(angle);
            b = dist * std::sin(angle);
        } else {
            a = px * r * sec;
            b = py * r * sec;
        }
        const double ell = (u - 0.5) * t.length;
        double C[3], T[3], N[3];
        if (t.bend > 0) {
            const double phi = ell / t.bend;
            C[0] = t.bend * std::sin(phi);
            C[1] = 0.0;
            C[2] = t.bend * (1.0 - std::cos(phi));
            T[0] = std::cos(phi);
            T[1] = 0.0;
            T[2] = std::sin(phi);
            N[0] = -std::sin(phi);  // towards the centre of the arc
            N[1] = 0.0;
            N[2] = std::cos(phi);
            inner = std::max(inner, a / t.bend);
        } else {
            C[0] = ell;
            C[1] = C[2] = 0.0;
            T[0] = 1.0;
            T[1] = T[2] = 0.0;
            N[0] = N[1] = 0.0;
            N[2] = 1.0;
        }
        const double B[3] = {T[1] * N[2] - T[2] * N[1], T[2] * N[0] - T[0] * N[2], T[0] * N[1] - T[1] * N[0]};
        m.x[i] = t.origin[0] + C[0] + a * N[0] + b * B[0];
        m.y[i] = t.origin[1] + C[1] + a * N[1] + b * B[1];
        m.z[i] = t.origin[2] + C[2] + a * N[2] + b * B[2];
    }
    if (inner >= 0.95)
        throw std::runtime_error("tube: too thick for its bend - the inside of the bend would fold over "
                                 "(make bend larger than the radius)");

    // The map is orientation-preserving up to one global sign; make every
    // tetrahedron positive and reject any that folded or collapsed.
    const size_t nc = m.numCells();
    std::vector<double> vol(nc);
    double maxAbs = 0.0;
    size_t negative = 0;
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t* nd = &m.cells[4 * c];
        double e[3][3];
        for (int k = 0; k < 3; ++k) {
            e[k][0] = m.x[nd[k + 1]] - m.x[nd[0]];
            e[k][1] = m.y[nd[k + 1]] - m.y[nd[0]];
            e[k][2] = m.z[nd[k + 1]] - m.z[nd[0]];
        }
        vol[c] = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) +
                 e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
        maxAbs = std::max(maxAbs, std::fabs(vol[c]));
        if (vol[c] < 0) ++negative;
    }
    const bool flip = negative > nc / 2;
    for (size_t c = 0; c < nc; ++c) {
        const double v = flip ? -vol[c] : vol[c];
        if (!(v > 1e-9 * maxAbs))
            throw std::runtime_error("tube: the mapping inverts or collapses elements; smooth the radius / section "
                                     "profiles or use more cells");
        if (flip) std::swap(m.cells[4 * c + 1], m.cells[4 * c + 2]);
    }

    m.sideAliases.clear();
    if (hollow) {
        m.sideNames = {"start", "end", "surface", "cavity"};  // sides already assigned above
    } else {
        m.sideNames = {"start", "end", "surface"};
        for (Mesh::Face& f : m.boundary) f.side = f.side <= 1 ? f.side : 2;
    }
    auto [x0, x1] = std::minmax_element(m.x.begin(), m.x.end());
    auto [y0, y1] = std::minmax_element(m.y.begin(), m.y.end());
    auto [z0, z1] = std::minmax_element(m.z.begin(), m.z.end());
    m.xmin = *x0;
    m.xmax = *x1;
    m.ymin = *y0;
    m.ymax = *y1;
    m.zmin = *z0;
    m.zmax = *z1;
    m.boxShaped = false;
    m.description = hollow ? "hollow tube " + std::to_string(t.cellsAlong) + " along x " + std::to_string(wallCells) +
                                 " through the wall x " + std::to_string(aroundCells) + " around"
                           : "tube " + std::to_string(t.cellsAlong) + " x " + std::to_string(t.cellsAcross) + " x " +
                                 std::to_string(t.cellsAcross) + " cells";
    return m;
}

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

Mesh makeGridMesh2D(const std::vector<double>& xs, const std::vector<double>& ys,
                    const std::function<bool(int, int)>& solid, double mirrorY,
                    const std::vector<std::string>& sideNames,
                    const std::function<int(double, double, double, double)>& sideOf) {
    const int nx = static_cast<int>(xs.size()) - 1, ny = static_cast<int>(ys.size()) - 1;
    if (nx < 1 || ny < 1) throw std::runtime_error("grid mesh: needs at least one cell each way");
    auto inside = [&](int i, int j) { return i >= 0 && j >= 0 && i < nx && j < ny && solid(i, j); };
    std::vector<int64_t> id(static_cast<size_t>(nx + 1) * (ny + 1), -1);
    Mesh m;
    m.dim = 2;
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i)
            if (inside(i, j) || inside(i - 1, j) || inside(i, j - 1) || inside(i - 1, j - 1)) {
                id[static_cast<size_t>(j) * (nx + 1) + i] = static_cast<int64_t>(m.x.size());
                m.x.push_back(xs[i]);
                m.y.push_back(ys[j]);
                m.z.push_back(0.0);
            }
    auto node = [&](int i, int j) { return static_cast<uint32_t>(id[static_cast<size_t>(j) * (nx + 1) + i]); };
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            if (!inside(i, j)) continue;
            const uint32_t n00 = node(i, j), n10 = node(i + 1, j), n01 = node(i, j + 1), n11 = node(i + 1, j + 1);
            if (0.5 * (ys[j] + ys[j + 1]) >= mirrorY) {
                m.cells.insert(m.cells.end(), {n00, n10, n11, n00, n11, n01});
            } else {
                m.cells.insert(m.cells.end(), {n00, n10, n01, n10, n11, n01});
            }
        }
    auto edge = [&](uint32_t a, uint32_t b, double nxo, double nyo) {
        const double xm = 0.5 * (m.x[a] + m.x[b]), ym = 0.5 * (m.y[a] + m.y[b]);
        const int side = sideOf(xm, ym, nxo, nyo);
        if (side < 0 || side >= static_cast<int>(sideNames.size()))
            throw std::runtime_error("grid mesh: no side for a boundary edge");
        m.boundary.push_back({{a, b, 0}, side});
    };
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            if (!inside(i, j)) continue;
            if (!inside(i - 1, j)) edge(node(i, j + 1), node(i, j), -1.0, 0.0);
            if (!inside(i + 1, j)) edge(node(i + 1, j), node(i + 1, j + 1), 1.0, 0.0);
            if (!inside(i, j - 1)) edge(node(i, j), node(i + 1, j), 0.0, -1.0);
            if (!inside(i, j + 1)) edge(node(i + 1, j + 1), node(i, j + 1), 0.0, 1.0);
        }
    m.sideNames = sideNames;
    m.xmin = xs.front();
    m.xmax = xs.back();
    m.ymin = ys.front();
    m.ymax = ys.back();
    m.boxShaped = false;
    m.description = "graded grid " + std::to_string(nx) + " x " + std::to_string(ny) + " cells";
    return m;
}

Mesh makeIBeamMesh(const IBeamSpec& s) {
    const double L = s.length, h = s.height, b = s.width, tw = s.web, tf = s.flange;
    if (!(L > 0) || !(h > 0) || !(b > 0) || !(tw > 0) || !(tf > 0))
        throw std::runtime_error("ibeam: length, height, width, web and flange must be > 0");
    if (!(tw < b)) throw std::runtime_error("ibeam: the web must be thinner than the flange width");
    if (!(2.0 * tf < h)) throw std::runtime_error("ibeam: the two flanges must be thinner than the height");
    if (s.cellsAlong < 1 || s.cellsAcross < 1 || s.cellsThrough < 1)
        throw std::runtime_error("ibeam: cell counts must be >= 1");

    // Grid lines across (y) and up (z), on every face of the flanges and the web.
    const double cell = b / s.cellsAcross;
    auto count = [cell](double len, int minimum) {
        return std::max(minimum, static_cast<int>(std::lround(len / cell)));
    };
    auto segment = [](std::vector<double>& v, double a, double c, int n) {
        for (int k = v.empty() ? 0 : 1; k <= n; ++k) v.push_back(k == n ? c : a + (c - a) * k / n);
    };
    const double hw = h - 2.0 * tf, out = 0.5 * (b - tw);
    const int nOut = count(out, 1), nWeb = count(tw, s.cellsThrough), nFl = count(tf, s.cellsThrough),
              nH = count(hw, 1);
    std::vector<double> ys, zs;
    segment(ys, -0.5 * b, -0.5 * tw, nOut);
    segment(ys, -0.5 * tw, 0.5 * tw, nWeb);
    segment(ys, 0.5 * tw, 0.5 * b, nOut);
    segment(zs, -0.5 * h, -0.5 * h + tf, nFl);
    segment(zs, -0.5 * h + tf, 0.5 * h - tf, nH);
    segment(zs, 0.5 * h - tf, 0.5 * h, nFl);
    const int ny = static_cast<int>(ys.size()) - 1, nz = static_cast<int>(zs.size()) - 1, nx = s.cellsAlong;
    // Section cell (j, k) belongs to the beam if its centre lies in a flange or the web.
    auto solid = [&](int j, int k) {
        if (j < 0 || k < 0 || j >= ny || k >= nz) return false;
        const double yc = 0.5 * (ys[j] + ys[j + 1]), zc = 0.5 * (zs[k] + zs[k + 1]);
        return std::fabs(zc) > 0.5 * h - tf || std::fabs(yc) < 0.5 * tw;
    };
    std::vector<int> sec(static_cast<size_t>(ny + 1) * (nz + 1), -1);  // section node -> index in a plane
    int perPlane = 0;
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j <= ny; ++j)
            if (solid(j, k) || solid(j - 1, k) || solid(j, k - 1) || solid(j - 1, k - 1))
                sec[static_cast<size_t>(k) * (ny + 1) + j] = perPlane++;
    const uint64_t nodes = static_cast<uint64_t>(nx + 1) * perPlane;
    if (nodes > 20'000'000ull) throw std::runtime_error("ibeam: too many nodes");

    Mesh m;
    m.dim = 3;
    m.x.reserve(nodes);
    m.y.reserve(nodes);
    m.z.reserve(nodes);
    for (int i = 0; i <= nx; ++i)
        for (int k = 0; k <= nz; ++k)
            for (int j = 0; j <= ny; ++j) {
                if (sec[static_cast<size_t>(k) * (ny + 1) + j] < 0) continue;
                m.x.push_back(s.origin[0] + (i == nx ? L : L * i / nx));
                m.y.push_back(s.origin[1] + ys[j]);
                m.z.push_back(s.origin[2] + zs[k]);
            }
    auto id = [&](int i, int j, int k) {
        return static_cast<uint32_t>(static_cast<uint64_t>(i) * perPlane + sec[static_cast<size_t>(k) * (ny + 1) + j]);
    };

    int corner[6][4][3];
    kuhnCorners(corner);
    for (int i = 0; i < nx; ++i)
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j) {
                if (!solid(j, k)) continue;
                for (int p = 0; p < 6; ++p)
                    for (int v = 0; v < 4; ++v)
                        m.cells.push_back(id(i + corner[p][v][0], j + corner[p][v][1], k + corner[p][v][2]));
            }

    // Boundary: every cell face without a solid neighbour, as two triangles
    // cut along the same (low, low)-(high, high) diagonal as the tetrahedra.
    enum Side { Start, End, Top, Bottom, Surface };
    auto quad = [&m](uint32_t c00, uint32_t c10, uint32_t c01, uint32_t c11, int side) {
        m.boundary.push_back({{c00, c10, c11}, side});
        m.boundary.push_back({{c00, c11, c01}, side});
    };
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j) {
            if (!solid(j, k)) continue;
            quad(id(0, j, k), id(0, j + 1, k), id(0, j, k + 1), id(0, j + 1, k + 1), Start);
            quad(id(nx, j, k), id(nx, j + 1, k), id(nx, j, k + 1), id(nx, j + 1, k + 1), End);
        }
    for (int i = 0; i < nx; ++i)
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j) {
                if (!solid(j, k)) continue;
                if (!solid(j - 1, k)) quad(id(i, j, k), id(i + 1, j, k), id(i, j, k + 1), id(i + 1, j, k + 1), Surface);
                if (!solid(j + 1, k))
                    quad(id(i, j + 1, k), id(i + 1, j + 1, k), id(i, j + 1, k + 1), id(i + 1, j + 1, k + 1), Surface);
                if (!solid(j, k - 1))
                    quad(id(i, j, k), id(i + 1, j, k), id(i, j + 1, k), id(i + 1, j + 1, k), k == 0 ? Bottom : Surface);
                if (!solid(j, k + 1))
                    quad(id(i, j, k + 1), id(i + 1, j, k + 1), id(i, j + 1, k + 1), id(i + 1, j + 1, k + 1),
                         k + 1 == nz ? Top : Surface);
            }

    m.sideNames = {"start", "end", "top", "bottom", "surface"};
    m.sideAliases = {{"left", Start}, {"right", End}, {"xmin", Start}, {"xmax", End}, {"zmax", Top}, {"zmin", Bottom}};
    m.xmin = s.origin[0];
    m.xmax = s.origin[0] + L;
    m.ymin = s.origin[1] - 0.5 * b;
    m.ymax = s.origin[1] + 0.5 * b;
    m.zmin = s.origin[2] - 0.5 * h;
    m.zmax = s.origin[2] + 0.5 * h;
    m.boxShaped = false;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "I-beam %g x %g mm (web %g, flange %g mm), %g m: %d cells along x, %d in the section",
                  1e3 * h, 1e3 * b, 1e3 * tw, 1e3 * tf, L, nx, static_cast<int>(m.cells.size() / 24 / nx));
    m.description = buf;
    return m;
}

}  // namespace fc
