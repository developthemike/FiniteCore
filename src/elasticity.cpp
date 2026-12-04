#include "elasticity.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace fc {

namespace {

constexpr int kTetEdge[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};
constexpr int kTriEdge[3][2] = {{0, 1}, {1, 2}, {0, 2}};

// 4-point rule on the tetrahedron, exact for quadratics (weights 1/4 of the volume).
constexpr double kTetA = 0.5854101966249685, kTetB = 0.1381966011250105;
// 6-point rule on the triangle, exact for degree 4 (Dunavant); weights sum to 1.
constexpr double kTriL[6][3] = {{0.108103018168070, 0.445948490915965, 0.445948490915965},
                                {0.445948490915965, 0.108103018168070, 0.445948490915965},
                                {0.445948490915965, 0.445948490915965, 0.108103018168070},
                                {0.816847572980459, 0.091576213509771, 0.091576213509771},
                                {0.091576213509771, 0.816847572980459, 0.091576213509771},
                                {0.091576213509771, 0.091576213509771, 0.816847572980459}};
constexpr double kTriW[6] = {0.223381589678011, 0.223381589678011, 0.223381589678011,
                             0.109951743655322, 0.109951743655322, 0.109951743655322};

std::string fmt(const char* f, double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), f, v);
    return buf;
}

// Volume and barycentric-coordinate gradients of tetrahedron c.
double tetGradients(const Mesh& m, size_t c, double g[4][3]) {
    const uint32_t* nd = &m.cells[4 * c];
    double e[3][3];
    for (int k = 0; k < 3; ++k) {
        e[k][0] = m.x[nd[k + 1]] - m.x[nd[0]];
        e[k][1] = m.y[nd[k + 1]] - m.y[nd[0]];
        e[k][2] = m.z[nd[k + 1]] - m.z[nd[0]];
    }
    auto cross = [](const double* a, const double* b, double* r) {
        r[0] = a[1] * b[2] - a[2] * b[1];
        r[1] = a[2] * b[0] - a[0] * b[2];
        r[2] = a[0] * b[1] - a[1] * b[0];
    };
    double c23[3], c31[3], c12[3];
    cross(e[1], e[2], c23);
    cross(e[2], e[0], c31);
    cross(e[0], e[1], c12);
    const double det = e[0][0] * c23[0] + e[0][1] * c23[1] + e[0][2] * c23[2];
    if (!(det > 0)) return 0.0;
    for (int a = 0; a < 3; ++a) {
        g[1][a] = c23[a] / det;
        g[2][a] = c31[a] / det;
        g[3][a] = c12[a] / det;
        g[0][a] = -(g[1][a] + g[2][a] + g[3][a]);
    }
    return det / 6.0;
}

// Shape functions (and gradients) of the linear / quadratic tetrahedron at the barycentric point L.
void tetShape(int order, const double L[4], double N[10]) {
    if (order == 1) {
        for (int k = 0; k < 4; ++k) N[k] = L[k];
        return;
    }
    for (int k = 0; k < 4; ++k) N[k] = L[k] * (2.0 * L[k] - 1.0);
    for (int e = 0; e < 6; ++e) N[4 + e] = 4.0 * L[kTetEdge[e][0]] * L[kTetEdge[e][1]];
}

void tetShapeGradients(int order, const double L[4], const double g[4][3], double G[10][3]) {
    if (order == 1) {
        for (int k = 0; k < 4; ++k)
            for (int a = 0; a < 3; ++a) G[k][a] = g[k][a];
        return;
    }
    for (int k = 0; k < 4; ++k)
        for (int a = 0; a < 3; ++a) G[k][a] = (4.0 * L[k] - 1.0) * g[k][a];
    for (int e = 0; e < 6; ++e) {
        const int i = kTetEdge[e][0], j = kTetEdge[e][1];
        for (int a = 0; a < 3; ++a) G[4 + e][a] = 4.0 * (L[i] * g[j][a] + L[j] * g[i][a]);
    }
}

void triShape(int order, const double L[3], double N[6]) {
    if (order == 1) {
        for (int k = 0; k < 3; ++k) N[k] = L[k];
        return;
    }
    for (int k = 0; k < 3; ++k) N[k] = L[k] * (2.0 * L[k] - 1.0);
    for (int e = 0; e < 3; ++e) N[3 + e] = 4.0 * L[kTriEdge[e][0]] * L[kTriEdge[e][1]];
}

// Area and unit normal of a boundary triangle (orientation as given).
double triangleNormal(const Mesh& m, const Mesh::Face& f, double* n) {
    const double ax = m.x[f.n[1]] - m.x[f.n[0]], ay = m.y[f.n[1]] - m.y[f.n[0]], az = m.z[f.n[1]] - m.z[f.n[0]];
    const double bx = m.x[f.n[2]] - m.x[f.n[0]], by = m.y[f.n[2]] - m.y[f.n[0]], bz = m.z[f.n[2]] - m.z[f.n[0]];
    n[0] = ay * bz - az * by;
    n[1] = az * bx - ax * bz;
    n[2] = ax * by - ay * bx;
    const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (len > 0)
        for (int a = 0; a < 3; ++a) n[a] /= len;
    return 0.5 * len;
}

// For every boundary facet the vertex of its tetrahedron that is not on the
// facet (the inside), so normals can be turned outwards.
std::vector<uint32_t> insideVertices(const Mesh& m) {
    struct Key {
        uint32_t v[3];
        uint32_t opposite;
        bool operator<(const Key& o) const {
            return std::lexicographical_compare(v, v + 3, o.v, o.v + 3);
        }
    };
    const size_t nc = m.numCells();
    std::vector<Key> keys;
    keys.reserve(nc * 4);
    for (size_t c = 0; c < nc; ++c) {
        const uint32_t* nd = &m.cells[4 * c];
        for (int k = 0; k < 4; ++k) {
            Key key{};
            int j = 0;
            for (int i = 0; i < 4; ++i)
                if (i != k) key.v[j++] = nd[i];
            std::sort(key.v, key.v + 3);
            key.opposite = nd[k];
            keys.push_back(key);
        }
    }
    std::sort(keys.begin(), keys.end());
    std::vector<uint32_t> out(m.boundary.size());
    for (size_t fi = 0; fi < m.boundary.size(); ++fi) {
        Key key{{m.boundary[fi].n[0], m.boundary[fi].n[1], m.boundary[fi].n[2]}, 0};
        std::sort(key.v, key.v + 3);
        auto it = std::lower_bound(keys.begin(), keys.end(), key);
        if (it == keys.end() || !std::equal(key.v, key.v + 3, it->v))
            throw std::runtime_error("boundary facet " + std::to_string(fi) + " is not a face of any element");
        out[fi] = it->opposite;
    }
    return out;
}

}  // namespace

ElementNodes buildElementNodes(const Mesh& m, int order) {
    if (m.dim != 3) throw std::runtime_error("elasticity needs a 3D tetrahedral mesh");
    ElementNodes en;
    en.order = order;
    en.numVertices = m.numNodes();
    en.x = m.x;
    en.y = m.y;
    en.z = m.z;
    const size_t nc = m.numCells();
    if (order == 1) {
        en.numNodes = en.numVertices;
        en.perCell = 4;
        en.perFace = 3;
        en.cell = m.cells;
        en.face.reserve(m.boundary.size() * 3);
        for (const Mesh::Face& f : m.boundary) en.face.insert(en.face.end(), {f.n[0], f.n[1], f.n[2]});
        return en;
    }
    en.perCell = 10;
    en.perFace = 6;
    auto key = [](uint32_t a, uint32_t b) {
        return a < b ? (static_cast<uint64_t>(a) << 32) | b : (static_cast<uint64_t>(b) << 32) | a;
    };
    std::vector<uint64_t> edges;
    edges.reserve(nc * 6);
    for (size_t c = 0; c < nc; ++c)
        for (const auto& e : kTetEdge) edges.push_back(key(m.cells[4 * c + e[0]], m.cells[4 * c + e[1]]));
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    en.numNodes = en.numVertices + edges.size();
    if (en.numNodes * 3 > 0xffffffffull) throw std::runtime_error("elasticity: too many unknowns");
    auto edgeNode = [&](uint32_t a, uint32_t b) {
        const auto it = std::lower_bound(edges.begin(), edges.end(), key(a, b));
        return static_cast<uint32_t>(en.numVertices + static_cast<size_t>(it - edges.begin()));
    };
    en.edgeEnds.reserve(2 * edges.size());
    for (uint64_t e : edges) {
        const uint32_t a = static_cast<uint32_t>(e >> 32), b = static_cast<uint32_t>(e & 0xffffffffu);
        en.edgeEnds.push_back(a);
        en.edgeEnds.push_back(b);
        en.x.push_back(0.5 * (m.x[a] + m.x[b]));
        en.y.push_back(0.5 * (m.y[a] + m.y[b]));
        en.z.push_back(0.5 * (m.z[a] + m.z[b]));
    }
    en.cell.resize(nc * 10);
    FC_OMP(parallel for schedule(static))
    for (int64_t c = 0; c < static_cast<int64_t>(nc); ++c) {
        const uint32_t* v = &m.cells[4 * c];
        uint32_t* out = &en.cell[10 * c];
        for (int k = 0; k < 4; ++k) out[k] = v[k];
        for (int e = 0; e < 6; ++e) out[4 + e] = edgeNode(v[kTetEdge[e][0]], v[kTetEdge[e][1]]);
    }
    en.face.reserve(m.boundary.size() * 6);
    for (const Mesh::Face& f : m.boundary) {
        for (int k = 0; k < 3; ++k) en.face.push_back(f.n[k]);
        for (const auto& e : kTriEdge) en.face.push_back(edgeNode(f.n[e[0]], f.n[e[1]]));
    }
    return en;
}

ElasticModel assembleElastic(const ProblemDef& p, const Mesh& m) {
    ElasticModel em;
    em.nodes = buildElementNodes(m, p.mesh.order);
    const ElementNodes& en = em.nodes;
    const int order = en.order, npc = en.perCell, npf = en.perFace;
    const size_t nc = m.numCells(), nn = en.numNodes, n = 3 * nn;
    em.n = n;
    em.loads.numNodes = n;

    // ---- materials: Lame parameters per element (region test at the centroid) ----
    em.lambda.resize(nc);
    em.mu.resize(nc);
    em.volume.resize(nc);
    std::vector<double> rho(nc);
    std::vector<size_t> matCount(p.materials.size() + 1, 0);
    for (size_t c = 0; c < nc; ++c) {
        double g[4][3];
        em.volume[c] = tetGradients(m, c, g);
        if (!(em.volume[c] > 0)) throw std::runtime_error("element " + std::to_string(c) + " is degenerate or inverted");
        double cen[3] = {0, 0, 0};
        for (int k = 0; k < 4; ++k) {
            cen[0] += 0.25 * m.x[m.cells[4 * c + k]];
            cen[1] += 0.25 * m.y[m.cells[4 * c + k]];
            cen[2] += 0.25 * m.z[m.cells[4 * c + k]];
        }
        const MaterialDef* mat = &p.baseMaterial;
        size_t mi = 0;
        for (size_t k = 0; k < p.materials.size(); ++k)
            if (p.materials[k].region.contains(cen[0], cen[1], cen[2])) {
                mat = &p.materials[k];
                mi = k + 1;
            }
        ++matCount[mi];
        const double E = mat->youngs, nu = mat->poisson;
        em.lambda[c] = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        em.mu[c] = E / (2.0 * (1.0 + nu));
        rho[c] = mat->density;
        em.totalVolume += em.volume[c];
        em.totalMass += rho[c] * em.volume[c];
    }
    auto describe = [](const MaterialDef& md) {
        return "E=" + fmt("%g", md.youngs / 1e9) + " GPa nu=" + fmt("%g", md.poisson) +
               (md.density > 0 ? " rho=" + fmt("%g", md.density) : std::string());
    };
    em.notes.push_back("material base: " + describe(p.baseMaterial) + "  " + std::to_string(matCount[0]) + " elements");
    for (size_t k = 0; k < p.materials.size(); ++k) {
        em.notes.push_back("material " + p.materials[k].name + ": " + describe(p.materials[k]) + "  " +
                           p.materials[k].region.describe() + "  " + std::to_string(matCount[k + 1]) + " elements");
        if (matCount[k + 1] == 0)
            em.warnings.push_back("material " + p.materials[k].name + " covers no element centroids (region too small?)");
    }

    // ---- sparsity: node-level neighbour lists, three unknowns per node ----
    // Row 3a+i holds, for every neighbour b of a (sorted), the columns 3b, 3b+1, 3b+2.
    std::vector<uint64_t> nodePtr(nn + 1, 0);
    std::vector<uint32_t> nodeCol;
    {
        std::vector<uint32_t> cellPtr(nn + 1, 0), nodeCells(nc * npc);
        for (uint32_t v : en.cell) cellPtr[v + 1]++;
        for (size_t i = 0; i < nn; ++i) cellPtr[i + 1] += cellPtr[i];
        std::vector<uint32_t> fill(cellPtr.begin(), cellPtr.end() - 1);
        for (size_t c = 0; c < nc; ++c)
            for (int k = 0; k < npc; ++k) nodeCells[fill[en.cell[c * npc + k]]++] = static_cast<uint32_t>(c);
        std::vector<std::vector<uint32_t>> rows(nn);
        FC_OMP(parallel for schedule(dynamic, 1024))
        for (int64_t a = 0; a < static_cast<int64_t>(nn); ++a) {
            std::vector<uint32_t>& row = rows[a];
            if (cellPtr[a + 1] == cellPtr[a]) continue;
            for (uint32_t k = cellPtr[a]; k < cellPtr[a + 1]; ++k)
                for (int v = 0; v < npc; ++v) row.push_back(en.cell[static_cast<size_t>(nodeCells[k]) * npc + v]);
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
        }
        for (size_t a = 0; a < nn; ++a) {
            if (rows[a].empty()) throw std::runtime_error("node " + std::to_string(a) + " belongs to no element");
            nodePtr[a + 1] = nodePtr[a] + rows[a].size();
        }
        nodeCol.reserve(nodePtr[nn]);
        for (auto& r : rows) nodeCol.insert(nodeCol.end(), r.begin(), r.end());
    }
    CsrMatrix& K = em.K;
    K.rows = K.cols = n;
    K.ptr.resize(n + 1);
    K.col.resize(9 * nodePtr[nn]);
    K.val.assign(9 * nodePtr[nn], 0.0);
    for (size_t a = 0; a < nn; ++a) {
        const uint64_t deg = nodePtr[a + 1] - nodePtr[a];
        for (int i = 0; i < 3; ++i) {
            const uint64_t start = 9 * nodePtr[a] + 3 * deg * i;
            K.ptr[3 * a + i] = start;
            for (uint64_t q = 0; q < deg; ++q)
                for (int j = 0; j < 3; ++j) K.col[start + 3 * q + j] = 3 * nodeCol[nodePtr[a] + q] + j;
        }
    }
    K.ptr[n] = K.col.size();

    // ---- stiffness: K_(a,i)(b,j) = int lambda dNa/dxi dNb/dxj + mu dNa/dxj dNb/dxi + mu delta_ij gradNa.gradNb ----
    // Element matrices (and where they go) are computed in parallel, chunk by
    // chunk, and added in element order, so the sums do not depend on threads.
    {
        constexpr size_t kChunk = 2048;
        const int ndof = 3 * npc;
        std::vector<double> keChunk(kChunk * ndof * ndof);
        std::vector<uint64_t> offChunk(kChunk * npc * npc), degChunk(kChunk * npc);
        for (size_t c0 = 0; c0 < nc; c0 += kChunk) {
            const size_t c1 = std::min(nc, c0 + kChunk);
            FC_OMP(parallel for schedule(dynamic, 64))
            for (int64_t ci = static_cast<int64_t>(c0); ci < static_cast<int64_t>(c1); ++ci) {
                const size_t c = static_cast<size_t>(ci), slot = c - c0;
                double g[4][3];
                const double vol = tetGradients(m, c, g);
                const uint32_t* cn = &en.cell[c * npc];
                double* Ke = &keChunk[slot * ndof * ndof];
                std::fill(Ke, Ke + ndof * ndof, 0.0);
                const int nq = order == 2 ? 4 : 1;
                for (int q = 0; q < nq; ++q) {
                    double L[4] = {kTetB, kTetB, kTetB, kTetB};
                    if (order == 2) L[q] = kTetA;
                    double G[10][3];
                    tetShapeGradients(order, L, g, G);
                    const double w = vol / nq, lam = em.lambda[c] * w, mu = em.mu[c] * w;
                    for (int A = 0; A < npc; ++A)
                        for (int B = 0; B < npc; ++B) {
                            const double gg = G[A][0] * G[B][0] + G[A][1] * G[B][1] + G[A][2] * G[B][2];
                            for (int i = 0; i < 3; ++i)
                                for (int j = 0; j < 3; ++j)
                                    Ke[(3 * A + i) * ndof + 3 * B + j] +=
                                        lam * G[A][i] * G[B][j] + mu * G[A][j] * G[B][i] + (i == j ? mu * gg : 0.0);
                        }
                }
                for (int A = 0; A < npc; ++A) {
                    const uint32_t a = cn[A];
                    const auto first = nodeCol.begin() + static_cast<std::ptrdiff_t>(nodePtr[a]);
                    const auto last = nodeCol.begin() + static_cast<std::ptrdiff_t>(nodePtr[a + 1]);
                    degChunk[slot * npc + A] = nodePtr[a + 1] - nodePtr[a];
                    for (int B = 0; B < npc; ++B)
                        offChunk[(slot * npc + A) * npc + B] =
                            9 * nodePtr[a] + 3 * static_cast<uint64_t>(std::lower_bound(first, last, cn[B]) - first);
                }
            }
            for (size_t c = c0; c < c1; ++c) {
                const size_t slot = c - c0;
                const double* Ke = &keChunk[slot * ndof * ndof];
                for (int A = 0; A < npc; ++A) {
                    const uint64_t deg = degChunk[slot * npc + A];
                    for (int B = 0; B < npc; ++B) {
                        const uint64_t off = offChunk[(slot * npc + A) * npc + B];
                        for (int i = 0; i < 3; ++i)
                            for (int j = 0; j < 3; ++j) K.val[off + 3 * deg * i + j] += Ke[(3 * A + i) * ndof + 3 * B + j];
                    }
                }
            }
        }
    }

    // ---- boundary facets: every [boundary.*] section acts on all the facets it
    // selects; supports combine per component (a later section overrides only
    // the components it prescribes) and loads add up ----
    const size_t nb = p.boundaries.size();
    std::vector<std::vector<bool>> sideMask(nb, std::vector<bool>(m.sideNames.size(), false));
    for (size_t bi = 0; bi < nb; ++bi)
        for (const std::string& side : p.boundaries[bi].sides) {
            if (side == "all") {
                std::fill(sideMask[bi].begin(), sideMask[bi].end(), true);
                continue;
            }
            const int si = m.sideIndex(side);
            if (si < 0)
                throw std::runtime_error("[boundary." + p.boundaries[bi].name + "] unknown side '" + side +
                                         "' (known: " + m.sideList() + ")");
            sideMask[bi][si] = true;
        }
    const size_t nf = m.boundary.size();
    std::vector<std::vector<uint8_t>> selected(nb, std::vector<uint8_t>(nf, 0));
    std::vector<double> faceArea(nf), faceNormal(3 * nf);
    std::vector<size_t> bcFaces(nb, 0);
    std::vector<double> bcArea(nb, 0.0);
    for (size_t fi = 0; fi < nf; ++fi) {
        const Mesh::Face& f = m.boundary[fi];
        faceArea[fi] = triangleNormal(m, f, &faceNormal[3 * fi]);
        const double cx = (m.x[f.n[0]] + m.x[f.n[1]] + m.x[f.n[2]]) / 3.0;
        const double cy = (m.y[f.n[0]] + m.y[f.n[1]] + m.y[f.n[2]]) / 3.0;
        const double cz = (m.z[f.n[0]] + m.z[f.n[1]] + m.z[f.n[2]]) / 3.0;
        for (size_t bi = 0; bi < nb; ++bi) {
            if (!sideMask[bi][f.side]) continue;
            if (p.boundaries[bi].where.valid() && p.boundaries[bi].where.eval(cx, cy, cz, 0.0) == 0.0) continue;
            selected[bi][fi] = 1;
            bcFaces[bi]++;
            bcArea[bi] += faceArea[fi];
        }
    }
    bool needNormals = false;
    for (const BoundaryDef& bd : p.boundaries) needNormals |= bd.support == SupportType::Pressure;
    if (needNormals) {  // turn the normals of all facets outwards
        const std::vector<uint32_t> inside = insideVertices(m);
        for (size_t fi = 0; fi < nf; ++fi) {
            const uint32_t a = m.boundary[fi].n[0], o = inside[fi];
            const double d = (m.x[o] - m.x[a]) * faceNormal[3 * fi] + (m.y[o] - m.y[a]) * faceNormal[3 * fi + 1] +
                             (m.z[o] - m.z[a]) * faceNormal[3 * fi + 2];
            if (d > 0)
                for (int k = 0; k < 3; ++k) faceNormal[3 * fi + k] = -faceNormal[3 * fi + k];
        }
    }

    // ---- loads: F(t) as weighted expression terms -----------------------------------
    // A term whose expression does not depend on position gets one entry per
    // unknown (weights summed); otherwise one entry per quadrature point.
    std::vector<double> acc(n, 0.0);
    std::vector<uint8_t> isTouched(n, 0);
    std::vector<uint32_t> touched;
    auto addEntry = [&](LoadModel::Term& term, uint32_t dof, double w, double x, double y, double z) {
        if (w == 0.0) return;
        if (term.expr.usesSpace()) {
            term.push(dof, w, x, y, z);
            return;
        }
        if (!isTouched[dof]) {
            isTouched[dof] = 1;
            touched.push_back(dof);
        }
        acc[dof] += w;
    };
    auto finishTerm = [&](LoadModel::Term& term) {
        std::sort(touched.begin(), touched.end());
        for (uint32_t dof : touched) {
            if (acc[dof] != 0.0) term.push(dof, acc[dof], 0.0, 0.0, 0.0);
            acc[dof] = 0.0;
            isTouched[dof] = 0;
        }
        touched.clear();
        if (!term.node.empty()) em.loads.add(std::move(term));
    };
    // Facet integrals int N_a s(x) dA: weight per (facet node, quadrature point).
    auto facetLoad = [&](size_t bi, const Expr& expr, int component, double scale, const std::string& label) {
        LoadModel::Term term;
        term.label = label;
        term.expr = expr;
        const double* nrm = nullptr;
        for (size_t fi = 0; fi < nf; ++fi) {
            if (!selected[bi][fi]) continue;
            const Mesh::Face& f = m.boundary[fi];
            const uint32_t* fnodes = &en.face[fi * npf];
            nrm = &faceNormal[3 * fi];
            for (int q = 0; q < 6; ++q) {
                double N[6];
                triShape(order, kTriL[q], N);
                double x = 0, y = 0, z = 0;
                for (int k = 0; k < 3; ++k) {
                    x += kTriL[q][k] * m.x[f.n[k]];
                    y += kTriL[q][k] * m.y[f.n[k]];
                    z += kTriL[q][k] * m.z[f.n[k]];
                }
                const double wq = kTriW[q] * faceArea[fi] * scale;
                for (int a = 0; a < npf; ++a) {
                    if (component >= 0) {
                        addEntry(term, 3 * fnodes[a] + component, wq * N[a], x, y, z);
                    } else {  // pressure: along the inward normal
                        for (int c = 0; c < 3; ++c) addEntry(term, 3 * fnodes[a] + c, -wq * N[a] * nrm[c], x, y, z);
                    }
                }
            }
        }
        finishTerm(term);
    };
    const char* axisName[3] = {"x", "y", "z"};
    for (size_t bi = 0; bi < nb; ++bi) {
        const BoundaryDef& bd = p.boundaries[bi];
        const std::string label = "boundary " + bd.name;
        switch (bd.support) {
            case SupportType::Pressure: facetLoad(bi, bd.pressure, -1, 1.0, label); break;
            case SupportType::Traction:
                for (int c = 0; c < 3; ++c) facetLoad(bi, bd.vec[c], c, 1.0, label + " " + axisName[c]);
                break;
            case SupportType::Force:  // a total force: traction F / area
                if (bcArea[bi] > 0)
                    for (int c = 0; c < 3; ++c) facetLoad(bi, bd.vec[c], c, 1.0 / bcArea[bi], label + " " + axisName[c]);
                break;
            default: break;
        }
    }
    if (p.hasGravity) {  // body force rho g: int N_a dV per element
        for (int c = 0; c < 3; ++c) {
            LoadModel::Term term;
            term.label = std::string("gravity ") + axisName[c];
            term.expr = p.gravity[c];
            for (size_t cell = 0; cell < nc; ++cell) {
                if (!(rho[cell] > 0)) continue;
                const uint32_t* cn = &en.cell[cell * npc];
                double w[10] = {};
                for (int q = 0; q < 4; ++q) {
                    double L[4] = {kTetB, kTetB, kTetB, kTetB}, N[10];
                    L[q] = kTetA;
                    tetShape(order, L, N);
                    for (int a = 0; a < npc; ++a) w[a] += 0.25 * N[a];
                }
                for (int a = 0; a < npc; ++a) addEntry(term, 3 * cn[a] + c, rho[cell] * em.volume[cell] * w[a], 0, 0, 0);
            }
            finishTerm(term);
        }
        em.notes.push_back("gravity: g = (" + p.gravity[0].text() + ", " + p.gravity[1].text() + ", " +
                           p.gravity[2].text() + ") m/s^2 on " + fmt("%.4g", em.totalMass) + " kg");
    }

    // ---- prescribed displacements: every node of the selected facets, per component the last section wins ----
    std::vector<int> dofBc(n, -1);
    std::vector<size_t> bcNodes(nb, 0);
    std::vector<int> nodeSeen(nn, -1);
    for (size_t bi = 0; bi < nb; ++bi) {
        const BoundaryDef& bd = p.boundaries[bi];
        if (bd.support != SupportType::Fixed && bd.support != SupportType::Displacement) continue;
        for (size_t fi = 0; fi < nf; ++fi) {
            if (!selected[bi][fi]) continue;
            for (int a = 0; a < npf; ++a) {
                const uint32_t node = en.face[fi * npf + a];
                if (bd.nodes.valid() && bd.nodes.eval(en.x[node], en.y[node], en.z[node], 0.0) == 0.0) continue;
                if (nodeSeen[node] != static_cast<int>(bi)) {
                    nodeSeen[node] = static_cast<int>(bi);
                    ++bcNodes[bi];
                }
                for (int c = 0; c < 3; ++c)
                    if (bd.support == SupportType::Fixed || bd.u[c].valid())
                        dofBc[3 * static_cast<size_t>(node) + c] = static_cast<int>(bi);
            }
        }
    }
    em.fixed.assign(n, 0);
    std::vector<int> prescribedIndex(n, -1);
    for (size_t d = 0; d < n; ++d) {
        if (dofBc[d] < 0) continue;
        const BoundaryDef& bd = p.boundaries[dofBc[d]];
        ElasticModel::Prescribed pr{static_cast<uint32_t>(d), dofBc[d], Expr()};
        if (bd.support == SupportType::Displacement) {
            pr.value = bd.u[d % 3];
            const bool zero = !pr.value.usesSpace() && !pr.value.usesT() && pr.value.eval(0, 0, 0, 0) == 0.0;
            if (!zero) em.prescribedNonzero = true;
        }
        em.fixed[d] = 1;
        prescribedIndex[d] = static_cast<int>(em.prescribed.size());
        em.prescribed.push_back(pr);
    }
    // Reaction rows (the original K) before the elimination.
    CsrMatrix& RR = em.reactionRows;
    RR.rows = em.prescribed.size();
    RR.cols = n;
    RR.ptr.assign(RR.rows + 1, 0);
    for (size_t k = 0; k < em.prescribed.size(); ++k) {
        const uint32_t d = em.prescribed[k].dof;
        for (uint64_t q = K.ptr[d]; q < K.ptr[d + 1]; ++q) {
            RR.col.push_back(K.col[q]);
            RR.val.push_back(K.val[q]);
        }
        RR.ptr[k + 1] = RR.col.size();
    }
    // Symmetric elimination: identity rows and columns for prescribed unknowns.
    for (size_t i = 0; i < n; ++i) {
        for (uint64_t q = K.ptr[i]; q < K.ptr[i + 1]; ++q) {
            const uint32_t j = K.col[q];
            if (em.fixed[i]) {
                K.val[q] = j == i ? 1.0 : 0.0;
            } else if (em.fixed[j]) {
                if (K.val[q] != 0.0)
                    em.couplings.push_back({static_cast<uint32_t>(i), static_cast<uint32_t>(prescribedIndex[j]), K.val[q]});
                K.val[q] = 0.0;
            }
        }
    }

    // ---- near-null space: rigid-body modes about the centre of the mesh ----
    {
        const double cx = 0.5 * (m.xmin + m.xmax), cy = 0.5 * (m.ymin + m.ymax), cz = 0.5 * (m.zmin + m.zmax);
        const double s = std::max({m.xmax - m.xmin, m.ymax - m.ymin, m.zmax - m.zmin, 1e-30});
        em.nullspace.assign(n * 6, 0.0);
        for (size_t a = 0; a < nn; ++a) {
            const double dx = (en.x[a] - cx) / s, dy = (en.y[a] - cy) / s, dz = (en.z[a] - cz) / s;
            double* bx = &em.nullspace[(3 * a) * 6];
            double* by = &em.nullspace[(3 * a + 1) * 6];
            double* bz = &em.nullspace[(3 * a + 2) * 6];
            bx[0] = by[1] = bz[2] = 1.0;  // translations
            by[3] = -dz;                  // rotation about x
            bz[3] = dy;
            bx[4] = dz;  // about y
            bz[4] = -dx;
            bx[5] = -dy;  // about z
            by[5] = dx;
            for (int c = 0; c < 3; ++c)
                if (em.fixed[3 * a + c]) std::fill(&em.nullspace[(3 * a + c) * 6], &em.nullspace[(3 * a + c) * 6] + 6, 0.0);
        }
    }

    // ---- summary of the boundary conditions ----
    size_t constrained[3] = {0, 0, 0};
    for (const auto& pr : em.prescribed) constrained[pr.dof % 3]++;
    const char* facetWord = " faces";
    for (size_t bi = 0; bi < nb; ++bi) {
        const BoundaryDef& bd = p.boundaries[bi];
        std::string detail;
        switch (bd.support) {
            case SupportType::Displacement:
                for (int c = 0; c < 3; ++c)
                    if (bd.u[c].valid())
                        detail += std::string(detail.empty() ? " " : ", ") + "u" + axisName[c] + "=" + bd.u[c].text();
                break;
            case SupportType::Pressure: detail = " p=" + bd.pressure.text() + " Pa"; break;
            case SupportType::Traction:
                detail = " t=(" + bd.vec[0].text() + ", " + bd.vec[1].text() + ", " + bd.vec[2].text() + ") Pa";
                break;
            case SupportType::Force:
                detail = " F=(" + bd.vec[0].text() + ", " + bd.vec[1].text() + ", " + bd.vec[2].text() + ") N";
                break;
            default: break;
        }
        const bool support = bd.support == SupportType::Fixed || bd.support == SupportType::Displacement;
        if (bd.nodes.valid()) detail += "  at nodes where " + bd.nodes.text();
        em.notes.push_back("boundary " + bd.name + ": " + supportTypeName(bd.support) + detail + "  (" +
                           std::to_string(bcFaces[bi]) + facetWord + ", " + fmt("%.4g", bcArea[bi]) + " m^2" +
                           (support ? ", " + std::to_string(bcNodes[bi]) + " nodes)" : ")"));
        if (bcFaces[bi] == 0) em.warnings.push_back("boundary " + bd.name + " matches no boundary faces");
        else if (support && bcNodes[bi] == 0)
            em.warnings.push_back("boundary " + bd.name + " holds no nodes (check nodes =)");
    }
    if (em.prescribed.empty())
        throw std::runtime_error("no displacement is prescribed anywhere: the body is free to fly away (add a "
                                 "[boundary.*] with type = fixed or displacement)");
    if (constrained[0] == 0 || constrained[1] == 0 || constrained[2] == 0)
        throw std::runtime_error("no support holds the body along " + std::string(constrained[0] == 0 ? "x " : "") +
                                 (constrained[1] == 0 ? "y " : "") + (constrained[2] == 0 ? "z " : "") +
                                 "- it could slide freely, so there is no static equilibrium (prescribe that "
                                 "displacement somewhere, e.g. on a single line with nodes = ...)");
    return em;
}

Amg::FirstLevel linearElementLevel(const ElasticModel& em) {
    const ElementNodes& en = em.nodes;
    const size_t nv = en.numVertices, nc = 3 * nv;
    Amg::FirstLevel fl;
    fl.blockSize = 3;
    fl.fixed.assign(em.fixed.begin(), em.fixed.begin() + static_cast<std::ptrdiff_t>(nc));
    fl.nullspace.assign(em.nullspace.begin(), em.nullspace.begin() + static_cast<std::ptrdiff_t>(nc * 6));
    CsrMatrix& P = fl.P;
    P.rows = em.n;
    P.cols = nc;
    P.ptr.assign(em.n + 1, 0);
    for (size_t node = 0; node < en.numNodes; ++node)
        for (int c = 0; c < 3; ++c) {
            const size_t row = 3 * node + c;
            if (!em.fixed[row]) {
                if (node < nv) {
                    P.col.push_back(static_cast<uint32_t>(row));
                    P.val.push_back(1.0);
                } else {
                    uint32_t ends[2] = {en.edgeEnds[2 * (node - nv)], en.edgeEnds[2 * (node - nv) + 1]};
                    if (ends[0] > ends[1]) std::swap(ends[0], ends[1]);
                    for (uint32_t v : ends) {
                        const size_t col = 3 * static_cast<size_t>(v) + c;
                        if (em.fixed[col]) continue;
                        P.col.push_back(static_cast<uint32_t>(col));
                        P.val.push_back(0.5);
                    }
                }
            }
            P.ptr[row + 1] = P.col.size();
        }
    return fl;
}

void ElasticModel::rightHandSide(double t, std::vector<double>& b, std::vector<double>& ud) const {
    loads.evaluate(t, b);
    ud.resize(prescribed.size());
    for (size_t k = 0; k < prescribed.size(); ++k) {
        const Prescribed& pr = prescribed[k];
        const uint32_t node = pr.dof / 3;
        ud[k] = pr.value.valid() ? pr.value.eval(nodes.x[node], nodes.y[node], nodes.z[node], t) : 0.0;
    }
    if (prescribedNonzero)
        for (const Coupling& c : couplings) b[c.row] -= c.value * ud[c.index];
    for (size_t k = 0; k < prescribed.size(); ++k) b[prescribed[k].dof] = ud[k];
}

std::vector<std::array<double, 3>> ElasticModel::reactions(const std::vector<double>& u, const std::vector<double>& F,
                                                           size_t numBoundaries) const {
    std::vector<std::array<double, 3>> out(numBoundaries, {0.0, 0.0, 0.0});
    for (size_t k = 0; k < prescribed.size(); ++k) {
        const uint32_t d = prescribed[k].dof;
        double r = -F[d];
        for (uint64_t q = reactionRows.ptr[k]; q < reactionRows.ptr[k + 1]; ++q)
            r += reactionRows.val[q] * u[reactionRows.col[q]];
        out[prescribed[k].boundary][d % 3] += r;
    }
    return out;
}

double vonMises(const double* s) {
    const double a = s[0] - s[1], b = s[1] - s[2], c = s[2] - s[0];
    return std::sqrt(0.5 * (a * a + b * b + c * c) + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
}

void vertexStresses(const ElasticModel& em, const Mesh& m, const std::vector<double>& u, std::vector<double>& sigma) {
    const ElementNodes& en = em.nodes;
    const size_t nc = m.numCells(), nv = en.numVertices;
    const int npc = en.perCell;
    // Element stress at each of its four vertices (linear in a P2 element, constant in P1).
    std::vector<double> local(nc * 4 * 6);
    FC_OMP(parallel for schedule(static))
    for (int64_t c = 0; c < static_cast<int64_t>(nc); ++c) {
        double g[4][3];
        tetGradients(m, c, g);
        const uint32_t* cn = &en.cell[c * npc];
        for (int v = 0; v < 4; ++v) {
            double L[4] = {0, 0, 0, 0};
            L[v] = 1.0;
            double G[10][3];
            tetShapeGradients(en.order, L, g, G);
            double du[3][3] = {};  // du[i][j] = d u_i / d x_j
            for (int a = 0; a < npc; ++a)
                for (int i = 0; i < 3; ++i) {
                    const double ua = u[3 * static_cast<size_t>(cn[a]) + i];
                    for (int j = 0; j < 3; ++j) du[i][j] += ua * G[a][j];
                }
            const double tr = du[0][0] + du[1][1] + du[2][2];
            const double lam = em.lambda[c], mu = em.mu[c];
            double* s = &local[(4 * c + v) * 6];
            s[0] = lam * tr + 2.0 * mu * du[0][0];
            s[1] = lam * tr + 2.0 * mu * du[1][1];
            s[2] = lam * tr + 2.0 * mu * du[2][2];
            s[3] = mu * (du[0][1] + du[1][0]);
            s[4] = mu * (du[1][2] + du[2][1]);
            s[5] = mu * (du[0][2] + du[2][0]);
        }
    }
    sigma.assign(nv * 6, 0.0);
    std::vector<double> weight(nv, 0.0);
    for (size_t c = 0; c < nc; ++c)
        for (int v = 0; v < 4; ++v) {
            const uint32_t node = m.cells[4 * c + v];
            const double w = em.volume[c];
            weight[node] += w;
            for (int k = 0; k < 6; ++k) sigma[node * 6 + k] += w * local[(4 * c + v) * 6 + k];
        }
    for (size_t i = 0; i < nv; ++i)
        if (weight[i] > 0)
            for (int k = 0; k < 6; ++k) sigma[i * 6 + k] /= weight[i];
}

bool locatePoint(const Mesh& m, double px, double py, double pz, PointSampler& s) {
    const double eps = -1e-9;
    for (size_t c = 0; c < m.numCells(); ++c) {
        double g[4][3];
        if (!(tetGradients(m, c, g) > 0)) continue;
        const uint32_t n0 = m.cells[4 * c];
        const double q[3] = {px - m.x[n0], py - m.y[n0], pz - m.z[n0]};
        double L[4];
        for (int k = 1; k < 4; ++k) L[k] = g[k][0] * q[0] + g[k][1] * q[1] + g[k][2] * q[2];
        L[0] = 1.0 - L[1] - L[2] - L[3];
        if (L[0] >= eps && L[1] >= eps && L[2] >= eps && L[3] >= eps) {
            s.cell = static_cast<uint32_t>(c);
            std::copy(L, L + 4, s.lambda);
            return true;
        }
    }
    return false;
}

void sampleDisplacement(const ElasticModel& em, const PointSampler& s, const std::vector<double>& u, double* out) {
    double N[10];
    tetShape(em.nodes.order, s.lambda, N);
    const uint32_t* cn = &em.nodes.cell[static_cast<size_t>(s.cell) * em.nodes.perCell];
    out[0] = out[1] = out[2] = 0.0;
    for (int a = 0; a < em.nodes.perCell; ++a)
        for (int c = 0; c < 3; ++c) out[c] += N[a] * u[3 * static_cast<size_t>(cn[a]) + c];
}

}  // namespace fc
