#pragma once

#include <array>
#include <string>
#include <vector>

#include "amg.h"
#include "fem.h"
#include "mesh.h"
#include "problem.h"
#include "sparse.h"

namespace fc {

// Nodes of linear (P1) or quadratic (P2) tetrahedra on a P1 mesh. The mesh
// vertices keep their indices; P2 adds one node per edge (at its midpoint)
// after them, so the first numVertices nodes are always the mesh nodes.
struct ElementNodes {
    int order = 1;
    size_t numVertices = 0, numNodes = 0;
    int perCell = 4, perFace = 3;
    std::vector<uint32_t> cell;  // per tetrahedron: vertices 0-3, then edges 01 12 02 03 13 23
    std::vector<uint32_t> face;  // per boundary facet: vertices 0-2, then edges 01 12 02
    std::vector<uint32_t> edgeEnds;  // P2: the two vertices of each edge node (node numVertices + i)
    std::vector<double> x, y, z;
};
ElementNodes buildElementNodes(const Mesh& m, int order);

// Static linear elasticity of an isotropic solid, small strains:
//   K u = F(t),   K = sum over elements of int B^T D B dV,
// three unknowns per node (index 3 node + component). Prescribed
// displacements are eliminated symmetrically: their rows and columns of K
// become identity and the couplings move to the right-hand side.
struct ElasticModel {
    ElementNodes nodes;
    size_t n = 0;  // unknowns
    CsrMatrix K;
    std::vector<uint8_t> fixed;     // prescribed unknowns
    std::vector<double> nullspace;  // n x 6 rigid-body modes (zero rows where fixed)
    LoadModel loads;                // F(t)

    // Prescribed displacements: unknown, value expression (invalid = 0) and
    // the boundary that set it (for the reactions).
    struct Prescribed {
        uint32_t dof;
        int boundary;
        Expr value;
    };
    std::vector<Prescribed> prescribed;
    bool prescribedNonzero = false;  // some prescribed value is not identically zero
    // K entries removed from free rows: (row, column into `prescribed`, value).
    struct Coupling {
        uint32_t row, index;
        double value;
    };
    std::vector<Coupling> couplings;
    // Original rows of K for the prescribed unknowns (reaction forces).
    CsrMatrix reactionRows;

    std::vector<double> lambda, mu;  // Lame parameters per element
    std::vector<double> volume;      // per element
    double totalVolume = 0, totalMass = 0;
    std::vector<std::string> notes, warnings;

    // b = F(t) with the prescribed displacements u_d(t) moved to the right:
    // b_free = F_free - K_fd u_d, b_fixed = u_d. Also returns u_d in ud.
    void rightHandSide(double t, std::vector<double>& b, std::vector<double>& ud) const;
    // Reaction force (x, y, z) on each boundary: K u - F over its prescribed unknowns.
    std::vector<std::array<double, 3>> reactions(const std::vector<double>& u, const std::vector<double>& F,
                                                 size_t numBoundaries) const;
};

ElasticModel assembleElastic(const ProblemDef& p, const Mesh& m);

// Quadratic models: the interpolation of linear-element displacements into
// the quadratic ones (vertices keep their value, edge nodes take the mean of
// their two vertices) as the first AMG coarsening, with the rigid-body modes
// and fixed unknowns of the vertices on the coarse side. Fixed unknowns on
// either side are left out of the interpolation.
Amg::FirstLevel linearElementLevel(const ElasticModel& em);

// Stresses at the mesh vertices (volume-weighted average over the elements
// around each vertex): sxx syy szz sxy syz sxz per vertex [Pa].
void vertexStresses(const ElasticModel& em, const Mesh& m, const std::vector<double>& u, std::vector<double>& sigma);
double vonMises(const double* s);

// Value of the displacement field at a point (the exact element interpolation).
struct PointSampler {
    uint32_t cell = 0;
    double lambda[4] = {0, 0, 0, 0};  // barycentric coordinates in the cell
};
bool locatePoint(const Mesh& m, double x, double y, double z, PointSampler& s);
void sampleDisplacement(const ElasticModel& em, const PointSampler& s, const std::vector<double>& u, double* out);

}  // namespace fc
