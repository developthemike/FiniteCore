#pragma once

#include <array>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "elasticity.h"
#include "mesh.h"
#include "problem.h"

namespace fc {

// The solution of one (pseudo-)time step, reduced to what is shown and written.
struct ElasticState {
    double t = 0.0;
    int step = 0;
    int iterations = 0;          // CG iterations of this step
    std::vector<float> u;        // displacement at the mesh vertices, 3 per vertex [m]
    std::vector<float> stress;   // sxx syy szz sxy syz sxz per vertex [Pa]
    double umin[3] = {0, 0, 0}, umax[3] = {0, 0, 0};  // per component, over all nodes [m]
    double umag = 0.0;           // largest |u| [m]
    uint32_t umagNode = 0;       // ... at this vertex
    double vonMises = 0.0;       // largest von Mises stress [Pa]
    uint32_t vonMisesNode = 0;
    double load[3] = {0, 0, 0};      // applied force: loads + weight [N]
    double loadAbs = 0.0;            // sum of |nodal load| over all unknowns [N] (a scale for the equilibrium check)
    double reaction[3] = {0, 0, 0};  // total support reaction [N]
    std::vector<std::array<double, 3>> reactions;  // per [boundary.*] section
    std::vector<std::array<double, 4>> probes;     // ux uy uz [m], von Mises [Pa]
    double errMax = 0.0, exactMax = 0.0;           // [verify]: max |u - u_exact|, max |u_exact| [m]
};

// timeseries.csv (scalars, probes, verification) and field.pvd + vtk/*.vtu
// (displacement vectors, stress tensors and von Mises on the tetrahedra).
class ElasticOutput {
public:
    ElasticOutput(const ProblemDef& p, const Mesh& mesh, const ElasticModel& em);
    bool enabled() const { return csv_ || vtk_; }
    const std::string& directory() const { return dir_; }
    void write(const ElasticState& s);
    void finish();
    std::vector<std::string> writtenFiles() const;

private:
    void writeVtu(const std::string& path, const ElasticState& s) const;
    const Mesh& mesh_;
    const ElasticModel& em_;
    std::string dir_;
    bool csv_ = false, vtk_ = false, exact_ = false;
    std::vector<std::string> probeNames_;
    std::ofstream csvFile_;
    std::vector<std::pair<double, std::string>> pvd_;
    int frame_ = 0;
};

}  // namespace fc
