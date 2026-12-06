#pragma once

#include <complex>
#include <string>
#include <vector>

#include "mesh.h"
#include "problem.h"

namespace fc {

using Complex = std::complex<double>;

// A rotationally symmetric antenna in free space, time-harmonic (e^{jwt}).
//
// For a wire along z the fields have only the components H_phi, E_rho and
// E_z, so Maxwell's equations reduce exactly to one scalar equation for
// H_phi(rho, z) in the half-plane rho >= 0:
//   d/drho (1/rho d(rho H)/drho) + d2H/dz2 + k^2 H = 0,
//   E_rho = -(1/(jw eps)) dH/dz,   E_z = (1/(jw eps)) (1/rho) d(rho H)/drho.
// Weak form (multiplied by rho v, i.e. integrated over the solid of revolution):
//   int (1/rho)(rho H)_rho (rho v)_rho + rho H_z v_z - k^2 rho H v  dA = int_boundary rho v jw eps E_t ds,
// with E_t the tangential field. The wire is a perfect conductor (E_t = 0:
// nothing to impose) cut out of the mesh; the feed is a gap in it across
// which E_t = V / gap is imposed (a delta-gap source). H = 0 on the axis.
// A perfectly matched layer (complex coordinate stretching in rho and z)
// around the region absorbs the outgoing waves. Quadratic triangles.
struct AntennaSolution {
    double frequency = 0, omega = 0, k = 0, lambda = 0;
    Mesh mesh;                // the (rho, z) half-plane as (x, y), absorbing layer included
    double region[2] = {0, 0};  // the region inside the layer: rho <= region[0], |z| <= region[1]
    size_t numVertices = 0, numNodes = 0;
    std::vector<uint32_t> tri;   // 6 nodes per triangle: vertices, then edges 01 12 02
    std::vector<double> nodeX, nodeY;
    std::vector<Complex> H;           // H_phi at every node [A/m, peak], scaled to the power
    std::vector<Complex> Erho, Ez;    // at the mesh vertices [V/m, peak]
    // solver
    size_t unknowns = 0, band = 0;
    double solveSeconds = 0, smallestPivot = 0;
    // feed (gap source; scaled to the power)
    Complex voltage, current, impedance;
    double inputPower = 0;
    std::vector<double> wireZ;        // current along the wire: positions [m]
    std::vector<Complex> wireCurrent;  // ... and values [A, peak]
    // far field from the wire current (gap) or exact (hertzian)
    std::vector<double> patternDeg, patternGain;  // theta [deg], directivity (linear)
    double radiatedPower = 0;  // [W] from the far field
    double fluxPower = 0;      // [W] Poynting flux out of the region
    double directivity = 0;    // largest
    // hertzian: the exact solution
    double errMax = 0, errRms = 0;  // relative |H - H_exact| / |H_exact| over the region's nodes
    double exactPower = 0;
    std::vector<std::string> notes, warnings;

    // rms field strength sqrt((|E_rho|^2 + |E_z|^2) / 2) at a vertex [V/m]
    double strength(size_t vertex) const;
    // Finds the triangle containing (rho, z) and the barycentric coordinates there.
    bool locate(double rho, double z, size_t& triangle, double* lambda) const;
};

AntennaSolution solveAntenna(const AntennaDef& a);

}  // namespace fc
