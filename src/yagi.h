#pragma once

#include <string>
#include <vector>

#include "antenna.h"  // Complex
#include "problem.h"

namespace fc {

// A Yagi antenna in free space, time-harmonic (e^{jwt}): straight, thin,
// parallel elements across a boom. The boom lies along x and forward is +x;
// the elements are parallel to y, centred on the boom.
//
// Parallel rods have no common axis of symmetry, so the half-plane equation of
// antenna.h does not apply, and a 3D mesh around rods millimetres thin and a
// good part of a wavelength apart would take millions of cells. But the only
// unknown is the current I(y) along the elements: the field it radiates follows
// exactly from the Green's function of free space, G = e^{-jkR} / R. So the
// finite elements lie on the elements of the antenna alone. The tangential
// field on them must be what drives their surface impedance Zs, for every test
// function v:
//   (j eta / 4 pi) [ k int int v I G - (1/k) int int v' I' G ] + int Zs / (2 pi a) v I = int v E_applied
// (the electric field integral equation in Galerkin form, or "method of
// moments"). Radiation into infinite space is part of G: there is no outer
// boundary and no absorbing layer. The current is quadratic on every cell and
// zero at the tips; the matrix is small, dense and symmetric.
struct WireCell {
    int wire = 0;             // index into AntennaDef::elements
    double y0 = 0, y1 = 0;    // [m]
    int node[3] = {0, 0, 0};  // unknowns at y0, halfway and at y1; -1 at a tip
};

// The antenna at one frequency. Amplitudes are peak values.
struct YagiSolution {
    double frequency = 0, k = 0, lambda = 0;
    // Transmitting: AntennaDef::power goes into the feed.
    std::vector<Complex> transmit;  // current at every unknown [A]
    Complex voltage, current;       // at the feed
    Complex impedance;              // [ohm]
    double inputPower = 0;          // [W] into the feed
    double lossPower = 0;           // [W] lost in the elements
    // Receiving: a plane wave of 1 V/m comes from the front, polarised along
    // the elements, and AntennaDef::impedance is connected to the feed.
    std::vector<Complex> receive;  // current at every unknown [A]
    Complex loadCurrent;           // through that load [A]
};

// The field of the currents on the elements at a point (peak values).
struct WireField {
    Complex Ex, Ey, Ez;  // [V/m]
    Complex Hx, Hz;      // [A/m]; Hy = 0
    double strength() const;  // rms |E| [V/m]
};

class YagiModel {
public:
    explicit YagiModel(const AntennaDef& a);

    YagiSolution solve(double frequency) const;
    // Power gain over an isotropic antenna (linear) towards the unit vector (x, y, z).
    double gain(const YagiSolution& s, double x, double y, double z) const;
    // Radiated power, integrated over the far-field sphere [W].
    double radiatedPower(const YagiSolution& s) const;
    // |reflection coefficient| at the feed on a line of AntennaDef::impedance, and the SWR it makes.
    double reflection(const YagiSolution& s) const;
    double swr(const YagiSolution& s) const;
    // Power received into the load from a plane wave of strength E [V/m rms] from the front [W].
    double receivedPower(const YagiSolution& s, double E) const;
    // Field of the currents I (transmit or receive) of a solution. A point
    // inside an element is taken at its surface.
    WireField field(const YagiSolution& s, const std::vector<Complex>& I, double x, double y, double z) const;

    size_t unknowns() const { return unknowns_; }
    const std::vector<WireCell>& cells() const { return cells_; }
    double nodeY(size_t unknown) const { return nodeY_[unknown]; }
    int nodeWire(size_t unknown) const { return nodeWire_[unknown]; }
    std::string description() const;

private:
    Complex farField(const YagiSolution& s, double x, double y) const;

    const AntennaDef a_;
    std::vector<WireCell> cells_;
    size_t unknowns_ = 0;
    std::vector<double> nodeY_;
    std::vector<int> nodeWire_;
    std::vector<double> feed_;  // int v / gap over the feed gap, for every unknown
};

}  // namespace fc
