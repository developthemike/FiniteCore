#pragma once

#include <string>
#include <vector>

#include "config.h"
#include "expr.h"

namespace fc {

// Region of the domain, tested at element centroids (materials, sources).
// rect/circle use x and y only (in 3D they extend through all z).
struct Region {
    enum class Kind { All, Rect, Circle, Box, Sphere, Where } kind = Kind::All;
    double v[6] = {0, 0, 0, 0, 0, 0};
    Expr where;
    bool contains(double x, double y, double z) const;
    std::string describe() const;
};

// heat: transient heat conduction (GPU time stepping).
// elasticity: static linear elasticity, solved at every (pseudo-)time step.
// antenna: time-harmonic Maxwell equations around a wire antenna in free
// space: a rotationally symmetric one, or a Yagi.
enum class Physics { Heat, Elasticity, Antenna };

struct MaterialDef {
    std::string name;
    Region region;
    double conductivity = 0;  // k   [W/(m K)]       heat
    double density = 0;       // rho [kg/m^3]        heat (rho c), elasticity (weight)
    double specificHeat = 0;  // cp  [J/(kg K)]      heat
    double youngs = 0;        // E   [Pa]            elasticity
    double poisson = 0;       // nu  [-]             elasticity
};

enum class BcType { Insulated, Dirichlet, Neumann, Robin };
const char* bcTypeName(BcType t);

// Elasticity boundary conditions. Fixed: u = 0. Displacement: the given
// components prescribed, the others free (e.g. uz = 0 for a roller).
// Pressure: normal pressure pushing into the body. Traction: a force per
// area. Force: a total force spread evenly over the selected area.
enum class SupportType { Free, Fixed, Displacement, Pressure, Traction, Force };
const char* supportTypeName(SupportType t);

struct BoundaryDef {
    std::string name;
    std::vector<std::string> sides;  // mesh side names; "all" = every side
    Expr where;                      // optional filter on the facet centroid
    BcType type = BcType::Insulated;
    Expr temperature;  // Dirichlet: T(x, y, z)              [K or degC]
    Expr flux;         // Neumann: q(x, y, z, t), into body  [W/m^2]
    Expr h;            // Robin: h(x, y, z)                  [W/(m^2 K)]
    Expr ambient;      // Robin: T_inf(x, y, z, t)
    // elasticity
    SupportType support = SupportType::Free;
    Expr nodes;     // Fixed / Displacement: only the facets' nodes where this (x, y, z) holds (lines, points)
    Expr u[3];      // Displacement: ux, uy, uz (x, y, z, t) [m]; invalid = free
    Expr pressure;  // Pressure: p(x, y, z, t) [Pa]
    Expr vec[3];    // Traction [Pa] or Force [N] components (x, y, z, t / t)
};

struct SourceDef {
    std::string name;
    Region region;
    bool total = false;  // true: `power` [W] spread over the region; false: `power_density` [W/m^3]
    Expr value;
};

struct ProbeDef {
    std::string name;
    double x = 0, y = 0, z = 0;
};

struct MeshDef {
    std::string kind = "rectangle";  // rectangle (2D) | box | tube | ibeam (3D)
    int dim = 2;
    int order = 1;  // element order: 1 = linear, 2 = quadratic (elasticity only)
    double origin[3] = {0, 0, 0};
    double size[3] = {1, 1, 0};
    int cells[3] = {64, 64, 0};           // tube: along, across; ibeam: along, across, through
    std::string pattern = "alternating";  // 2D diagonal pattern
    double thickness = 1.0;               // 2D plate thickness [m]; 1 = per unit depth
    // tube
    double length = 0.0, bend = 0.0;  // centre-line length and arc radius [m]
    Expr radius;   // radius(s) [m], s in [0, 1] along the tube
    Expr section;  // relative radius vs. (angle around the centre line, s)
    Expr cavity;   // radius(s) [m] of a hole along the centre line; invalid = solid
    // ibeam (length above)
    double height = 0.0, width = 0.0, web = 0.0, flange = 0.0;  // [m]
};

struct TimeDef {
    double end = 1.0;
    double dt = 0.0;  // 0 = auto
    double theta = 1.0;
    std::string scheme = "backward_euler";
    std::string mass = "auto";  // auto | consistent | lumped
};

struct SolverDef {
    double tolerance = 1e-6;
    int maxIterations = 1000;
};

struct ViewDef {
    bool window = true;
    int width = 0;  // 0 = fit to the domain
    int height = 800;
    double playback = 12.0;  // wall-clock seconds for the whole simulation
    std::string range = "auto";  // auto | dynamic | fixed
    double rangeMin = 0, rangeMax = 1;
    int colormap = 0;
    int contours = 10;
    bool mesh = false;
    std::string unit = "\xC2\xB0" "C";
    // elasticity
    std::string field = "von_mises";  // colour: von_mises | displacement | ux uy uz | sxx syy szz sxy syz sxz
    double scale = 0.0;               // drawn displacement = scale * u; 0 = auto
    // 3D only
    int mode = 2;  // 0 surface, 1 clip, 2 octant, 3 slices
    int axis = 0;  // clip axis
    bool cutSet = false;
    double cut[3] = {0, 0, 0};
    double yaw = -60.0, pitch = 25.0, zoom = 1.0;  // degrees, degrees, factor
    double spin = 0.0;                             // degrees per second of playback
};

struct OutputDef {
    std::string directory;
    double interval = 0.0;  // 0 = end / 120
    bool png = false, gif = true, vtk = false, csv = true;
    int width = 0, height = 600;
    double gifFps = 20.0;
    double chartMiles = 10.0;  // antenna: the field-strength-vs-distance chart reaches this far (0 = none)
    std::vector<ProbeDef> probes;
};

// One element of a Yagi: a straight rod across the boom, centred on it.
struct ElementDef {
    std::string name;
    double position = 0.0;  // [m] along the boom; forward is +
    double length = 0.0;    // [m] tip to tip
    double radius = 0.0;    // [m]
    bool feed = false;      // the driven element, fed across a gap at its centre
};

// physics = antenna. The fields of an antenna that is rotationally symmetric
// about the z axis are solved in the (rho, z) half-plane; a Yagi is solved for
// the currents along its elements.
struct AntennaDef {
    std::string source = "gap";  // gap: a centre-fed wire dipole; hertzian: an ideal point dipole (exact check); yagi
    double frequency = 435e6;    // [Hz]; yagi: the transmit frequency
    double power = 10.0;         // [W] delivered at the feed (gap, yagi)
    double length = 0.0;         // [m] tip to tip (gap)
    double radius = 0.001;       // [m] wire radius (gap); half-size of the box cut out around the point dipole (hertzian)
    double gap = 0.002;          // [m] feed gap (gap, yagi)
    double moment = 1.0;         // [A m] current x length of the point dipole (hertzian)
    double limit = 0.0;          // [V/m rms] field-strength reference level to report the distance of; 0 = none
    // yagi
    std::vector<ElementDef> elements;  // from the rear to the front of the boom
    double receive = 0.0;              // [Hz] the receive frequency
    double impedance = 50.0;           // [ohm] feed line and radio: the reference of the SWR, the load when receiving
    double conductivity = 0.0;         // [S/m] of the elements; 0 = perfect conductor
    double signal = 1e-6;              // [V/m rms] strength of the wave received from the front
    double sweep[2] = {0.0, 0.0};      // [Hz] range of the frequency sweep
    // [mesh]
    double extent[2] = {1.5, 1.5};   // [m] region shown: rho <= extent[0], |z| <= extent[1]
    double pml = 0.0;                // [m] absorbing layer around it; 0 = half a wavelength
    double cellsPerWavelength = 12;  // cell size far from the wire; yagi: of the longest cells along the elements
    double growth = 1.25;            // size ratio of neighbouring cells going away from the wire
    double region[4] = {0, 0, 0, 0};  // [m] yagi, region shown: x0, y0, x1, y1 (along the boom, along the elements)
};

struct ProblemDef {
    std::string title;
    std::string configPath;
    Physics physics = Physics::Heat;
    AntennaDef antenna;
    MeshDef mesh;
    MaterialDef baseMaterial;
    std::vector<MaterialDef> materials;  // applied in order over the base material
    Expr initial;
    std::vector<BoundaryDef> boundaries;  // later definitions win on shared facets
    std::vector<SourceDef> sources;
    double faceH = 0.0;  // 2D plate model: convection from the large faces [W/(m^2 K)]
    Expr faceAmbient;
    int faceCount = 2;
    bool hasExact = false;
    Expr exact;
    // elasticity
    bool hasGravity = false;
    Expr gravity[3];     // acceleration [m/s^2] (may use t)
    Expr exactU[3];      // [verify] ux, uy, uz (x, y, z, t)
    TimeDef time;
    SolverDef solver;
    ViewDef view;
    OutputDef output;
};

ProblemDef parseProblem(const Config& cfg);
const char* colormapName(int index);
const char* viewModeName(int mode);
// Elasticity colour fields, in the order the window's `f` key cycles them.
const std::vector<std::string>& elasticFieldNames();
// Antenna colour fields, likewise: of the rotationally symmetric antennas and of the Yagi.
const std::vector<std::string>& antennaFieldNames();
const std::vector<std::string>& yagiFieldNames();

}  // namespace fc
