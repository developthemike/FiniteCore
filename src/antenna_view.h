#pragma once

// What the two antenna front ends share (antenna_app.cpp: rotationally
// symmetric antennas, yagi_app.cpp: Yagis): number formatting, the field
// strength vs. distance chart, the VTK file, and the pictures, animations and
// window that show fields on a 2D mesh.

#include <complex>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "app.h"
#include "mesh.h"
#include "problem.h"

namespace fc {

constexpr double kMile = 1609.344;  // m

// Field strength with a fitting prefix: 12.3 V/m, 45.6 mV/m, 7.8 uV/m.
std::string fieldText(double E);
std::string complexText(std::complex<double> z, const char* unit, int digits = 4);
double dBuV(double E);  // E [V/m] in dBuV/m

// Value below which the fraction p of v lies.
double percentile(std::vector<double> v, double p);

struct RangePoint {
    double miles, E;  // distance, field strength (rms) [V/m]
    bool simulated;   // from the solution, or the far-field formula beyond its region
};

// Field strength against distance on log-log axes, in miles, with the
// reference level (0 = none), a few marked distances and, where the points
// change from the solution to the formula, the edge of the simulated region.
struct RangeChart {
    std::string title;
    std::vector<std::string> subtitle;
    std::string direction;  // of the distance: "broadside"
    std::vector<RangePoint> points;
    double edgeMiles = 0.0;  // 0 = everything is simulated
    double limit = 0.0;      // [V/m]
    double xmin = 0.0, xmax = 0.0;
};
// Fills in the points, evenly spaced on the log axis from about `nearest` [m]
// out to `miles`, with the field strength E(r [m]); those within `edge` [m]
// (0 = all) are simulated.
void sampleRange(RangeChart& chart, double nearest, double miles, double edge,
                 const std::function<double(double r)>& E);
void writeRangeCsv(const std::string& path, const RangeChart& chart);
void drawRangeChart(const std::string& path, int W, int H, const RangeChart& chart);

// A 2D mesh with nodal fields as an ASCII .vtu file.
using VtuField = std::pair<const char*, std::function<double(size_t node)>>;
void writeFieldVtu(const std::string& path, const Mesh& mesh, const std::vector<VtuField>& fields);

// A field at the nodes of a 2D mesh, drawn as a colour map.
struct PlotField {
    std::string caption;    // over the colour bar
    std::string heading;    // first status line
    std::string status;     // second status line (an animated field adds its phase)
    bool animated = false;  // follows the RF cycle
    float lo = 0.0f, hi = 1.0f;
    int contours = 10;
    std::function<double(uint32_t node, double phase)> value;
};

struct FieldMap {
    Mesh mesh;
    std::vector<PlotField> fields;  // in the order the window's `f` key cycles them
    size_t first = 0;               // the one the config asks for: shown first, takes [view] range
    // Files to write and the field each shows: name.png, or name.gif over one RF period.
    std::vector<std::pair<std::string, size_t>> pictures;
};

// Writes the map's pictures, lists all files written (`written`: the ones so
// far) and runs the live window. The map is built only if it is needed.
void showFieldMap(const Options& opt, const ProblemDef& prob, double plotAspect,
                  const std::function<FieldMap()>& build, std::vector<std::string> written);

}  // namespace fc
