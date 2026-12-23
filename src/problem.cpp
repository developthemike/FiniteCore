#include "problem.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace fc {

namespace {

const char* kColormaps[] = {"inferno", "viridis", "turbo", "gray"};
const char* kViewModes[] = {"surface", "clip", "octant", "slices"};
const std::vector<std::string> kElasticFields = {"von_mises", "displacement", "ux", "uy",  "uz", "sxx",
                                                 "syy",       "szz",          "sxy", "syz", "sxz"};
const std::vector<std::string> kAntennaFields = {"strength_db", "strength", "field_lines", "ez", "erho", "hphi"};
const std::vector<std::string> kYagiFields = {"strength_db", "strength", "ey", "hz", "receive"};
constexpr double kSpeedOfLight = 299792458.0;  // m/s

std::string fmt(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", v);
    return buf;
}

Region parseRegion(const SectionReader& r, bool required, int dim) {
    const char* keys[] = {"rect", "circle", "box", "sphere", "where"};
    int count = 0;
    for (const char* k : keys) count += r.has(k) ? 1 : 0;
    if (count > 1) r.fail("rect", "use only one of rect, circle, box, sphere or where");
    Region g;
    auto needs3d = [&](const char* key) {
        if (dim != 3) r.fail(key, std::string(key) + " regions need a 3D (box) mesh; use rect or circle in 2D");
    };
    if (r.has("rect")) {
        std::vector<double> v = r.numbers("rect");
        if (v.size() != 4) r.fail("rect", "expected rect = x0, y0, x1, y1");
        g.kind = Region::Kind::Rect;
        g.v[0] = std::fmin(v[0], v[2]);
        g.v[1] = std::fmin(v[1], v[3]);
        g.v[2] = std::fmax(v[0], v[2]);
        g.v[3] = std::fmax(v[1], v[3]);
    } else if (r.has("circle")) {
        std::vector<double> v = r.numbers("circle");
        if (v.size() != 3 || !(v[2] > 0)) r.fail("circle", "expected circle = cx, cy, radius (radius > 0)");
        g.kind = Region::Kind::Circle;
        std::copy(v.begin(), v.end(), g.v);
    } else if (r.has("box")) {
        needs3d("box");
        std::vector<double> v = r.numbers("box");
        if (v.size() != 6) r.fail("box", "expected box = x0, y0, z0, x1, y1, z1");
        g.kind = Region::Kind::Box;
        for (int a = 0; a < 3; ++a) {
            g.v[a] = std::fmin(v[a], v[a + 3]);
            g.v[a + 3] = std::fmax(v[a], v[a + 3]);
        }
    } else if (r.has("sphere")) {
        needs3d("sphere");
        std::vector<double> v = r.numbers("sphere");
        if (v.size() != 4 || !(v[3] > 0)) r.fail("sphere", "expected sphere = cx, cy, cz, radius (radius > 0)");
        g.kind = Region::Kind::Sphere;
        std::copy(v.begin(), v.end(), g.v);
    } else if (r.has("where")) {
        g.kind = Region::Kind::Where;
        g.where = r.expr("where", "", dim == 3 ? "xyz" : "xy");
    } else if (required) {
        r.fail("rect", dim == 3 ? "a region is required: box, sphere, rect, circle or where"
                                : "a region is required: rect = x0, y0, x1, y1 | circle = cx, cy, r | where = <expression>");
    }
    return g;
}

double positive(const SectionReader& r, const std::string& key, double v) {
    if (!(v > 0)) r.fail(key, "must be > 0");
    return v;
}

int countFromList(const SectionReader& r, const std::string& key, double v) {
    if (std::fabs(v - std::round(v)) > 1e-9 || v < 1) r.fail(key, "cell counts must be positive integers");
    return static_cast<int>(std::lround(v));
}

// Rectangle (2D) or box (3D) mesh parameters.
void parseBlock(const SectionReader& r, const std::string& mtype, MeshDef& md) {
    const std::vector<double> size = r.numbers("size");
    if (mtype == "box") {
        md.dim = 3;
    } else if (mtype == "rectangle") {
        md.dim = 2;
    } else if (mtype.empty()) {
        md.dim = size.size() == 3 ? 3 : 2;
    } else {
        r.fail("type", "expected rectangle (2D), box or tube (3D)");
    }
    const int dim = md.dim;
    md.kind = dim == 3 ? "box" : "rectangle";
    const bool hasWH = r.has("width") || r.has("height");
    if (!size.empty()) {
        if (static_cast<int>(size.size()) != dim)
            r.fail("size", dim == 3 ? "expected size = Lx, Ly, Lz" : "expected size = Lx, Ly");
        if (hasWH) r.fail("size", "use either size or width/height");
        for (int a = 0; a < dim; ++a) md.size[a] = positive(r, "size", size[a]);
    } else if (dim == 2) {
        md.size[0] = positive(r, "width", r.numberRequired("width"));
        md.size[1] = positive(r, "height", r.numberRequired("height"));
    } else {
        r.fail("size", "a box mesh needs size = Lx, Ly, Lz");
    }
    const std::vector<double> origin = r.numbers("origin");
    if (!origin.empty()) {
        if (static_cast<int>(origin.size()) != dim)
            r.fail("origin", dim == 3 ? "expected origin = x0, y0, z0" : "expected origin = x0, y0");
        for (int a = 0; a < dim; ++a) md.origin[a] = origin[a];
    }
    const std::vector<double> cellList = r.numbers("cells");
    if (!cellList.empty()) {
        if (static_cast<int>(cellList.size()) != dim)
            r.fail("cells", dim == 3 ? "expected cells = nx, ny, nz" : "expected cells = nx, ny");
        if (r.has("nx") || r.has("ny") || r.has("nz")) r.fail("cells", "use either cells or nx/ny/nz");
        for (int a = 0; a < dim; ++a) md.cells[a] = countFromList(r, "cells", cellList[a]);
    } else {
        // Missing counts keep the cells roughly cubic.
        const int nx = r.integer("nx", dim == 3 ? 32 : 64);
        md.cells[0] = nx;
        for (int a = 1; a < dim; ++a) {
            const int def = std::max(1, static_cast<int>(std::lround(nx * md.size[a] / md.size[0])));
            md.cells[a] = r.integer(a == 1 ? "ny" : "nz", def);
        }
    }
    for (int a = 0; a < dim; ++a)
        if (md.cells[a] < 1) r.fail("nx", "cell counts must be >= 1");
    if (dim == 2) {
        md.pattern = toLower(r.str("pattern", "alternating"));
        if (md.pattern != "alternating" && md.pattern != "right" && md.pattern != "left")
            r.fail("pattern", "expected alternating, right or left");
        md.thickness = positive(r, "thickness", r.number("thickness", 1.0));
    } else {
        if (r.has("thickness")) r.fail("thickness", "only for 2D plate models (a box is meshed through its depth)");
        if (r.has("pattern")) r.fail("pattern", "only for 2D meshes");
    }
}

// Tube: a solid swept along a circular arc with a radius profile radius(s)
// (s in [0, 1] along the centre line) and a cross-section shape
// section(angle, s); optionally hollow with a round hole of radius cavity(s).
void parseTube(const SectionReader& r, const Constants& consts, MeshDef& md) {
    md.kind = "tube";
    md.dim = 3;
    md.length = positive(r, "length", r.numberRequired("length"));
    md.bend = r.number("bend", 0.0);
    if (md.bend < 0) r.fail("bend", "must be >= 0 (0 = straight)");
    auto profile = [&](const std::string& key, const std::string& def, const Expr::VarNames& vars) {
        const std::string text = def.empty() ? r.strRequired(key) : r.str(key, def);
        try {
            Expr e = Expr::parse(text, consts, vars);
            return e;
        } catch (const std::runtime_error& err) {
            r.fail(key, err.what());
        }
    };
    constexpr double pi = 3.14159265358979323846;
    md.radius = profile("radius", "", {"s", "", "", ""});
    md.section = profile("section", "1", {"angle", "s", "", ""});
    if (r.has("cavity")) md.cavity = profile("cavity", "", {"s", "", "", ""});
    for (int k = 0; k <= 1000; ++k) {
        const double sv = k / 1000.0;
        const double rv = md.radius.eval(sv, 0, 0, 0);
        if (!(rv > 0) || !std::isfinite(rv))
            r.fail("radius", "must be positive for every s in [0, 1] (radius(" + fmt(sv) + ") = " + fmt(rv) + ")");
        if (md.cavity.valid()) {
            const double cv = md.cavity.eval(sv, 0, 0, 0);
            if (!(cv > 0) || !std::isfinite(cv))
                r.fail("cavity", "must be positive for every s in [0, 1]: the hole runs through the tube; leave "
                                 "cavity out for a solid tube (cavity(" + fmt(sv) + ") = " + fmt(cv) + ")");
        }
    }
    for (int i = 0; i <= 100; ++i) {
        const double sv = i / 100.0;
        for (int k = 0; k <= 360; ++k) {
            const double av = -pi + 2.0 * pi * k / 360.0;
            const double sec = md.section.eval(av, sv, 0, 0);
            if (!(sec > 0) || !std::isfinite(sec))
                r.fail("section", "must be positive for every angle and s (section(" + fmt(av) + ", " + fmt(sv) +
                                      ") = " + fmt(sec) + ")");
        }
    }
    const std::vector<double> cells = r.numbers("cells");
    if (!cells.empty()) {
        if (cells.size() != 2) r.fail("cells", "a tube expects cells = along, across");
        md.cells[0] = countFromList(r, "cells", cells[0]);
        md.cells[1] = countFromList(r, "cells", cells[1]);
    } else {
        md.cells[0] = 64;
        md.cells[1] = 12;
    }
    if (md.cells[1] < 2) r.fail("cells", "a tube needs at least 2 cells across");
    const std::vector<double> origin = r.numbers("origin");
    if (!origin.empty()) {
        if (origin.size() != 3) r.fail("origin", "expected origin = x0, y0, z0 (middle of the centre line)");
        for (int a = 0; a < 3; ++a) md.origin[a] = origin[a];
    }
    for (const char* key : {"size", "width", "height", "nx", "ny", "nz", "thickness", "pattern"})
        if (r.has(key)) r.fail(key, "not used by tube meshes (use length, bend, radius, section, cavity, cells)");
}

// I-beam: a doubly symmetric I-section (flanges + web) extruded along x.
void parseIBeam(const SectionReader& r, MeshDef& md) {
    md.kind = "ibeam";
    md.dim = 3;
    md.length = positive(r, "length", r.numberRequired("length"));
    md.height = positive(r, "height", r.numberRequired("height"));
    md.width = positive(r, "width", r.numberRequired("width"));
    md.web = positive(r, "web", r.numberRequired("web"));
    md.flange = positive(r, "flange", r.numberRequired("flange"));
    if (!(md.web < md.width)) r.fail("web", "the web must be thinner than the flange width");
    if (!(2.0 * md.flange < md.height)) r.fail("flange", "the two flanges must be thinner than the height");
    const std::vector<double> cells = r.numbers("cells");
    md.cells[1] = 8;  // across the flange width
    md.cells[2] = 1;  // at least this many through each plate
    if (!cells.empty()) {
        if (cells.size() < 2 || cells.size() > 3) r.fail("cells", "an ibeam expects cells = along, across[, through]");
        md.cells[0] = countFromList(r, "cells", cells[0]);
        md.cells[1] = countFromList(r, "cells", cells[1]);
        if (cells.size() == 3) md.cells[2] = countFromList(r, "cells", cells[2]);
    } else {
        // Cells about twice as long as they are wide in the section.
        md.cells[0] = std::max(1, static_cast<int>(std::lround(md.length / (2.0 * md.width / md.cells[1]))));
    }
    const std::vector<double> origin = r.numbers("origin");
    if (!origin.empty()) {
        if (origin.size() != 3) r.fail("origin", "expected origin = x0, y0, z0 (centroid of the start section)");
        for (int a = 0; a < 3; ++a) md.origin[a] = origin[a];
    }
    for (const char* key : {"size", "nx", "ny", "nz", "thickness", "pattern", "bend", "radius", "section", "cavity"})
        if (r.has(key)) r.fail(key, "not used by ibeam meshes (use length, height, width, web, flange, cells, origin)");
}

}  // namespace

const std::vector<std::string>& elasticFieldNames() { return kElasticFields; }
const std::vector<std::string>& antennaFieldNames() { return kAntennaFields; }
const std::vector<std::string>& yagiFieldNames() { return kYagiFields; }

const char* supportTypeName(SupportType t) {
    switch (t) {
        case SupportType::Fixed: return "fixed";
        case SupportType::Displacement: return "displacement";
        case SupportType::Pressure: return "pressure";
        case SupportType::Traction: return "traction";
        case SupportType::Force: return "force";
        default: return "free";
    }
}

const char* colormapName(int index) {
    if (index < 0 || index > 3) index = 0;
    return kColormaps[index];
}

const char* viewModeName(int mode) {
    if (mode < 0 || mode > 3) mode = 0;
    return kViewModes[mode];
}

const char* bcTypeName(BcType t) {
    switch (t) {
        case BcType::Dirichlet: return "dirichlet";
        case BcType::Neumann: return "neumann";
        case BcType::Robin: return "robin";
        default: return "insulated";
    }
}

bool Region::contains(double x, double y, double z) const {
    switch (kind) {
        case Kind::Rect: return x >= v[0] && x <= v[2] && y >= v[1] && y <= v[3];
        case Kind::Circle: {
            const double dx = x - v[0], dy = y - v[1];
            return dx * dx + dy * dy <= v[2] * v[2];
        }
        case Kind::Box: return x >= v[0] && x <= v[3] && y >= v[1] && y <= v[4] && z >= v[2] && z <= v[5];
        case Kind::Sphere: {
            const double dx = x - v[0], dy = y - v[1], dz = z - v[2];
            return dx * dx + dy * dy + dz * dz <= v[3] * v[3];
        }
        case Kind::Where: return where.eval(x, y, z, 0.0) != 0.0;
        default: return true;
    }
}

std::string Region::describe() const {
    switch (kind) {
        case Kind::Rect: return "rect (" + fmt(v[0]) + ", " + fmt(v[1]) + ")-(" + fmt(v[2]) + ", " + fmt(v[3]) + ")";
        case Kind::Circle: return "circle at (" + fmt(v[0]) + ", " + fmt(v[1]) + ") r=" + fmt(v[2]);
        case Kind::Box:
            return "box (" + fmt(v[0]) + ", " + fmt(v[1]) + ", " + fmt(v[2]) + ")-(" + fmt(v[3]) + ", " + fmt(v[4]) +
                   ", " + fmt(v[5]) + ")";
        case Kind::Sphere:
            return "sphere at (" + fmt(v[0]) + ", " + fmt(v[1]) + ", " + fmt(v[2]) + ") r=" + fmt(v[3]);
        case Kind::Where: return "where " + where.text();
        default: return "everywhere";
    }
}

namespace {

// [view] keys every physics reads the same way (contours and the rest are the caller's).
void parseViewCommon(const SectionReader& vw, ProblemDef& p, const char* defaultColormap, double defaultPlayback) {
    p.view.window = vw.boolean("window", true);
    p.view.width = toLower(vw.str("width", "auto")) == "auto" ? 0 : vw.integer("width", 0);
    p.view.height = vw.integer("height", 800);
    if (p.view.width < 0 || p.view.height < 120) vw.fail("height", "window size too small");
    p.view.playback = positive(vw, "playback", vw.number("playback", defaultPlayback));
    const std::string range = toLower(vw.str("range", "auto"));
    if (range == "auto" || range == "dynamic") {
        p.view.range = range;
    } else {
        std::vector<double> rv = vw.numbers("range");
        if (rv.size() != 2 || !(rv[1] > rv[0])) vw.fail("range", "expected auto, dynamic or 'min, max' with max > min");
        p.view.range = "fixed";
        p.view.rangeMin = rv[0];
        p.view.rangeMax = rv[1];
    }
    const std::string cmap = toLower(vw.str("colormap", defaultColormap));
    p.view.colormap = -1;
    for (int i = 0; i < 4; ++i)
        if (cmap == kColormaps[i]) p.view.colormap = i;
    if (p.view.colormap < 0) vw.fail("colormap", "expected inferno, viridis, turbo or gray");
    p.view.mesh = vw.boolean("mesh", false);
}

// [output] keys every physics reads the same way (the interval is the caller's).
void parseOutputCommon(const SectionReader& out, ProblemDef& p, const std::string& stem, bool defaultPng) {
    p.output.directory = out.str("directory", "output/" + stem);
    p.output.png = out.boolean("png", defaultPng);
    p.output.gif = out.boolean("gif", true);
    p.output.vtk = out.boolean("vtk", false);
    p.output.csv = out.boolean("csv", true);
    p.output.width = toLower(out.str("width", "auto")) == "auto" ? 0 : out.integer("width", 0);
    p.output.height = out.integer("height", 600);
    if (p.output.width < 0 || p.output.height < 120 || p.output.height > 4096 || p.output.width > 4096)
        out.fail("height", "image size must be within 120..4096 pixels");
    p.output.gifFps = positive(out, "gif_fps", out.number("gif_fps", 20.0));
    if (p.output.gifFps > 50) out.fail("gif_fps", "GIF frame rate must be <= 50");
}

// source = gap or hertzian: the rotationally symmetric antenna and the mesh around it.
void parseSymmetricAntenna(const SectionReader& an, const SectionReader& ms, AntennaDef& a) {
    a.frequency = positive(an, "frequency", an.numberRequired("frequency"));
    const double lambda = kSpeedOfLight / a.frequency;
    if (a.source == "gap") {
        a.power = positive(an, "power", an.numberRequired("power"));
        a.length = positive(an, "length", an.numberRequired("length"));
        a.radius = positive(an, "radius", an.number("radius", 0.001));
        a.gap = positive(an, "gap", an.number("gap", 2.0 * a.radius));
        if (!(a.gap < 0.5 * a.length)) an.fail("gap", "must be shorter than half the antenna");
        if (!(a.radius < 0.05 * a.length)) an.fail("radius", "a wire antenna must be much thinner than it is long");
        if (an.has("moment")) an.fail("moment", "only for source = hertzian");
    } else {
        a.moment = positive(an, "moment", an.number("moment", 1.0));
        a.radius = positive(an, "radius", an.number("radius", lambda / 20.0));
        for (const char* key : {"power", "length", "gap"})
            if (an.has(key)) an.fail(key, "not used by source = hertzian (moment and radius set the point dipole)");
    }
    const std::vector<double> size = ms.numbers("size");
    if (!size.empty()) {
        if (size.size() != 2) ms.fail("size", "expected size = rho, z: the region around the antenna (m)");
        a.extent[0] = positive(ms, "size", size[0]);
        a.extent[1] = positive(ms, "size", size[1]);
    } else {
        a.extent[0] = a.extent[1] = 2.0 * lambda;
    }
    const double reach = a.source == "gap" ? 0.5 * a.length : a.radius;
    if (!(a.extent[1] > reach + 0.1 * lambda) || !(a.extent[0] > a.radius + 0.1 * lambda))
        ms.fail("size", "the region must reach at least a tenth of a wavelength past the antenna");
    a.pml = ms.number("pml", 0.5 * lambda);
    if (!(a.pml >= 0.1 * lambda)) ms.fail("pml", "the absorbing layer must be at least a tenth of a wavelength thick");
    a.cellsPerWavelength = ms.number("cells_per_wavelength", 12.0);
    if (!(a.cellsPerWavelength >= 4)) ms.fail("cells_per_wavelength", "must be >= 4");
    a.growth = ms.number("growth", 1.25);
    if (!(a.growth >= 1.05 && a.growth <= 2.0)) ms.fail("growth", "must be in [1.05, 2]");
    for (const char* key : {"type", "cells", "nx", "ny", "nz", "length", "width", "height", "order", "origin"})
        if (ms.has(key)) ms.fail(key, "not used by antenna problems (size, pml, cells_per_wavelength, growth)");
}

// source = yagi: the antenna, one [element.NAME] section per element, and the region to show.
void parseYagi(const Config& cfg, const Constants& consts, const SectionReader& an, const SectionReader& ms,
               AntennaDef& a) {
    if (an.has("frequency")) an.fail("frequency", "source = yagi takes the frequencies as transmit and receive");
    for (const char* key : {"length", "moment"})
        if (an.has(key)) an.fail(key, "not used by source = yagi (every element has its own [element.NAME] section)");
    a.frequency = positive(an, "transmit", an.numberRequired("transmit"));
    a.receive = positive(an, "receive", an.number("receive", a.frequency));
    a.power = positive(an, "power", an.numberRequired("power"));
    a.impedance = positive(an, "impedance", an.number("impedance", 50.0));
    a.conductivity = an.number("conductivity", 0.0);
    if (a.conductivity < 0) an.fail("conductivity", "must be >= 0 (S/m; 0 = a perfect conductor)");
    a.signal = positive(an, "signal", an.number("signal", 1e-6));
    a.sweep[0] = 0.97 * std::min(a.frequency, a.receive);
    a.sweep[1] = 1.03 * std::max(a.frequency, a.receive);
    if (an.has("sweep")) {
        const std::vector<double> f = an.numbers("sweep");
        if (f.size() != 2 || !(f[0] > 0) || !(f[1] > f[0]))
            an.fail("sweep", "expected sweep = lowest, highest frequency (Hz)");
        a.sweep[0] = f[0];
        a.sweep[1] = f[1];
    }
    const double lambda = kSpeedOfLight / a.frequency;
    const double shortest = kSpeedOfLight / std::max({a.frequency, a.receive, a.sweep[1]});

    // The elements, from the rear to the front of the boom.
    const double commonRadius = an.has("radius") ? positive(an, "radius", an.number("radius", 0.0)) : 0.0;
    int fed = 0;
    for (const ConfigSection* s : cfg.sectionsWithPrefix("element")) {
        SectionReader r(cfg, s, consts);
        ElementDef el;
        el.name = s->name.substr(std::string("element.").size());
        el.position = r.numberRequired("position");
        el.length = positive(r, "length", r.numberRequired("length"));
        if (el.length > 10.0 * lambda) r.fail("length", "longer than 10 wavelengths (it is in metres)");
        if (!r.has("radius") && !(commonRadius > 0))
            r.fail("radius", "required key is missing (here, or in [antenna] for all elements)");
        el.radius = positive(r, "radius", r.number("radius", commonRadius));
        if (!(el.radius < 0.05 * el.length) || !(el.radius < 0.01 * shortest))
            r.fail("radius",
                   "an element must be much thinner than it is long (< 1/20) and than the wavelength (< 1/100)");
        el.feed = r.boolean("feed", false);
        if (el.feed) {
            ++fed;
            a.gap = positive(an, "gap", an.number("gap", 2.0 * el.radius));
            if (!(a.gap < 0.5 * el.length)) an.fail("gap", "must be shorter than half the driven element");
        }
        a.elements.push_back(el);
    }
    if (a.elements.empty())
        throw std::runtime_error(cfg.path + ": source = yagi needs an [element.NAME] section for every element");
    if (fed != 1)
        throw std::runtime_error(cfg.path + ": exactly one [element.NAME] must have feed = true (the driven " +
                                 "element), " + std::to_string(fed) + " have");
    std::stable_sort(a.elements.begin(), a.elements.end(),
                     [](const ElementDef& p, const ElementDef& q) { return p.position < q.position; });
    double longest = 0.0;
    for (size_t i = 0; i < a.elements.size(); ++i) {
        const ElementDef& el = a.elements[i];
        longest = std::max(longest, el.length);
        if (i > 0 && !(el.position - a.elements[i - 1].position >= 4.0 * (el.radius + a.elements[i - 1].radius)))
            throw std::runtime_error(cfg.path + ": elements '" + a.elements[i - 1].name + "' and '" + el.name +
                                     "' are too close together (at least 4 x the sum of their radii apart)");
    }

    // The region shown, in the plane of the elements: unless told otherwise, a
    // third of what the boom leaves free lies behind the antenna.
    const double rear = a.elements.front().position, front = a.elements.back().position;
    if (front - rear > 25.0 * lambda)
        throw std::runtime_error(cfg.path + ": the boom is longer than 25 wavelengths (positions are in metres)");
    std::vector<double> size = ms.numbers("size"), origin = ms.numbers("origin");
    if (!ms.has("size")) size = {front - rear + 3.0 * lambda, std::max(2.0 * lambda, longest + lambda)};
    if (size.size() != 2 || !(size[0] > 0) || !(size[1] > 0))
        ms.fail("size", "expected size = along the boom, along the elements: the region shown (m)");
    if (!ms.has("origin")) origin = {rear - (size[0] - (front - rear)) / 3.0, -0.5 * size[1]};
    if (origin.size() != 2) ms.fail("origin", "expected origin = x, y: the lower left corner of the region shown (m)");
    a.region[0] = origin[0];
    a.region[1] = origin[1];
    a.region[2] = origin[0] + size[0];
    a.region[3] = origin[1] + size[1];
    const double margin = 0.1 * lambda;
    if (a.region[0] > rear - margin || a.region[2] < front + margin || a.region[1] > -0.5 * longest - margin ||
        a.region[3] < 0.5 * longest + margin)
        ms.fail("size", "the region must reach at least a tenth of a wavelength past the antenna on every side");
    if (std::max(size[0], size[1]) > 30.0 * shortest) ms.fail("size", "the region must be at most 30 wavelengths wide");
    a.cellsPerWavelength = ms.number("cells_per_wavelength", 20.0);
    if (!(a.cellsPerWavelength >= 4 && a.cellsPerWavelength <= 1000))
        ms.fail("cells_per_wavelength", "must be in [4, 1000]");
    for (const char* key : {"type", "cells", "nx", "ny", "nz", "length", "width", "height", "order", "pml", "growth"})
        if (ms.has(key)) ms.fail(key, "not used by source = yagi (size, origin, cells_per_wavelength)");
}

// physics = antenna: [antenna], [mesh] (the region around it), [view], [output], [probes].
void parseAntenna(const Config& cfg, const Constants& consts, ProblemDef& p, const std::string& stem) {
    auto reader = [&](const std::string& name) { return SectionReader(cfg, cfg.section(name), consts); };
    for (const char* name : {"material", "initial", "time", "gravity", "faces", "verify", "solver", "boundary", "source"})
        if (cfg.section(name) || !cfg.sectionsWithPrefix(name).empty())
            throw std::runtime_error(cfg.path + ": [" + name + "] is not used by antenna problems (physics = antenna)");
    AntennaDef& a = p.antenna;
    SectionReader an = reader("antenna"), ms = reader("mesh");
    if (!an.exists()) throw std::runtime_error(cfg.path + ": missing [antenna] section");
    a.source = toLower(an.str("source", "gap"));
    const bool yagi = a.source == "yagi";
    if (yagi) {
        parseYagi(cfg, consts, an, ms, a);
    } else if (a.source == "gap" || a.source == "hertzian") {
        if (!cfg.sectionsWithPrefix("element").empty())
            throw std::runtime_error(cfg.path + ": [element.*] sections need source = yagi in [antenna]");
        parseSymmetricAntenna(an, ms, a);
    } else {
        an.fail("source", "expected gap (a centre-fed wire), yagi or hertzian (an ideal point dipole)");
    }
    a.limit = an.number("limit", 0.0);
    if (a.limit < 0) an.fail("limit", "must be >= 0 (V/m rms; 0 = none)");
    p.mesh.kind = "antenna";
    p.mesh.dim = 2;
    p.mesh.order = 2;
    p.time.end = 1.0 / a.frequency;  // one period, for the animated fields
    p.time.dt = p.time.end;

    SectionReader vw = reader("view");
    parseViewCommon(vw, p, "turbo", 2.0);
    p.view.field = toLower(vw.str("field", "strength_db"));
    const std::vector<std::string>& fields = yagi ? yagiFieldNames() : antennaFieldNames();
    if (std::find(fields.begin(), fields.end(), p.view.field) == fields.end()) {
        std::string list;
        for (const std::string& f : fields) list += (list.empty() ? "" : ", ") + f;
        vw.fail("field", "expected one of " + list);
    }
    if (toLower(vw.str("contours", "auto")) == "auto") {
        p.view.contours = -1;  // every 10 dB, or 24 field lines
    } else {
        p.view.contours = vw.integer("contours", 0);
        if (p.view.contours < 0 || p.view.contours > 200) vw.fail("contours", "must be auto or in [0, 200]");
    }

    SectionReader out = reader("output");
    parseOutputCommon(out, p, stem, true);
    p.output.chartMiles = out.number("chart_miles", 10.0);
    if (p.output.chartMiles < 0) out.fail("chart_miles", "must be >= 0 (miles; 0 = no range chart)");
    SectionReader pr = reader("probes");
    if (const ConfigSection* ps = cfg.section("probes")) {
        for (const ConfigEntry& e : ps->entries) {
            std::vector<double> v = pr.numbers(e.key);
            if (yagi) {
                if (v.size() != 3)
                    pr.fail(e.key, "expected name = x, y, z (along the boom, along the elements, across; m)");
                p.output.probes.push_back({e.key, v[0], v[1], v[2]});
                continue;
            }
            if (v.size() != 2) pr.fail(e.key, "expected name = rho, z (distance from the antenna axis, height; m)");
            p.output.probes.push_back({e.key, std::fabs(v[0]), v[1], 0.0});
        }
    }
}

}  // namespace

ProblemDef parseProblem(const Config& cfg) {
    ProblemDef p;
    p.configPath = cfg.path;
    const std::string stem = std::filesystem::path(cfg.path).stem().string();

    // [constants]: evaluated in order, each may use the previous ones.
    Constants consts;
    if (const ConfigSection* cs = cfg.section("constants")) {
        for (const ConfigEntry& e : cs->entries) {
            e.used = true;
            const std::string loc = (e.line > 0 ? cfg.path + ":" + std::to_string(e.line) : std::string("--set")) +
                                    ": [constants] " + e.key + ": ";
            if (e.key == "x" || e.key == "y" || e.key == "z" || e.key == "t" || e.key == "pi" || e.key == "e")
                throw std::runtime_error(loc + "'" + e.key + "' is a reserved name");
            try {
                Expr ex = Expr::parse(e.value, consts);
                if (ex.usesSpace() || ex.usesT()) throw std::runtime_error("constants cannot use x, y, z or t");
                consts[e.key] = ex.eval(0, 0, 0, 0);
            } catch (const std::runtime_error& err) {
                throw std::runtime_error(loc + err.what());
            }
        }
    }
    auto reader = [&](const std::string& name) { return SectionReader(cfg, cfg.section(name), consts); };

    SectionReader global = reader("");
    p.title = global.str("title", stem);
    const std::string physics = toLower(global.str("physics", "heat"));
    if (physics == "heat" || physics == "thermal") {
        p.physics = Physics::Heat;
    } else if (physics == "elasticity" || physics == "structural") {
        p.physics = Physics::Elasticity;
    } else if (physics == "antenna") {
        p.physics = Physics::Antenna;
        parseAntenna(cfg, consts, p, stem);
        return p;
    } else {
        global.fail("physics", "expected heat, elasticity or antenna");
    }
    const bool elastic = p.physics == Physics::Elasticity;
    // Sections that only one of the physics uses: say so instead of ignoring them.
    auto onlyFor = [&](const std::string& name, bool allowed, const char* what) {
        if (!allowed && (cfg.section(name) || !cfg.sectionsWithPrefix(name).empty()))
            throw std::runtime_error(cfg.path + ": [" + name + "] " + what);
    };
    onlyFor("initial", !elastic, "is for heat problems (elasticity starts from the undeformed shape)");
    onlyFor("source", !elastic, "is for heat problems (use [gravity] or a boundary load for elasticity)");
    onlyFor("faces", !elastic, "is for 2D heat problems");
    onlyFor("gravity", elastic, "is for elasticity problems (physics = elasticity)");

    // ---- mesh -------------------------------------------------------------
    SectionReader mesh = reader("mesh");
    if (!mesh.exists()) throw std::runtime_error(cfg.path + ": missing [mesh] section");
    const std::string mtype = toLower(mesh.str("type", ""));
    if (mtype == "tube") {
        parseTube(mesh, consts, p.mesh);
    } else if (mtype == "ibeam" || mtype == "i-beam") {
        parseIBeam(mesh, p.mesh);
    } else {
        parseBlock(mesh, mtype, p.mesh);
    }
    const int dim = p.mesh.dim;
    const std::string sp = dim == 3 ? "xyz" : "xy";
    const std::string spt = sp + "t";
    if (elastic && dim != 3) mesh.fail("type", "elasticity needs a 3D mesh (box, tube or ibeam)");
    p.mesh.order = mesh.integer("order", elastic ? 2 : 1);
    if (p.mesh.order != 1 && p.mesh.order != 2) mesh.fail("order", "expected 1 (linear) or 2 (quadratic) elements");
    if (!elastic && p.mesh.order != 1) mesh.fail("order", "heat problems use linear elements (order = 1)");

    // ---- materials --------------------------------------------------------
    SectionReader mat = reader("material");
    if (!mat.exists()) throw std::runtime_error(cfg.path + ": missing [material] section");
    p.baseMaterial.name = "base";
    auto poisson = [](const SectionReader& r, double v) {
        if (!(v > -1.0 && v < 0.5)) r.fail("poisson_ratio", "must be in (-1, 0.5)");
        return v;
    };
    if (elastic) {
        p.baseMaterial.youngs = positive(mat, "youngs_modulus", mat.numberRequired("youngs_modulus"));
        p.baseMaterial.poisson = poisson(mat, mat.numberRequired("poisson_ratio"));
        p.baseMaterial.density = mat.number("density", 0.0);
        if (p.baseMaterial.density < 0) mat.fail("density", "must be >= 0");
    } else {
        p.baseMaterial.conductivity = positive(mat, "conductivity", mat.numberRequired("conductivity"));
        p.baseMaterial.density = positive(mat, "density", mat.numberRequired("density"));
        p.baseMaterial.specificHeat = positive(mat, "specific_heat", mat.numberRequired("specific_heat"));
    }
    for (const ConfigSection* s : cfg.sectionsWithPrefix("material")) {
        SectionReader r(cfg, s, consts);
        MaterialDef m;
        m.name = s->name.substr(std::string("material.").size());
        m.region = parseRegion(r, true, dim);
        if (elastic) {
            m.youngs = positive(r, "youngs_modulus", r.number("youngs_modulus", p.baseMaterial.youngs));
            m.poisson = poisson(r, r.number("poisson_ratio", p.baseMaterial.poisson));
            m.density = r.number("density", p.baseMaterial.density);
            if (m.density < 0) r.fail("density", "must be >= 0");
        } else {
            m.conductivity = positive(r, "conductivity", r.number("conductivity", p.baseMaterial.conductivity));
            m.density = positive(r, "density", r.number("density", p.baseMaterial.density));
            m.specificHeat = positive(r, "specific_heat", r.number("specific_heat", p.baseMaterial.specificHeat));
        }
        p.materials.push_back(m);
    }

    // ---- initial condition ------------------------------------------------
    if (!elastic) {
        SectionReader init = reader("initial");
        if (!init.exists()) throw std::runtime_error(cfg.path + ": missing [initial] section");
        p.initial = init.exprRequired("temperature", sp.c_str());
    }

    // ---- boundary conditions ----------------------------------------------
    for (const ConfigSection* s : cfg.sectionsWithPrefix("boundary")) {
        SectionReader r(cfg, s, consts);
        BoundaryDef b;
        b.name = s->name.substr(std::string("boundary.").size());
        for (const std::string& part : splitTopLevel(r.str("side", b.name))) {
            if (part.empty()) r.fail("side", "empty side name");
            b.sides.push_back(toLower(part));
        }
        b.where = r.expr("where", "", sp.c_str());
        const std::string type = toLower(r.strRequired("type"));
        if (elastic) {
            auto vector3 = [&](const char* key, const char* allowed) {
                std::vector<Expr> v = r.exprList(key, allowed);
                if (v.size() != 3) r.fail(key, std::string("expected ") + key + " = x, y, z components");
                for (int a = 0; a < 3; ++a) b.vec[a] = v[a];
            };
            if (type == "fixed" || type == "clamped") {
                b.support = SupportType::Fixed;
            } else if (type == "displacement" || type == "support") {
                b.support = SupportType::Displacement;
                const char* keys[3] = {"ux", "uy", "uz"};
                for (int a = 0; a < 3; ++a) b.u[a] = r.expr(keys[a], "", spt.c_str());
                if (!b.u[0].valid() && !b.u[1].valid() && !b.u[2].valid())
                    r.fail("type", "a displacement boundary needs at least one of ux, uy, uz (e.g. uz = 0 for a roller)");
            } else if (type == "pressure") {
                b.support = SupportType::Pressure;
                b.pressure = r.exprRequired("pressure", spt.c_str());
            } else if (type == "traction") {
                b.support = SupportType::Traction;
                vector3("traction", spt.c_str());
            } else if (type == "force") {
                b.support = SupportType::Force;
                vector3("force", "t");
            } else if (type == "free") {
                b.support = SupportType::Free;
            } else {
                r.fail("type", "expected fixed, displacement, pressure, traction, force or free");
            }
            if (b.support == SupportType::Fixed || b.support == SupportType::Displacement)
                b.nodes = r.expr("nodes", "", sp.c_str());
            else if (r.has("nodes"))
                r.fail("nodes", "only supports (fixed, displacement) can be narrowed to nodes");
            p.boundaries.push_back(b);
            continue;
        }
        if (type == "dirichlet" || type == "temperature" || type == "fixed") {
            b.type = BcType::Dirichlet;
            b.temperature = r.exprRequired("temperature", sp.c_str());
        } else if (type == "neumann" || type == "flux") {
            b.type = BcType::Neumann;
            b.flux = r.exprRequired("flux", spt.c_str());
        } else if (type == "robin" || type == "convection") {
            b.type = BcType::Robin;
            b.h = r.exprRequired("h", sp.c_str());
            b.ambient = r.exprRequired("ambient", spt.c_str());
        } else if (type == "insulated" || type == "adiabatic") {
            b.type = BcType::Insulated;
        } else {
            r.fail("type", "expected dirichlet, neumann, robin or insulated");
        }
        p.boundaries.push_back(b);
    }

    // ---- heat sources -----------------------------------------------------
    for (const ConfigSection* s : cfg.sectionsWithPrefix("source")) {
        SectionReader r(cfg, s, consts);
        SourceDef src;
        src.name = s->name.substr(std::string("source.").size());
        src.region = parseRegion(r, false, dim);
        const bool hasPower = r.has("power"), hasDensity = r.has("power_density");
        if (hasPower == hasDensity) r.fail("power", "specify exactly one of power [W] or power_density [W/m^3]");
        if (hasPower) {
            src.total = true;
            src.value = r.expr("power", "", "t");
        } else {
            src.value = r.expr("power_density", "", spt.c_str());
        }
        p.sources.push_back(src);
    }

    // ---- plate faces (2D plate model) ---------------------------------------
    SectionReader faces = reader("faces");
    if (dim == 3) {
        if (faces.exists())
            throw std::runtime_error(cfg.path + ": [faces] is the 2D plate model; in 3D put robin boundaries on the "
                                                "faces instead (e.g. [boundary.air] side = top, bottom)");
    } else {
        p.faceH = faces.number("h", 0.0);
        if (p.faceH < 0) faces.fail("h", "must be >= 0");
        if (p.faceH > 0 && !faces.has("ambient")) faces.fail("ambient", "required when h > 0");
        p.faceAmbient = faces.expr("ambient", "0", spt.c_str());
        p.faceCount = faces.integer("count", 2);
        if (p.faceCount != 1 && p.faceCount != 2) faces.fail("count", "must be 1 or 2");
    }

    // ---- gravity (elasticity) -----------------------------------------------
    SectionReader grav = reader("gravity");
    if (grav.exists()) {
        std::vector<Expr> g = grav.exprList("acceleration", "t");
        if (g.size() != 3) grav.fail("acceleration", "expected acceleration = gx, gy, gz [m/s^2], e.g. 0, 0, -9.81");
        p.hasGravity = true;
        for (int a = 0; a < 3; ++a) p.gravity[a] = g[a];
        if (!(p.baseMaterial.density > 0))
            mat.fail("density", "gravity needs the density of the material (kg/m^3)");
    }

    // ---- verification -----------------------------------------------------
    SectionReader ver = reader("verify");
    if (elastic) {
        const char* keys[3] = {"ux", "uy", "uz"};
        for (int a = 0; a < 3; ++a) {
            p.exactU[a] = ver.expr(keys[a], "", spt.c_str());
            if (p.exactU[a].valid()) p.hasExact = true;
        }
    } else if (ver.has("exact")) {
        p.hasExact = true;
        p.exact = ver.expr("exact", "", spt.c_str());
    }

    // ---- time integration -------------------------------------------------
    SectionReader tm = reader("time");
    if (elastic) {
        // Every step is a static equilibrium under the loads at time t, so t can
        // ramp a load up or move it; without [time] there is a single step.
        p.time.end = positive(tm, "end", tm.number("end", 1.0));
        p.time.dt = positive(tm, "dt", tm.number("dt", p.time.end));
        p.time.scheme = "static";
    } else {
        if (!tm.exists()) throw std::runtime_error(cfg.path + ": missing [time] section");
        p.time.end = positive(tm, "end", tm.numberRequired("end"));
        if (toLower(tm.str("dt", "auto")) == "auto") {
            p.time.dt = 0.0;
        } else {
            p.time.dt = positive(tm, "dt", tm.number("dt", 0.0));
        }
        p.time.scheme = toLower(tm.str("scheme", "backward_euler"));
        if (p.time.scheme == "explicit" || p.time.scheme == "forward_euler") {
            p.time.scheme = "explicit";
            p.time.theta = 0.0;
        } else if (p.time.scheme == "backward_euler" || p.time.scheme == "implicit") {
            p.time.scheme = "backward_euler";
            p.time.theta = 1.0;
        } else if (p.time.scheme == "crank_nicolson" || p.time.scheme == "cn") {
            p.time.scheme = "crank_nicolson";
            p.time.theta = 0.5;
        } else if (p.time.scheme == "theta") {
            p.time.theta = tm.numberRequired("theta");
            if (p.time.theta < 0 || p.time.theta > 1) tm.fail("theta", "must be in [0, 1]");
        } else {
            tm.fail("scheme", "expected explicit, backward_euler, crank_nicolson or theta");
        }
        p.time.mass = toLower(tm.str("mass", "auto"));
        if (p.time.mass != "auto" && p.time.mass != "consistent" && p.time.mass != "lumped")
            tm.fail("mass", "expected auto, consistent or lumped");
    }

    // ---- linear solver ----------------------------------------------------
    SectionReader sv = reader("solver");
    p.solver.tolerance = sv.number("tolerance", elastic ? 1e-8 : 1e-6);
    if (!(p.solver.tolerance > 0 && p.solver.tolerance < 1)) sv.fail("tolerance", "must be in (0, 1)");
    p.solver.maxIterations = sv.integer("max_iterations", elastic ? 500 : 1000);
    if (p.solver.maxIterations < 1) sv.fail("max_iterations", "must be >= 1");

    // ---- live view ----------------------------------------------------------
    SectionReader vw = reader("view");
    parseViewCommon(vw, p, elastic ? "turbo" : "inferno", 12.0);
    p.view.contours = vw.integer("contours", 10);
    if (p.view.contours < 0 || p.view.contours > 200) vw.fail("contours", "must be in [0, 200]");
    if (elastic) {
        // The colour bar unit follows the field (mm or MPa).
        p.view.field = toLower(vw.str("field", "von_mises"));
        if (std::find(kElasticFields.begin(), kElasticFields.end(), p.view.field) == kElasticFields.end()) {
            std::string list;
            for (const std::string& f : kElasticFields) list += (list.empty() ? "" : ", ") + f;
            vw.fail("field", "expected one of " + list);
        }
        if (toLower(vw.str("scale", "auto")) == "auto") {
            p.view.scale = 0.0;
        } else {
            p.view.scale = vw.number("scale", 0.0);
            if (p.view.scale < 0) vw.fail("scale", "must be auto or >= 0 (0 = auto, 1 = true scale)");
        }
    } else {
        p.view.unit = vw.str("unit", p.view.unit);
    }
    if (dim == 3) {
        const std::string mode = toLower(vw.str("mode", elastic ? "surface" : "octant"));
        p.view.mode = -1;
        for (int i = 0; i < 4; ++i)
            if (mode == kViewModes[i]) p.view.mode = i;
        if (p.view.mode < 0) vw.fail("mode", "expected surface, clip, octant or slices");
        const std::string axis = toLower(vw.str("axis", "x"));
        if (axis != "x" && axis != "y" && axis != "z") vw.fail("axis", "expected x, y or z");
        p.view.axis = axis[0] - 'x';
        const std::vector<double> cut = vw.numbers("cut");
        if (!cut.empty()) {
            if (cut.size() != 3) vw.fail("cut", "expected cut = x, y, z");
            p.view.cutSet = true;
            std::copy(cut.begin(), cut.end(), p.view.cut);
        }
        p.view.yaw = vw.number("yaw", -60.0);
        p.view.pitch = std::clamp(vw.number("pitch", 25.0), -89.0, 89.0);
        p.view.zoom = positive(vw, "zoom", vw.number("zoom", 1.0));
        p.view.spin = vw.number("spin", 0.0);
    }

    // ---- file output --------------------------------------------------------
    SectionReader out = reader("output");
    if (toLower(out.str("interval", "auto")) == "auto") {
        p.output.interval = elastic ? p.time.dt : p.time.end / 120.0;
    } else {
        p.output.interval = positive(out, "interval", out.number("interval", 0.0));
    }
    parseOutputCommon(out, p, stem, false);

    SectionReader pr = reader("probes");
    if (const ConfigSection* ps = cfg.section("probes")) {
        for (const ConfigEntry& e : ps->entries) {
            std::vector<double> v = pr.numbers(e.key);
            if (static_cast<int>(v.size()) != dim) pr.fail(e.key, dim == 3 ? "expected name = x, y, z" : "expected name = x, y");
            p.output.probes.push_back({e.key, v[0], v[1], dim == 3 ? v[2] : 0.0});
        }
    }
    return p;
}

}  // namespace fc
