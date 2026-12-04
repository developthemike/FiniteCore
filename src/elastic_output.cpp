#include "elastic_output.h"

#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace fc {

namespace fs = std::filesystem;

ElasticOutput::ElasticOutput(const ProblemDef& p, const Mesh& mesh, const ElasticModel& em)
    : mesh_(mesh), em_(em), dir_(p.output.directory), csv_(p.output.csv), vtk_(p.output.vtk), exact_(p.hasExact) {
    for (const ProbeDef& pr : p.output.probes) probeNames_.push_back(pr.name);
    if (!csv_ && !vtk_) return;
    fs::create_directories(dir_);
    if (vtk_) fs::create_directories(fs::path(dir_) / "vtk");
    if (csv_) {
        csvFile_.open((fs::path(dir_) / "timeseries.csv").string());
        if (!csvFile_) throw std::runtime_error("cannot write " + dir_ + "/timeseries.csv");
        // SI units throughout: m, Pa, N.
        csvFile_ << "time,step,cg_iterations,ux_min,ux_max,uy_min,uy_max,uz_min,uz_max,u_max,von_mises_max,"
                    "load_x,load_y,load_z,reaction_x,reaction_y,reaction_z";
        for (const std::string& n : probeNames_)
            csvFile_ << ",probe_" << n << "_ux,probe_" << n << "_uy,probe_" << n << "_uz,probe_" << n << "_von_mises";
        if (exact_) csvFile_ << ",err_max";
        csvFile_ << "\n";
    }
}

void ElasticOutput::write(const ElasticState& s) {
    if (csv_) {
        char buf[64];
        auto put = [&](double v) {
            std::snprintf(buf, sizeof(buf), ",%.9g", v);
            csvFile_ << buf;
        };
        std::snprintf(buf, sizeof(buf), "%.10g,%d,%d", s.t, s.step, s.iterations);
        csvFile_ << buf;
        for (int c = 0; c < 3; ++c) {
            put(s.umin[c]);
            put(s.umax[c]);
        }
        put(s.umag);
        put(s.vonMises);
        for (double v : s.load) put(v);
        for (double v : s.reaction) put(v);
        for (const auto& pr : s.probes)
            for (double v : pr) put(v);
        if (exact_) put(s.errMax);
        csvFile_ << "\n";
        csvFile_.flush();
    }
    if (vtk_) {
        char name[64];
        std::snprintf(name, sizeof(name), "field_%05d.vtu", frame_);
        pvd_.emplace_back(s.t, std::string("vtk/") + name);
        writeVtu((fs::path(dir_) / "vtk" / name).string(), s);
    }
    ++frame_;
}

void ElasticOutput::writeVtu(const std::string& path, const ElasticState& s) const {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    const Mesh& m = mesh_;
    const size_t n = m.numNodes(), ne = m.numCells();
    std::fprintf(f, "<?xml version=\"1.0\"?>\n");
    std::fprintf(f, "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    std::fprintf(f, "  <UnstructuredGrid>\n");
    std::fprintf(f, "    <FieldData>\n      <DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"ascii\">%.10g</DataArray>\n    </FieldData>\n", s.t);
    std::fprintf(f, "    <Piece NumberOfPoints=\"%zu\" NumberOfCells=\"%zu\">\n", n, ne);
    std::fprintf(f, "      <PointData Vectors=\"displacement\" Scalars=\"von_mises\" Tensors=\"stress\">\n");
    std::fprintf(f, "        <DataArray type=\"Float32\" Name=\"displacement\" NumberOfComponents=\"3\" format=\"ascii\">\n");
    for (size_t i = 0; i < n; ++i) std::fprintf(f, "%.7g %.7g %.7g\n", s.u[3 * i], s.u[3 * i + 1], s.u[3 * i + 2]);
    std::fprintf(f, "        </DataArray>\n");
    std::fprintf(f, "        <DataArray type=\"Float32\" Name=\"von_mises\" format=\"ascii\">\n");
    for (size_t i = 0; i < n; ++i) {
        const double sg[6] = {s.stress[6 * i], s.stress[6 * i + 1], s.stress[6 * i + 2],
                              s.stress[6 * i + 3], s.stress[6 * i + 4], s.stress[6 * i + 5]};
        std::fprintf(f, "%.7g\n", vonMises(sg));
    }
    std::fprintf(f, "        </DataArray>\n");
    // Symmetric tensor in ParaView's order: xx yy zz xy yz xz.
    std::fprintf(f, "        <DataArray type=\"Float32\" Name=\"stress\" NumberOfComponents=\"6\" format=\"ascii\">\n");
    for (size_t i = 0; i < n; ++i)
        std::fprintf(f, "%.7g %.7g %.7g %.7g %.7g %.7g\n", s.stress[6 * i], s.stress[6 * i + 1], s.stress[6 * i + 2],
                     s.stress[6 * i + 3], s.stress[6 * i + 4], s.stress[6 * i + 5]);
    std::fprintf(f, "        </DataArray>\n      </PointData>\n");
    std::fprintf(f, "      <CellData Scalars=\"youngs_modulus\">\n");
    std::fprintf(f, "        <DataArray type=\"Float32\" Name=\"youngs_modulus\" format=\"ascii\">\n");
    for (size_t e = 0; e < ne; ++e) {
        const double lam = em_.lambda[e], mu = em_.mu[e];
        std::fprintf(f, "%.7g\n", mu * (3.0 * lam + 2.0 * mu) / (lam + mu));
    }
    std::fprintf(f, "        </DataArray>\n      </CellData>\n");
    std::fprintf(f, "      <Points>\n        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n");
    for (size_t i = 0; i < n; ++i) std::fprintf(f, "%.12g %.12g %.12g\n", m.x[i], m.y[i], m.z[i]);
    std::fprintf(f, "        </DataArray>\n      </Points>\n      <Cells>\n");
    std::fprintf(f, "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n");
    for (size_t e = 0; e < ne; ++e)
        std::fprintf(f, "%u %u %u %u\n", m.cells[4 * e], m.cells[4 * e + 1], m.cells[4 * e + 2], m.cells[4 * e + 3]);
    std::fprintf(f, "        </DataArray>\n        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n");
    for (size_t e = 0; e < ne; ++e) std::fprintf(f, "%zu\n", 4 * (e + 1));
    std::fprintf(f, "        </DataArray>\n        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n");
    for (size_t e = 0; e < ne; ++e) std::fprintf(f, "10\n");  // VTK_TETRA
    std::fprintf(f, "        </DataArray>\n      </Cells>\n    </Piece>\n  </UnstructuredGrid>\n</VTKFile>\n");
    std::fclose(f);
}

void ElasticOutput::finish() {
    if (csvFile_.is_open()) csvFile_.close();
    if (vtk_ && !pvd_.empty()) {
        const std::string path = (fs::path(dir_) / "field.pvd").string();
        if (std::FILE* f = std::fopen(path.c_str(), "w")) {
            std::fprintf(f, "<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n  <Collection>\n");
            for (const auto& [t, file] : pvd_)
                std::fprintf(f, "    <DataSet timestep=\"%.10g\" group=\"\" part=\"0\" file=\"%s\"/>\n", t, file.c_str());
            std::fprintf(f, "  </Collection>\n</VTKFile>\n");
            std::fclose(f);
        }
        pvd_.clear();
    }
}

std::vector<std::string> ElasticOutput::writtenFiles() const {
    std::vector<std::string> out;
    if (csv_) out.push_back("timeseries.csv");
    if (vtk_) out.push_back("field.pvd (+ vtk/*.vtu)");
    return out;
}

}  // namespace fc
