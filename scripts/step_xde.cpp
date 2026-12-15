// Optional inspection converter. No OCCT linkage in PyRITE or on workers.
#include <gp_Lin.hxx>
#include <gp_Pln.hxx>
#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRep_Tool.hxx>
#include <STEPCAFControl_Reader.hxx>
#include <Standard_Version.hxx>
#include <TDF_Tool.hxx>
#include <TDataStd_Name.hxx>
#include <TDocStd_Document.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <XCAFDoc_DocumentTool.hxx>
#include <XCAFDoc_ShapeTool.hxx>
#include <nlohmann/json.hpp>

#include <array>
#include <set>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using json = nlohmann::json;
using Shapes = XCAFDoc_ShapeTool;

static std::string name(const TDF_Label& label) {
    Handle(TDataStd_Name) attr;
    if (!label.FindAttribute(TDataStd_Name::GetID(), attr)) return {};
    const auto& value = attr->Get();
    std::string text(value.LengthOfCString(), '\0');
    auto buffer = text.data();
    value.ToUTF8CString(buffer);
    return text;
}

static json triangles(const TopoDS_Shape& shape, double chord, double angle) {
    if (shape.ShapeType() != TopAbs_SOLID || !BRepCheck_Analyzer(shape).IsValid())
        throw std::runtime_error("expected one valid solid per leaf");
    BRepMesh_IncrementalMesh mesh(shape, chord, false, angle);
    if (!mesh.IsDone()) throw std::runtime_error("meshing failed");
    json result = json::array();
    for (TopExp_Explorer faces(shape, TopAbs_FACE); faces.More(); faces.Next()) {
        const auto& face = TopoDS::Face(faces.Current());
        TopLoc_Location location;
        auto data = BRep_Tool::Triangulation(face, location);
        if (data.IsNull()) throw std::runtime_error("unmeshed face");
        for (int i = 1; i <= data->NbTriangles(); ++i) {
            int a, b, c;
            data->Triangle(i).Get(a, b, c);
            if (face.Orientation() == TopAbs_REVERSED) std::swap(b, c);
            json row = json::array();
            for (int index : {a, b, c}) {
                auto p = data->Node(index).Transformed(location.Transformation());
                row.push_back({p.X(), p.Y(), p.Z()});
            }
            result.push_back(std::move(row));
        }
    }
    return result;
}

// Only exact local boxes. Keep the analytic record independent of tessellation.
using Point = std::array<double, 3>;
using Corners = std::set<Point>;

static json rectangular_bounds(const TopoDS_Shape& shape) {
    std::set<Corners> faces;
    std::array<std::set<double>, 3> coordinates;
    for (TopExp_Explorer it(shape, TopAbs_FACE); it.More(); it.Next()) {
        const auto& face = TopoDS::Face(it.Current());
        BRepAdaptor_Surface surface(face);
        if (surface.GetType() != GeomAbs_Plane) return nullptr;
        auto plane = surface.Plane();
        auto normal = plane.Axis().Direction();
        if (std::abs(normal.X()) + std::abs(normal.Y()) + std::abs(normal.Z()) != 1.0)
            return nullptr;
        Corners corners;
        int edge_count = 0;
        for (TopExp_Explorer edges(face, TopAbs_EDGE); edges.More(); edges.Next()) {
            const auto& edge = TopoDS::Edge(edges.Current());
            BRepAdaptor_Curve curve(edge);
            if (++edge_count > 4 || curve.GetType() != GeomAbs_Line)
                return nullptr;
            auto line = curve.Line();
            Corners ends;
            for (TopExp_Explorer vertices(edge, TopAbs_VERTEX); vertices.More(); vertices.Next()) {
                auto p = BRep_Tool::Pnt(TopoDS::Vertex(vertices.Current()));
                for (int k = 1; k <= 3; ++k) {
                    if (normal.Coord(k) != 0 && p.Coord(k) != plane.Location().Coord(k))
                        return nullptr;
                    if (line.Direction().Coord(k) == 0 && p.Coord(k) != line.Location().Coord(k))
                        return nullptr;
                }
                ends.insert({p.X(), p.Y(), p.Z()});
            }
            if (ends.size() != 2) return nullptr;
            int changes = 0;
            for (int i = 0; i < 3; ++i) {
                bool varies = (*ends.begin())[i] != (*ends.rbegin())[i];
                if (varies != (line.Direction().Coord(i + 1) != 0)) return nullptr;
                changes += varies;
            }
            if (changes != 1) return nullptr;
            corners.insert(ends.begin(), ends.end());
        }
        if (edge_count != 4 || corners.size() != 4 || !faces.insert(corners).second)
            return nullptr;
        for (const auto& corner : corners)
            for (int i = 0; i < 3; ++i)
                coordinates[i].insert(corner[i]);
    }
    if (faces.size() != 6) return nullptr;
    Point lo, hi;
    for (int i = 0; i < 3; ++i) {
        if (coordinates[i].size() != 2) return nullptr;
        lo[i] = *coordinates[i].begin();
        hi[i] = *coordinates[i].rbegin();
        if (!(hi[i] - lo[i] > Precision::Confusion())) return nullptr;
    }
    for (int i = 0; i < 3; ++i) {
        for (double side : coordinates[i]) {
            Corners expected;
            for (double x : coordinates[0])
                for (double y : coordinates[1])
                    for (double z : coordinates[2]) {
                        Point p{x, y, z};
                        if (p[i] == side) expected.insert(p);
                    }
            if (!faces.count(expected)) return nullptr;
        }
    }
    return json::array({lo, hi});
}

static void visit(const TDF_Label& node, const TopLoc_Location& parent, std::string path,
                  double chord, double angle, json& output) {
    TDF_Label definition = node;
    TopLoc_Location world = parent;
    if (Shapes::IsReference(node)) {
        if (!Shapes::GetReferredShape(node, definition))
            throw std::runtime_error(path + ": unresolved reference");
        world = parent * Shapes::GetLocation(node);
    }
    TCollection_AsciiString entry;
    TDF_Tool::Entry(definition, entry);
    std::string id = entry.ToCString();
    auto tr = world.Transformation();
    json transform = json::array();
    for (int i = 1; i <= 3; ++i)
        transform.push_back({tr.Value(i,1), tr.Value(i,2), tr.Value(i,3), tr.Value(i,4)});
    bool assembly = Shapes::IsAssembly(definition);
    output["nodes"][path] = {{"definition", id}, {"label", name(node)},
                             {"definition_label", name(definition)},
                             {"assembly", assembly}, {"lab_mm", transform}};
    if (assembly) {
        TDF_LabelSequence children;
        Shapes::GetComponents(definition, children);
        if (children.IsEmpty()) throw std::runtime_error(path + ": empty assembly");
        for (int i = 1; i <= children.Length(); ++i)
            visit(children.Value(i), world, path + "/" + std::to_string(i), chord, angle, output);
    } else if (!output["definitions"].contains(id)) {
        try {
            auto shape = Shapes::GetShape(definition);
            output["definitions"][id] = triangles(shape, chord, angle);
            auto bounds = rectangular_bounds(shape);
            if (!bounds.is_null()) output["box_bounds_mm"][id] = bounds;
        } catch (const std::exception& e) {
            throw std::runtime_error(path + ": " + e.what());
        }
    }
}

int main(int argc, char** argv) try {
    if (argc != 5) throw std::runtime_error("expected input.step chord_mm angle_rad output.json");
    double chord = std::stod(argv[2]), angle = std::stod(argv[3]);
    if (!(chord > Precision::Confusion() && std::isfinite(chord)
          && angle > Precision::Angular() && angle < 3.141592653589793))
        throw std::runtime_error("unresolved chord_mm or angle_rad");
    STEPCAFControl_Reader reader;
    if (reader.ReadFile(argv[1]) != IFSelect_RetDone) throw std::runtime_error("STEP read failed");
    TColStd_SequenceOfAsciiString length, angular, solid;
    reader.ChangeReader().FileUnits(length, angular, solid);
    if (length.Length() != 1 || length.First().IsEmpty())
        throw std::runtime_error("missing or mixed STEP length units");
    reader.ChangeReader().SetSystemLengthUnit(1.0);
    Handle(TDocStd_Document) doc = new TDocStd_Document("BinXCAF");
    if (!reader.Transfer(doc) || !reader.ExternFiles().IsEmpty())
        throw std::runtime_error("incomplete STEP transfer or unsupported external references");
    TDF_LabelSequence roots;
    XCAFDoc_DocumentTool::ShapeTool(doc->Main())->GetFreeShapes(roots);
    if (roots.IsEmpty()) throw std::runtime_error("no STEP roots");
    json output = {{"occt", OCC_VERSION_COMPLETE}, {"source_unit", length.First().ToCString()}};
    for (int i = 1; i <= roots.Length(); ++i)
        visit(roots.Value(i), {}, "/" + std::to_string(i), chord, angle, output);
    std::ofstream file(argv[4]);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file << output << std::endl;
    return 0;
} catch (const Standard_Failure& e) {
    std::cerr << e.GetMessageString() << std::endl;
    return 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
