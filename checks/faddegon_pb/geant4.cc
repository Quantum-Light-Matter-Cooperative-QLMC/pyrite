// Analog forward fluence for the Faddegon 4-degree Pb case (#1042).
#include "G4Box.hh"
#include "G4Electron.hh"
#include "G4EmParameters.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Event.hh"
#include "G4Gamma.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4PhysicalConstants.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4Tubs.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "G4VProcess.hh"
#include "Randomize.hh"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr double world_half = 3.5 * m;

struct Layer {
    std::string name;
    double lo_cm, hi_cm;
    std::vector<std::pair<std::string, double>> composition;
};

struct Ring {
    double radius, cosine_low, cosine_high;
};

struct Case {
    double beam_eV, beam_z_cm, beam_radius_cm, lead_radius_cm, photon_cutoff_eV;
    std::vector<Layer> layers;
    std::vector<Ring> rings;

    explicit Case(const std::string& path) {
        std::ifstream in(path);
        int layers_count = 0;
        int rings_count = 0;
        in >> beam_eV >> beam_z_cm >> beam_radius_cm >> lead_radius_cm >> photon_cutoff_eV
           >> layers_count >> rings_count;
        if (!in || layers_count < 1 || rings_count < 1) {
            throw std::runtime_error("invalid Faddegon case header");
        }
        for (int i = 0; i < layers_count; ++i) {
            Layer layer;
            int elements = 0;
            in >> layer.name >> layer.lo_cm >> layer.hi_cm >> elements;
            if (!in || elements < 1 || layer.hi_cm <= layer.lo_cm) {
                throw std::runtime_error("invalid Faddegon layer");
            }
            for (int j = 0; j < elements; ++j) {
                std::string symbol;
                double density = 0.;
                in >> symbol >> density;
                if (!in || !(density > 0.)) {
                    throw std::runtime_error("invalid elemental number density");
                }
                layer.composition.emplace_back(symbol, density);
            }
            layers.push_back(std::move(layer));
        }
        for (int i = 0; i < rings_count; ++i) {
            double radius_cm = 0., lower_deg = 0., upper_deg = 0.;
            in >> radius_cm >> lower_deg >> upper_deg;
            if (!in || !(radius_cm > 0.) || radius_cm * cm >= world_half
                || lower_deg < 0. || upper_deg > 180. || upper_deg <= lower_deg) {
                throw std::runtime_error("invalid scoring ring");
            }
            rings.push_back({radius_cm * cm, std::cos(upper_deg * deg), std::cos(lower_deg * deg)});
        }
    }
};

G4Material* material(const Layer& layer) {
    auto* nist = G4NistManager::Instance();
    std::vector<std::pair<G4Element*, double>> components;
    double total = 0.;
    for (const auto& [symbol, number_density] : layer.composition) {
        auto* element = nist->FindOrBuildElement(symbol);
        if (!element) throw std::runtime_error("unknown element " + symbol);
        const double density = number_density / (angstrom * angstrom * angstrom)
                               * element->GetA() / Avogadro;
        total += density;
        components.emplace_back(element, density);
    }
    const auto state = layer.name == "air" ? kStateGas : kStateSolid;
    auto* result = new G4Material("Case_" + layer.name, total, components.size(), state);
    for (const auto& [element, density] : components) {
        result->AddElement(element, density / total);
    }
    return result;
}

class Detector : public G4VUserDetectorConstruction {
public:
    explicit Detector(const Case& setup) : setup_(setup) {}
    G4VPhysicalVolume* Construct() override {
        auto* vacuum = G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic");
        auto* bounds = new G4Box("World", world_half, world_half, world_half);
        auto* world = new G4LogicalVolume(bounds, vacuum, "World");
        auto* root = new G4PVPlacement(nullptr, {}, world, "World", nullptr, false, 0);
        std::map<std::string, G4Material*> materials;
        for (std::size_t i = 0; i < setup_.layers.size(); ++i) {
            const auto& layer = setup_.layers[i];
            const auto name = layer.name + std::to_string(i);
            const double half_z = (layer.hi_cm - layer.lo_cm) * cm / 2;
            G4VSolid* solid;
            if (layer.name == "lead") {
                solid = new G4Tubs(name, 0., setup_.lead_radius_cm * cm, half_z, 0., twopi);
            } else {
                solid = new G4Box(name, world_half, world_half, half_z);
            }
            auto [entry, inserted] = materials.try_emplace(layer.name, nullptr);
            if (inserted) entry->second = material(layer);
            auto* volume = new G4LogicalVolume(solid, entry->second, name);
            const double z = (layer.hi_cm + layer.lo_cm) * cm / 2;
            auto* physical = new G4PVPlacement(
                nullptr, {0., 0., z}, volume, name, world, false, static_cast<int>(i));
            if (physical->CheckOverlaps(1000, 1. * nm, false)) {
                throw std::runtime_error("overlapping volume " + name);
            }
        }
        return root;
    }
private:
    const Case& setup_;
};

class Physics : public G4VModularPhysicsList {
public:
    Physics() {
        RegisterPhysics(new G4EmStandardPhysics_option4());
        G4EmParameters::Instance()->SetLowestElectronEnergy(100. * keV);
        SetDefaultCutValue(1. * um);
    }
};

class Gun : public G4VUserPrimaryGeneratorAction {
public:
    explicit Gun(const Case& setup) : setup_(setup) {
        gun_.SetParticleDefinition(G4Electron::Electron());
        gun_.SetParticleEnergy(setup_.beam_eV * eV);
        gun_.SetParticleMomentumDirection({0., 0., 1.});
    }
    void GeneratePrimaries(G4Event* event) override {
        const double radius = setup_.beam_radius_cm * cm * std::sqrt(G4UniformRand());
        const double phi = twopi * G4UniformRand();
        gun_.SetParticlePosition({radius * std::cos(phi), radius * std::sin(phi), setup_.beam_z_cm * cm});
        gun_.GeneratePrimaryVertex(event);
    }
private:
    const Case& setup_;
    G4ParticleGun gun_{1};
};

class Events : public G4UserEventAction {
public:
    void BeginOfEventAction(const G4Event* event) override { id = event->GetEventID(); }
    int id = -1;
};

class Scorer : public G4UserSteppingAction {
public:
    Scorer(const Case& setup, const Events& event, std::ostream& output, bool tag)
        : setup_(setup), event_(event), output_(output), tag_(tag) {}
    void UserSteppingAction(const G4Step* step) override {
        const auto* pre = step->GetPreStepPoint();
        const double energy = pre->GetKineticEnergy() / eV;
        if (step->GetTrack()->GetDefinition() != G4Gamma::Gamma()
            || energy <= setup_.photon_cutoff_eV) return;
        const auto start = pre->GetPosition();
        const auto chord = step->GetPostStepPoint()->GetPosition() - start;
        const double length = chord.mag();
        if (length <= 0.) return;
        const auto direction = chord / length;
        const double along = start.dot(direction);
        const double radius_sq = start.mag2();
        for (std::size_t i = 0; i < setup_.rings.size(); ++i) {
            const auto& ring = setup_.rings[i];
            const double discriminant = along * along + ring.radius * ring.radius - radius_sq;
            if (discriminant <= 0.) continue;
            // Outward intersection of this step with the reference sphere.
            const double distance = -along + std::sqrt(discriminant);
            if (distance <= 0. || distance > length) continue;
            const double cosine = (start.z() + distance * direction.z()) / ring.radius;
            if (cosine >= ring.cosine_low && cosine < ring.cosine_high) {
                output_ << event_.id << ',' << i << ',' << energy;
                if (tag_) {
                    const auto* track = step->GetTrack();
                    const auto* volume = track->GetLogicalVolumeAtVertex();
                    const auto* creator = track->GetCreatorProcess();
                    output_ << ',' << (volume ? volume->GetName() : "unknown")
                            << ',' << (creator ? creator->GetProcessName() : "unknown");
                }
                output_ << '\n';
            }
        }
    }
private:
    const Case& setup_;
    const Events& event_;
    std::ostream& output_;
    bool tag_;
};
}  // namespace

int main(int argc, char** argv) {
    const bool tag = argc == 6 && std::string(argv[5]) == "--tag-layers";
    if (argc != 5 && !tag) {
        std::cerr << "usage: faddegon_pb_geant4 CASE HISTORIES SEED OUTPUT.csv [--tag-layers]\n";
        return 2;
    }
    const Case setup(argv[1]);
    const int histories = std::stoi(argv[2]);
    const long seed = std::stol(argv[3]);
    if (histories <= 0 || seed <= 0) return 2;
    std::ofstream output(argv[4]);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output << "event,ring,energy_eV" << (tag ? ",birth_volume,creator" : "") << '\n'
           << std::setprecision(17);

    G4Random::setTheSeed(seed);
    G4RunManager run;
    run.SetUserInitialization(new Detector(setup));
    run.SetUserInitialization(new Physics());
    auto* events = new Events();
    run.SetUserAction(new Gun(setup));
    run.SetUserAction(events);
    run.SetUserAction(new Scorer(setup, *events, output, tag));
    run.Initialize();
    // Overlap probes and initialization must not consume the production stream.
    G4Random::setTheSeed(seed);
    run.BeamOn(histories);
    output.close();
    std::cout << "complete " << histories << " seed " << seed << ' ' << G4Version << '\n';
}
