// Independent silicon depth tally for #488. All particles contribute.
#include "G4Box.hh"
#include "G4Electron.hh"
#include "G4EmParameters.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "Randomize.hh"

#include <array>
#include <fstream>
#include <iomanip>
#include <string>
#include <stdexcept>

namespace {
constexpr std::array<double, 6> edges_um{0., 0.8, 1.6, 2.4, 3.2, 10.};

class Detector : public G4VUserDetectorConstruction {
public:
    G4VPhysicalVolume* Construct() override {
        auto* nist = G4NistManager::Instance();
        auto* world = new G4LogicalVolume(new G4Box("world", cm, cm, cm),
                                          nist->FindOrBuildMaterial("G4_Galactic"), "world");
        auto* root = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, -1);
        auto* silicon = new G4Material("Si", 2.32915 * g / cm3, 1);
        silicon->AddElement(nist->FindOrBuildElement("Si"), 1.0);
        for (int i = 0; i < 5; ++i) {
            const double lo = edges_um[i] * um, hi = edges_um[i + 1] * um;
            auto* box = new G4Box("bin", 2.5 * mm, 2.5 * mm, (hi - lo) / 2);
            auto* volume = new G4LogicalVolume(box, silicon, "bin");
            auto* slab = new G4PVPlacement(nullptr, {0., 0., (hi + lo) / 2}, volume,
                                           "bin", world, false, i);
            if (slab->CheckOverlaps()) throw std::runtime_error("overlapping slices");
        }
        return root;
    }
};

class Physics : public G4VModularPhysicsList {
public:
    Physics(double cutoff, double range) {
        RegisterPhysics(new G4EmStandardPhysics_option4());
        G4EmParameters::Instance()->SetLowestElectronEnergy(cutoff * keV);
        SetDefaultCutValue(range * um);
    }
};

class Gun : public G4VUserPrimaryGeneratorAction {
    G4ParticleGun gun{1};
public:
    Gun() {
        gun.SetParticleDefinition(G4Electron::Electron());
        gun.SetParticleEnergy(20. * keV);
        gun.SetParticlePosition({0., 0., -um});
        gun.SetParticleMomentumDirection({0., 0., 1.});
    }
    void GeneratePrimaries(G4Event* event) override { gun.GeneratePrimaryVertex(event); }
};

class Events : public G4UserEventAction {
    std::ofstream out;
public:
    std::array<double, 5> bins{};
    explicit Events(const char* path) : out(path) {
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << std::setprecision(17);
    }
    void EndOfEventAction(const G4Event*) override {
        for (auto value : bins) out << value << ' ';
        out << '\n';
        bins.fill(0.);
    }
};

class Scorer : public G4UserSteppingAction {
    Events& events;
public:
    explicit Scorer(Events& output) : events(output) {}
    void UserSteppingAction(const G4Step* step) override {
        const int index = step->GetPreStepPoint()->GetPhysicalVolume()->GetCopyNo();
        if (index >= 0) events.bins.at(index) += step->GetTotalEnergyDeposit() / keV;
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        G4cerr << "usage: local_dose_geant4 cutoff_keV production_um output.txt" << G4endl;
        return 2;
    }
    G4RunManager run;
    run.SetUserInitialization(new Detector());
    auto* physics = new Physics(std::stod(argv[1]), std::stod(argv[2]));
    run.SetUserInitialization(physics);
    auto* events = new Events(argv[3]);
    run.SetUserAction(new Gun());
    run.SetUserAction(events);
    run.SetUserAction(new Scorer(*events));
    run.Initialize();
    physics->DumpCutValuesTable();
    G4Random::setTheSeed(488);
    run.BeamOn(65536);
    G4cout << G4Version << " complete" << G4endl;
}
