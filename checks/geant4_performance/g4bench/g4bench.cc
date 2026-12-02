// Matched-bounds Geant4 single-scattering benchmark for issue #821.
//
// One primary electron per event enters a 10 x 10 mm slab in vacuum. Physics is
// an electron-only constructor holding exactly the processes PyRITE's frozen
// transport models: eIoni (no delta rays: 1 m electron cut, no fluctuations),
// eBrem (Seltzer-Berger, photon cut exactly 1 keV) and DPWA single Coulomb
// scattering (scattering-power correction on, the counterpart of PyRITE's
// atomic-electron deflection). No ePairProd, PIXE, Auger or fluorescence.
// Every secondary is scored at creation and killed; the primary is killed on
// its first slab exit or below the selected cutoff (nominally 10 keV).
//
// --absorbing 1 (#1601) adds the matched narrow-beam photon tally: gamma
// physics (Livermore photoelectric, Compton, Rayleigh and conversion) is
// registered; a >=10 keV photon created by the primary in the detector cone is
// tracked, killed unscored at its first non-transport interaction and scored
// when it leaves the slab through any face (its direction is still the
// creation direction). Every other secondary is killed at stacking.
//
// Per-primary records live in per-thread memory and are written once after the
// timed run, so no logging enters the event loop. main() times
// /run/initialize, an untimed-for-ranking warmup run (seed + 1000000) and the
// measured run separately with a steady clock.

#include "G4Box.hh"
#include "G4Electron.hh"
#include "G4EmParameters.hh"
#include "G4Event.hh"
#include "G4Gamma.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4PhysicsListHelper.hh"
#include "G4Positron.hh"
#include "G4ProcessManager.hh"
#include "G4ProductionCutsTable.hh"
#include "G4Run.hh"
#include "G4RunManager.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Threading.hh"
#include "G4ThreeVector.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserRunAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VPhysicsConstructor.hh"
#include "G4VProcess.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4CoulombScattering.hh"
#include "G4eBremsstrahlung.hh"
#include "G4eDPWACoulombScatteringModel.hh"
#include "G4eCoulombScatteringModel.hh"
#include "G4eMultipleScattering.hh"
#include "G4GoudsmitSaundersonMscModel.hh"
#include "G4MscStepLimitType.hh"
#include "G4WentzelVIModel.hh"
#include "G4eIonisation.hh"
#include "G4LivermoreGammaConversionModel.hh"
#include "G4ComptonScattering.hh"
#include "G4GammaConversion.hh"
#include "G4LivermoreComptonModel.hh"
#include "G4LivermorePhotoElectricModel.hh"
#include "G4LivermoreRayleighModel.hh"
#include "G4PhotoElectricEffect.hh"
#include "G4RayleighScattering.hh"
#include "Randomize.hh"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace
{
struct Config
{
  bool spectral = false;
  bool absorbing = false;  // #1601 narrow-beam escaping cone tally
  std::string material = "Si";
  double energy_keV = 300.;
  double thickness_um = 100.;
  double angle_deg = 0.;
  long histories = 1000;
  long warmup = 1000;
  long seed = 1;
  int threads = 1;
  std::string output = "g4bench";
  // Independent eIoni step controls, nominally (0.2, 1 mm).
  double step_dr = 0.2;
  double step_final_um = 1000.;
  double electron_cutoff_keV = 10.;
  int bins_per_decade = 7;
  double msc_range_factor = 0.;
  std::string elastic = "ss";  // ss | wvi | gs
  // Detector cone (polar centre from +z in the x-z plane, half-angle).
  double cone_center_deg = 90.;
  double cone_half_deg = 10.;
};
Config gConfig;

// Fixed-width per-primary record; numpy dtype in geant4_bench.py.
#pragma pack(push, 1)
struct Record
{
  int32_t event;
  int32_t terminal;  // 4 back, 5 transmitted, 6 side, 7 stopped (PyRITE codes)
  double exit_keV;
  double path_um;
  int32_t photons[4];  // [1,10), [10,50), [50,100), [100,inf) keV
  double photon_keV_ge10;
  int32_t steps_coulomb;
  int32_t steps_ioni;
  int32_t steps_brem;
  int32_t steps_other;
  int32_t cone_photons[3];  // at creation into the cone: [10,50), [50,100), [100,inf) keV
  int32_t escape_photons[3];  // cone photons leaving the slab uninteracted (--absorbing 1)
};
#pragma pack(pop)

struct SpectrumRecord { int32_t event; int32_t counts[2][24]; };

class Recorder
{
 public:
  std::vector<Record> records;
  Record current{};
  SpectrumRecord spectrum{};
  std::vector<SpectrumRecord> spectra;
  bool done = false;
  void Reset(int event)
  {
    std::memset(&current, 0, sizeof current);
    current.event = event;
    if (gConfig.spectral) {
      std::memset(&spectrum, 0, sizeof spectrum);
      spectrum.event = event;
    }
    current.terminal = -1;
    done = false;
  }
};

class Detector : public G4VUserDetectorConstruction
{
 public:
  G4VPhysicalVolume* Construct() override
  {
    // Frozen #510 compositions: exact catalog Si number density, W 19.3 g/cm3.
    G4Material* slab = gConfig.material == "Si"
                         ? new G4Material("BenchSi", 14., 28.085 * g / mole,
                                          2.3291534103942357 * g / cm3)
                         : new G4Material("BenchW", 74., 183.84 * g / mole, 19.3 * g / cm3);
    if (gConfig.material == "C")
      slab = new G4Material("BenchC", 6., 12.011 * g / mole,
                            (0.11363677327755675 * 1.e24 / 6.02214076e23 * 12.011) * g / cm3);
    G4Material* vacuum = G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic");
    const double half_z = 0.5 * gConfig.thickness_um * um;
    auto* world_box = new G4Box("World", 1. * cm, 1. * cm, half_z + 1. * mm);
    auto* world_lv = new G4LogicalVolume(world_box, vacuum, "World");
    auto* world = new G4PVPlacement(nullptr, {}, world_lv, "World", nullptr, false, 0);
    auto* slab_box = new G4Box("Slab", 5. * mm, 5. * mm, half_z);
    fSlabLV = new G4LogicalVolume(slab_box, slab, "Slab");
    fSlab = new G4PVPlacement(nullptr, {}, fSlabLV, "Slab", world_lv, false, 0);
    return world;
  }
  static G4VPhysicalVolume* fSlab;
  G4LogicalVolume* fSlabLV = nullptr;
};
G4VPhysicalVolume* Detector::fSlab = nullptr;

class ElectronOnlyPhysics : public G4VPhysicsConstructor
{
 public:
  ElectronOnlyPhysics() : G4VPhysicsConstructor("ElectronOnlySS") {}
  void ConstructParticle() override { G4Electron::Electron(); }
  void ConstructProcess() override
  {
    auto* ph = G4PhysicsListHelper::GetPhysicsListHelper();
    auto* e = G4Electron::Electron();
    if (gConfig.absorbing) {
      // Narrow-beam removal channels of PyRITE's EPDL2025 total attenuation.
      auto* g = G4Gamma::Gamma();
      auto* phot = new G4PhotoElectricEffect();
      phot->SetEmModel(new G4LivermorePhotoElectricModel());
      auto* compt = new G4ComptonScattering();
      compt->SetEmModel(new G4LivermoreComptonModel());
      auto* rayl = new G4RayleighScattering();
      rayl->SetEmModel(new G4LivermoreRayleighModel());
      auto* conv = new G4GammaConversion();
      conv->SetEmModel(new G4LivermoreGammaConversionModel());
      ph->RegisterProcess(phot, g);
      ph->RegisterProcess(compt, g);
      ph->RegisterProcess(rayl, g);
      ph->RegisterProcess(conv, g);
    }
    ph->RegisterProcess(new G4eIonisation(), e);
    ph->RegisterProcess(new G4eBremsstrahlung(), e);
    // As G4EmStandardPhysicsSS with Mott correction: DPWA over all angles,
    // scattering-power correction on (constructor defaults).
    if (gConfig.elastic == "ss") {
      auto* ss = new G4CoulombScattering(false);
      ss->SetEmModel(new G4eDPWACoulombScatteringModel());
      ph->RegisterProcess(ss, e);
      return;
    }
    // Mixed-scheme counterparts of PyRITE transport_mode="mixed" (#894).
    auto* msc = new G4eMultipleScattering();
    if (gConfig.elastic == "gs") {
      // As G4EmStandardPhysicsGS: condensed history, no explicit hard events.
      msc->SetEmModel(new G4GoudsmitSaundersonMscModel());
      ph->RegisterProcess(msc, e);
      return;
    }
    // As G4EmStandardPhysicsWVI, with WentzelVI at every energy: multiple
    // scattering below the limit angle, single Coulomb scattering above it.
    msc->SetEmModel(new G4WentzelVIModel());
    ph->RegisterProcess(msc, e);
    auto* ss = new G4CoulombScattering();
    ss->SetEmModel(new G4eCoulombScatteringModel());
    ph->RegisterProcess(ss, e);
  }
};

class PhysicsList : public G4VModularPhysicsList
{
 public:
  PhysicsList()
  {
    auto* p = G4EmParameters::Instance();
    p->SetDefaults();
    p->SetLossFluctuations(false);
    p->SetFluo(false);
    p->SetAuger(false);
    p->SetPixe(false);
    p->SetLowestElectronEnergy(gConfig.electron_cutoff_keV * keV);
    p->SetNumberOfBinsPerDecade(gConfig.bins_per_decade);
    p->SetMscThetaLimit(gConfig.elastic == "wvi" ? 0.15 : 0.0);
    if (gConfig.elastic == "gs") {
      p->SetMscEnergyLimit(1. * GeV);
      p->SetMscStepLimitType(fUseSafetyPlus);
      p->SetMscSkin(3);
      p->SetMscRangeFactor(0.08);
    }
    if (gConfig.msc_range_factor > 0.) p->SetMscRangeFactor(gConfig.msc_range_factor);
    p->SetUseMottCorrection(true);
    p->SetStepFunction(gConfig.step_dr, gConfig.step_final_um * um);
    RegisterPhysics(new ElectronOnlyPhysics());
  }
  void ConstructParticle() override
  {
    G4VModularPhysicsList::ConstructParticle();
    // Secondaries need definitions to be created (then killed at stacking).
    G4Gamma::Gamma();
    G4Positron::Positron();
  }
  void SetCuts() override
  {
    // Gamma cut: 1 nm range maps below the table's lower edge, so the cut is
    // exactly the 1 keV edge = PyRITE's hard-photon cutoff. Electron cut 1 m:
    // far above E0/2, so eIoni never emits a delta ray.
    G4ProductionCutsTable::GetProductionCutsTable()->SetEnergyRange(1. * keV, 100. * GeV);
    SetCutValue(1. * nm, "gamma");
    SetCutValue(1. * m, "e-");
    SetCutValue(1. * m, "e+");
    SetCutValue(1. * m, "proton");
  }
};

class Gun : public G4VUserPrimaryGeneratorAction
{
 public:
  Gun()
  {
    fGun.SetParticleDefinition(G4Electron::Electron());
    fGun.SetParticleEnergy(gConfig.energy_keV * keV);
    const double a = gConfig.angle_deg * deg;
    const double z0 = -0.5 * gConfig.thickness_um * um - 1. * nm;
    fGun.SetParticlePosition({-std::tan(a) * 1. * nm, 0., z0});
    fGun.SetParticleMomentumDirection({std::sin(a), 0., std::cos(a)});
  }
  void GeneratePrimaries(G4Event* event) override { fGun.GeneratePrimaryVertex(event); }

 private:
  G4ParticleGun fGun{1};
};

class Stepping : public G4UserSteppingAction
{
 public:
  explicit Stepping(Recorder* r)
    : fRec(r),
      fAxis(std::sin(gConfig.cone_center_deg * deg), 0., std::cos(gConfig.cone_center_deg * deg)),
      fCosHalf(std::cos(gConfig.cone_half_deg * deg))
  {}
  void UserSteppingAction(const G4Step* step) override
  {
    auto* track = step->GetTrack();
    if (track->GetTrackID() != 1) {
      // Only admitted cone photons reach here (Stacking kills the rest).
      if (!gConfig.absorbing) return;
      const auto* post = step->GetPostStepPoint();
      const G4VProcess* proc = post->GetProcessDefinedStep();
      if (proc == nullptr || proc->GetProcessName() != "Transportation") {
        track->SetTrackStatus(fStopAndKill);  // removed from the narrow beam
        return;
      }
      if (post->GetStepStatus() == fGeomBoundary
          && step->GetPreStepPoint()->GetPhysicalVolume() == Detector::fSlab) {
        const double k = track->GetKineticEnergy() / keV;
        ++fRec->current.escape_photons[k < 50. ? 0 : k < 100. ? 1 : 2];
        track->SetTrackStatus(fStopAndKill);
      }
      return;
    }
    const auto* pre = step->GetPreStepPoint();
    if (pre->GetPhysicalVolume() != Detector::fSlab) return;
    const auto* post = step->GetPostStepPoint();
    Record& r = fRec->current;
    r.path_um += step->GetStepLength() / um;
    const G4VProcess* proc = post->GetProcessDefinedStep();
    const G4String& name = proc ? proc->GetProcessName() : G4String("none");
    if (name == "CoulombScat") ++r.steps_coulomb;
    else if (name == "eIoni") ++r.steps_ioni;
    else if (name == "eBrem") ++r.steps_brem;
    else ++r.steps_other;
    for (const G4Track* s : *step->GetSecondaryInCurrentStep()) {
      if (s->GetParticleDefinition() != G4Gamma::Gamma()) continue;
      const double k = s->GetKineticEnergy() / keV;
      const int band = k < 10. ? 0 : k < 50. ? 1 : k < 100. ? 2 : 3;
      ++r.photons[band];
      if (gConfig.spectral && k >= 10. && k <= gConfig.energy_keV) {
        const int bin = std::min(23, static_cast<int>(24. * std::log(k / 10.) /
                                                     std::log(gConfig.energy_keV / 10.)));
        ++fRec->spectrum.counts[0][bin];
        if (s->GetMomentumDirection().dot(fAxis) >= fCosHalf)
          ++fRec->spectrum.counts[1][bin];
      }
      if (k >= 10.) {
        r.photon_keV_ge10 += k;
        if (s->GetMomentumDirection().dot(fAxis) >= fCosHalf) ++r.cone_photons[band - 1];
      }
    }
    const bool exit = post->GetStepStatus() == fGeomBoundary;
    const bool stopped = track->GetTrackStatus() == fStopAndKill
                         || post->GetKineticEnergy() <= 0.;
    if (!(exit || stopped) || fRec->done) return;
    int terminal = 7;
    if (exit) {
      const double z = post->GetPosition().z();
      const double half = 0.5 * gConfig.thickness_um * um;
      const double tol = 1e-6 * mm;
      terminal = std::abs(z - half) < tol ? 5 : std::abs(z + half) < tol ? 4 : 6;
    }
    r.terminal = terminal;
    r.exit_keV = terminal == 7 ? 0. : post->GetKineticEnergy() / keV;
    fRec->done = true;
    track->SetTrackStatus(fStopAndKill);
  }

 private:
  Recorder* fRec;
  G4ThreeVector fAxis;
  double fCosHalf;
};

class Stacking : public G4UserStackingAction
{
 public:
  Stacking()
    : fAxis(std::sin(gConfig.cone_center_deg * deg), 0., std::cos(gConfig.cone_center_deg * deg)),
      fCosHalf(std::cos(gConfig.cone_half_deg * deg))
  {}
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override
  {
    if (t->GetParentID() == 0) return fUrgent;
    // #1601: track only >=10 keV primary photons created in the cone.
    if (gConfig.absorbing && t->GetParentID() == 1
        && t->GetParticleDefinition() == G4Gamma::Gamma()
        && t->GetKineticEnergy() >= 10. * keV
        && t->GetMomentumDirection().dot(fAxis) >= fCosHalf)
      return fUrgent;
    return fKill;
  }

 private:
  G4ThreeVector fAxis;
  double fCosHalf;
};

class Events : public G4UserEventAction
{
 public:
  explicit Events(Recorder* r) : fRec(r) {}
  void BeginOfEventAction(const G4Event* e) override { fRec->Reset(e->GetEventID()); }
  void EndOfEventAction(const G4Event*) override {
    fRec->records.push_back(fRec->current);
    if (gConfig.spectral) fRec->spectra.push_back(fRec->spectrum);
  }

 private:
  Recorder* fRec;
};

std::mutex gWriteMutex;

class Runs : public G4UserRunAction
{
 public:
  explicit Runs(Recorder* r) : fRec(r) {}
  void BeginOfRunAction(const G4Run*) override
  {
    if (!fRec) return;
    fRec->records.clear();
    fRec->spectra.clear();
    fRec->records.reserve(static_cast<std::size_t>(gConfig.histories));
  }
  void EndOfRunAction(const G4Run* run) override
  {
    // Run 0 is the warmup; only the measured run (1) is written.
    if (!fRec || run->GetRunID() != 1) return;
    const int tid = std::max(0, G4Threading::G4GetThreadId());
    const std::string path = gConfig.output + ".t" + std::to_string(tid) + ".bin";
    std::lock_guard<std::mutex> lock(gWriteMutex);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(fRec->records.data()),
              static_cast<std::streamsize>(fRec->records.size() * sizeof(Record)));
    if (gConfig.spectral) {
      std::ofstream spectral(path + ".spectrum", std::ios::binary);
      spectral.write(reinterpret_cast<const char*>(fRec->spectra.data()),
                     static_cast<std::streamsize>(fRec->spectra.size() * sizeof(SpectrumRecord)));
    }
  }

 private:
  Recorder* fRec;
};

class Actions : public G4VUserActionInitialization
{
 public:
  void BuildForMaster() const override { SetUserAction(new Runs(nullptr)); }
  void Build() const override
  {
    auto* rec = new Recorder();  // one per worker (or the serial thread)
    SetUserAction(new Gun());
    SetUserAction(new Stepping(rec));
    SetUserAction(new Stacking());
    SetUserAction(new Events(rec));
    SetUserAction(new Runs(rec));
  }
};

double Seconds(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b)
{
  return std::chrono::duration<double>(b - a).count();
}

void SetSeeds(long seed)
{
  long seeds[3] = {seed, 67890, 0};
  G4Random::setTheSeeds(seeds);
}
}  // namespace

int main(int argc, char** argv)
{
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--spectral") gConfig.spectral = std::stoi(v) != 0;
    else if (k == "--absorbing") gConfig.absorbing = std::stoi(v) != 0;
    else if (k == "--material") gConfig.material = v;
    else if (k == "--energy-kev") gConfig.energy_keV = std::stod(v);
    else if (k == "--thickness-um") gConfig.thickness_um = std::stod(v);
    else if (k == "--angle-deg") gConfig.angle_deg = std::stod(v);
    else if (k == "--histories") gConfig.histories = std::stol(v);
    else if (k == "--warmup") gConfig.warmup = std::stol(v);
    else if (k == "--seed") gConfig.seed = std::stol(v);
    else if (k == "--threads") gConfig.threads = std::stoi(v);
    else if (k == "--output") gConfig.output = v;
    else if (k == "--cone-center-deg") gConfig.cone_center_deg = std::stod(v);
    else if (k == "--cone-half-deg") gConfig.cone_half_deg = std::stod(v);
    else if (k == "--step-dr") gConfig.step_dr = std::stod(v);
    else if (k == "--step-final-um") gConfig.step_final_um = std::stod(v);
    else if (k == "--electron-cutoff-kev") gConfig.electron_cutoff_keV = std::stod(v);
    else if (k == "--bins-per-decade") gConfig.bins_per_decade = std::stoi(v);
    else if (k == "--msc-range-factor") gConfig.msc_range_factor = std::stod(v);
    else if (k == "--elastic") gConfig.elastic = v;
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  if (gConfig.material != "Si" && gConfig.material != "W" && gConfig.material != "C") return 2;
  if (gConfig.elastic != "ss" && gConfig.elastic != "wvi" && gConfig.elastic != "gs") return 2;
  if (!(gConfig.electron_cutoff_keV > 0. && gConfig.electron_cutoff_keV < gConfig.energy_keV)
      || gConfig.bins_per_decade < 5 || gConfig.bins_per_decade >= 1000000
      || !std::isfinite(gConfig.electron_cutoff_keV)
      || !std::isfinite(gConfig.msc_range_factor)
      || gConfig.msc_range_factor < 0. || gConfig.msc_range_factor >= 1.
      || (gConfig.elastic == "ss" && gConfig.msc_range_factor != 0.)
      || !std::isfinite(gConfig.step_dr) || !std::isfinite(gConfig.step_final_um)
      || gConfig.step_dr <= 0. || gConfig.step_dr > 1. || gConfig.step_final_um <= 0.) return 2;
  const auto t0 = std::chrono::steady_clock::now();
  auto type = gConfig.threads > 1 ? G4RunManagerType::MTOnly : G4RunManagerType::SerialOnly;
  auto* rm = G4RunManagerFactory::CreateRunManager(type, gConfig.threads);
  rm->SetVerboseLevel(0);
  rm->SetUserInitialization(new Detector());
  rm->SetUserInitialization(new PhysicsList());
  rm->SetUserInitialization(new Actions());
  rm->Initialize();
  const auto t1 = std::chrono::steady_clock::now();
  SetSeeds(gConfig.seed + 1000000);
  rm->BeamOn(static_cast<G4int>(gConfig.warmup));
  const auto t2 = std::chrono::steady_clock::now();
  SetSeeds(gConfig.seed);
  rm->BeamOn(static_cast<G4int>(gConfig.histories));
  const auto t3 = std::chrono::steady_clock::now();
  // Cuts and process list for the bounds audit (outside every timer).
  G4ProductionCutsTable::GetProductionCutsTable()->DumpCouples();
  const auto* processes = G4Electron::Electron()->GetProcessManager()->GetProcessList();
  for (std::size_t i = 0; i < processes->size(); ++i) {
    std::printf("G4BENCH_PROCESS e- %s\n", (*processes)[i]->GetProcessName().c_str());
  }
  const auto* gamma_processes = G4Gamma::Gamma()->GetProcessManager()->GetProcessList();
  for (std::size_t i = 0; i < gamma_processes->size(); ++i) {
    std::printf("G4BENCH_PROCESS gamma %s\n", (*gamma_processes)[i]->GetProcessName().c_str());
  }
  std::printf("G4BENCH_TALLY absorbing=%d cone_center_deg=%.17g cone_half_deg=%.17g\n",
              gConfig.absorbing ? 1 : 0, gConfig.cone_center_deg, gConfig.cone_half_deg);
  const auto* em = G4EmParameters::Instance();
  // Read back effective parameters after initialization; never echo requests.
  std::printf("G4BENCH_NUMERICS electron_cutoff_keV=%.17g bins_per_decade=%d "
              "msc_range_factor=%.17g msc_theta_limit_rad=%.17g msc_skin=%.17g\n",
              em->LowestElectronEnergy() / keV, em->NumberOfBinsPerDecade(),
              em->MscRangeFactor(), em->MscThetaLimit(), em->MscSkin());
  std::printf("G4BENCH_TIMING init_s=%.6f warmup_s=%.6f measured_s=%.6f threads=%d\n",
              Seconds(t0, t1), Seconds(t1, t2), Seconds(t2, t3), gConfig.threads);
  std::printf("G4BENCH_RECORD_BYTES %zu\n", sizeof(Record));
  delete rm;
  return 0;
}
