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
// --workload A|B|C|D (#1663) selects the contract-driven spectral mode instead:
// material, slab, bins, floor and acceptance come from a #1660 request lowered
// by geant4_spectral.py. A keeps coupled radiative loss with no photon score;
// B/C score primary photons at creation (4pi / forward) and kill them at birth;
// D tracks admitted forward photons, scores them on boundary escape before any
// interaction (face recorded) and co-tallies their creation. Each worker
// reduces every primary into a fixed-size SpectralTally at end of event; the
// workers are merged and serialized after the measured run (see
// spectral_tally.hh). No per-primary storage grows with N.
//
// Legacy per-primary records live in per-thread memory and are written once after the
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
#include "G4StepLimiter.hh"
#include "G4UserLimits.hh"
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
#include "G4VEmModel.hh"
#include "G4VEmProcess.hh"
#include "G4VEnergyLossProcess.hh"
#include "G4VMultipleScattering.hh"
#include "G4Version.hh"
#include "G4CoulombScattering.hh"
#include "G4Generator2BS.hh"
#include "G4SeltzerBergerModel.hh"
#include "G4VEmAngularDistribution.hh"
#include "G4eBremsstrahlungRelModel.hh"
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
#include "spectral_tally.hh"

#include <sched.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <atomic>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace
{
struct Config
{
  std::string brem_angular = "2bs";
  bool spectral = false;
  bool transport_capture = false;  // #1040: raw primary steps, no photon scores
  bool transport_event_seeds = false;  // paired numerical refinements
  bool no_brem_recoil = false;
  bool radiation_off = false;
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
  double transport_max_step_um = 0.;  // optional condensed-history geometric cap
  std::string elastic = "ss";  // ss | wvi | gs
  // Detector cone (polar centre from +z in the x-z plane, half-angle).
  double cone_center_deg = 90.;
  double cone_half_deg = 10.;
  // #1663 spectral mode (workload != 0).
  char workload = 0;
  double z = 0., a_g_mole = 0., density_g_cm3 = 0.;
  double width_mm = 10.;
  std::string edges_file;
  double floor_keV = 1.;
  double min_cosine = -1.;
  bool source_cotally = true;
  int batches = 16;
  int top_k = 8;
  int moment_block = 512;
  long long first_primary = 0;
  long raw_photon_capacity = 0;
  long raw_terminal_capacity = 0;
  std::vector<double> edges;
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
  std::unique_ptr<g4spectral::SpectralTally> tally;  // #1663 spectral mode
  std::set<const G4Track*> tracked;  // D: photons admitted at creation
  std::ofstream transport_rows;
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
    G4Material* slab = gConfig.workload ? SpectralMaterial()
                         : gConfig.material == "Si"
                         ? new G4Material("BenchSi", 14., 28.085 * g / mole,
                                          2.3291534103942357 * g / cm3)
                         : new G4Material("BenchW", 74., 183.84 * g / mole, 19.3 * g / cm3);
    if (!gConfig.workload && gConfig.material == "C")
      slab = new G4Material("BenchC", 6., 12.011 * g / mole,
                            (0.11363677327755675 * 1.e24 / 6.02214076e23 * 12.011) * g / cm3);
    G4Material* vacuum = G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic");
    const double half_z = 0.5 * gConfig.thickness_um * um;
    const double half_xy = 0.5 * gConfig.width_mm * mm;
    auto* world_box = new G4Box("World", half_xy + 5. * mm, half_xy + 5. * mm, half_z + 1. * mm);
    auto* world_lv = new G4LogicalVolume(world_box, vacuum, "World");
    auto* world = new G4PVPlacement(nullptr, {}, world_lv, "World", nullptr, false, 0);
    auto* slab_box = new G4Box("Slab", half_xy, half_xy, half_z);
    fSlabLV = new G4LogicalVolume(slab_box, slab, "Slab");
    if (gConfig.transport_max_step_um > 0.) {
      slab_limits.SetMaxAllowedStep(gConfig.transport_max_step_um * um);
      fSlabLV->SetUserLimits(&slab_limits);
    }
    fSlab = new G4PVPlacement(nullptr, {}, fSlabLV, "Slab", world_lv, false, 0);
    return world;
  }
  static G4VPhysicalVolume* fSlab;
  G4LogicalVolume* fSlabLV = nullptr;

 private:
  G4UserLimits slab_limits;

  // #1663: G4Element with integer Z adopts NIST natural isotopes and so its own
  // effective A. Scale the mass density so the atom number density equals the
  // contract's (density * N_A / A_requested); the audit reports both.
  static G4Material* SpectralMaterial()
  {
    auto* element = new G4Element("BenchSpectralEl", "Bx", gConfig.z, gConfig.a_g_mole * g / mole);
    const double a_eff = element->GetA() / (g / mole);
    auto* m = new G4Material("BenchSpectral", gConfig.density_g_cm3 * a_eff / gConfig.a_g_mole * g / cm3, 1);
    m->AddElement(element, 1);
    return m;
  }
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
    if (gConfig.transport_max_step_um > 0.) {
      e->GetProcessManager()->AddDiscreteProcess(new G4StepLimiter());
    }
    if (gConfig.absorbing || gConfig.workload == 'D') {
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
    if (!gConfig.radiation_off) {
      auto* brem = new G4eBremsstrahlung();
      if (gConfig.brem_angular == "2bs") {
        auto* sb = new G4SeltzerBergerModel();
        sb->SetAngularDistribution(new G4Generator2BS());
        brem->SetEmModel(sb, 0);
        auto* rel = new G4eBremsstrahlungRelModel();
        rel->SetAngularDistribution(new G4Generator2BS());
        brem->SetEmModel(rel, 1);
      }
      ph->RegisterProcess(brem, e);
    }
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
    // exactly the 1 keV edge. Electron cut 1 m:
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
    if (gConfig.transport_capture) {
      CaptureStep(step);
      return;
    }
    if (gConfig.workload) {
      SpectralStep(step);
      return;
    }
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
  // Contract face priority for exact ties: entrance, downstream, side.
  static int Face(const G4ThreeVector& x)
  {
    const double half = 0.5 * gConfig.thickness_um * um;
    const double tol = 1e-6 * mm;
    return std::abs(x.z() + half) < tol ? g4spectral::kEntrance
           : std::abs(x.z() - half) < tol ? g4spectral::kDownstream
                                          : g4spectral::kSideFace;
  }

  void CaptureStep(const G4Step* step)
  {
    auto* track = step->GetTrack();
    const auto* pre = step->GetPreStepPoint();
    if (track->GetParentID() != 0 || pre->GetPhysicalVolume() != Detector::fSlab) return;
    auto* post = step->GetPostStepPoint();
    const auto mid = (pre->GetPosition() + post->GetPosition()) / 2.;
    const auto incoming = pre->GetMomentumDirection();
    auto outgoing = post->GetMomentumDirection();
    const auto* process = post->GetProcessDefinedStep();
    const double post_keV = post->GetKineticEnergy() / keV;
    double pre_debit_keV = post_keV;
    if (process && process->GetProcessName() == "eBrem") {
      // Read the energy debit only. Stacking kills these secondaries.
      for (const auto* secondary : *step->GetSecondaryInCurrentStep()) {
        if (secondary->GetParticleDefinition() == G4Gamma::Gamma())
          pre_debit_keV += secondary->GetKineticEnergy() / keV;
      }
      // DPWA SS has no along-step deflection to preserve on this step.
      if (gConfig.no_brem_recoil) {
        outgoing = incoming;
        track->SetMomentumDirection(outgoing);
        // The next step copies this post-step point into its pre-step state.
        post->SetMomentumDirection(outgoing);
      }
    }
    int terminal = 0;
    if (post->GetStepStatus() == fGeomBoundary) {
      const int face = Face(post->GetPosition());
      terminal = face == g4spectral::kEntrance ? 4 : face == g4spectral::kDownstream ? 5 : 6;
    } else if (track->GetTrackStatus() == fStopAndKill || post_keV <= gConfig.electron_cutoff_keV) {
      terminal = 7;
    }
    if (terminal != 0) {
      fRec->done = true;
      track->SetTrackStatus(fStopAndKill);
    }
    if (!fRec->transport_rows.is_open()) return;
    const double row[] = {
      static_cast<double>(fRec->current.event), step->GetStepLength() / um,
      mid.x() / um, mid.y() / um, mid.z() / um + gConfig.thickness_um / 2.,
      incoming.x(), incoming.y(), incoming.z(), pre->GetKineticEnergy() / keV,
      pre_debit_keV, post_keV, outgoing.x(), outgoing.y(), outgoing.z(),
      static_cast<double>(terminal),
    };
    fRec->transport_rows.write(reinterpret_cast<const char*>(row), sizeof row);
  }

  void SpectralStep(const G4Step* step)
  {
    auto* track = step->GetTrack();
    auto& tally = *fRec->tally;
    const auto* pre = step->GetPreStepPoint();
    const auto* post = step->GetPostStepPoint();
    if (track->GetTrackID() != 1) {
      // Only D photons admitted at creation are stacked (Stacking kills the rest).
      ++tally.photon_steps;
      const double k = track->GetKineticEnergy() / keV;
      const double cosine = track->GetMomentumDirection().z();
      const G4VProcess* proc = post->GetProcessDefinedStep();
      if (proc == nullptr || proc->GetProcessName() != "Transportation") {
        // First interaction removes it from the beam. The track now holds the
        // outcome, so record the photon as it was before the interaction.
        tally.Removed(pre->GetKineticEnergy() / keV, pre->GetMomentumDirection().z());
        track->SetTrackStatus(fStopAndKill);
        return;
      }
      if (post->GetStepStatus() == fGeomBoundary && pre->GetPhysicalVolume() == Detector::fSlab) {
        tally.Escaped(k, cosine, Face(post->GetPosition()));
        track->SetTrackStatus(fStopAndKill);
      }
      return;
    }
    if (pre->GetPhysicalVolume() != Detector::fSlab) return;
    ++tally.electron_steps;
    for (const G4Track* s : *step->GetSecondaryInCurrentStep()) {
      if (s->GetParticleDefinition() != G4Gamma::Gamma()) continue;
      if (tally.Created(s->GetKineticEnergy() / keV, s->GetMomentumDirection().z()))
        fRec->tracked.insert(s);
    }
    const bool exit = post->GetStepStatus() == fGeomBoundary;
    const bool stopped = track->GetTrackStatus() == fStopAndKill || post->GetKineticEnergy() <= 0.;
    if (!(exit || stopped) || fRec->done) return;
    int terminal = g4spectral::kStopped;
    if (exit) {
      const int face = Face(post->GetPosition());
      terminal = face == g4spectral::kEntrance     ? g4spectral::kBack
                 : face == g4spectral::kDownstream ? g4spectral::kTransmitted
                                                   : g4spectral::kSide;
    }
    tally.Terminal(terminal, terminal == g4spectral::kStopped ? 0. : post->GetKineticEnergy() / keV);
    fRec->done = true;
    track->SetTrackStatus(fStopAndKill);
  }

  Recorder* fRec;
  G4ThreeVector fAxis;
  double fCosHalf;
};

class Stacking : public G4UserStackingAction
{
 public:
  explicit Stacking(Recorder* r)
    : fRec(r),
      fAxis(std::sin(gConfig.cone_center_deg * deg), 0., std::cos(gConfig.cone_center_deg * deg)),
      fCosHalf(std::cos(gConfig.cone_half_deg * deg))
  {}
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override
  {
    if (t->GetParentID() == 0) return fUrgent;
    if (gConfig.transport_capture) return fKill;
    // #1663: D keeps exactly the photons the tally admitted at creation.
    if (gConfig.workload) return fRec->tracked.erase(t) ? fUrgent : fKill;
    // #1601: track only >=10 keV primary photons created in the cone.
    if (gConfig.absorbing && t->GetParentID() == 1
        && t->GetParticleDefinition() == G4Gamma::Gamma()
        && t->GetKineticEnergy() >= 10. * keV
        && t->GetMomentumDirection().dot(fAxis) >= fCosHalf)
      return fUrgent;
    return fKill;
  }

 private:
  Recorder* fRec;
  G4ThreeVector fAxis;
  double fCosHalf;
};

// Key each capture history separately. Changing one event's number of draws
// then leaves the next event's initial state identical across refinements.
void SetTransportEventSeed(int event)
{
  std::uint64_t key = (static_cast<std::uint64_t>(gConfig.seed) << 32)
                      | static_cast<std::uint32_t>(event);
  key += 0x9e3779b97f4a7c15ULL;
  key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
  key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
  key ^= key >> 31;
  constexpr std::uint64_t seed_mod = 2147483646;
  long seeds[3] = {
    1 + static_cast<long>((key >> 32) % seed_mod),
    1 + static_cast<long>((key & 0xffffffffULL) % seed_mod),
    0,
  };
  G4Random::setTheSeeds(seeds);
}

class Events : public G4UserEventAction
{
 public:
  explicit Events(Recorder* r) : fRec(r) {}
  void BeginOfEventAction(const G4Event* e) override
  {
    if (gConfig.transport_event_seeds) SetTransportEventSeed(e->GetEventID());
    fRec->Reset(e->GetEventID());
    if (gConfig.workload) fRec->tally->BeginPrimary(e->GetEventID());
  }
  void EndOfEventAction(const G4Event*) override {
    if (gConfig.workload) {
      if (!fRec->tracked.empty()) throw std::logic_error("admitted photon was never stacked");
      fRec->tally->EndPrimary();
      return;
    }
    if (gConfig.transport_capture) {
      if (!fRec->done) throw std::runtime_error("missing primary terminal step");
      return;
    }
    fRec->records.push_back(fRec->current);
    if (gConfig.spectral) fRec->spectra.push_back(fRec->spectrum);
  }

 private:
  Recorder* fRec;
};

std::mutex gWriteMutex;
// #1663: one tally owner per worker; main merges them after the measured run.
std::mutex gRegistryMutex;
std::vector<Recorder*> gRecorders;
std::atomic<bool> gMeasuredRun{false};

g4spectral::Request SpectralRequest(long long histories)
{
  g4spectral::Request r;
  r.workload = gConfig.workload;
  r.edges = gConfig.edges;
  r.floor_keV = gConfig.floor_keV;
  r.min_cosine = gConfig.min_cosine;
  r.source_cotally = gConfig.source_cotally;
  r.batches = gConfig.batches;
  r.top_k = gConfig.top_k;
  r.moment_block = gConfig.moment_block;
  r.first_primary = gConfig.first_primary;
  r.histories = histories;
  // Raw audit rows only in the measured run; warm-up reserves nothing.
  r.raw_photon_capacity = gMeasuredRun ? gConfig.raw_photon_capacity : 0;
  r.raw_terminal_capacity = gMeasuredRun ? gConfig.raw_terminal_capacity : 0;
  return r;
}

class Runs : public G4UserRunAction
{
 public:
  explicit Runs(Recorder* r) : fRec(r) {}
  void BeginOfRunAction(const G4Run*) override
  {
    if (!fRec) return;
    if (gConfig.workload) {
      // Worker event IDs span the whole run, so the bound is the run's total.
      fRec->tally = std::make_unique<g4spectral::SpectralTally>(
        SpectralRequest(gMeasuredRun ? gConfig.histories : gConfig.warmup));
      fRec->tracked.clear();
      if (gMeasuredRun) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        const int allowed = sched_getaffinity(0, sizeof mask, &mask) == 0 ? CPU_COUNT(&mask) : -1;
        std::lock_guard<std::mutex> lock(gWriteMutex);
        std::printf("G4BENCH_WORKER tid=%d cpu=%d allowed_cpus=%d\n",
                    G4Threading::G4GetThreadId(), sched_getcpu(), allowed);
      }
      return;
    }
    if (gConfig.transport_capture) {
      if (gMeasuredRun) {
        const int tid = std::max(0, G4Threading::G4GetThreadId());
        auto& stream = fRec->transport_rows;
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.open(gConfig.output + ".t" + std::to_string(tid) + ".rows", std::ios::binary);
      }
      return;
    }
    fRec->records.clear();
    fRec->spectra.clear();
    fRec->records.reserve(static_cast<std::size_t>(gConfig.histories));
  }
  void EndOfRunAction(const G4Run* run) override
  {
    if (gConfig.transport_capture) {
      if (fRec && fRec->transport_rows.is_open()) fRec->transport_rows.close();
      return;
    }
    // Run 0 is the warmup; only the measured run (1) is written.
    if (!fRec || gConfig.workload || run->GetRunID() != 1) return;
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
    {
      std::lock_guard<std::mutex> lock(gRegistryMutex);
      gRecorders.push_back(rec);
    }
    SetUserAction(new Gun());
    SetUserAction(new Stepping(rec));
    SetUserAction(new Stacking(rec));
    SetUserAction(new Events(rec));
    SetUserAction(new Runs(rec));
  }
};

double Seconds(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b)
{
  return std::chrono::duration<double>(b - a).count();
}

// #1663 runtime audit: read back what Geant4 actually built and runs.
void PrintModels(const G4ParticleDefinition* particle)
{
  const auto* list = particle->GetProcessManager()->GetProcessList();
  for (std::size_t i = 0; i < list->size(); ++i) {
    G4VProcess* proc = (*list)[i];
    std::vector<G4VEmModel*> models;
    if (auto* p = dynamic_cast<G4VEnergyLossProcess*>(proc))
      for (int m = 0; m < static_cast<int>(p->NumberOfModels()); ++m) models.push_back(p->GetModelByIndex(m, true));
    else if (auto* p = dynamic_cast<G4VEmProcess*>(proc))
      for (int m = 0; m < static_cast<int>(p->NumberOfModels()); ++m) models.push_back(p->GetModelByIndex(m, true));
    else if (auto* p = dynamic_cast<G4VMultipleScattering*>(proc))
      for (int m = 0; m < static_cast<int>(p->NumberOfModels()); ++m) models.push_back(p->GetModelByIndex(m, true));
    for (const auto* model : models)
      if (model)
        std::printf("G4BENCH_MODEL %s %s %s emin_keV=%.17g emax_keV=%.17g\n",
                    particle->GetParticleName().c_str(), proc->GetProcessName().c_str(),
                    model->GetName().c_str(), model->LowEnergyLimit() / keV,
                    model->HighEnergyLimit() / keV);
  }
}

// Probe the initialized radiative model in the slab, outside timed intervals.
void AuditBremsstrahlung(const G4LogicalVolume& slab)
{
  const auto* electron = G4Electron::Electron();
  const auto* list = electron->GetProcessManager()->GetProcessList();
  const auto* couple = slab.GetMaterialCutsCouple();
  const auto* cuts = G4ProductionCutsTable::GetProductionCutsTable();
  auto index = static_cast<std::size_t>(couple->GetIndex());
  const double gamma_cut = cuts->GetEnergyCutsVector(0)->at(index);
  const double beam = gConfig.energy_keV * keV;
  for (std::size_t i = 0; i < list->size(); ++i) {
    auto* brem = dynamic_cast<G4eBremsstrahlung*>((*list)[i]);
    if (!brem) continue;
    auto* model = brem->SelectModelForMaterial(beam, index);
    const auto* angular = model->GetAngularDistribution();
    std::printf("G4BENCH_BREM_ANGULAR energy_model=%s generator=%s\n",
                model->GetName().c_str(), angular->GetName().c_str());
    if (!gConfig.workload) return;
    double model_min = 0.;
    for (std::size_t j = 0; j < brem->NumberOfModels(); ++j) {
      auto* model = brem->GetModelByIndex(j, true);
      if (model) model_min = std::max(model_min, model->MinEnergyCut(electron, couple));
    }
    const double split = std::max(gamma_cut, model_min);
    const double restricted = model->ComputeDEDXPerVolume(slab.GetMaterial(), electron, beam, split);
    const double total = model->ComputeDEDXPerVolume(slab.GetMaterial(), electron, beam, beam);
    std::printf("G4BENCH_BREM_SPLIT beam_keV=%.17g gamma_cut_keV=%.17g model_min_keV=%.17g "
                "restricted_keV_per_mm=%.17g total_keV_per_mm=%.17g\n",
                beam / keV, gamma_cut / keV, model_min / keV, restricted / (keV / mm),
                total / (keV / mm));
    return;
  }
}

void AuditSpectral(const G4RunManager& rm)
{
  const auto* box = static_cast<const G4Box*>(Detector::fSlab->GetLogicalVolume()->GetSolid());
  const auto* mat = Detector::fSlab->GetLogicalVolume()->GetMaterial();
  const auto* element = mat->GetElement(0);
  std::printf("G4BENCH_GEOMETRY z=%.17g a_g_mol=%.17g density_g_cm3=%.17g "
              "atoms_per_ang3=%.17g elements=%zu isotopes=%zu "
              "half_x_mm=%.17g half_y_mm=%.17g half_z_um=%.17g\n",
              element->GetZ(), element->GetA() / (g / mole), mat->GetDensity() / (g / cm3),
              mat->GetTotNbOfAtomsPerVolume() * (1e-30 * m3), mat->GetNumberOfElements(),
              element->GetNumberOfIsotopes(), box->GetXHalfLength() / mm,
              box->GetYHalfLength() / mm, box->GetZHalfLength() / um);
  const auto* em = G4EmParameters::Instance();
  std::printf("G4BENCH_EMFLAGS fluo=%d auger=%d pixe=%d loss_fluctuations=%d\n", em->Fluo() ? 1 : 0,
              em->Auger() ? 1 : 0, em->Pixe() ? 1 : 0, em->LossFluctuation() ? 1 : 0);
  PrintModels(G4Electron::Electron());
  PrintModels(G4Gamma::Gamma());
#ifdef G4MULTITHREADED
  const int mt = 1;
#else
  const int mt = 0;
#endif
#ifdef NDEBUG
  const int ndebug = 1;
#else
  const int ndebug = 0;
#endif
#ifdef __OPTIMIZE__
  const int optimized = 1;
#else
  const int optimized = 0;
#endif
  const char* ledata = std::getenv("G4LEDATA");
  std::printf("G4BENCH_BUILD g4version=%d multithreaded=%d ndebug=%d optimized=%d "
              "run_manager_type=%d workers=%zu g4ledata=%s\n",
              G4VERSION_NUMBER, mt, ndebug, optimized, static_cast<int>(rm.GetRunManagerType()),
              gRecorders.size(), ledata ? ledata : "unset");
  std::printf("G4BENCH_SPECTRAL workload=%c floor_keV=%.17g min_cosine=%.17g source_cotally=%d "
              "first_primary=%lld histories=%ld\n",
              gConfig.workload, gConfig.floor_keV, gConfig.min_cosine,
              gConfig.source_cotally ? 1 : 0, gConfig.first_primary, gConfig.histories);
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
    if (k == "--transport-capture") gConfig.transport_capture = std::stoi(v) != 0;
    else if (k == "--transport-event-seeds") gConfig.transport_event_seeds = std::stoi(v) != 0;
    else if (k == "--no-brem-recoil") gConfig.no_brem_recoil = std::stoi(v) != 0;
    else if (k == "--radiation-off") gConfig.radiation_off = std::stoi(v) != 0;
    else if (k == "--spectral") gConfig.spectral = std::stoi(v) != 0;
    else if (k == "--brem-angular") gConfig.brem_angular = v;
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
    else if (k == "--transport-max-step-um") gConfig.transport_max_step_um = std::stod(v);
    else if (k == "--elastic") gConfig.elastic = v;
    else if (k == "--workload") gConfig.workload = v.size() == 1 ? v[0] : '?';
    else if (k == "--z") gConfig.z = std::stod(v);
    else if (k == "--a-g-mol") gConfig.a_g_mole = std::stod(v);
    else if (k == "--density-g-cm3") gConfig.density_g_cm3 = std::stod(v);
    else if (k == "--width-mm") gConfig.width_mm = std::stod(v);
    else if (k == "--edges-file") gConfig.edges_file = v;
    else if (k == "--floor-kev") gConfig.floor_keV = std::stod(v);
    else if (k == "--min-cosine") gConfig.min_cosine = std::stod(v);
    else if (k == "--source-cotally") gConfig.source_cotally = std::stoi(v) != 0;
    else if (k == "--batches") gConfig.batches = std::stoi(v);
    else if (k == "--top-k") gConfig.top_k = std::stoi(v);
    else if (k == "--moment-block") gConfig.moment_block = std::stoi(v);
    else if (k == "--first-primary") gConfig.first_primary = std::stoll(v);
    else if (k == "--raw-photon-capacity") gConfig.raw_photon_capacity = std::stol(v);
    else if (k == "--raw-terminal-capacity") gConfig.raw_terminal_capacity = std::stol(v);
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  if (gConfig.material != "Si" && gConfig.material != "W" && gConfig.material != "C") return 2;
  if (gConfig.brem_angular != "2bs" && gConfig.brem_angular != "modified-tsai") {
    std::fprintf(stderr, "--brem-angular must be 2bs or modified-tsai\n");
    return 2;
  }
  if ((gConfig.no_brem_recoil || gConfig.radiation_off) && !gConfig.transport_capture) return 2;
  if (gConfig.transport_event_seeds
      && (!gConfig.transport_capture || gConfig.threads != 1 || gConfig.warmup != 0
          || gConfig.seed <= 0 || gConfig.seed > std::numeric_limits<std::uint32_t>::max())) return 2;
  if (gConfig.transport_capture
      && (gConfig.workload || gConfig.spectral || gConfig.absorbing || gConfig.material != "W"
          || gConfig.angle_deg != 0. || gConfig.width_mm != 10. || gConfig.thickness_um != 100.
          || gConfig.electron_cutoff_keV != 10.
          || (gConfig.no_brem_recoil && (gConfig.elastic != "ss" || gConfig.radiation_off))
          || (gConfig.energy_keV != 3000. && gConfig.energy_keV != 30000.
              && gConfig.energy_keV != 100000.))) return 2;
  // Geant4 event IDs and BeamOn counts are signed 32-bit.
  constexpr long kMaxEvents = std::numeric_limits<G4int>::max();
  if (gConfig.histories < 1 || gConfig.histories > kMaxEvents || gConfig.warmup < 0
      || gConfig.warmup > kMaxEvents) {
    std::fprintf(stderr, "histories must be in [1, %ld] and warmup in [0, %ld]\n", kMaxEvents,
                 kMaxEvents);
    return 2;
  }
  if (gConfig.workload) {
    if (std::string("ABCD").find(gConfig.workload) == std::string::npos || gConfig.absorbing
        || gConfig.spectral || !(gConfig.z >= 1.) || !(gConfig.a_g_mole > 0.)
        || !(gConfig.density_g_cm3 > 0.) || !(gConfig.width_mm > 0.) || gConfig.batches < 1
        || gConfig.top_k < 1 || gConfig.moment_block < 1 || gConfig.first_primary < 0
        || gConfig.first_primary > (1LL << 52) - gConfig.histories
        || gConfig.raw_photon_capacity < 0 || gConfig.raw_terminal_capacity < 0
        || !(gConfig.min_cosine >= -1. && gConfig.min_cosine <= 1.)) {
      std::fprintf(stderr, "invalid spectral request\n");
      return 2;
    }
    std::ifstream edges(gConfig.edges_file, std::ios::binary);
    gConfig.edges.resize(g4spectral::kFine + 1);
    edges.read(reinterpret_cast<char*>(gConfig.edges.data()),
               static_cast<std::streamsize>(gConfig.edges.size() * sizeof(double)));
    if (!edges || edges.peek() != EOF
        || std::abs(gConfig.edges.back() - gConfig.energy_keV) > 1e-12 * gConfig.energy_keV
        || !(gConfig.floor_keV >= gConfig.edges.front() && gConfig.floor_keV < gConfig.edges.back())) {
      std::fprintf(stderr, "edges file must hold 257 float64 edges ending at the beam energy\n");
      return 2;
    }
    g4spectral::SpectralTally probe(SpectralRequest(gConfig.histories));  // validates edges
  }
  if (gConfig.elastic != "ss" && gConfig.elastic != "wvi" && gConfig.elastic != "gs") return 2;
  if (!(gConfig.electron_cutoff_keV > 0. && gConfig.electron_cutoff_keV < gConfig.energy_keV)
      || gConfig.bins_per_decade < 5 || gConfig.bins_per_decade >= 1000000
      || !std::isfinite(gConfig.electron_cutoff_keV)
      || !std::isfinite(gConfig.msc_range_factor)
      || gConfig.msc_range_factor < 0. || gConfig.msc_range_factor >= 1.
      || (gConfig.elastic == "ss" && gConfig.msc_range_factor != 0.)
      || !std::isfinite(gConfig.transport_max_step_um) || gConfig.transport_max_step_um < 0.
      || (gConfig.transport_max_step_um > 0. && (!gConfig.transport_capture || gConfig.elastic == "ss"))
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
  if ((!gConfig.workload && !gConfig.transport_capture) || gConfig.warmup > 0) rm->BeamOn(static_cast<G4int>(gConfig.warmup));
  const auto t2 = std::chrono::steady_clock::now();
  SetSeeds(gConfig.seed);
  gMeasuredRun = true;
  rm->BeamOn(static_cast<G4int>(gConfig.histories));
  const auto t3 = std::chrono::steady_clock::now();
  if (gConfig.workload) {
    // In-memory reduction of the worker tallies (no I/O), then serialization.
    std::vector<Recorder*> workers;
    for (Recorder* r : gRecorders)
      if (r->tally) workers.push_back(r);
    if (workers.empty()) throw std::runtime_error("no worker tallies");
    auto total = g4spectral::SpectralTally::Empty(workers.front()->tally->request());
    std::size_t reserved = 0;
    for (Recorder* w : workers) {
      total.Merge(*w->tally);
      reserved += w->tally->ReservedBytes();
    }
    const auto t4 = std::chrono::steady_clock::now();
    total.Write(gConfig.output + ".tally",
                "\"seed\":" + std::to_string(gConfig.seed) + ",\"workers\":"
                  + std::to_string(workers.size()) + ",\"reserved_bytes\":" + std::to_string(reserved));
    if (gConfig.raw_photon_capacity > 0 || gConfig.raw_terminal_capacity > 0)
      for (std::size_t i = 0; i < workers.size(); ++i)
        workers[i]->tally->WriteRaw(gConfig.output + ".w" + std::to_string(i));
    const auto t5 = std::chrono::steady_clock::now();
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::printf("G4BENCH_SPECTRAL_TIMING init_s=%.6f warmup_s=%.6f transport_s=%.6f "
                "reduce_s=%.6f output_s=%.6f\n",
                Seconds(t0, t1), Seconds(t1, t2), Seconds(t2, t3), Seconds(t3, t4), Seconds(t4, t5));
    std::printf("G4BENCH_MEMORY peak_rss_kib=%ld reserved_bytes=%zu workers=%zu\n", usage.ru_maxrss,
                reserved, workers.size());
  }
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
  AuditBremsstrahlung(*Detector::fSlab->GetLogicalVolume());
  if (gConfig.workload) AuditSpectral(*rm);
  if (gConfig.transport_capture) {
    std::printf("G4BENCH_TRANSPORT geant4=%s recoil=%d radiative=%d event_seeds=%d\n",
                G4Version.c_str(), !gConfig.no_brem_recoil, !gConfig.radiation_off,
                gConfig.transport_event_seeds);
    if (auto* limits = Detector::fSlab->GetLogicalVolume()->GetUserLimits()) {
      std::printf("G4BENCH_SLAB_STEP_LIMIT_UM %.17g\n", limits->GetMaxAllowedStep(G4Track()) / um);
    }
    PrintModels(G4Electron::Electron());
  }
  delete rm;
  return 0;
}
