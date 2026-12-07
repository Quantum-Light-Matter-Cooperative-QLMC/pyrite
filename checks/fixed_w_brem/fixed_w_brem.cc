// Native Geant4 validation measurements at prescribed states. No BeamOn.
#include "G4DynamicParticle.hh"
#include "G4Electron.hh"
#include "G4EmParameters.hh"
#include "G4Gamma.hh"
#include "G4Generator2BS.hh"
#include "G4LivermoreComptonModel.hh"
#include "G4LivermoreGammaConversionModel.hh"
#include "G4LivermorePhotoElectricModel.hh"
#include "G4LivermoreRayleighModel.hh"
#include "G4Material.hh"
#include "G4SeltzerBergerModel.hh"
#include "G4SystemOfUnits.hh"
#include "G4Version.hh"
#include "Randomize.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {
constexpr double z = 74.;
constexpr double a = 183.84;
constexpr std::array beams{3., 30., 100.};
constexpr std::array angles_deg{0.2, 0.5, 1., 2., 5., 10., 15., 20., 30., 90., 180.};
constexpr std::array attenuation_keV{
    10.20, 10.21, 11.53, 11.55, 12.09, 12.11, 69.52, 69.54, 100., 1000., 1021., 1023.,
    1100., 3000., 10'000., 30'000., 100'000.};

void MeasureAngular(G4VEmAngularDistribution& model, const G4DynamicParticle& electron,
                    const G4Material& metal, double k, long draws)
{
    std::array<double, angles_deg.size()> negative_cosines;
    std::transform(angles_deg.begin(), angles_deg.end(), negative_cosines.begin(),
                   [](double angle) { return -std::cos(angle * deg); });
    std::array<long, angles_deg.size()> histogram{};
    for (long i = 0; i < draws; ++i) {
        const auto& ray = model.SampleDirection(&electron, electron.GetTotalEnergy() - k,
                                                static_cast<int>(z), &metal);
        const auto bin = std::lower_bound(negative_cosines.begin(), negative_cosines.end(),
                                          -ray.dot(electron.GetMomentumDirection()));
        if (bin == negative_cosines.end()) std::abort();
        ++histogram[bin - negative_cosines.begin()];
    }
    long count = 0;
    for (std::size_t i = 0; i < angles_deg.size(); ++i) {
        count += histogram[i];
        std::cout << "CDF," << model.GetName() << ',' << electron.GetKineticEnergy() / MeV
                  << ',' << k / MeV << ',' << angles_deg[i] << ',' << count << ',' << draws << '\n';
    }
}

void MeasureAttenuation(const G4Material& metal)
{
    const auto* gamma = G4Gamma::Gamma();
    G4LivermorePhotoElectricModel photoelectric;
    G4LivermoreRayleighModel rayleigh;
    G4LivermoreComptonModel compton;
    G4LivermoreGammaConversionModel pair;
    std::array<G4VEmModel*, 4> models{&photoelectric, &rayleigh, &compton, &pair};
    for (auto* model : models) model->Initialise(gamma, {});
    const double number_density = metal.GetTotNbOfAtomsPerVolume();
    for (double k : attenuation_keV) {
        std::cout << "MU," << k;
        for (auto* model : models) {
            model->SetupForMaterial(gamma, &metal, k * keV);
            const double sigma = model->ComputeCrossSectionPerAtom(gamma, k * keV, z, a);
            std::cout << ',' << sigma * number_density * mm;
        }
        std::cout << '\n';
    }
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) return 2;
    const long draws = std::stol(argv[1]);
    if (draws <= 0) return 2;
    G4Random::setTheSeed(103917);
    std::cout << std::setprecision(17);
    G4Material metal("FixedW", z, a * g / mole, 19.3 * g / cm3);
    auto* electron = G4Electron::Electron();
    G4SeltzerBergerModel sb(electron);
    G4Generator2BS alternative;
    std::cout << "PIN," << G4VERSION_NUMBER << ',' << sb.GetName() << ','
              << sb.GetAngularDistribution()->GetName() << ','
              << G4EmParameters::Instance()->EnableSamplingTable() << ','
              << metal.GetElectronDensity() * mm * mm * mm << ",103917\n";
    for (double beam_MeV : beams) {
        const double beam = beam_MeV * MeV;
        G4DynamicParticle particle(electron, G4ThreeVector(.25881904510252074, 0., .9659258262890683), beam);
        sb.SetupForMaterial(electron, &metal, beam);
        for (int band = 0; band < 6; ++band) {
            const double low = 10 * keV * std::pow(beam / (10 * keV), band / 6.);
            const double high = 10 * keV * std::pow(beam / (10 * keV), (band + 1) / 6.);
            const double k = std::sqrt(low * high);
            // The native integral subtracts two independently integrated tails
            // when high<T. The Python reduction integrates only the target band.
            const double sigma = sb.ComputeCrossSectionPerAtom(electron, beam, z, a, low, high);
            std::cout << "SB," << beam_MeV << ',' << band << ',' << sigma / cm2 << '\n';
            MeasureAngular(*sb.GetAngularDistribution(), particle, metal, k, draws);
            MeasureAngular(alternative, particle, metal, k, draws);
        }
    }
    MeasureAttenuation(metal);
}
