"""Add per-event energy accounting to an isolated #341-patched TestEm5."""

import argparse
from pathlib import Path


def _replace_once(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(f"unrecognized TestEm5 source hook {anchor!r}")
    return text.replace(anchor, replacement, 1)


def patch_energy_ledger(source: Path) -> None:
    """Report deposition, charged escape, and the escaping positron reservoir in eV."""
    event_path = source / "EventAction.cc"
    tracking_path = source / "TrackingAction.cc"
    event = event_path.read_text()
    tracking = tracking_path.read_text()
    if '"GAM "' not in tracking or '"DEP "' in event or '"CHG "' in tracking:
        raise ValueError("expected #341-patched TestEm5 without coupled energy records")

    include = '#include "G4VProcess.hh"\n'
    event = _replace_once(
        event, include, include + '#include "G4SystemOfUnits.hh"\n\n#include <iomanip>\n'
    )
    action = "void EventAction::EndOfEventAction(const G4Event*)"
    event = _replace_once(event, action, action.replace("Event*)", "Event* event)"))
    hook = "  run->AddEnergy(fEnergyDeposit);\n"
    event = _replace_once(
        event,
        hook,
        hook
        + """  G4cout << std::setprecision(17) << "DEP " << event->GetEventID() << ' '
         << fEnergyDeposit / eV << std::setprecision(6) << G4endl;
""",
    )

    hook = "  // transmitted + reflected particles counter\n"
    tracking = _replace_once(
        tracking,
        hook,
        """  if (charge != 0. && aTrack->GetStep() != nullptr
      && aTrack->GetStep()->GetPostStepPoint()->GetStepStatus() == fWorldBoundary)
  {
    const auto event = G4EventManager::GetEventManager()->GetConstCurrentEvent()->GetEventID();
    // Mirror TestEm5 Run::AddEnergyLeak's convention for secondary positrons.
    const auto rest = aTrack->GetTrackID() > 1 && aTrack->GetDefinition() == G4Positron::Positron()
                        ? 2 * electron_mass_c2 : 0.;
    G4cout << std::setprecision(17) << "CHG " << event << ' ' << aTrack->GetTrackID()
           << ' ' << energy / eV << ' ' << rest / eV << std::setprecision(6) << G4endl;
  }

"""
        + hook,
    )
    event_path.write_text(event)
    tracking_path.write_text(tracking)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="TestEm5 src directory")
    patch_energy_ledger(parser.parse_args().source)
