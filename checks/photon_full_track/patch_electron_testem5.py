"""Select the primary bremsstrahlung shower in isolated #2048 TestEm5."""

import argparse
from pathlib import Path

from patch_coupled_testem5 import _replace_once

TRACK_INFORMATION = """#include "G4VUserTrackInformation.hh"

class PrimaryBremTrackInfo final : public G4VUserTrackInformation
{
 public:
  explicit PrimaryBremTrackInfo(G4bool isRoot) : root(isRoot) {}
  const G4bool root;
};
"""


def patch_primary_brem(source: Path, *, filtered=False) -> None:
    """Carry the source lineage through tracking, stacking and aperture logging."""
    tracking_path = source / "TrackingAction.cc"
    stacking_path = source / "StackingAction.cc"
    tracking = tracking_path.read_text()
    stacking = stacking_path.read_text()
    if '"CHG "' not in tracking or "fKillSecondary == 3" not in stacking:
        raise ValueError("expected the isolated #2048 energy-ledger TestEm5 source")

    include = '#include "G4Track.hh"\n'
    tracking = _replace_once(
        tracking,
        include,
        include + '#include "G4TrackingManager.hh"\n#include "PrimaryBremTrackInfo.hh"\n',
    )
    hook = "  // Issue #341: every photon leaving the (vacuum) world.\n"
    tracking = _replace_once(
        tracking,
        hook,
        """  // Only eBrem directly emitted by the incident electron starts a shower.
  const auto* shower = dynamic_cast<const PrimaryBremTrackInfo*>(aTrack->GetUserInformation());
  if (auto* children = fpTrackingManager->GimmeSecondaries()) {
    for (auto* child : *children) {
      const auto* process = child->GetCreatorProcess();
      const auto root = aTrack->GetTrackID() == 1 && child->GetDefinition() == G4Gamma::Gamma()
                        && process && process->GetProcessName() == "eBrem";
      if (root || shower) {
        child->SetUserInformation(new PrimaryBremTrackInfo(root));
      }
    }
  }

"""
        + hook,
    )
    tracking = _replace_once(
        tracking,
        "if (aTrack->GetDefinition() == G4Gamma::Gamma()",
        "if (shower && aTrack->GetDefinition() == G4Gamma::Gamma()",
    )
    tracking = _replace_once(
        tracking,
        "const G4bool direct = energy",
        "const G4bool direct = shower->root && energy",
    )
    stacking = _replace_once(stacking, include, include + '#include "PrimaryBremTrackInfo.hh"\n')
    hook = "  // Issue #341: photon-only secondaries; charged daughters vanish undeposited.\n"
    stacking = _replace_once(
        stacking,
        hook,
        """  // Only the selected bremsstrahlung shower is transported as secondaries.
  if (!dynamic_cast<const PrimaryBremTrackInfo*>(aTrack->GetUserInformation())) return fKill;
"""
        + hook,
    )
    header = source.parent / "include" / "PrimaryBremTrackInfo.hh"
    if header.exists():
        raise ValueError("TestEm5 primary-bremsstrahlung tag is already installed")
    if filtered:
        patch_named_filter(source / "DetectorConstruction.cc")
    header.write_text(TRACK_INFORMATION)
    tracking_path.write_text(tracking)
    stacking_path.write_text(stacking)


def patch_named_filter(detector: Path) -> None:
    """Put a 1 mm W box at z=6.5 mm in the target-entrance frame."""
    text = detector.read_text()
    size = "  fWorldSizeX = 2.4 * xmax;"
    text = _replace_once(text, size, "  fWorldSizeX = std::max(2.4 * xmax, 16 * mm);")
    hook = "  // always return the physical World"
    text = _replace_once(
        text,
        hook,
        """  // #2048: matched named tungsten filter, with a 2 mm vacuum gap.
  auto* filterBox =
    new G4Box("TungstenFilter", 0.5 * mm, fAbsorberSizeYZ / 2, fAbsorberSizeYZ / 2);
  auto* filterVolume = new G4LogicalVolume(filterBox, fAbsorberMaterial, "TungstenFilter");
  new G4PVPlacement(nullptr, G4ThreeVector(fXstartAbs + 6.5 * mm, 0., 0.), filterVolume,
                    "TungstenFilter", fLogicWorld, false, 0, true);
  G4cout << "2048 matched W filter: centre 6.5 mm, thickness 1 mm" << G4endl;

"""
        + hook,
    )
    detector.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="TestEm5 src directory")
    parser.add_argument("--filtered", action="store_true")
    args = parser.parse_args()
    patch_primary_brem(args.source, filtered=args.filtered)
