"""Add the #440 native bulk-suppression controls to TestEm5 PhysicsList.cc.

Pass the patched application's source file to this script. At runtime set
PYRITE_G4_BREM_CONTROL to sb, rel or sb-only and keep the empenelope physics list.
Except in sb-only (Seltzer–Berger through 1 GeV), the electron
retains PenBrem through 100 MeV. Above that,
Geant4 uses its native Seltzer–Berger or relativistic bremsstrahlung model.
"""

import sys
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_text()
include = '#include "G4ProcessManager.hh"\n'
anchor = "  fEmPhysicsList->ConstructProcess();\n"
if source.count(include) != 1 or source.count(anchor) != 1 or "PYRITE_G4_BREM_CONTROL" in source:
    raise ValueError("expected unmodified TestEm5 PhysicsList.cc")
source = source.replace(
    include,
    include
    + '#include "G4Electron.hh"\n'
    + '#include "G4SeltzerBergerModel.hh"\n'
    + '#include "G4eBremsstrahlung.hh"\n\n'
    + "#include <cstdlib>\n#include <stdexcept>\n#include <string_view>\n",
)
source = source.replace(
    anchor,
    anchor
    + """
  if (const char* control = std::getenv("PYRITE_G4_BREM_CONTROL")) {
    const std::string_view model(control);
    if (fEmName != "empenelope" || (model != "sb" && model != "rel" && model != "sb-only")) {
      throw std::runtime_error("bulk bremsstrahlung control needs empenelope and sb, rel or sb-only");
    }
    auto* manager = G4Electron::Electron()->GetProcessManager();
    G4eBremsstrahlung* brem = nullptr;
    for (G4int index = 0; index < manager->GetProcessListLength(); ++index) {
      brem = dynamic_cast<G4eBremsstrahlung*>((*manager->GetProcessList())[index]);
      if (brem != nullptr) break;
    }
    if (brem == nullptr || brem->EmModel(0) == nullptr ||
        brem->EmModel(0)->GetName() != "PenBrem" || brem->EmModel(1) != nullptr) {
      throw std::runtime_error("expected the Penelope electron bremsstrahlung process");
    }
    if (model == "sb-only") {
      // Higher priority than the models registered at order 1 by G4eBremsstrahlung.
      auto* sb = new G4SeltzerBergerModel();
      sb->SetLowEnergyLimit(0.0);
      sb->SetHighEnergyLimit(1.0 * GeV);
      brem->AddEmModel(0, sb);
      G4cout << "PYRITE BREM_CONTROL sb-only 1 GeV" << G4endl;
    } else {
      brem->EmModel(0)->SetHighEnergyLimit(100.0 * MeV);
      if (model == "sb") {
        brem->SetEmModel(new G4SeltzerBergerModel());
      }
      // Otherwise G4eBremsstrahlung installs its own relativistic model above the switch.
      G4cout << "PYRITE BREM_CONTROL " << control << " 100 MeV" << G4endl;
    }
  }
""",
)
path.write_text(source)
