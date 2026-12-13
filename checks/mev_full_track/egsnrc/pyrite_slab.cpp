// SPDX-License-Identifier: AGPL-3.0-or-later
// Standalone #440 scorer adapted from #1897 (3e96d9dc6). Primary exits include cos(theta).
#include "egs_advanced_application.h"
#include "egs_functions.h"
#include "egs_input.h"
#include "egs_interface2.h"

#include <cmath>
#include <vector>

class APP_EXPORT SlabApplication : public EGS_AdvancedApplication {
public:
    SlabApplication(int argc, char **argv) : EGS_AdvancedApplication(argc, argv) {}

    int initScoring() override {
        if (input->getInput("pyrite box maxima cm", maxima) || maxima.size() != 3 ||
            input->getInput("pyrite score creation", score_creation)) {
            egsFatal("Missing PyRITE slab scoring inputs\n");
        }
        for (int call : {BeforeTransport, AfterTransport, EgsCut, PegsCut,
                        UserDiscard, AfterBrems, AfterMoller, AfterEII}) {
            setAusgabCall(static_cast<AusgabCall>(call), true);
        }
        return 0;
    }

    int startNewShower() override {
        terminal = nullptr;
        if (p.q != -1 || p.wt != 1 || p.ir != 0 || p.x.x != 0 || p.x.y != 0 ||
            p.x.z != 0 || p.u.x != 0 || p.u.y != 0 || p.u.z != 1) {
            egsFatal("Expected a unit-weight incident electron at the slab entrance\n");
        }
        if (current_case == 1) {
            egsInformation("\nPYRITE audit %.17g %.17g %.17g %.17g %.17g %d %d %d %d\n",
                           the_useful->rm, the_thresh->ae[0], the_thresh->ap[0],
                           the_media->rho[0], p.E, the_egsvr->nbr_split,
                           the_xoptions->ibr_nist, the_xoptions->spin_effects, the_xoptions->eii_flag);
        }
        return EGS_AdvancedApplication::startNewShower();
    }

    int ausgab(int call) override {
        const int index = the_stack->np - 1;
        if (call == AfterMoller || call == AfterEII) {
            egsFatal("Unexpected discrete collisional energy loss\n");
        }
        if (call == AfterBrems) {
            // With splitting disabled, the incident electron stays at NPold and
            // the sole newly created photon is immediately above it.
            if (index != 1 || the_stack->npold != 1 || the_stack->iq[index] != 0 ||
                the_stack->iq[0] != -1 || the_stack->wt[index] != 1) {
                egsFatal("Unexpected EGSnrc bremsstrahlung stack\n");
            }
            if (score_creation) {
                egsInformation("\nPYRITE photon %lld %.17g\n",
                               static_cast<long long>(current_case), the_stack->E[index]);
            }
            return 0;
        }
        if (call == BeforeTransport) {
            if (index != 0 || the_stack->iq[index] != -1 || the_stack->ir[index] != 2) {
                egsFatal("Unexpected particle transport outside the primary in the slab\n");
            }
            if (current_case == 1 && !logged_controls) {
                logged_controls = true;
                egsInformation("\nPYRITE transport %.17g %.17g %.17g %.17g %d %d\n",
                               the_bounds->ecut, the_bounds->pcut, the_etcontrol->estepe,
                               the_etcontrol->skindepth_for_bca, the_etcontrol->exact_bca,
                               the_etcontrol->transport_algorithm);
            }
            return 0;
        }
        // The exterior is vacuum. egs++ requests deferred discard at the outer
        // boundary. The crossing callback has the post-step position and energy.
        if (call == AfterTransport && the_stack->ir[index] == 1) {
            if (terminal || index != 0 || the_stack->iq[index] != -1) {
                egsFatal("Invalid first-exit callback\n");
            }
            terminal = exitFace(index);
            exit_cosine = the_stack->w[index];
            exit_energy = the_stack->E[index] - the_useful->rm;
        }
        if ((call == EgsCut || call == PegsCut) && index == 0 && !terminal) {
            if (the_stack->iq[0] != -1 || the_stack->ir[0] != 2) {
                egsFatal("Invalid primary cutoff callback\n");
            }
            terminal = "stopped";
            exit_cosine = 0;
            exit_energy = 0;
        }
        return 0;
    }

    int finishShower() override {
        if (!terminal) {
            egsFatal("Primary history has no terminal state\n");
        }
        egsInformation("\nPYRITE terminal %lld %s %.17g %.17g\n",
                       static_cast<long long>(current_case), terminal, exit_energy, exit_cosine);
        return 0;
    }

private:
    const char *exitFace(int index) const {
        constexpr double tolerance_cm = 1e-7;
        const double z = the_stack->z[index];
        if (std::abs(z) <= tolerance_cm) {
            return "backscattered";
        }
        if (std::abs(z - maxima[2]) <= tolerance_cm) {
            return "transmitted";
        }
        if (std::abs(std::abs(the_stack->x[index]) - maxima[0]) <= tolerance_cm ||
            std::abs(std::abs(the_stack->y[index]) - maxima[1]) <= tolerance_cm) {
            return "side_exited";
        }
        egsFatal("First exit does not lie on a slab face\n");
        return nullptr;
    }

    std::vector<EGS_Float> maxima;
    int score_creation = 0;
    bool logged_controls = false;
    const char *terminal = nullptr;
    double exit_energy = 0;
    double exit_cosine = 0;
};

APP_MAIN(SlabApplication)
