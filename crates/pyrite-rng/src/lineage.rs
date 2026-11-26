//! Lineage-addressed keys of cascade daughters (`montecarlo/transport/lineage.py`).
//!
//! A daughter, an event or a draw namespace hangs off its parent's key through
//! a process salt and a parent-local ordinal:
//!
//! `key = mix(mix(parent ^ LINEAGE ^ process) + GOLDEN * (ordinal + 1))`
//!
//! `CASCADE_RNG_MODEL` names this scheme in a cascade's scientific identity;
//! changing a salt or the mixing needs a marker bump.

use crate::counter::{address, splitmix64};

/// `_LINEAGE_SALT`.
pub const LINEAGE_SALT: u64 = 0x6A09_E667_F3BC_C909;
/// `PROCESS_SHELL`: shell-ionisation daughters.
pub const PROCESS_SHELL: u64 = 0x0B5A_D4EC_EDA1_CE2A;
/// `PROCESS_PAIR_PHOTON`: pair-conversion photon events.
pub const PROCESS_PAIR_PHOTON: u64 = 0x8E3C_5B2F_17A6_D094;
/// `PROCESS_PAIR_ELECTRON`: the electron of a converted pair.
pub const PROCESS_PAIR_ELECTRON: u64 = 0x2F9A_61C7_E4D8_3B05;
/// `PROCESS_PAIR_POSITRON`: the positron of a converted pair.
pub const PROCESS_PAIR_POSITRON: u64 = 0xC4E8_1B3A_905F_7D26;
/// `PROCESS_ANNIHILATION_IN_FLIGHT`: annihilation clocks.
pub const PROCESS_ANNIHILATION_IN_FLIGHT: u64 = 0x71D3_F0A8_B6C2_E957;
/// `PROCESS_ANNIHILATION_EMISSION`: annihilation photon emission.
pub const PROCESS_ANNIHILATION_EMISSION: u64 = 0xE527_4C9D_3A1B_60F8;
/// `PROCESS_HARD_PHOTON_DIRECTION`: hard-photon directions.
pub const PROCESS_HARD_PHOTON_DIRECTION: u64 = 0x3D8B_6E05_F2C9_A714;

/// Key of the `ordinal`-th `process` event of the parent keyed `parent` (`daughter_keys`).
#[inline]
#[must_use]
pub const fn daughter_key(parent: u64, process: u64, ordinal: u64) -> u64 {
    address(splitmix64(parent ^ LINEAGE_SALT ^ process), ordinal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daughter_key_known_answers() {
        let parent = 0x6e74_11b0_6820_371c;
        assert_eq!(
            daughter_key(parent, PROCESS_SHELL, 0),
            0x6e63_a646_8145_d4fd
        );
        assert_eq!(
            daughter_key(parent, PROCESS_PAIR_POSITRON, 5),
            0x11db_e3bf_6ae3_5a32
        );
    }

    #[test]
    fn process_salts_are_distinct() {
        let salts = [
            LINEAGE_SALT,
            PROCESS_SHELL,
            PROCESS_PAIR_PHOTON,
            PROCESS_PAIR_ELECTRON,
            PROCESS_PAIR_POSITRON,
            PROCESS_ANNIHILATION_IN_FLIGHT,
            PROCESS_ANNIHILATION_EMISSION,
            PROCESS_HARD_PHOTON_DIRECTION,
        ];
        for (i, a) in salts.iter().enumerate() {
            for b in &salts[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }
}
