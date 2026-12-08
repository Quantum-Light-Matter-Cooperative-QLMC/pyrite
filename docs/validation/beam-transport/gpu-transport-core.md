# `gpu-transport-core`

Ledger row: [`gpu-transport-core`](../ledger-transport-background.md#gpu-transport-core). Code: `montecarlo/transport/cores.py::make_cpu_transport_core`, `montecarlo/transport/batching.py::resolve_transport_core`, `montecarlo/runner/adaptive.py::adaptive_transport_core`. Evidence check: `checks/transport_core_parity_1618.py`.

## Claim

The CPU lockstep core and the CPU per-electron core (and its CUDA port) sample the same distribution. They differ only in where each uniform deviate comes from: one shared step-major stream for lockstep, one counter-addressed SplitMix64 stream per electron for per-electron. No equation is new; the physics is `electron-transport` and its collision, radiative and straggling rows.

## Re-derivation (2026-12-02, fresh context, #1618)

**Shared row body.** `make_cpu_transport_core` generates both cores from one row body. The `per_electron` specialization changes only:

- the source of the elastic draws: the optical depth once per flight, the element choice only when a layer has more than one element, then $\cos\theta$ and $\phi$. Each source is uniform on $[0, 1)$, and a full elastic step draws the same number of uniforms in the same order in both cores;
- element rates: lockstep caches them at $E_j$, per-electron recomputes them at $E_j$, with equal values;
- layer data access: packed and ragged stopping helpers read the same arrays, because the packed element counts are built from the ragged sizes;
- the step limit: a round-robin step counter or a per-electron counter, both meaning `max_steps` rows per electron. On overflow lockstep raises and per-electron caps and replays.

Hard-collision, radiative and straggling draws use the same per-electron keys in both cores. `lazy_cutoff`, cutoff handling, `inelastic`, `radiative` and secondaries are the same in both. `cone_split` and `mixed` exist only in the per-electron core. No flag changes the sampled law.

**Routing.** On CPU, `auto` sends fixed-N and grooved runs to lockstep and adaptive and `mixed` runs to per-electron. Cone-split runs go to the split core. Replaying `run_case` for the 2 MeV h-BN case gives equal positional arguments and equal keyword arguments except `transport_core`. `PYRITE_MC_TRANSPORT_CORE` overrides an explicit core in `resolve_transport_core`, so the parity check refuses to run with it set.

**Statistics.** Recomputed from the raw per-seed rows (`~/dev/pyrite-benches/issue-1618/`): every ratio, 90 % interval and TOST verdict in the ledger row reproduces exactly. The check bootstraps the two cores independently, although rows are paired by seed, and its delta-method $z$ ignores the covariance between cores. Both choices are conservative: the paired interval for the hard-radiative count is $[0.984, 1.000]$ against the unpaired $[0.981, 1.004]$.

**The #1533 gap.** A detector at about 90° to the beam sees the few electrons heading sideways. The path within 25° of the detector direction is about 0.4 % of the total, with a per-seed CV of 0.37–0.40, and per-seed brem correlates with it at $r = 0.94$–$0.97$. On the 16 seeds of #1533 that tail sits at 0.811 (lockstep) and 1.220 (per-electron) of its 512-seed means. Resampling 16 seeds per core from the 192 fresh brem seeds gives a ratio SD of 0.061 and $P(\text{ratio} \ge 1.215) \approx 3.7 \times 10^{-4}$, about $3.5\sigma$. The fresh-seed brem interval $[0.958, 1.017]$ excludes 1.215.

**Regression test.** `tests/montecarlo/transport/test_transport_core_parity_mev.py` passes (8 seeds, 300 µm, 4σ gate). It is a coarse guard: its "+x" proxy approximates the detector direction $\hat n \approx (0.9995, 0.0026, -0.030)$.

**Geant4.** Lockstep `mev_full_track` si_3mev passes every gate and differs from the per-electron run by about 1σ.

## Verdict

`rederived`: the re-derivation matches, units and conventions pass, and the limiting cases hold. Residual gaps:

- cxr yields are not TOST-bounded directly; only the sideways-path tail and the characteristic line area are;
- the MeV evidence is h-BN plus lockstep si_3mev; other materials rest on the code-structure argument;
- some observables lack a TOST verdict (all with |z| < 1.7): backscatter, cutoff stops and the 18° cone at 2 MeV 1 mm on 512 seeds; the 18°–37° cones, `hard_radiative_keV` and the outcome counts other than transmission on 192 seeds; side exits at 1 MeV; and at 10 µm backscatter, the hard-radiative tallies and the 18°–60° cones;
- the CUDA core was not re-examined.

## Grooved exact CUDA transport

The independent #973 review matched the CUDA material and vacuum event order
to the grooved per-electron CPU reference. A vacuum leg preserves energy and
direction, advances the clock by $L/\beta(E)$, and consumes no random draws.
Re-entry starts a new material flight and leaves the charged step budget
alone. Continuation preserves the stream counters, optical depths, flight
identity, and surface event counters by history. Its joins restore electron
and traversal order after lane refills.

The fresh-context verdict was **rederived** for this extension. The
first-row regressions cover SR, the synthetic Mott fixture, and ELSEPA
with frozen stopping and straggling disabled, and with midpoint stopping
and straggling enabled.
The paired eight-seed test screens for ensemble discrepancies in exit
fractions, vacuum legs, path length, and path-weighted depth and energy.
Schedule parity tests use permuted refills, vacuum capacity replay, and
step-budget retry. The block test joins resident material rows and host
vacuum rows. Job 21977 at `76e9aea6cfd6` passed the first-row, schedule
and retry checks. Job 21982 used the same pinned kernel and corrected
fixtures from `ef995d7275e7`. Both block checks and all six paired
ensemble cases passed. CI confirmation remains pending.
