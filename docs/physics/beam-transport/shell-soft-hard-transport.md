# Shell soft/hard inelastic transport

```{index} ! shell soft/hard, ! shell-soft-hard
```

Continuous stopping removes the whole corrected collision stopping continuously (see [Stopping power](stopping-power.md)). `simulate_trajectories(..., physics=Physics(inelastic_model="shell-soft-hard"))` instead follows PENELOPE's mixed scheme{cite:p}`salvat2024penelope`: energy losses $W\le W_c$ stay continuous, and losses $W>W_c$ become discrete hard collisions that lower the primary energy by $W$ and deflect it by the sampled recoil. Both parts come from one stopping-closed shell generalized-oscillator-strength (GOS) model, so neither is added on top of the other. The mode requires `energy_model="midpoint"`. Production runs select it by default (see [Configuration](#configuration)); public `simulate_trajectories` calls use the same `Physics` defaults. Private reference-engine calls retain continuous stopping by default.

## Model

For each layer the host builds the PENELOPE-2024 shell oscillators, their distant (longitudinal and transverse) and close Møller moments, EEDL-substituted inner-shell rates, and one outer-shell factor $\mathcal N(E)$ that closes the first moment to the corrected SBETHE `stp.dat` stopping $S(E)$ (see the validation records `penelope-shell-rate-closure` and `penelope-shell-soft-hard-partition`). Split at $W_c$, that closure gives soft moments $\sigma_s^{(1)},\sigma_s^{(2)}$ and hard zeroth and first moments $\sigma_{h,k}^{(0)},\sigma_h^{(1)}$ for each hard channel $k$ (oscillator × branch), with $\sigma_s^{(1)}+\sigma_h^{(1)}=\sigma^{(1)}$.

At every node $E_i$ of the layer's SBETHE table, with the transport's own stopping $S(E_i)$:

```{math}
:label: eq-shell-soft-hard-tables

S_s(E_i)=S(E_i)\,\frac{\sigma_s^{(1)}}{\sigma_s^{(1)}+\sigma_h^{(1)}},\qquad
\mu_k(E_i)=S(E_i)\,\frac{\sigma_{h,k}^{(0)}}{\sigma_s^{(1)}+\sigma_h^{(1)}},\qquad
\Omega_s^2(E_i)=S(E_i)\,\frac{\sigma_s^{(2)}}{\sigma_s^{(1)}+\sigma_h^{(1)}} .
```

$S_s$ (keV Å$^{-1}$) is interpolated log-log like the full table; the hard rates $\mu_k$ (Å$^{-1}$) and the soft straggling parameter $\Omega_s^2$ (keV² Å$^{-1}$) are interpolated linearly in $\ln E$. Because only ratios enter, soft plus mean hard loss per path equals the transport's own $S$ at every node, whatever number density the table uses.

**Scheduling.** Each physical flight draws an elastic optical depth, as before, and an independent hard optical depth $\tau_h=-\ln u$. Its step is the shorter of $\tau_{\rm el}\lambda_{\rm el}$ and $\tau_h/\mu_h$ with $\mu_h=\sum_k\mu_k$, then truncated by geometry, the cutoff and the `max_dE_frac` cap as usual. Both optical depths are consumed across numerical substeps at each substep's start-energy hazard and redrawn after every flight-closing event. Two independent Poisson processes with piecewise-constant hazards are exactly their superposition, so this is equivalent to sampling the combined rate and selecting the type.

**Hard collision.** At a hard event the channel is chosen with probability $\mu_k/\mu_h$. $W$ is drawn by inverting that channel's restricted loss CDF on $W>W_c$ (bound distant $p_{\rm dis}(W)/W$, close $F^{(-)}(E+U,W)/W^2$), and the primary polar angle follows PENELOPE Eqs. 3.126–3.129 (longitudinal), 3.134 (close) or no deflection (transverse), with uniform azimuth. These are scalar twins of the host sampler in `shell_sampling.py`. The collision uses the row's start energy, where its hazard was evaluated. The primary continues at $E_{\rm end}-W$; if that is at or below its cutoff, the row becomes a terminal `CUTOFF` row at the collision point.

**Soft losses.** Without straggling, the row loses $\int S_s\,ds$ under the midpoint rule. With `straggling=True`, it loses a sample from PENELOPE's two-moment distribution (Eqs. 4.54–4.63) with mean $S_s(E)s$ and variance $\Omega_s^2(E)s$: a truncated Gaussian, uniform, or delta-plus-uniform law depending on $\langle\omega\rangle^2/{\rm var}(\omega)$. The Urban sampler is not used in this mode, because it models the unrestricted loss spectrum and would count the explicit hard tail twice.

## Requirements and limits

- $W_c$ must be strictly above every layer's conduction-band resonance $W_{cb}$ (Si 16.7, SiO₂ 22, MoS₂ 23 eV). The closed model's total inelastic mean free path is 26–35% below independent full Penn calculations. That excess sits in the conduction-band distant loss at exactly $W_{cb}$, which is soft for $W_c>W_{cb}$; below that cutoff it would drive hard events, so it is rejected.
- Each layer needs a catalog key with a packaged conduction band (currently `silicon`, `sio2`, `mos2`), and the transport table must share that key's SBETHE energy nodes.
- The hard and soft DCS are frozen at the row's start energy; PENELOPE's Eq. 4.65 energy-dependence correction is not applied. `max_dE_frac` bounds the resulting error.
- Soft-fraction tables inherit the kinks that EEDL node interpolation leaves in $\mathcal N(E)$. $S_s/S$ has a 1–3% sawtooth between those nodes, so the transport LUT may report a stopping interpolation error of about $2\times10^{-4}$.
- Each hard row records its transfer `hard_W_keV` and channel `hard_channel` ($3\times$oscillator + branch). `shell_transport.hard_event_energy_accounting` splits $W$ into local deposit, emitted secondary energy and reserved inner-shell binding, following the host sampler's rules. Without `secondary_threshold_eV` secondaries are not transported: the primary's energy balance closes exactly, and the secondary's energy leaves the primary without being deposited or radiated further. With it, secondaries above the threshold are transported as described in [Secondary electron transport](#secondary-electron-transport). Vacancies are never transported (#91).
- It runs on the lockstep and per-electron CPU cores (exact and LUT) and on the exact CUDA core. The CUDA LUT core and grooved transport raise; production runs on CUDA disable the LUT to reach the exact kernel.

### Cutoff sensitivity of narrow line features

Narrow CXR line structure is not converged in $W_c$. Moving $W_c$ in either direction from the 50 eV default changes the narrow peak of the line while leaving yield and transport moments unchanged.

**Measured.** The scene is HOPG (perfect crystal) at 30 keV, 2 µm thick and tilted 45°. The dominant line is at 848 eV. Each arm uses 4 seeds × 8192 histories, with restricted straggling on. Relative to $W_c=50$ eV:

| $W_c$ | Peak density | FWHM | Yield |
|---|---|---|---|
| 35 eV | −4.3 % ± 0.2 % | +1.4 % ± 0.5 % | +0.2 % |
| 100 eV | +3.4 % ± 0.9 % | +0.9 % ± 1.0 % | +0.2 % |

The mosaic HOPG line shows the same sign with a larger FWHM response ([sampled mosaic study](../../validation/materials/mosaic-mc-sampled.md#transport-arms-on-the-sampled-route-job-12666)). Evidence: `checks/inelastic_cutoff_flights_1208.py` and `checks/inelastic_cutoff_flights_1208_results.json`.

**Cause.** A hard collision deflects the primary by its GOS or Møller recoil angle. At $W_c=35$–100 eV in carbon, about 98 % of hard collisions turn it by more than 1°. A collision below $W_c$ has no discrete deflection. Its angular effect enters only through the moment-matched rate scale of [atomic-electron deflection](atomic-electron-deflection.md), which is zero for HOPG at 30 keV when $W_c \lesssim 35$ eV.

At this geometry, a 1° turn moves the resonance energy by more than the ~4 eV line width. The narrow peak therefore counts track length before the first such turn, and that rate is not invariant under the soft/hard split even though the angular moments are. The measured rate of deflections larger than 1° is 17.0, 18.1 and 19.2 per µm at 100, 50 and 35 eV; path length per primary and the angular quantiles do not change.

Three other explanations were tested and ruled out:
- Flight segmentation. Summing amplitudes coherently across hard collisions moves the peak by less than 0.2 %.
- Soft-loss straggling. It shifts the baseline line but not the cutoff dependence.
- Mean stopping. Path length per primary and yield are unchanged across the arms.

**Other codes.** Moment-level treatment of soft deflection is standard in condensed-history codes:
- PENELOPE folds the deflection of soft inelastic collisions into its random-hinge event through the soft transport mean free paths {cite:p}`asai2021penelope,salvat2024penelope`.
- EGSnrc and Geant4's Goudsmit–Saunderson model add the deflection by sub-threshold delta rays to multiple scattering as a scattering-power correction {cite:p}`kawrakow2021egsnrc,novak2024geant4gs`.

These treatments preserve angular diffusion. They do not make an observable that resolves single deflections independent of the cutoff. The convergent limit is detailed simulation: PENELOPE becomes purely detailed for elastic and inelastic collisions with $C_1=C_2=W_{cc}=0$ {cite:p}`asai2021penelope`. PyRITE cannot reach that limit, because $W_c$ must exceed $W_{cb}$ (see the first item above).

**Use.** Compare narrow-line peak heights and widths only at one stated $W_c$. Carry the cutoff dependence above as a model systematic of those features. Yields, centroids and broad spectral shapes are not affected at this level.

## Secondary electron transport

`simulate_trajectories(..., physics=Physics(secondary_threshold_eV=T_s, ...))` transports the electrons that hard collisions emit. It needs `inelastic_model="shell-soft-hard"`, the only mode with hard collisions, and is rejected otherwise. The default `None` transports no secondaries, and the run is then bit-for-bit the primary-only transport: no launch field is allocated and no random number is drawn.

**One threshold.** $T_s$ is both the production cut and the tracking cutoff of every secondary. A hard row with transfer $W$ gives the secondary kinetic energy $T=W-U_k$ for an EEDL-substituted inner shell and $T=W$ for an outer shell or the conduction band, following the host sampler (`penelope-shell-hard-loss-sampling`). The secondary is launched when $T>T_s$. Otherwise $T$ is deposited at the collision point, as `hard_event_energy_accounting` already does. Every launched electron is tracked until it leaves the target or its energy reaches $T_s$, which replaces `E_cut_keV` for all secondaries. Primaries keep their own `E_cut_keV`. Launched secondaries emit their own secondaries under the same rule.

**Launch state.** A secondary starts at the end point of its parent's hard row, $\mathbf r_{\rm mid}+\tfrac12L\,\hat{\mathbf v}$. It takes the row's layer, the clock `t_end_ang` of the collision, and its primary's bunch offset `t0_ang`. Its direction is the PENELOPE-2024 §3.2.5.4 emission direction of `penelope-shell-secondary-direction`, rotated about the parent's pre-collision direction $\hat{\mathbf v}$ in the same frame as the primary's recoil. Its polar cosine comes from the momentum transfer (longitudinal: modified resonance $W'_k$ and sampled recoil $Q$; close: $Q=W$; transverse: fixed cosine 0.5), and its azimuth is the primary's plus $\pi$. The core evaluates this from the four hard draws it already makes, so it adds no draw. A collision that absorbs the primary (a terminal `CUTOFF` row) still emits its secondary.

**Identity.** Every trajectory is a track.

- `electron_id` names the primary history. Every track carries its primary's index in $[0,N_e)$, so `electron_limit` selections, per-primary normalization by `Ne`, and the bunch offset act on whole showers.
- `generation` is 0 for primaries and $g+1$ for a secondary of a generation-$g$ track.
- `track_id` is unique per track. Primaries use their electron index. The tracks of generation $g+1$ are numbered after all earlier tracks, in order of (parent `track_id`, parent hard ordinal).
- The parent hard ordinal $k$ counts the parent's rows with `hard_channel >= 0` in flight order from 0, including an absorbing `CUTOFF` row.
- `parent_id` is the parent's `track_id`, and $-1$ for primaries.

**Generation batching.** The primaries run first, on the core the run resolves. Their launched secondaries form generation 1, and each generation is transported with the same configuration, tables and cores from its explicit launch state; beam sampling is skipped. Its launched secondaries form the next generation. The loop ends when a generation launches nothing. Each generation reuses the per-electron batching of `batching.py`, so accelerator memory is bounded per launch as for primaries. Since $W\le(E+U_k)/2$ on every hard channel, a secondary carries at most about half its parent's energy. The number of generations is therefore at most about $\log_2(E_0/T_s)+1$. `max_secondary_generations` (default 64) and `max_secondary_tracks` (default $1000\,N_e$) bound the loop. Exceeding either raises; nothing is truncated silently.

**Random numbers.** Generation 0 uses the streams of the primary-only run. Cascade streams are *lineage-addressed* (`cascade_rng_model = "lineage-addressed-v1"`, #923). A primary's lineage key is its transport stream key, a function of the seed and its global primary index (or the key an explicit launch supplies). A secondary's key is a SplitMix64 hash of its parent's lineage key, a process namespace and the parent's hard ordinal. The ordinal counts every hard collision in flight order, before the launch threshold is applied. The key therefore depends on neither batch size, the primary block a history runs in, its position there, generation scheduling, nor the dense `track_id`, which stays an array index. The hard, soft-straggling and coupled-radiative streams derive from that key exactly as they derive from a primary's key. Lockstep shares one elastic-scattering `Generator` within each canonical primary block and cannot address a stream per track. Secondaries therefore always run on a per-electron core: the CUDA core when generation 0 ran on CUDA, the per-electron CPU core otherwise. Photon directions of coupled hard radiative events are completed on the host. Each photon's two uniforms come from its own key: the emitting track's lineage key and the photon's ordinal among that track's hard-photon rows in (flight, substep) order. A block of primaries therefore reproduces each history of the joined run bit for bit on CPU. Fixed-seed cascade realizations recorded before #923 differ; their cases carry no `cascade_rng_model`, and the runner refuses to replay them.

**Energy balance.** Summed over all tracks of a run, with $E_0$ the initial energy of every primary that entered the target,

```{math}
:label: eq-secondary-energy-balance

\sum E_0 = E_{\rm escaped} + E_{\rm deposited} + E_{\rm binding} + E_{\rm radiated}.
```

- $E_{\rm escaped}$ is the kinetic energy at the exit row of every track that leaves the target through any face.
- $E_{\rm deposited}$ collects the continuous (soft) loss $E_{\rm start}-E_{\rm end}$ of every row, the residual energy of every track that ends at its cutoff, and the kinetic energy of every secondary at or below $T_s$. In the coupled radiative mode the continuous loss also carries the soft radiative share below `radiative_cutoff_eV`.
- $E_{\rm binding}$ is the inner-shell binding $U_k$ reserved at every explicit vacancy (`binding_reserved`). Vacancies stay bookkeeping-only until #91; see below.
- $E_{\rm radiated}$ is the energy of hard photons in the coupled `bremslib-soft-hard` mode. With the uncoupled model, radiation is scored after transport and debits no electron energy.

The identity also holds per primary history. Launched secondary energy appears in no term directly: it is the next generation's initial energy. $E_{\rm binding}$ is not small: with $W_c=50$ eV the L shells of Si are explicit vacancies, and reserved binding is about 12% of the incident energy of a 20 keV beam stopped in Si. A dose tally that omits it undercounts local deposition until #91 relaxes the vacancies; `checks/shell_secondary_transport_observables.py` deposits it at the collision point.

**Particle balance.** Each track ends exactly once, by backscatter, transmission, side exit or cutoff. The number of tracks in generation $g+1$ equals the number of generation-$g$ hard rows with $T>T_s$.

**Radiation.** Secondary rows are ordinary transport rows. The track-length bremsstrahlung and characteristic estimators and the coupled hard-photon scoring therefore score them with no change. Characteristic emission keeps the track-length estimator as its only source: explicit inner-shell vacancies at hard collisions emit no photon, and their binding counts as $E_{\rm binding}$. A secondary's segments ionize inner shells along its own path. Scoring them is not a double count: each track's estimator covers only that track's path. Consumers keep their own validity floors. Characteristic scoring clips every track at 1 keV, so a lower $T_s$ adds no characteristic path. Coherent spectra sum phases within one `electron_id`, which would make a whole shower one emitter. They are not supported with secondary transport and raise.

**Coverage at the threshold.** $T_s$ must lie inside every table the secondaries use. It is checked against each floor like a primary cutoff, and an out-of-coverage value raises; nothing clamps or falls back.

| model | coverage | at $T_s$ |
| --- | --- | --- |
| SBETHE soft stopping and shell soft/hard tables | catalog nodes, 1 keV–1 GeV | range check; sets the floor $T_s\ge1$ keV |
| ELSEPA elastic (`elastic_model="elsepa"`) | 100 eV–100 MeV | `check_elsepa_coverage` |
| Mott (Browning fit) | stated 0.1–30 keV | below the SBETHE floor, so never reached |
| screened Rutherford | analytic | no table |
| BremsLib (`bremslib-soft-hard`) | per-element SDCS tables | `radiative_cutoff_eV` $\le T_s$ and table range checks |

**Supported paths.** The lockstep, per-electron (exact and LUT) CPU cores and the exact CUDA core. Grooved transport and the CUDA LUT core already reject the shell mode. `collect_diagnostics` is rejected with secondaries, because its per-electron summaries assume one track per electron.

`Validation: shell-secondary-transport` (rederived). See [secondary transport validation](../../validation/beam-transport/shell-secondary-transport.md).

## Outputs

The result adds per-row `hard_W_keV` (0 on rows without a collision) and `hard_channel` (−1 without a collision), plus an `inelastic` metadata dict with the cutoff, the layer materials and each layer's channel table. `stopping_tables` on the result are the soft tables, so post-transport cutoff clips use the continuous rule the transport ran with. A clip also marks a hard row `CUTOFF` when the collision drops the primary below the consumer's floor. Rows ending in a hard collision carry `EVENT_HARD_INELASTIC` and satisfy `check_segment_event_contract`: they close the flight, energy drops by exactly `hard_W_keV`, and position and clock stay continuous.

## RNG layout

Hard draws use a counter-addressed SplitMix64 stream keyed by the electron's stream key XOR a dedicated salt, re-hashed. It is disjoint from the free-path/scattering stream and from the straggling key domain. The per-electron counter advances by one per flight for $\tau_h$ and by four per hard event (channel, $W$, recoil, azimuth). Soft fluctuations use the existing per-(flight, substep) straggling keys. The lockstep cores keep their shared `Generator` for elastic draws only. With $W_c$ above every channel endpoint the mode is bitwise the continuous transport; the regression test checks this.

## Configuration

`Physics`, profile settings and `Settings` default to
`inelastic_model="shell-soft-hard"` with $W_c=50$ eV. The run requires
`energy_model="midpoint"`, ungrooved geometry, and a catalog crystal with
packaged conduction-band shell data for every transport layer. Coverage is
listed in `src/pyrite/data/conduction_band.toml`; an amorphous
absorber layer has no crystal key. `air` (all bound shells) and `ss304` (a
free-electron proxy) have no record there: they are accepted only where
materials are named explicitly, as in charged scene feedback, and are still
refused as `Sweep` target layers. Unsupported scenes raise before transport.
Missing installable reference data also raises: absent `pdatconf.p14` names
`pyrite tables fetch sbethe`. Every layer requires $W_c>W_{cb}$.

### Migrating conditional selection

For uncovered materials, amorphous layers, grooves or frozen integration,
choose `Physics(inelastic_model="continuous", straggling=False)` explicitly,
or set `pyrite profile physics set PROFILE --inelastic-model continuous
--no-straggling`. Continuous stopping omits hard inelastic events; this is an
explicit physical approximation without a general accuracy bound. It takes no
inelastic cutoff and has no straggling default: `straggling=False` keeps the
historical deterministic loss, `straggling=True` selects unrestricted Urban
fluctuations, and omitting it raises. When replacing an existing shell
configuration, clear its inherited cutoff too:
`replace(physics, inelastic_model="continuous", inelastic_cutoff_eV=None, straggling=False)`.

Explicit `inelastic_model="auto"` retains the historical selection: shell at
50 eV for supported scenes, otherwise continuous with a warning. Existing
serialized omissions and `auto` records retain their historical meanings.
Covered scenes have the same resolved cases, dataset identities and content
keys as legacy `auto` at 50 eV; stored continuous cases retain omitted shell
keys. The typed `simulate_trajectories` resolves `Physics` through the same
lowering, so it inherits the shell default; the private flat
`montecarlo.transport._simulate_trajectories` engine entry keeps its
continuous default.
The singleton pixel-profile adapter retains its historical frozen integration;
`pixelated_detector_demo` explicitly selects continuous stopping to preserve
its resolved model and identities. Other frozen adapter profiles must explicitly
choose continuous stopping, or choose midpoint integration to use the shell model.
This selector migration changes admission of unsupported scenes, not the
shell transport equations or their model marker.

### Default soft-loss straggling

An omitted `straggling` (`None` on `Physics`, profiles and `build_cases`)
resolves with the inelastic model: **on** for `"shell-soft-hard"`, off for
legacy `"auto"`, and an error for `"continuous"`. The shell default therefore
samples the restricted soft-loss distribution above instead of debiting its
mean. This completes the PENELOPE mixed scheme rather than adding a model: the
hard tail is still sampled explicitly and Urban is never applied in shell mode.
`straggling=False` keeps the deterministic soft-loss approximation.

The decision (#642, 2026-11-15) rests on sensitivity evidence, not on an
experimental accuracy comparison. Terminal transport observables did not
change within the stage-2 margins. On thin 30 keV HOPG the intrinsic dominant
CXR line widens by about 12% (peak −6%); silicon, layered and mosaic HOPG
scenes show no resolved change, and warm cost is unchanged
([pilot](../../validation/beam-transport/collision-straggling-default-pilot.md)).
Cases record `straggling=True`, so default shell runs receive new content
keys and dataset identities. Existing checkpoints refuse resumption under the
new default (identity mismatch); resume them with an explicit `straggling=False`
(`--no-straggling`), archive them, or `--recompute`. Stored omissions keep their
historical deterministic meaning.

`Validation: shell-soft-hard-transport` (rederived). See [shell soft/hard transport validation](../../validation/beam-transport/shell-soft-hard-transport.md).
