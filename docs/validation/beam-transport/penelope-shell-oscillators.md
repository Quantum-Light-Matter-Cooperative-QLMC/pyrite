# PENELOPE shell oscillators

> Ownership refresh (2026-10-20, #599): module paths below point to current
> owners. Dated implementation excerpts, line numbers and measurements retain
> their original revision and evidence scope; this does not revalidate physics.

Validation: `penelope-shell-oscillators`. Status: `rederived` for the scope in the linked verification record. The oscillator set
is host-side input for a shell GOS model; its historical standalone construction is verified in the [verification record](penelope-shell-oscillators-verification.md). Later material extensions retain their ledgered evidence limits.

## Source and equations

PENELOPE-2024 §3.2.1 (NEA/MBDAV/R(2024)1, pp. 117–118) describes a material
per formula unit ($Z$ electrons) with one conduction-band oscillator and one
oscillator per bound shell $k$. The conduction band has $U_{cb}=0$ and cutoff
$Q_{cb}=W_{cb}$. Its strength $f_{cb}$ and resonance $W_{cb}$ "should be
identified with" the effective plasmon electron count and the plasmon energy
from EELS or optical data. When no data are available, $f_{cb}$ counts
electrons with $U<15$ eV, and

$$
W_{cb}=\sqrt{f_{cb}/Z}\;\Omega_p \qquad \text{(Eq. 3.62)}.
$$

Each bound shell uses Sternheimer's form with a Lorentz–Lorenz term,

$$
W_k=\sqrt{(aU_k)^2+\tfrac{2}{3}\tfrac{f_k}{Z}\Omega_p^2}\qquad \text{(Eq. 3.63)},
$$

and one material factor $a$ satisfies

$$
Z\ln I=f_{cb}\ln W_{cb}+\sum_k f_k\ln W_k \qquad \text{(Eqs. 3.61, 3.64)}.
$$

Compounds use Bragg additivity (Eq. 3.65), matching SBETHE's input $I$.
$\Omega_p$ is the all-electron plasma energy (`plasma_energy_eV`, Eq. 3.51).
Shells and $U_k$ come from the checksum-pinned `pdatconf.p14`
([`sbethe-atomic-shell-inputs`](sbethe-atomic-shell-inputs.md)).

## Measured conduction bands

Following the manual's preferred route, `src/pyrite/data/conduction_band.toml`
supplies measured $W_{cb}$ and the chemical-valence $f_{cb}$ per formula unit:

| material | $f_{cb}$ | $W_{cb}$ (eV) | basis | Eq. 3.62 (eV) | $a$ |
| --- | ---: | ---: | --- | ---: | ---: |
| silicon | 4 | 16.7 | ELF maximum, [Yang et al. 2019](https://doi.org/10.1103/PhysRevB.100.245209) | 16.60 | 2.2024 |
| sio2 | 16 | 22.0 | AR-EELS $q=0$ volume plasmon of amorphous SiO₂, [Saito et al. 2025](https://doi.org/10.1093/jmicro/dfae056) | 22.06 | 3.4701 |
| mos2 | 18 | 23.0 | π+σ bulk plasmon, [Moynihan et al. 2020](https://doi.org/10.1111/jmi.12900) | 21.61 | 1.7797 |
| hopg | 4 | 25.0 | in-plane ($E\perp c$) optical ELF π+σ maximum, [Taft & Philipp 1965](https://doi.org/10.1103/PhysRev.138.A197) | 25.03 | 2.6359 |
| diamond | 4 | 33.3 | valence-plasmon loss maximum, 80 keV transmission EELS, 2 mrad collection (small non-zero $q$, not an optical-limit fit), [Egerton & Whelan 1974](https://doi.org/10.1080/14786437408207231) | 31.18 | 1.4846 |
| hbn | 8 | 26.4 | in-plane ($q\perp c$) low-$q$ EELS σ+π plasmon, [Tarrio & Schnatterly 1989](https://doi.org/10.1103/PhysRevB.40.7852) | 24.70 | 2.5860 |
| wse2 | 18 | 22.0 | in-plane ($q=0.1$ Å⁻¹ along ΓM) transmission-EELS volume plasmon, [Ahmad et al. 2017](https://doi.org/10.1088/1361-648X/aa63a7) | 20.26 | 2.0383 |
| mose2 | 18 | 22.1 | in-plane ($q\perp c$) transmission-EELS main plasmon, 2H, [Bell & Liang 1976](https://doi.org/10.1080/00018737600101362) | 20.25 | 1.9008 |
| ws2 | 18 | 23.3 | in-plane ($q\perp c$) transmission-EELS main plasmon, 3R, [Bell & Liang 1976](https://doi.org/10.1080/00018737600101362) | 21.63 | 2.0033 |
| mote2 | 18 | 19.4 | in-plane ($q\perp c$) transmission-EELS main plasmon, α (2H), [Bell & Liang 1976](https://doi.org/10.1080/00018737600101362) | 18.22 | 1.5922 |
| nbs2 | 17 | 22.5 | in-plane ($q\perp c$) transmission-EELS main plasmon, metal, [Bell & Liang 1976](https://doi.org/10.1080/00018737600101362) | 20.26 | 1.7792 |
| nbse2 | 17 | 21.0 | in-plane ($q\perp c$) transmission-EELS main plasmon, 2H, metal, [Bell & Liang 1976](https://doi.org/10.1080/00018737600101362) | 19.05 | 1.9101 |
| 2h_tas2 | 17 | 22.0 | in-plane ($q\perp c$) transmission-EELS main plasmon, 2H, metal, [Bell & Liang 1976](https://doi.org/10.1080/00018737600101362) | 20.19 | 2.0668 |
| 2h_tase2 | 17 | 21.0 | in-plane ($q\perp c$) transmission-EELS main plasmon, 2H, metal, [Bell & Liang 1976](https://doi.org/10.1080/00018737600101362) | 19.03 | 2.0800 |
| zrse2 | 16 | 19.1 | in-plane ($q\perp c$) transmission-EELS main plasmon, 1T, [Bell & Liang 1976](https://doi.org/10.1080/00018737600101362) | 17.09 | 1.9056 |
| tungsten | 6 | 25.5 | bulk-plasmon maximum of the REELS-derived ELF (reverse Monte Carlo, 1–3 keV), [Li et al. 2024](https://doi.org/10.1016/j.rinp.2023.107247) | 22.85 | 1.9772 |

The ELF maxima were read from the authors' tabulated 0.1 eV grids
(Si: 3.7585 at 16.7 eV). For SiO₂ the owner selected Saito's amorphous
22 eV value, which matches the catalog's amorphous density; see the caveat
below. The MoS₂ value is the reported thick-terrace peak ("around
23 eV"); its separate 8.6 eV π plasmon has no oscillator here. HOPG and
h-BN likewise keep only the π+σ plasmon (their π plasmons near 7 and
8.5 eV have no oscillator). The WSe₂ value is the reported "about 22 eV"
volume plasmon of all valence electrons. The dichalcogenides below WSe₂ are Bell & Liang's Table 4 $\omega_L$
values for the main (all-valence) plasmon. The tungsten value is the 25.5 eV bulk plasmon, the global maximum of Li et al.'s averaged ELF (Fig. 3; Werner's REELS ELF also peaks near 25 eV); its 43 and 53 eV peaks (5p/4f) have no conduction-band oscillator. Each measured value lies within
12% of the free-electron Eq. 3.62 value with the same $f_{cb}$ (Si 0.6%,
MoS₂ 6.4%, SiO₂ −0.25%, HOPG −0.14%, h-BN 6.9%, WSe₂ 8.6%, MoSe₂ 9.2%,
WS₂ 7.7%, MoTe₂ 6.5%, NbS₂ 11.1%, NbSe₂ 10.2%, TaS₂ 9.0%, TaSe₂ 10.4%,
ZrSe₂ 11.8%, W 11.6%).

Caveats on these inputs:

- **SiO₂ density and value choice.** The REELS ELF of Da et al. peaks at
  23.6 eV for a 2.65 g/cm³ sample; the catalog `sio2` is amorphous at
  2.20 g/cm³. A $\sqrt{\rho}$ rescale of that peak gives about 21.5 eV.
  The owner selected Saito's amorphous-SiO₂ AR-EELS $q=0$ peak, 22 eV. The
  authors note that surface losses lower their $q=0$ peak; it rises to about
  24 eV for $q>0.4$ Å⁻¹. The 21.5–23.6 eV spread measures the input
  uncertainty.
- **Layered-crystal anisotropy and π plasmon.** HOPG and h-BN are
  c-axis-normal in the catalog, so small-angle distant losses of normally
  incident primaries carry $q$ mostly in the basal plane; both entries use
  the in-plane branch. For $q\parallel c$ the π+σ peak falls to about
  18 eV (graphite; Marinopoulos et al., PRL 89, 076402 (2002),
  doi:10.1103/PhysRevLett.89.076402) and 23 eV (h-BN, Tarrio &
  Schnatterly). Scattered electrons and secondaries sample mixed
  orientations. A π-plasmon oscillator ($W_{cb}\approx7$–8.5 eV) with the
  whole-valence $f_{cb}$ drives $a$ above 24 and the K resonances to
  5–10 keV, so it is not a usable single-oscillator choice. Both
  π and π+σ losses lie below the default 50 eV cutoff, so the choice moves
  the soft-loss spectrum and IMFP, not the hard-event split.
- **HOPG value choice.** Taft & Philipp's ELF maximum (25 eV) sits at the
  26 eV edge of their measured reflectance, so it depends on the
  Kramers–Kronig extrapolation and is likely biased low. In-plane EELS on
  single-crystal graphite gives 28 eV at $q=0.25$ Å⁻¹ (Marinopoulos et al.),
  and the π+σ plasmon disperses upward, so $q\to0$ lies below that; 27 eV
  is often quoted but no primary source was verified. The 25–28 eV spread
  measures the input uncertainty. The catalog density (2.2665 g/cm³) is
  ideal-crystal; real HOPG (2.25–2.26 g/cm³) moves Eq. 3.62 by <0.4%.
- **h-BN value and density.** Tarrio & Schnatterly's samples are described
  only as hexagonal BN of varying purity; whether 26.4 eV is a $q\to0$
  extrapolation or a low-$q$ peak was not verified. Its 6.9% excess over
  Eq. 3.62 is second only to WSe₂. The catalog density (2.279 g/cm³)
  is ideal-crystal; pyrolytic or turbostratic BN (1.9–2.2 g/cm³) gives a
  lower plasmon. c-BN values (about 30 eV) do not apply.
- **WSe₂ value.** Ahmad et al. measured transmission EELS on ~100 nm 2H
  films, exfoliated from single crystals and checked by electron
  diffraction, at 20 K. They used $q=0.1$ Å⁻¹ along ΓM, which they call the
  optical limit. That in-plane $q$ matches the c-normal catalog geometry, as
  for HOPG and h-BN. The value is read from their text ("about 22 eV"), not
  from a tabulated loss function, so it carries roughly ±0.5 eV reading
  uncertainty.
  The same spectrum has a broad 44 eV feature that the authors assign to
  multiple scattering and W 5p levels; pdatconf places W 4f
  and 5p at 36–51 eV, and these stay bound shells. The loss function's
  low-energy excitonic and interband structure (1.8–2.3 eV and above) has
  no oscillator.
- **Bell & Liang dichalcogenides.** Bell & Liang measured 50–100 nm
  vapour-transport crystals (natural molybdenite for MoS₂) with a 50 keV
  beam along $c$ and selected 1.0 mrad scattering, so $q$ lies in the basal
  plane, as for the c-normal catalog crystals. Their tabulated free-electron
  $\omega_p$ matches Eq. 3.62 at catalog density to 0.1 eV. The measured
  excess over Eq. 3.62 (6.5–11.8%) is the interband shift they model as
  $\omega_L^2\approx\omega_p^2+\omega_T^2$. Their WSe₂ (22.2 eV) and
  MoS₂ (23.1 eV) values corroborate the entries above. Their WS₂ was the 3R
  polytype; the catalog `ws2` is 2H, with the same layers. The partial
  plasmons near 7–9 eV (Mo compounds, NbS₂, NbSe₂) and the 1 eV
  carrier plasmons of the metals NbS₂, NbSe₂, TaS₂ and TaSe₂ have no
  oscillator. The metals' $f_{cb}=17$ includes the one $d$ carrier, as in
  Bell & Liang's $n$. They state a 10% error on $\omega_T$, not on
  $\omega_L$. They name 2H-NbSe₂ but give no polytype for NbS₂
  (vapour-grown NbS₂ is often 3R; the layers are the same).
- **Hafnium dichalcogenides unsupported.** Bell & Liang give HfS₂ 20.6 eV
  and HfSe₂ 19.5 eV with $n=16$, which excludes Hf 4f. `pdatconf.p14`
  places Hf N7 (4f7/2, 20.0 eV) below the chalcogen $s$ shell
  (20.15–20.2 eV), so the count jumps from 12 to 20 and 16 electrons do not
  end on a whole-shell boundary and no measured band can be built. `hfs2` and `hfse2` stay
  unsupported; a test pins the failure.
- **Effective electron count.** $f_{cb}$ is the chemical valence, which the
  manual permits (it cites Sternheimer) but does not prescribe. A partial
  f-sum of the Da ELF reaches only about 8–11 electrons by 80 eV. So 16 is
  an upper-bound count, and O 2s contributes only partly to the SiO₂
  plasmon.
- **Peak versus log-mean.** The ELF peak lies below the valence ELF's
  log-mean energy (Si about 18.6 eV). Re-solving $a$ preserves $I$ and
  stopping, but the choice moves the IMFP.
- **Mo configuration.** `pdatconf.p14` lists Mo as N4 (4 electrons) plus O1
  (2), both at 8.317 eV, rather than $4d^55s^1$. Both are consumed together,
  so the valence total is unaffected.

A measured band consumes whole `pdatconf.p14` shells in increasing $U$ until
it reaches $f_{cb}$. A boundary that splits a shell, or a group of shells
with equal $U$, raises. Si uses M1+M2 (next shell 104 eV); SiO₂ uses Si
M1+M2 and O L1–L3 (next 104 eV); MoS₂ uses Mo N4+O1 and S M1–M3 (next
42 eV); HOPG uses C L1+L2 (next 288 eV); h-BN uses B L1+L2 and N L1–L3
(next 192 eV); WSe₂ uses W O4+P1 and Se N1–N3 (next W N7, 36 eV). The Bell & Liang
MX₂ entries use the metal's outer $d$+$s$ shells (Mo N4+O1, W and Ta
O4+P1, Nb N4+O1, Zr N4+O1) plus the chalcogen's outer $s$+$p$ shells. Unlike the 15 eV default, this includes O 2s (28.5 eV), S 3s (20.2 eV), Se 4s (20.15 eV) and Te 5s (17.8 eV) valence electrons. Materials without a measured entry use the
manual default, labelled in `conduction_source`.

## Faddegon stack materials

The inputs below support the coupled-scene transport prerequisite for
[issue #1042](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1042).
The regression uses a square footprint and bundled catalog compositions to
exercise material handoffs and the energy ledger. The experimental spectrum
comparison is a separate check.

| Catalog key | Oscillator input | Source or assumption |
|---|---|---|
| `alpha_ti` | $f_{cb}=4$, $W_{cb}=17.6$ eV | Low-loss EELS peak from the α-Ti matrix, Fig. S4B. Pinned shells M4 and N1 represent four occupied $3d+4s$ states. [De Graaf et al.](https://doi.org/10.1126/sciadv.aay4312) |
| `lead` | $f_{cb}=4$, $W_{cb}=12.7$ eV | Experimental REELS loss-function peak in Fig. 3 of Zubizarreta et al. The pinned P1 and P2 shells give four valence electrons. A separate measurement cited there gives $13.25\pm0.2$ eV. [Werner et al.](https://doi.org/10.1063/1.3243762) · [Zubizarreta et al.](https://doi.org/10.1103/PhysRevB.90.165121) |
| `ss304` | $U<15$ eV and Eq. 3.62, giving $W_{cb}\approx30.5$ eV at the bundled composition | The PENELOPE solid fallback uses the bundled AISI 304 as a window proxy. Measured loss peaks from other stainless grades give a sensitivity range to test, with 22 eV for ferritic stainless and 25 eV for 316L. [Ferritic stainless](https://durham-repository.worktribe.com/OutputFile/1240330#page=8) · [316L matrix](https://pmc.ncbi.nlm.nih.gov/articles/PMC10253493/) |
| `air` | $f_{cb}=0$, keeping all bound shells | The dilute gas uses the bound-shell limit in PENELOPE-2024 §3.2.1. Atomic shell data and the Bragg-additive catalog $I$ approximate the molecular mixture. A positive collision cutoff admits the all-bound model. [PENELOPE-2024](https://www.oecd-nea.org/upload/docs/application/pdf/2025-07/nea_mbdav_r_2024_1_penelope-2024_2025-07-10_15-48-34_125.pdf#page=137) |

Each construction closes the oscillator strength and logarithmic $I$ sums.
The new material assignments and the scene approximation remain subject to
independent verification.

## Checks and limits

- Dipole sum: $f_{cb}+\sum_k f_k=Z$.
- Eq. 3.64 closes to relative $10^{-12}$ for fixtures and all 14
  measured materials.
- Limiting case from the manual: a single bound shell with $f=Z$ and no
  conduction band gives $W=I$.
- Si's default rule reproduces $f_{cb}=4$, $W_{cb}=16.60$ eV and
  $a=2.208$.
- The fitted $a$ is pinned to $10^{-4}$: 2.2024 (Si), 3.4701 (SiO₂),
  1.7797 (MoS₂), 2.6359 (HOPG), 2.5860 (h-BN), 2.0383 (WSe₂),
  1.9008 (MoSe₂), 2.0033 (WS₂), 1.5922 (MoTe₂), 1.7792 (NbS₂), 1.9101 (NbSe₂),
  2.0668 (TaS₂), 2.0800 (TaSe₂), 1.9056 (ZrSe₂), 1.9772 (W). SiO₂ gave 3.2025 with the earlier 23.6 eV input.
- Split-shell and equal-$U$ boundaries, a formula mismatch, a missing
  element, non-finite or non-positive inputs, $W_{cb}\ge I$, any bound
  $W_k\le U_k$, and an $I$ below the zero-binding limit all raise.

The measured $W_{cb}$ strongly affects inelastic mean free paths, while
stopping is nearly insensitive (manual, Fig. 3.11 discussion). The optical
($q\to0$) plasmon energy is used without dispersion. These parameters do not
validate the GOS spectrum, rates or transport; those checks come with the
shell GOS model. `material.f` is not available locally, so its coded default
is unchecked.

Fresh-context re-derivation: [verification record](penelope-shell-oscillators-verification.md).
