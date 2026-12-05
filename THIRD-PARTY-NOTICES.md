# Third-Party Notices

PyRITE is distributed under the UCLA Academic Software License (see
`LICENSE.txt`; academic/nonprofit use only). The external data and codes below
carry their own licenses and attribution requirements. The external codes are
integrated as separate driver-tier tooling (`pyrite.xsgen`, tracked under
`agentdocs/specs/2026-09-21-external-fortran-code-integration.md` and GitHub
issue #161); their notices were prepared in advance of that integration,
per issue #162.

Except for the explicitly identified adaptations below, PyRITE's own source
is not licensed under any of these terms. This
file exists to satisfy the attribution obligations that follow from
redistributing or downloading these codes and data, from invoking them, and from redistributing
tables derived or resampled from their output.

## Gemmi (CIF structural importer)

- **Authors**: Marcin Wojdyr and Gemmi contributors.
- **License**: Mozilla Public License 2.0 (MPL-2.0), the MPL option of
  Gemmi's MPL-2.0 / LGPL-3.0 dual license. PyRITE uses the MPL option.
- **Source and license**: [upstream Gemmi repository](https://github.com/project-gemmi/gemmi),
  [0.7.5 source](https://github.com/project-gemmi/gemmi/tree/v0.7.5),
  [MPL-2.0 text](https://github.com/project-gemmi/gemmi/blob/v0.7.5/LICENSE.txt).
  `pixi.lock` identifies the installed release; upstream provides its source.
- **Nature of PyRITE's use**: an unmodified runtime dependency for CIF parsing,
  crystallographic symmetry expansion, lattice parameters, and cell volume.
  PyRITE's scattering and transport implementations remain in PyRITE.
  Gemmi replaces the GPLv3 `crystals` dependency. Its focused structural API
  avoids the larger dependency stack of a general materials-analysis library.
  When redistributing Gemmi binaries, retain its notices and provide access
  to the corresponding Gemmi source under MPL-2.0.

## cuFINUFFT (GPU non-uniform FFT)

- **Authors**: Flatiron Institute; FINUFFT and cuFINUFFT contributors
  (A. H. Barnett, J. F. Magland, L. af Klinteberg, Y.-H. Shih, M. Barbone and others).
- **License**: Apache License 2.0.
- **Source and license**: [upstream FINUFFT repository](https://github.com/flatironinstitute/finufft)
  (includes cuFINUFFT), [Apache-2.0 text](https://github.com/flatironinstitute/finufft/blob/master/LICENSE).
  `pixi.lock` identifies the installed release.
- **Nature of PyRITE's use**: an unmodified optional runtime dependency (the
  `nvidia` extra) for type-1 non-uniform FFTs in the default CUDA incoherent
  CXR bin-mean reduction (#1192). PyRITE's own line-shape physics, mode
  planning and fallback kernels remain in PyRITE. The wheels' CUDA 12 runtime
  libraries come from NVIDIA's `nvidia-*-cu12` packages under NVIDIA's terms.
  Users of cuFINUFFT in published work are asked to cite Shih et al., IPDPSW
  2021, and Barnett, Magland and af Klinteberg, SIAM J. Sci. Comput. 41 (2019).

## EPICS2025 EADL atomic relaxation data

- **Author**: D. E. Cullen, Livermore Evaluated Atomic Data Library (EADL),
  `NDS-IAEA-224`.
- **License**: Creative Commons Attribution 4.0 International,
  <https://creativecommons.org/licenses/by/4.0/>, as stated on the
  [EPICS2025 distribution page](https://nuclear.llnl.gov/EPICS/index.html).
- **Source**: the unmodified ENDF-6 `EADL2025.ALL` file from
  <https://nuclear.llnl.gov/EPICS/ENDF2025/EADL2025.ALL>, evaluated August
  2023 and distributed January 2025. SHA-256:
  `78ccf8a4e07c1c120a2e3d94ff051aab2180d151f35e8bc3406d52df5af5e88c`.
- **Nature of PyRITE's use**: PyRITE does not ship the file. `pyrite tables
  fetch eadl` downloads the published file unchanged from the URL above (or,
  when it is unreachable, from PyRITE's private mirror release
  `mirror-eadl2025-1`, which holds the same bytes) into the user's data
  directory, and PyRITE reads its File 28 (MT 533) subshell binding energies, occupancies, and
  radiative and nonradiative transition data for the characteristic-radiation
  relaxation cascade.

## xraylib Compton profiles (Biggs et al. 1975)

- **Data authors**: F. Biggs, L. B. Mendelsohn, J. B. Mann, "Hartree-Fock
  Compton profiles for the elements", *Atomic Data and Nuclear Data Tables*
  **16**, 201–309 (1975), <https://doi.org/10.1016/0092-640X(75)90030-3>,
  taken by xraylib from the LSCAT extension of EGS4 (Namito et al.).
- **Distribution**: xraylib 4.3.0, <https://github.com/tschoonj/xraylib>
  (`ComptonProfile_Partial`).
- **License**: BSD 3-Clause. Copyright (c) 2009, Bruno Golosio, Antonio
  Brunetti, Manuel Sanchez del Rio, Tom Schoonjans and Teemu Ikonen. All
  rights reserved. Redistribution and use in source and binary forms, with or
  without modification, are permitted provided that the following conditions
  are met: (1) redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer;
  (2) redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer in the
  documentation and/or other materials provided with the distribution;
  (3) the names of the contributors may not be used to endorse or promote
  products derived from this software without specific prior written
  permission. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND
  ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
  (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
  ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
  (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
  THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
- **Nature of PyRITE's use**: PyRITE **redistributes** a derived table in its
  wheel and source distribution,
  `src/pyrite/data/photon_cross_sections/compton_profile_j0.csv` (SHA-256
  `31671e65c882134a3fa591f0497a524846137a97c3e60e06317f08e228a35e81`):
  one-electron profile values at zero momentum, `J_i(0)`, keyed by EADL2025
  subshell, written by `scripts/generate_compton_profiles.py` from xraylib.
  **Modifications:** values are rounded to six significant figures; where
  Biggs lists one `n,l` orbital, its value is assigned to both spin-orbit
  subshells; Bk 6d uses the Cm value. xraylib itself is a validation-only
  dependency and is not redistributed.

## EPICS2025 EPDL photon interaction data

- **Author**: D. E. Cullen, Livermore Evaluated Photon Data Library (EPDL),
  `NDS-IAEA-225`, distributed by the IAEA Nuclear Data Section.
- **License**: Creative Commons Attribution 4.0 International,
  <https://creativecommons.org/licenses/by/4.0/>, as stated for the EPICS
  library on the
  [EPICS2025 distribution page](https://nuclear.llnl.gov/EPICS/index.html).
- **Source**: the ENDF-6 file
  <https://nuclear.llnl.gov/EPICS/ENDF2025/EPDL2025.ALL>, evaluated August 2023
  and distributed January 2025. SHA-256:
  `59bbd8c559685dda0bf0de2762bc43126f599cd154d635940f17b6a59c1c43fd`.
- **Nature of PyRITE's use**: PyRITE redistributes a **derived** table,
  `epdl2025_mf23.npz`, not the upstream file. It is published on PyRITE's
  release `tables-epdl-1` and installed with `pyrite tables fetch epdl`. It keeps five File 23 integrated cross sections (MT 522, 502, 504, 517,
  515) for Z = 1--100. **Modifications:** knots were removed where lin-lin
  interpolation through the kept knots reproduces every removed upstream value
  to 5e-4 relative, and cross sections are stored as float32. The generator is
  `scripts/release_epdl_table.py`; see the table's README for provenance.
- A second derived table, `epdl2025_differential.npz`, is published on
  release `tables-epdl-differential-1` and installed with
  `pyrite tables fetch epdl-differential`. It keeps, for Z = 1--100, the
  File 23 subshell photoionization cross sections (MT 534--599, with binding
  energies) and the File 27 coherent form factor (MT 502) and incoherent
  scattering function (MT 504); MT 505/506 are not kept. **Modifications:**
  the same 5e-4 relative knot thinning and float32 storage, generated by
  `scripts/release_epdl_table.py --table differential`.

## EPICS2025 EEDL electron interaction data

- **Author**: D. E. Cullen, Livermore Evaluated Electron Data Library (EEDL),
  `NDS-IAEA-226`, translated from ENDL to ENDF-6 and distributed by the IAEA
  Nuclear Data Section.
- **License**: Creative Commons Attribution 4.0 International,
  <https://creativecommons.org/licenses/by/4.0/>, as stated on the
  [EPICS2025 distribution page](https://nuclear.llnl.gov/EPICS/index.html).
- **Source**: the unmodified ENDF-6 file from
  <https://nuclear.llnl.gov/EPICS/ENDF2025/EEDL2025.ALL>, evaluated August
  2023 and distributed January 2025, installed as `EEDL.endf`. SHA-256 of
  the installed bytes:
  `f3ef54f66efaa606a4a5ea7afb3cfe10e35a22b543887dafb3fc7ec830d1769c` (the
  published file with its final CRLF removed; see
  `src/pyrite/data/characteristic_cross_sections/README.md`).
- **Nature of PyRITE's use**: PyRITE does not ship the file. `pyrite tables
  fetch eedl` downloads it from the URL above (or, when it is unreachable,
  from PyRITE's private mirror release `mirror-eedl2025-1`, which holds the
  installed bytes) into the user's data directory,
  and PyRITE reads its File 23 subshell electroionization cross sections (MT
  534--572) and its File 23/26 bremsstrahlung totals and photon spectra (MT
  527).

## NIST SRD 64 (not redistributed)

- **Source**: NIST Standard Reference Database 64, *NIST Electron
  Elastic-Scattering Cross-Section Database*, <https://srdata.nist.gov/srd64/>.
- **Terms**: NIST Standard Reference Data are copyrighted by the U.S.
  Secretary of Commerce under the Standard Reference Data Act and may not be
  reproduced or redistributed without prior permission
  (<https://www.nist.gov/srd/public-law>).
- **Nature of PyRITE's use**: PyRITE ships none of it. Earlier revisions
  packaged five exported transport cross-section tables
  (`mott_transport_cross_sections/DisplayCalcTCSTableFor<El>.csv`); they were
  removed from the tree and the wheel under #263 and remain only in Git
  history. The opt-in `elastic_model="mott"` reads tables each user exports
  from SRD 64 into the directory named by the `mott.tables_dir` config key.
  The test suite uses synthetic tables in the same file format
  (`tests/data/mott_srd64_synthetic/`), whose numbers are computed from an
  analytic formula and are not NIST data.

ELSEPA and SBETHE are both CC BY-NC 3.0. PyRITE is itself distributed for
academic/nonprofit use only, so the NonCommercial clause imposes no
additional restriction, and neither carries ShareAlike, so no copyleft
reaches PyRITE's own code from either. Both require attribution, and both
require derived or adapted material to be marked as such.

## ELSEPA (2020 release)

- **Authors**: Francesc Salvat, Aleksander Jablonski, Cedric J. Powell.
- **License**: CC BY-NC 3.0 (Creative Commons Attribution-NonCommercial 3.0
  Unported), <https://creativecommons.org/licenses/by-nc/3.0>, as recorded on
  the Mendeley Data deposit.
- **Archive**: DOI [10.17632/w4hm5vymym.1](https://doi.org/10.17632/w4hm5vymym.1)
  (version-pinned). Program article: DOI
  [10.1016/j.cpc.2020.107704](https://doi.org/10.1016/j.cpc.2020.107704).
- **Nature of PyRITE's use**: PyRITE **redistributes** the ELSEPA Fortran
  source and its `database/` directory in its source distribution (the
  repository checkout and the sdist, under `vendor/xsgen/elsepa/`; not the
  wheel), so that elastic-table generation works offline. The upstream
  test-run output `dcs_1p000e03.dat` is redistributed unchanged as a test
  fixture under `tests/data/xsgen/elsepa/`. PyRITE compiles that source
  and invokes the `elscata` program to generate elastic scattering
  cross-section tables. Redistribution is unmodified unless a modification is
  recorded at the vendored tree; tables derived or resampled from ELSEPA
  output are **adaptations** under the license and are marked as such in the
  provenance manifest stored beside each generated table.

## SBETHE

- **Authors**: Francesc Salvat, Pedro Andreo.
- **License**: CC BY-NC 3.0 (Creative Commons Attribution-NonCommercial 3.0
  Unported), <https://creativecommons.org/licenses/by-nc/3.0>, as recorded in
  the Mendeley Data deposit's own license metadata (verified 2026-09-21).
- **Archive**: DOI [10.17632/7zw25f428t.2](https://doi.org/10.17632/7zw25f428t.2)
  (version-pinned), <https://data.mendeley.com/datasets/7zw25f428t/2>.
- **Nature of PyRITE's use**: PyRITE **redistributes** the SBETHE Fortran
  source `sbethe.f` in its source distribution (the repository checkout and
  the sdist, under `vendor/xsgen/sbethe/`; not the wheel), compiles it, and invokes
  the resulting program to generate material-scoped stopping-power and
  related inelastic cross-section tables. PyRITE does **not** bundle the
  accompanying `sdbase/` database, the prebuilt Windows binary, or the
  documentation into any source or wheel distribution. It **redistributes**
  the deposit's archive byte for byte, unmodified (same SHA-256 as the
  pin), as a separately downloaded asset on its release `mirror-sbethe2-1`,
  whose notes carry this attribution; `pyrite tables fetch sbethe` tries
  that mirror, then the deposit above, and extracts only `sdbase/` into the
  user's own data directory. Tables derived or
  resampled from SBETHE output are **adaptations** under the license and are
  marked as such in the provenance manifest stored beside each generated
  table. **Modification:** the vendored `sbethe.f` differs from the deposit
  in one statement pair, marked `PyRITE modification` in the source: the
  compound shell correction weights each element by its electron fraction
  `STF*Z/ZT` instead of `STF`, which makes compound stopping independent of
  how the stoichiometric indices are normalized. Single-element results are
  unchanged. The `mirror-sbethe2-1` archive remains the unmodified deposit. PyRITE **redistributes** the stopping tables for its catalogue
  materials as one SHA-256-pinned archive on its release `tables-sbethe-1`,
  installed with `pyrite tables fetch sbethe-tables`; the release notes carry
  this attribution and the modifications statement.

## BremsLib (2.0.8)

- **Author**: Andrius Poškus.
- **Citation**: Poškus, Andrius (2025), “BremsLib v2.0.8”, Mendeley Data, V9,
  DOI [10.17632/6zfsc9xsz8.9](https://doi.org/10.17632/6zfsc9xsz8.9).
- **License**: two distinct sets of terms cover this deposit, and they must
  not be conflated.
  - The **Fortran sources** are GPL-3.0-or-later (GPL headers present in
    `Interpolate_DCS/Interpolate_DCS.f90` and in `Brems/{Brems,
    Bremsstrahlung, FitExp, Born_SM_appr, Brems_common}.f90` plus
    `Read_S_integrals.f90`, per source-header verification on 2026-09-21).
  - The **dataset deposit** is CC BY 4.0 International,
    <https://creativecommons.org/licenses/by/4.0>, confirmed from the
    deposit's own license metadata on 2026-09-21. Note that the deposit's own
    terms caution that further permission may be required for content within
    it identified as belonging to a third party — which is how the GPL-3
    sources bundled inside it are to be read.
- **Nature of PyRITE's use**: PyRITE reads a precomputed BremsLib library
  from a local checkout that the user obtains themselves, and interpolates
  from it; it does not build or run any BremsLib program. The three artifacts
  are treated differently:
  - PyRITE does **not** redistribute the GPL-3 Fortran sources, and does
    **not** port or translate BremsLib routines (in particular
    `Interpolate_DCS.f90` and `Brems_CS_interp.f90`) into its own code, since
    a translation would be a GPL-3 derivative work incompatible with PyRITE's
    nonprofit-only distribution terms (GPL-3 section 7 forbids adding
    field-of-use restrictions). Clean-room reimplementation from the published
    manuals is how the equivalent functionality is obtained.
  - PyRITE does **not** redistribute the precomputed data library itself,
    which is impractically large.
  - PyRITE **does** redistribute cross-section tables **derived** from that
    library, for every element its built-in catalogue materials may contain.
    They are not in the PyRITE package: they are published as one
    SHA-256-pinned archive (PyRITE release `tables-bremslib-4`) that
    `pyrite tables fetch bremslib` installs into
    the user's own data directory. These are **adaptations** of a CC BY 4.0
    work and are not the upstream data: they are parsed and restructured on
    the library's own grids, per-node angular integrals are added (and the library's Born-approximation SDCS carried alongside), the
    double-differential cross section is reduced to single precision, the
    per-point uncertainties are removed, and the library's zero placeholders
    above 30 MeV are marked as missing. Andrius Poškus is credited as the
    author of the source dataset, the CC BY 4.0 licence is linked above, and
    each table carries a provenance manifest recording the upstream deposit
    version and the nature of the modifications, as CC BY 4.0 requires.
- **Documentation**: the manuals `BremsLib_v2.0.pdf` and
  `Interpolate_DCS.pdf` are published alongside the library in the same
  deposit and are the basis for any clean-room reimplementation.

## refractiveindex.info optical response: Rakić Au

- **Database author**: Mikhail Polyanskiy and contributors.
- **License**: CC0 1.0 Universal Public Domain Dedication,
  <https://creativecommons.org/publicdomain/zero/1.0/>; the upstream record
  explicitly states this dedication.
- **Source**: [Au Rakić Lorentz–Drude record](https://github.com/polyanskiy/refractiveindex.info-database/blob/c5c2f188e848453def5970e347399d653df2ffc2/database/data/main/Au/nk/Rakic-LD.yml),
  revision `c5c2f188e848453def5970e347399d653df2ffc2`.
  Unmodified bytes ship in `src/pyrite/data/optical/Au-Rakic-LD.yml`, SHA-256
  `a91fca57ee99efc77354908fa11b9c4822e8852394042069caaac7610c52e602`.
- **Reference**: A. D. Rakić, A. B. Djurišic, J. M. Elazar, M. L. Majewski,
  “Optical properties of metallic films for vertical-cavity optoelectronic
  devices,” *Applied Optics* **37**, 5271–5283 (1998),
  <https://doi.org/10.1364/AO.37.005271>.
- **Use**: fitted scalar gold refractive index, converted from vacuum wavelength
  in micrometers to photon energy in eV and from `n+ik` to `(n+ik)^2`.
  Interpolation is linear in complex permittivity versus energy; support is
  restricted to the record's actual endpoints (about 0.2–5 eV). Sample
  temperature is unspecified. This is a fit to measurements, not a new
  measured dataset or a general optical material library.

## refractiveindex.info optical response: Johnson–Christy Au

- **Database author**: Mikhail Polyanskiy and contributors.
- **License**: CC0 1.0 Universal Public Domain Dedication,
  <https://creativecommons.org/publicdomain/zero/1.0/>; the upstream record
  explicitly states this dedication.
- **Source**: [Au Johnson–Christy record](https://github.com/polyanskiy/refractiveindex.info-database/blob/c5c2f188e848453def5970e347399d653df2ffc2/database/data/main/Au/nk/Johnson.yml),
  revision `c5c2f188e848453def5970e347399d653df2ffc2`.
  Unmodified bytes ship in `src/pyrite/data/optical/Au-Johnson.yml`, SHA-256
  `9f4bdab6bd49f7c6a1c48b5fb5482c7448caf4b6de39594a34ecd66dcf592774`.
- **Reference**: P. B. Johnson and R. W. Christy, “Optical constants of the
  noble metals,” *Physical Review B* **6**, 4370–4379 (1972),
  <https://doi.org/10.1103/PhysRevB.6.4370>.
- **Use**: measured room-temperature scalar gold refractive index (49 nodes,
  about 0.64–6.6 eV), converted as for the Rakić record; used for the
  published optical transition-radiation comparison with Coenen et al. (2011),
  whose calculation used these constants.

## refractiveindex.info optical response: Franta fused silica

- **Database author**: Mikhail Polyanskiy and contributors.
- **License**: CC0 1.0 Universal Public Domain Dedication,
  <https://creativecommons.org/publicdomain/zero/1.0/>; stated in the upstream file.
- **Source**: [SiO2 Franta record](https://github.com/polyanskiy/refractiveindex.info-database/blob/c5c2f188e848453def5970e347399d653df2ffc2/database/data/main/SiO2/nk/Franta.yml),
  revision `c5c2f188e848453def5970e347399d653df2ffc2`.
  Unmodified bytes ship in `src/pyrite/data/optical/SiO2-Franta.yml`, SHA-256
  `89e3065c48040e9347fb8707371d5528ab45ff4e05be5fd6644658b588ce458e`.
- **Reference**: D. Franta, D. Nečas, I. Ohlídal, A. Giglia,
  “Optical characterization of SiO2 thin films using universal dispersion
  model over wide spectral range,” *Proc. SPIE* **9890**, 989014 (2016),
  <https://doi.org/10.1117/12.2227580>.
- **Use**: fitted scalar complex-index reference, converted and interpolated
  by the existing optical-response loader. Absorption ordinates are retained;
  the broad table is not a validated production Cherenkov band.

## Experimental inner-shell ionization measurements

- **Files**: `src/pyrite/validation/reference_data/inner_shell_ionization/*.csv`.
- **Sources**: K-shell numerical values and reported uncertainties from the
  compilation by S. P. Limandri et al., *Experimental cross sections for K-shell
  ionization by electron impact* (2025), [arXiv:2506.22856](https://arxiv.org/abs/2506.22856),
  Table 2; Pb/Th L-subshell values from H. V. Rahangdale et al., *Absolute
  L-shell ionization and X-ray production cross sections of Lead and Thorium
  by 16–45 keV electron impact* (2015), [arXiv:1508.02877](https://arxiv.org/abs/1508.02877).
- **Attribution**: each measurement row names its primary publication through
  `references.csv`, which records authors, journal citation and DOI. CSV headers
  describe the selection and transcription. These numerical measurements are
  attributed to their original authors; no license to the source articles or
  compilation is asserted here.

## NumPy (Rust random number generators and scalar math)

- **License**: BSD-3-Clause.
- **Source**: [NumPy 2.5.5 random module](https://github.com/numpy/numpy/tree/v2.5.5/numpy/random)
  [`compiled_base.c`](https://github.com/numpy/numpy/blob/v2.5.5/numpy/_core/src/multiarray/compiled_base.c)
  and [`scalarmath.c.src`](https://github.com/numpy/numpy/blob/v2.5.5/numpy/_core/src/umath/scalarmath.c.src).
- **Use**: `crates/pyrite-rng/src/` adapts `SeedSequence`, the PCG64 and
  Philox wrappers and streams, and `Generator` distributions and choice.
  `crates/pyrite-materials/src/chantler.rs` adapts `arr_interp` (`np.interp`
  with its default end values).
  `crates/pyrite-reference/src/lib.rs` reproduces NumPy's libm scalar power
  at the endpoints of the not-a-knot CubicSpline system.

NumPy's distribution license is reproduced below.

```text
Copyright (c) 2005-2025, NumPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above
       copyright notice, this list of conditions and the following
       disclaimer in the documentation and/or other materials provided
       with the distribution.

    * Neither the name of the NumPy Developers nor the names of any
       contributors may be used to endorse or promote products derived
       from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

NumPy random module BSD-3-Clause option.

```text
Copyright (c) 2019 Kevin Sheppard. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
THE POSSIBILITY OF SUCH DAMAGE.
```

NumPy's distribution kernels also carry the following notices.

```text
Copyright (c) 2005-2017, NumPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

* Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

* Neither the name of the NumPy Developers nor the names of any
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

```text
The ziggurat methods were derived from Julia.

Copyright (c) 2009-2019: Jeff Bezanson, Stefan Karpinski, Viral B. Shah,
and other contributors:

https://github.com/JuliaLang/julia/contributors

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

Philox was originally written at D. E. Shaw Research.

```text
Copyright 2010-2012, D. E. Shaw Research.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

* Redistributions of source code must retain the above copyright
  notice, this list of conditions, and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions, and the following disclaimer in the
  documentation and/or other materials provided with the distribution.

* Neither the name of D. E. Shaw Research nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## SciPy (Rust root solver, special functions, matrix exponential, splines and peak finding)

- **License**: BSD-3-Clause.
- **Source**: [SciPy 1.18.1](https://github.com/scipy/scipy/tree/v1.18.1),
  including [Brent's implementation](https://github.com/scipy/scipy/blob/v1.18.1/scipy/optimize/Zeros/brentq.c)
  and [bounded Brent minimization](https://github.com/scipy/scipy/blob/v1.18.1/scipy/optimize/_optimize.py)
  and the [matrix exponential wrapper](https://github.com/scipy/scipy/blob/v1.18.1/scipy/linalg/_matfuncs.py)
  and [complex implementation](https://github.com/scipy/scipy/blob/v1.18.1/scipy/linalg/src/_matfuncs_expm.c),
  the [FITPACK C translation](https://github.com/scipy/scipy/blob/v1.18.1/scipy/interpolate/src/dfitpack.c),
  and the interpolation sources
  [`_bsplines.py`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/interpolate/_bsplines.py),
  [`_cubic.py`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/interpolate/_cubic.py),
  [`__fitpack.cc`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/interpolate/src/__fitpack.cc),
  [`__fitpack.h`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/interpolate/src/__fitpack.h),
  [`_interpolate.py`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/interpolate/_interpolate.py),
  [`_ppoly.pyx`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/interpolate/_ppoly.pyx)
  and [`_poly_common.pxi`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/interpolate/_poly_common.pxi),
  with solver dispatch from
  [`_basic.py`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/linalg/_basic.py)
  and [`_linalg_solve.hh`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/linalg/src/_linalg_solve.hh),
  and peak finding from
  [`_peak_finding.py`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/signal/_peak_finding.py)
  and [`_peak_finding_utils.pyx`](https://github.com/scipy/scipy/blob/v1.18.1/scipy/signal/_peak_finding_utils.pyx).
- **Use**: `crates/pyrite-materials/src/chantler.rs` adapts FITPACK's
  `curfit`/`fpcurf` (interpolating `s = 0` path), `fpbspl`, `fpgivs`,
  `fprota`, `fpback` and `splev`.
  `crates/pyrite-materials/src/spline.rs` adapts not-a-knot construction,
  Dierckx collocation, FITPACK `splder` and the scalar power-basis conversion,
  derivative and evaluation paths of `PPoly`.
  `crates/pyrite-materials/src/spline/reduced_energy.rs` adapts the not-a-knot
  `CubicSpline` derivative systems and Hermite coefficients, cubic
  `BSpline` evaluation, and weighted Dierckx `data_matrix`, `qr_reduce`
  and `fpback`.
  `crates/pyrite-special/src/roots.rs` adapts `brentq` and its
  argument and error handling. `crates/pyrite-special/src/minimize.rs` adapts
  the bounded Brent iteration in `_minimize_scalar_bounded`, also used by
  `fminbound`. SciPy's xsf dependency redistributes the
  Cephes routines used by `crates/pyrite-special/src/cephes.rs` and
  `crates/pyrite-special/src/sici.rs` and `crates/pyrite-special/src/spence.rs`.
  `crates/pyrite-quantum/src/expm.rs` adapts the complex-double Padé order
  selection, evaluation and scaling and squaring from SciPy; its
  large-matrix one-norm estimator is listed under Reference LAPACK below.
  `crates/pyrite-core/src/peaks.rs` adapts local maxima with plateaus,
  the height, prominence and width conditions, unrestricted prominence
  searches, and half-prominence width interpolation.

SciPy's distribution license is reproduced below.

```text
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

Cephes BSD-3-Clause notice from the [xsf bundled licenses](https://github.com/scipy/xsf/blob/f7b85f505a94fd398024478d2e747b01dd2d7a6d/LICENSES_bundled.txt).

```text
Distributed under 3-clause BSD license with permission from the author,
see https://lists.debian.org/debian-legal/2004/12/msg00295.html

Cephes Math Library Release 2.8:  June, 2000
Copyright 1984, 1995, 2000 by Stephen L. Moshier

This software is derived from the Cephes Math Library and is
incorporated herein by permission of the author.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the <organization> nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL <COPYRIGHT HOLDER> BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

Additional notice from SciPy's `_optimize.py`.

```text
optimize.py module by Travis E. Oliphant

You may copy and use this module as you see fit with no
guarantee implied provided you keep this notice in all copies.
```

## Reference LAPACK (Rust one-norm estimator and spline solvers)

- **License**: modified BSD (Reference LAPACK's license).
- **Source**: [Reference LAPACK 3.12.1 `zlacn2.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/zlacn2.f).
- **Use**: `crates/pyrite-quantum/src/expm.rs` adapts ZLACN2, the one-norm
  estimator behind SciPy's large-matrix Padé order selection.
  `crates/pyrite-materials/src/spline.rs` adapts the unblocked factorization
  and single-right-hand-side solve from
  [`dgbtf2.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.0/SRC/dgbtf2.f)
  and [`dgbtrs.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.0/SRC/dgbtrs.f),
  as called by [`dgbsv.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.0/SRC/dgbsv.f)
  and [`dgbtrf.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.0/SRC/dgbtrf.f)
  at cubic spline bandwidth.
  `crates/pyrite-materials/src/spline/reduced_energy.rs` adapts the
  single-right-hand-side tridiagonal solve
  [`dgtsv.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dgtsv.f)
  and the scaled Givens rotation
  [`dlartg.f90`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dlartg.f90).
  The dense three-node special cases use the
  [`dgesv.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dgesv.f)
  factorization and solve sequence and
  [`dpotrs.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dpotrs.f)
  for the symmetric system.

Reference LAPACK's license is reproduced below.

```text
Copyright (c) 1992-2023 The University of Tennessee and The University
                        of Tennessee Research Foundation.  All rights
                        reserved.
Copyright (c) 2000-2023 The University of California Berkeley. All
                        rights reserved.
Copyright (c) 2006-2023 The University of Colorado Denver.  All rights
                        reserved.

$COPYRIGHT$

Additional copyrights may follow

$HEADER$

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

- Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer listed
  in this license in the documentation and/or other materials
  provided with the distribution.

- Neither the name of the copyright holders nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

The copyright holders provide no reassurances that the source code
provided does not infringe any patent, copyright, or any other
intellectual property rights of third parties.  The copyright holders
disclaim any liability to any recipient for claims brought against
recipient by any third party for infringement of that parties
intellectual property rights.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## OpenBLAS (Rust spline band and dense solvers)

- **License**: BSD-3-Clause (project and AArch64 DAXPY), BSD-2-Clause
  (DGER, DTBSV and the small dense solve drivers).
- **Source**: [OpenBLAS 0.3.34](https://github.com/OpenMathLib/OpenBLAS/tree/v0.3.34),
  [`ger.c`](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.34/kernel/generic/ger.c),
  [`tbsv_U.c`](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.34/driver/level2/tbsv_U.c)
  and [`axpy.S`](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.34/kernel/arm64/axpy.S).
  The small dense paths use
  [`getrf_single.c`](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.34/lapack/getrf/getrf_single.c),
  [`getf2_k.c`](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.34/lapack/getf2/getf2_k.c),
  [`getrs_single.c`](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.34/lapack/getrs/getrs_single.c)
  (built as `getrs_N_single`),
  [`trsv_L.c`](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.34/driver/level2/trsv_L.c),
  [`trsv_U.c`](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.34/driver/level2/trsv_U.c),
  [`potf2_U.c`](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.34/lapack/potf2/potf2_U.c)
  and [`trsm_L.c`](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.34/driver/level3/trsm_L.c).
- **Use**: `crates/pyrite-materials/src/spline.rs` adapts the column updates
  in DGER, the upper non-transposed DTBSV solve and their short DAXPY updates.
  `crates/pyrite-materials/src/spline/reduced_energy.rs` adapts the left-looking
  GETF2 column updates, the single-RHS triangular solves and the fixed
  three-node upper Cholesky factorization and solve.

```text
Copyright (c) 2011-2014, The OpenBLAS Project
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   1. Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

   2. Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the
      distribution.
   3. Neither the name of the OpenBLAS project nor the names of
      its contributors may be used to endorse or promote products
      derived from this software without specific prior written
      permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

```text
Copyright 2009, 2010 The University of Texas at Austin.
All rights reserved.

Redistribution and use in source and binary forms, with or
without modification, are permitted provided that the following
conditions are met:

1. Redistributions of source code must retain the above
copyright notice, this list of conditions and the following
disclaimer.

2. Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following
disclaimer in the documentation and/or other materials
provided with the distribution.

THIS  SOFTWARE IS PROVIDED  BY THE  UNIVERSITY OF  TEXAS AT
AUSTIN  ``AS IS''  AND ANY  EXPRESS OR  IMPLIED WARRANTIES,
INCLUDING, BUT  NOT LIMITED  TO, THE IMPLIED  WARRANTIES OF
MERCHANTABILITY  AND FITNESS FOR  A PARTICULAR  PURPOSE ARE
DISCLAIMED.  IN  NO EVENT SHALL THE UNIVERSITY  OF TEXAS AT
AUSTIN OR CONTRIBUTORS BE  LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL,  SPECIAL, EXEMPLARY,  OR  CONSEQUENTIAL DAMAGES
(INCLUDING, BUT  NOT LIMITED TO,  PROCUREMENT OF SUBSTITUTE
GOODS  OR  SERVICES; LOSS  OF  USE,  DATA,  OR PROFITS;  OR
BUSINESS INTERRUPTION) HOWEVER CAUSED  AND ON ANY THEORY OF
LIABILITY, WHETHER  IN CONTRACT, STRICT  LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE)  ARISING IN ANY WAY OUT
OF  THE  USE OF  THIS  SOFTWARE,  EVEN  IF ADVISED  OF  THE
POSSIBILITY OF SUCH DAMAGE.

The views and conclusions contained in the software and
documentation are those of the authors and should not be
interpreted as representing official policies, either expressed
or implied, of The University of Texas at Austin.
```

```text
Copyright (c) 2015, The OpenBLAS Project
All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:
1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in
the documentation and/or other materials provided with the
distribution.
3. Neither the name of the OpenBLAS project nor the names of
its contributors may be used to endorse or promote products
derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE OPENBLAS PROJECT OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Faddeeva (Rust complex error function)

- **License**: MIT.
- **Source**: Steven G. Johnson’s [Faddeeva package], as distributed in
  [SciPy’s xsf dependency](https://github.com/scipy/xsf/blob/f7b85f505a94fd398024478d2e747b01dd2d7a6d/include/xsf/faddeeva.h).
- **Use**: `crates/pyrite-special/src/faddeeva.rs` adapts the machine-precision
  Faddeeva function and its real-axis and imaginary-axis approximations.

[Faddeeva package]: http://ab-initio.mit.edu/Faddeeva

```text
Copyright (c) 2012 Massachusetts Institute of Technology

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## xsf (Cephes special-function adaptations)

- **License**: BSD-3-Clause. See also the Cephes notice in the SciPy section.
- **Source**: [SciPy 1.18.1's xsf revision](https://github.com/scipy/xsf/tree/f7b85f505a94fd398024478d2e747b01dd2d7a6d).
- **Use**: `crates/pyrite-special/src/cephes.rs` adapts the standard normal
  CDF and quantile, error functions and polynomial evaluation routines.
  Original Cephes copyright 1984, 1987, 1988, 1989, 1992, 1995 by
  Stephen L. Moshier.
- **Use**: `crates/pyrite-special/src/modified_bessel.rs` adapts the modified
  Bessel functions from `k0.h` and `k1.h`, their small-argument first-kind
  terms from `i0.h` and `i1.h`, and the Chebyshev recurrence from `chbevl.h`.
  Original Cephes copyright 1984, 1985, 1987, 2000 by Stephen L. Moshier.
- **Use**: `crates/pyrite-special/src/sici.rs` adapts the sine and cosine
  integrals (`sici.h`): the power series below 4, the rational auxiliary fits
  between 4 and infinity (split at 8) and the polynomial evaluation routines.
  Original Cephes copyright 1984, 1987, 1989 by Stephen L. Moshier.
- **Use**: `crates/pyrite-special/src/spence.rs` adapts the rational
  approximation and transformations in
  [xsf `spence.h`](https://github.com/scipy/xsf/blob/f7b85f505a94fd398024478d2e747b01dd2d7a6d/include/xsf/cephes/spence.h).
  Original Cephes copyright 1985, 1987, 1989 by Stephen L. Moshier.
- **Use**: The coefficients in
  `src/pyrite/montecarlo/spectrum/cxr/_sine_integral.py` are adapted from
  [xsf `sici.h`](https://github.com/scipy/xsf/blob/55c14c958e42b7457071978f5b8ab8097174c172/include/xsf/cephes/sici.h).
  Original Cephes copyright 1984, 1987, 1989 by Stephen L. Moshier.

xsf's distribution license is reproduced below.

```text
BSD 3-Clause License

Copyright (c) 2024, SciPy

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## PCG (PCG64 and SeedSequence)

- **License**: MIT.
- **Source**: [NumPy's PCG64 implementation](https://github.com/numpy/numpy/tree/v2.5.5/numpy/random/src/pcg64)
  and [NumPy's SeedSequence implementation](https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/bit_generator.pyx).
- **Use**: `crates/pyrite-rng/src/pcg64.rs` adapts the PCG64 stream.
  `crates/pyrite-rng/src/seed_sequence.rs` adapts NumPy's SeedSequence,
  which derives from Melissa E. O'Neill's C++ SeedSequence.

PCG64 MIT notice as distributed by NumPy, with both authors credited in its source header.

```text
The MIT License

PCG Random Number Generation for C.

Copyright 2014 Melissa O'Neill <oneill@pcg-random.org>
Copyright 2015 Robert Kern <robert.kern@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

SeedSequence MIT notice from NumPy's source.

```text
The MIT License (MIT)

Copyright (c) 2015 Melissa E. O'Neill
Copyright (c) 2019 NumPy Developers

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
