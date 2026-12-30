# Pinned reference data

Static external reference tables read by checks; nothing here is runnable.
`estar/` holds NIST ESTAR electron stopping-power and range text tables (see
`estar/README.md` for columns, units and download date). Keep files verbatim
so check results stay comparable to the upstream source.

`uglov_vukolov_2021_fig11.csv` holds readings from the embedded JPEGs in
[Uglov & Vukolov, arXiv:2103.00579v4, Fig. 11](https://arxiv.org/pdf/2103.00579v4#page=12)
(PDF SHA-256 `cc3f89f62ab536e40fa6d13a0a54ec00fef4e3c5b17c451dd7fd90c21a803900`).
Use `pdfimages -j` on the whole PDF. Images 013 and 014 are panels a and b
at 1076 × 809 and 1087 × 835 pixels. Zero-based coordinates start at top
left. Columns give foil, marker centre, half the vertical cap separation,
and the red calculation's ordinate at the marker column. The final Si point
has no visible caps and lies beyond the red curve. The two superposed Si
markers near 73.5° use the midpoints of the two pairs of caps. Fig. 8
also shows the overlap. These are approximate readings, not raw counts.
See [the calibration and uncertainties](../../docs/research/physics/xray-cherenkov.md#reading-the-scans).

## Knulst et al. (2001), Si L edge

These are approximate numerical readings for research from
[Appl. Phys. Lett. 79, 2999–3001](https://doi.org/10.1063/1.1415049)
([author's university copy](https://pure.tue.nl/ws/portalfiles/portal/2384123/Metis192904.pdf)).
The AIP copy used here has a cover sheet and SHA-256
`63fc0ec631914531c5e2b5ac57a21fac00b30cb2bef2e9967dc4616406b1212b`.
Downloads can differ in their stamps. Extract the native monochrome rasters
with `pdfimages -f 2 -l 4 -png paper.pdf fig`. Pixel centres are zero-based
from top left. The article is © 2001 American Institute of Physics. The
[TU/e terms](https://pure.tue.nl/ws/portalfiles/portal/2384123/Metis192904.pdf#page=1)
allow sharing the URL and restrict redistribution of the publication.
No source image, PDF, raw experimental record or optical database is bundled.
The repository's software license conveys no rights to those sources.

- `knulst_2001_fig2b.csv` reads the centre lines of the four **calculated**
  Mo/Si power reflectances on p. 3000 (904 × 677, lower panel). In order,
  solid, dashed, dotted and dash-dot mean 88.5°, 80°, 74° and 70° from
  the mirror **plane**. For pixel `(x,y)`, let `u = (x − 145.5)/755`.
  The abscissa is `95 + 10u` eV and reflectance is `(602.5 + u − y)/360`.
  Follow the dashes across intersections. The steep edge and unresolved
  tails limit interpolation. Three pixels are 0.040 eV or 0.0083 in power.
- `knulst_2001_fig4.csv` reads all background-subtracted **squares** on
  p. 3001 (871 × 694). Upper panel 10°, lower 5° from the electron beam.
  The horizontal scale decreases by 2° per setting, from x ≈ 175.5 at 80°
  to 804 at 60°. Snap to those settings. For the zero-based setting index
  `j`, subtract the marker's y from `312.5 − 0.15j` (10°) or
  `627.5 − 0.15j` (5°) to allow for slight skew. Divide the difference and
  the typical half-cap separation by 37.32 or 10.64 pixels respectively.
  One plotted unit is 10⁻⁷ photons per beam electron. Two pixels correspond
  to 0.054 or 0.19 units. Use cap midpoints at overlaps including the
  below-axis point at 64° in the 5° scan. Bar statistics are unspecified.

The `theory_1e7` column gives the **open circles** in those plotted units,
before the authors' dashed rescaling. Where the circles disappear behind
the squares a raster centre is ambiguous. For a consistent reading use
the vector circles throughout from the same first series in
[Knulst's thesis, Fig. 5.3, p. 82](https://pure.tue.nl/ws/files/2268067/200410462.pdf#page=93).
In the panel labels (a) is 10°, (b) 5°, despite the reversed caption.
Subtract its horizontal angle from 90°. Measure circle height above the
zero line relative to the distance from zero to the frame top (8 or 25
units). The replot's squares agree with the article to within two pixels.
The later series in Fig. 5.8 uses different background processing and is
excluded.

### Filtered detector sensitivity

`knulst_2004_fig4_6.csv` gives numerical readings from the solid Si/Zr
curve in [Knulst (2004), Fig. 4.6, p. 67](https://pure.tue.nl/ws/files/2268067/200410462.pdf#page=78).
The TU/e copy has SHA-256
`56050f900a64a537962663e6b4f74e49757e6c87e547bace6fd63076b4a86396`.
Only the relevant numerical interval is used. Rights to the thesis and
its artwork remain with the author and other rights holders.

In the figure's local path coordinates (`mutool draw -F trace`, PDF page
78), use the four-decade horizontal axis and six-decade vertical axis.
For a vertex `(x,y)`, read `log10(E/eV) = 4(x − 1113.99)/2892.45` and
`log10(G) = 6(−y − 2814.72)/1314.57 − 3`. Here `G` is electrons collected
per incident photon, including the filter. Start one vertex below 59.5 eV.
Stop at the intersection with the lower frame at 114.193 eV. The curve
stays below the frame to 150.5 eV. The digits retain the plotted geometry
for interpolation. They convey no experimental precision. The segment
from 98.27 to 99.84 eV spans the Si edge, so the trace cannot establish
the gain at the resonance.
