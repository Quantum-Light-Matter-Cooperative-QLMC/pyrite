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
