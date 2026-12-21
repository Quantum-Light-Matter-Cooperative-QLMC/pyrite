# Optical inputs for the planar width diagnostic

Both files retain dimensionless n and k. The check pins the local file hashes
and passes the central values to the scalar OpticalResponse model. For diamond
it also perturbs one component at a time using the tabulated errors. Neither
table establishes a channeling radiation spectrum.

## Diamond

Izzatjon Allayarov, Nicola Di Palo, Fatemehsadat Ghaffari, Simone Bonetti,
Martin Zukerstein, Matteo Talarico, Giacomo Inzani, A. Giglia, N. Mahne,
L. Pasquali, Irene Fernandez-Cuesta, Matteo Lucchini, Andrea Trabattoni
and Antonio Calà Lesina (2026).
[Dataset for “Towards extreme-ultraviolet meta-optics in diamond”](https://doi.org/10.25835/jwwhwqrl).
LUIS. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Original file](https://data.uni-hannover.de/dataset/6c8ddb63-c4f9-48b4-80db-4bf6e12ecc09/resource/d44cf8b2-dec2-48e6-92f1-4fb0bc85c355/download/nkdiamondineuv.txt)
SHA-256 `cee329fcad528b525b3767ee1217bade51adcea1f5c7baaa1c074f74f3cab128`.
In `diamond.txt` only trailing whitespace and line endings changed. All
measured values and error columns remain. Columns 1, 3 and 6 give energy
in eV, n and k. The file does not specify temperature.

## Silicon

D. Franta et al., [Applied Surface Science 421, 405–419 (2017)](https://doi.org/10.1016/j.apsusc.2017.02.021).
[RefractiveIndex.INFO record](https://github.com/polyanskiy/refractiveindex.info-database/blob/c5c2f188e848453def5970e347399d653df2ffc2/database/data/main/Si/nk/Franta-300K.yml)
under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
Original SHA-256 `45e271e0e8d20aa9617da5e98522cbbf29867ab7294d382760188b4d1fa5f969`.
`silicon.txt` contains the tabulated wavelength (µm), n and k rows up to
0.125 µm, separated by single spaces. This is a 300 K dispersion fit for
float-zone crystalline Si. Fit uncertainty is unspecified.
