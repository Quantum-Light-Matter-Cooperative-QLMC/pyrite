# Photoabsorption in an active silicon layer

Validation: `si-sensor-absorption`.

## Verification boundary

Fresh-context verification on 2026-12-23. The verifier did not write the code.
The derivation and the reference numbers below were produced from the ledger row
and docstring before the implementation body or its tests were read. The
reference numbers use no PyRITE helper.

## Claim

A photon at normal incidence on homogeneous active silicon of thickness $t$ is
photoabsorbed with probability $\varepsilon(E)=1-\exp[-t/L_{\rm abs}(E)]$.
The Eagle XO cross-check curve multiplies this by a constant peak.

## Independent derivation

Let $S(z)$ be the probability that the photon survives to depth $z$. With a
constant absorption probability $\mu\,dz$ per path element,
$dS/dz=-\mu S$ and $S(0)=1$, so $S(t)=e^{-\mu t}$ and

$$
\boxed{\varepsilon(E)=1-e^{-t/L_{\rm abs}(E)}},\qquad L_{\rm abs}=\mu^{-1}.
$$

The coefficient follows from the forward amplitude. With $n=1-\delta+i\beta$ and
$\beta=r_e\lambda^2 n_{\rm at}f_2/(2\pi)$, the intensity decays as
$e^{-2k\beta z}$, hence

$$
\mu=\frac{4\pi\beta}{\lambda}=2r_e\lambda n_{\rm at}f_2,\qquad
n_{\rm at}=\frac{\rho N_A}{M}.
$$

Here $\rho=2.329$ g/cm³ and $M=28.0855$ g/mol.

## Limits

- Units: $r_e\lambda n_{\rm at}$ is an inverse length, so the exponent is
  dimensionless.
- Thin: $\varepsilon=t/L_{\rm abs}-\tfrac12(t/L_{\rm abs})^2+\dots$
- Thick: $\varepsilon\to1$. With a peak factor $p$ the limits are
  $p\,t/L_{\rm abs}$ and $p$.

## Comparison with the code

`absorption_efficiency` evaluates `1.0 - np.exp(-(d * 1e4) / L_abs_ang)`, and
`qe_absorption_model` the same expression times `peak`. The factor `1e4` converts
µm to Å. The reference uses CODATA constants, the formula above, and
`xraydb.f2_chantler` directly.

| $E$ (eV) | $L_{\rm abs}$ (µm) | code, 300 µm | code, 16 µm | largest relative difference |
| --- | --- | --- | --- | --- |
| 1500 | 8.9123 | 1.000000 | 0.833922 | $6.4\times10^{-6}$ |
| 4000 | 9.7150 | 1.000000 | 0.807367 | $7.0\times10^{-6}$ |
| 10000 | 133.495 | 0.894317 | 0.112953 | $1.7\times10^{-5}$ |
| 20000 | 1090.71 | 0.240470 | 0.0145626 | $1.8\times10^{-5}$ |

The residual follows from the molar mass, 28.085 in the code and 28.0855 here.
The Eagle XO curve has the same residuals at 16 µm with peak 0.93.

The $f_2$ data are shared with the code. As a separate data check, the
`xraydb.mu_elam` photoabsorption table gives $L_{\rm abs}=9.513$, 129.5 and
1050 µm at 4, 10 and 20 keV, which is 2–4 % shorter. Just below the K edge
the tables differ more (13.96 against 8.13 µm at 1838 eV), because the Chantler
interpolation already mixes in the edge.

The finite range of both functions is 1.01 eV to 966 keV. Outside it,
`absorption_efficiency` returns NaN and `qe_absorption_model` returns 0, as the
ledger states. The `qe_absorption_model` docstring instead gives a range of about
30 eV to 30 keV with 0 outside; at 100 keV the function returns
$8.6\times10^{-5}$.

## Assumptions that limit use

Photoabsorption is not full energy deposition: fluorescence escape and scattering
are absent. Oblique rays need $t/\cos\theta$. The formula inherits the few-percent
uncertainty of $f_2$, and more at the K edge.

## Verdict

**`rederived`**. Formula, factors and units match.
