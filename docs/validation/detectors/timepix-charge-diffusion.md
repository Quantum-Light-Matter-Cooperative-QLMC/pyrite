# Drift-diffusion width at the Timepix pixels

Validation: `timepix-charge-diffusion`.

## Verification boundary

Fresh-context verification on 2026-12-23. The verifier did not write the code.
The derivation and the reference numbers below were produced from the ledger row
and docstring before the implementation body or its tests were read. The
reference numbers use no PyRITE helper.

## Claim

A cloud drifting the full thickness $d$ under bias $V$ has transverse rms
$\sigma=d\sqrt{2k_BT/(qV)}$ at the pixels.

## Independent derivation

Transverse diffusion obeys $\partial_t n=D\nabla_\perp^2 n$, so each transverse
coordinate has variance $2Dt$. This is the per-axis variance; the radial rms is
$\sqrt2$ larger. In the field $\mathcal E=V/d$ the drift time is
$t_d=d/(\mu\mathcal E)=d^2/(\mu V)$. With $D=\mu k_BT/q$,

$$
\sigma^2=2\,\frac{\mu k_BT}{q}\,\frac{d^2}{\mu V}
\quad\Longrightarrow\quad
\boxed{\sigma=d\sqrt{\frac{2k_BT}{qV}}}.
$$

The mobility cancels. For generation at depth $z$ below the back face the drift
length is $d-z$ in the same field, so

$$
\sigma^2(z)=\frac{2k_BT}{qV}\,d\,(d-z),
$$

and the back-face value is an upper bound.

## Limits

- Units: $k_BT/q$ and $V$ are both voltages, so $\sigma$ has the unit of $d$.
- $\sigma\to0$ for $d\to0$ or $V\to\infty$; $\sigma\propto V^{-1/2}$ and
  $\sigma\propto T^{1/2}$.

## Comparison with the code

The code is `d * np.sqrt(2.0 * K_OVER_Q_V_PER_K * T / V)` with
$k_B/q=8.617333\times10^{-5}$ V/K.

| $d$ (µm), $V$ (V), $T$ (K) | code (µm) | CODATA reference (µm) |
| --- | --- | --- |
| 300, 100, 300 | 6.82155394 | 6.82155405 |
| 500, 50, 250 | 14.6776471 | 14.6776473 |

The relative difference is $1.5\times10^{-8}$, from the rounded constant.

The size of the back-face approximation follows from averaging $\sigma^2(z)$ over
the absorption profile $e^{-z/L_{\rm abs}}$ in 300 µm of silicon:

| $E$ (keV) | mean depth (µm) | rms width relative to the back-face value |
| --- | --- | --- |
| 4 | 9.7 | 0.984 |
| 10 | 98.0 | 0.820 |
| 20 | 143.1 | 0.723 |

## Assumptions that limit use

The result is the per-axis rms. A real depleted diode has a field that varies with
depth, so $V/d$ is adequate only well above full depletion. Repulsion and the
initial cloud size would widen the cloud.

## Verdict

**`rederived`**. The expression matches, and the ledger is right that it
overestimates $\sigma$ for penetrating photons.
