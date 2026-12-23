# Solid angle of a planar rectangular face

Validation: `planar-face-solid-angle`.

## Verification boundary

Fresh-context verification on 2026-12-23. The verifier did not write the code.
The derivation and the reference numbers below were produced from the ledger row
and docstring before the implementation body or its tests were read. The
reference numbers use no PyRITE helper.

## Claim

A planar rectangle seen from a point source subtends the sum of two Van
Oosterom–Strackee triangles, $4\arctan[ab/(d\sqrt{a^2+b^2+d^2})]$ for half-sides
$a,b$ when centred on its normal. A pixel subtends $A\cos\theta/r^2$ at its centre.

## Independent derivation

An area element at $\mathbf r$ with unit normal $\hat{\mathbf n}$ subtends

$$
d\Omega=\frac{\lvert\hat{\mathbf n}\cdot\mathbf r\rvert}{r^3}\,dA
=\frac{\cos\theta}{r^2}\,dA .
$$

**Centred rectangle.** Since
$\partial_x\partial_y\arctan[xy/(d\sqrt{x^2+y^2+d^2})]=d\,(x^2+y^2+d^2)^{-3/2}$,

$$
\Omega=\int_{-a}^{a}\!\int_{-b}^{b}\frac{d\,dx\,dy}{(x^2+y^2+d^2)^{3/2}}
=\boxed{4\arctan\frac{ab}{d\sqrt{a^2+b^2+d^2}}}.
$$

With full sides $w=2a$ and $h=2b$ this equals
$4\arctan[wh/(2d\sqrt{4d^2+w^2+h^2})]$, the form in `detector-sensor-acceptance`.

**General pose.** For corners $\mathbf a,\mathbf b,\mathbf c$ the spherical excess
of the projected triangle satisfies the Van Oosterom–Strackee relation

$$
\tan\frac{\Omega_\triangle}{2}=
\frac{\lvert\mathbf a\cdot(\mathbf b\times\mathbf c)\rvert}
{abc+(\mathbf a\cdot\mathbf b)c+(\mathbf a\cdot\mathbf c)b+(\mathbf b\cdot\mathbf c)a}.
$$

The denominator is negative when $\Omega_\triangle>\pi$, so the two-argument
arctangent is required. A diagonal splits the rectangle into two triangles that
share only an edge. Both lie in one plane and have the same orientation relative
to the source, so their unsigned solid angles add for any off-plane source.

**Pixels.** Evaluating the integrand at the centre of a $p_x\times p_y$ pixel is
the midpoint rule. For $g=\cos\theta/r^2$ the error per pixel is

$$
\frac{p_xp_y}{24}\left(p_x^2\,\partial_x^2g+p_y^2\,\partial_y^2g\right)+O(p^6),
$$

so the sum over a fixed face converges as the pitch squared.

**Eagle XO angle.** A centred sensor of height $h$ at distance $d$ spans the full
angle $2\arctan[h/(2d)]$ in the plane containing its normal and height axis.

**Corners.** The corners are
$\mathbf c\pm\tfrac w2\hat{\mathbf x}\pm\tfrac h2\hat{\mathbf y}$, taken
counterclockwise in the local axes.

## Limits

- Units: the arctangent arguments are length ratios.
- Far field: $\Omega\to4ab/d^2=A/d^2$.
- Contact, $d\to0$: $\Omega\to2\pi$.
- Cube face, $a=b=d$: $4\arctan(1/\sqrt3)=4\pi/6$.

## Comparison with the code

`solid_angle_sr` is the boxed centred form. `_triangle_solid_angle_sr` is the
Van Oosterom–Strackee relation with `np.arctan2`, so it is correct for
$\Omega_\triangle>\pi$. `_rectangle_solid_angle_sr` splits the face along one
diagonal and uses the centred form when the normal passes through the source.
`planar_rays` uses $p_xp_y\,\hat{\mathbf n}\cdot\hat{\mathbf r}/r^2$ and rejects
faces whose pixel centres are not on the positive-normal side of the source.

| case | code | reference |
| --- | --- | --- |
| oblique, rolled, offset $30\times22$ mm face at 40 mm | 0.318021352498 sr | 0.318021352498 sr, 80-point product quadrature |
| $30\times22$ mm face 1 mm from the source, offset 3 mm | 5.82480082028 sr | 5.82480082028 sr, 3000-point product quadrature |
| cube face | $4\pi/6$ to $2\times10^{-16}$ | $4\pi/6$ |
| Eagle XO 42-40 at 250 mm | 0.0121511536944 sr, 6.31904° | 0.0121511536944 sr, 6.31904° |
| Eagle XO 47-10 at 250 mm | 0.00282823908697 sr, 3.04742° | 0.00282823908697 sr, 3.04742° |

For the oblique face, the relative error of the pixel sum is
$3.78\times10^{-3}$, $9.40\times10^{-4}$, $2.35\times10^{-4}$,
$5.87\times10^{-5}$ and $1.47\times10^{-5}$ for $4^2$ to $64^2$ pixels. The
successive ratios are 4.02, 4.00, 4.00 and 4.00, as the midpoint rule requires.

`detector_corners_mm` returns the four expected corners to $4\times10^{-15}$ mm,
counterclockwise about the local $+z$ axis. That axis points away from the source,
so the order is clockwise as seen from the source.

## Assumptions that limit use

The source is a point. The pixel form is accurate only when the pixel is small
compared with its distance. The Eagle XO opening angle is the polar span only if
the sensor height lies in the scattering plane.

## Verdict

**`rederived`** for the exact face, the pixel form, the Eagle XO geometry and the
corners.
