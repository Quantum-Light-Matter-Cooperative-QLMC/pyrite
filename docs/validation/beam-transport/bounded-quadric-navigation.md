# Bounded plane and quadric crossings

The claim `bounded-quadric-navigation` extends the
[Boolean preview](general-csg-navigation.md) to a polynomial half-space
inside a physical clipping box. [ADR-0025](../../adr/0025-general-geometry.md)
defines directional ownership.

## Independent derivation

Use local coordinates in mm. Write $F(x)=x^TQx+u^Tx+k$, with each mixed
coefficient divided equally between symmetric entries of $Q$. For
dimensionless $F$, the units of $Q$, $u$ and $k$ are respectively
$\mathrm{mm}^{-2}$, $\mathrm{mm}^{-1}$ and unity. A rigid inverse transform
preserves ray distance $t$ and the length of the unit direction $d$.
For local origin $p$ the expansion gives

$$
F(p+td)=at^2+bt+c,\qquad
a=d^TQd,\quad b=(2Qp+u)\cdot d,\quad c=F(p).
$$

Keep the negative side. For $a=0$ and $b>0$, keep distances below
$-c/b$. For $b<0$, keep those above it. If both vanish, keep the entire
line for $c<0$ or owned equality. Otherwise discard it.

For $a\ne0$, a positive discriminant $D=b^2-4ac$ gives two roots.
Keep the interval between them for $a>0$ and the two exterior intervals
for $a<0$. For $D\le0$ only $a<0$ retains positive length. A double root
does not change ownership. Intersect each surviving interval with the
three clipping slabs and $t\ge0$. Parallel slabs own their lower face.
Each leaf therefore contributes at most four endpoints to the Boolean sweep.

At a simple quadratic root the gradient $g=2Q(p+td)+u$ satisfies
$g\cdot d=2at+b=\pm\sqrt D$. Rotate
$\operatorname{sgn}(g\cdot d)g/\lVert g\rVert$ back to the lab for the
forward normal. A plane has constant gradient. On a clipping face use
the corresponding oriented axis. A plane yields at most one chord.
An uncut sphere gives $2\sqrt{R^2-h^2}$ at impact parameter $h<R$
and zero at tangency. Its complement can give two visits.

## Implementation and evidence

The CPU implementation forms the polynomial, discriminant sign and slab
ratios exactly for the local binary64 inputs. It uses an integer square
root with 128 additional fractional bits and obtains the smaller-magnitude
root from the product of the roots to avoid cancellation. Section samples
near cancellation fall back to rational evaluation. The crossing query
refuses normals if a single distance spacing can change a gradient
component by more than $10^{-12}$ of the largest absolute component.
This limits sensitivity to the rounded ray distance.

Independent review found and rechecked corrections for cancellation and
underflow in section signs, coincident cuts and an overflowing distance
to an unrelated near-parallel face. The regression module
`tests/campaign/test_assembly_quadric.py` also checks a rotated contact,
a clipped exterior and 64 rays each against the sphere and cylinder
kernels with seed 2108. The $10^{-13}$ comparison tolerance allows for
different projections and root evaluation away from tangencies.
These checks cover resolved CPU probes. They establish neither global
disjointness nor accelerator or production admission.
