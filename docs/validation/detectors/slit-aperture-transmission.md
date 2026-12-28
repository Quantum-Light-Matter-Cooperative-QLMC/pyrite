# Transmission through a finite slit

The claim `slit-aperture-transmission` concerns the length of material on a
straight segment from a point source to a pixel centre. It uses the
[Bouguer–Beer law for positioned filters](positioned-filter-attenuation.md)
for a homogeneous plate. Scattered photons leave the primary beam. The
model omits diffraction, secondary emission and averaging over pixel area.

## Independent derivation

Use orthonormal plate coordinates centred on the body, with $z$ along the
normal. The outer box $B$ has full dimensions $(W,H,t)$ in mm. The clear
box $A$ has dimensions $(w,h,t)$, with $0<w<W$ and $0<h<H$. Both boxes
include their boundaries, so a ray lying on an inner wall is clear for
the length of that wall.

Let $\mathbf{q}$ be the source in this frame and $\hat{\mathbf{d}}$ the
unit direction to pixel $p$ at distance $D$. For a box $C$ with half-sizes
$a_i$, the portion of the segment inside it is the interval

$$
I_C=[0,D]\cap\bigcap_{i=x,y,z}
\{s:\lvert q_i+s\hat{d}_i\rvert\le a_i\}.
$$

For a parallel component, the corresponding inequality either holds
everywhere or excludes the entire segment. Otherwise the two bounding
planes give the interval endpoints in increasing order, regardless of
direction. An empty interval or a single point has zero length.

Because $A\subset B$, integrating the material indicator yields

$$
\ell_p=\int_0^D
(\mathbf{1}_B-\mathbf{1}_A)(\mathbf{q}+s\hat{\mathbf{d}})\,ds
=\lvert I_B\rvert-\lvert I_A\rvert.
$$

This counts both pieces when a ray traverses a jaw, the opening and the
opposite jaw. A miss or a fully clear crossing gives $\ell_p=0$. A normal
ray through a closed end traverses $t$. Reflecting the segment across
$x=0$ or $y=0$ leaves the length unchanged.

The narrow-beam removal rate per mm in the material is $\mu(E)\ge 0$ at
energy $E$. Integrating $dI/ds=-\mu(E)I$ over each material interval gives
the primary intensity ratio $T_p(E)=\exp[-\mu(E)\ell_p]$. The exponent
is dimensionless and nonpositive since $0\le\ell_p\le D$. Transmission is
unity for a clear ray and tends to zero for any positive chord as the
attenuation coefficient increases without bound.

## Material for overlap checks

Outside the opening's width, the two jaws each span the full height.
Within that width only the top and bottom ends remain. Their local
centres and full sizes are

| Part | Centre (mm) | Size (mm) |
| --- | --- | --- |
| Side jaws | $(\pm(W+w)/4,0,0)$ | $((W-w)/2,H,t)$ |
| Ends | $(0,\pm(H+h)/4,0)$ | $(w,(H-h)/2,t)$ |

The four interiors are disjoint. Their total volume is
$t[(W-w)H+w(H-h)]=t(WH-wh)$, and the jaw volumes vanish as $w\to W$.
The closed boxes share faces. Summing their chords would double count a
ray along a shared face, whereas the indicator difference counts it once.

## Analytic checks

Take $(W,H,t)=(10,8,4)$ and $(w,h)=(2,4)$ in mm. Let $z$ range from
$-6$ to $6$ mm, with all coordinates in the table in mm.

| Ray in the plate frame | Material crossing | $\ell_p$ (mm) |
| --- | --- | --- |
| $x=1,\ y=0$ | Clear inner wall | $0$ |
| $x=1,\ y=3$ | Shared jaw and end face | $4$ |
| $x=z+7,\ y=0$ | Single point on outer edge | $0$ |
| $x=z+4,\ y=0$ | Side escape at $z=1$ after entry at $z=-2$ | $3\sqrt{2}$ |
| $x=2z,\ y=0$ | Two jaws, each spanning $1/2<\lvert z\rvert\le2$ on its side | $3\sqrt{5}$ |

For the last ray, $ds=\sqrt{5}\,dz$ and the clear interval spans 1 mm in
$z$. A test coefficient of $0.2\ \mathrm{mm}^{-1}$ gives
$T_p=\exp(-0.6\sqrt{5})$. This tests the optical depth independently of
any material table.

## Comparison with the implementation

{source}`src/pyrite/instrument/geometry.py::_slit_paths` calls
{source}`src/pyrite/instrument/geometry.py::ray_box_path_lengths` for two
boxes of equal thickness and pose. It subtracts the clear chord from the
outer chord and bounds the result below by zero.
{source}`src/pyrite/instrument/model.py::_material_boxes` applies the
tabulated shifts along the plate axes, preserving thickness and material.
These boxes serve overlap checks separately from the chord calculation.
{source}`src/pyrite/instrument/attenuation.py::primary_transmission` uses
the negative optical depth once. Its opaque branch transmits precisely
the rays with zero material length for this slit.

The analytic cases gave the expected lengths and transmissions both in
the lab axes and after rotating the plate and rays together. The rotated
local $x$ and $z$ axes were $(0.8,0.6,0)$ and $(0.48,-0.64,0.6)$. The largest
absolute errors were $8.9\times10^{-16}$ mm and $5.6\times10^{-17}$,
respectively. An independent check used 200 more segments with the same
$z$ endpoints. Python's `random.Random(1076)` supplied four successive
`randint(-16, 16)` coordinates per segment, one $(x,y)$ pair per endpoint.
The check split each segment at every face crossing, classified the
subintervals by their midpoints using rational arithmetic and summed
only the material spans. With and without rotation,
the largest chord error was $1.25\times10^{-14}$ mm, consistent with
roundoff in projections and subtraction of distances of order 10 mm.

A ray just touching the lip is sensitive to roundoff. A transverse
projection error $\delta x$ shifts the inferred crossing distance by
$\lvert\delta x/\hat{d}_x\rvert$. The implementation therefore checks
whether an opening enlarged on each side by 16 machine epsilons times
the geometry scale contains the entire outer chord. The scale is the
largest of 1 mm, the plate dimensions and the distance to its centre.
This tolerance resolves ambiguous boundary hits as clear. It leaves the calculated
length of a resolved partial crossing unchanged.

In the rolled geometry of {source}`tests/instrument/test_slit.py`, the
ray reaching $x=0.02$ mm at the exit face 400 mm from the source gave
zero material. Increasing the exit coordinate by $10^{-9}$ mm gave
$1.99996\times10^{-5}$ mm of material, versus $2.00000\times10^{-5}$ mm
analytically. The difference corresponds to about $2\times10^{-14}$ mm
transversely at this shallow slope.

The independent derivation agrees with both owners for the stated
straight-ray model. It does not validate the tabulated attenuation
coefficients or the response of a physical instrument.
