# Intrinsic CXR Stokes parameters

Project laboratory +x into the plane orthogonal to the outgoing unit ray
$\hat n$. Normalize the projection to obtain $\hat x_t$, using laboratory +y
when $|\hat n\cdot\hat x| > 1-10^{-12}$. Set $\hat y_t=\hat n\times\hat x_t$.
The frame uses the fixed simulation axes, where the slab normal is +z.
It is independent of the reflection and the crystallite tilt.

The local $\sigma,\pi$ amplitudes represent the field
$\mathbf E=A_\sigma\hat e_\sigma+A_\pi\hat e_\pi$. Project the actual
polarization vectors onto $\hat x_t,\hat y_t$ to get $E_x,E_y$.
Write $J_{ab}=E_a E_b^*$ for the resulting coherency matrix. With the
quadratic field representation of [Mishchenko et al., §1.3][mishchenko]
and the signs used by PyRITE's axial source, the Stokes parameters are

$$
I=J_{xx}+J_{yy},\quad Q=J_{xx}-J_{yy},\quad
U=2\operatorname{Re}J_{yx},\quad V=2\operatorname{Im}J_{yx}.
$$

Positive $Q$ is along $\hat x_t$. Positive $U$ is linear polarization at
+45 degrees from $\hat x_t$ toward $\hat y_t$. With the time factor
$\exp(-i\omega t)$, the Jones field $(1,+i)/\sqrt{2}$ gives $V=+I$.
All four Stokes parameters use the units of the scalar intensity.

The trace is invariant under orthogonal basis changes. Mathematical
agreement of the two trace expressions permits floating-point rounding
differences, so bitwise recovery of the production intensity requires
retaining its original summation. At a fixed observation direction,
independent reflections and orientations add as coherencies. Within a
coherent group the segment fields add before constructing $J$. The same
scalar mosaic or bunch weights apply to each entry of $J$.
The coherent distinct-pair estimator can fall outside the physical
polarization cone at finite sample count. The signed estimates are retained.

The flight-grouped windowed reduction evaluates the orthogonal analyzer
powers on the trace's common exact-node window. The far-tail moments are
the same quadratic field products as the trace, projected onto the
analyzers before taking power differences.

For equal-weight rotationally symmetric populations about the observation
axis, the azimuthal average cancels the linear coefficients $Q$ and $U$,
which transform with twice the rotation angle. A pure PXR or CBS Jones
vector with real components times a common complex prefactor gives $V=0$.
Relative phase between PXR and CBS or between coherent contributions with
different polarization directions can give nonzero $V$.

[Shchagin (2015), Eq. (20)][shchagin] gives
$E_\perp/E_\parallel=-\delta_\perp/[\delta_\parallel\cos(2\phi)]$
in the small-angle kinematic approximation for PXR. At $\phi=30^\circ$
and equal nonzero angular offsets, that ratio is $-2$. With the lab
analyzer aligned with the parallel and perpendicular directions, the
predictions are $Q/I=-0.6$, $U/I=-0.8$, $V/I=0$, and linear degree
$\sqrt{Q^2+U^2}/I=1$. This is a single-ray analytic reference.

[mishchenko]: https://www.giss.nasa.gov/pubs/books/2002_Mishchenko_mi06300n/book2_part_i.pdf#page=17
[shchagin]: https://doi.org/10.3367/UFNe.0185.201508g.0885
