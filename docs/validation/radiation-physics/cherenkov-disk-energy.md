# Closed-surface energy balance for a dielectric disk

Validation: cherenkov-disk-energy

## Claim and conventions

The disk energy reference compares outward scattered spectral energy with
the source work for one prescribed electron moving along $+z$ at constant
speed. The reference uses $\beta=0.8$ by default. The [displaced threshold study](cherenkov-offset-disk.md#displaced-crossings-across-the-bulk-threshold) varies the speed in the paired solve.
The finite disk has real scalar index $n$, unit relative permeability and
thickness $L$, the 2 eV vacuum wavelength. For photon energy $E_\gamma$,
let $\lambda$ be its vacuum wavelength. Dimensions specified in $L$
acquire the factor $L/\lambda=E_\gamma/(2\,\mathrm{eV})$ in current
wavelengths. The padding and cells per wavelength refer directly to $\lambda$.

## Independent derivation

Use the [azimuthal modes](cherenkov-offset-disk.md) and the transform with
$e^{+i\omega t}$. Scale all coordinates by $2\pi/\lambda$, writing $u$ for
scaled radius and $w$ for scaled axial distance from entrance. The electric
and magnetic transforms have scales $qZ_0/\lambda$ and $q/\lambda$,
respectively, with electron charge $q$ and vacuum impedance $Z_0$.
Denote the scaled vacuum electric field by $\mathbf e_v$ and the scattered
fields by $\mathbf e,\mathbf h$. The prescribed current cancels on subtracting
the vacuum solution. With $\chi=\epsilon_r-1$ equal to $n^2-1$ inside and
zero outside, Maxwell's curls (Jackson, *Classical Electrodynamics*,
3rd ed., §§6.3, 6.7) give

$$
\nabla\times\mathbf e=i\mathbf h,\qquad
\nabla\times\mathbf h=-i\epsilon_r\mathbf e-i\chi\mathbf e_v .
$$

Apply the divergence identity to the complex Poynting product.
Since $\epsilon_r$ is real,

$$
\begin{aligned}
\nabla\cdot\operatorname{Re}(\mathbf e\times\mathbf h^*)
&=\operatorname{Re}\!\left(i\lvert\mathbf h\rvert^2-i\epsilon_r\lvert\mathbf e\rvert^2-i\chi\mathbf e\cdot\mathbf e_v^*\right)\\
&=\chi\operatorname{Im}(\mathbf e\cdot\mathbf e_v^*).
\end{aligned}
$$

The last term is work supplied by the equivalent current $-i\chi\mathbf e_v$
to the scattered field. Conjugating the scattered field instead reverses
the imaginary part. The work measures radiation in the lossless problem
and gives no material heating estimate.

For each Fourier order $m$, define
$P_z=\operatorname{Re}(e_r h_\phi^*-e_\phi h_r^*)$ and
$P_r=\operatorname{Re}(e_\phi h_z^*-e_z h_\phi^*)$ from that order alone.
Let $R,D,C$ be scaled disk radius, thickness and clearance. The vacuum
cylinder has radius $A=R+C$ and end planes $w_-=-C$, $w_+=D+C$.
Integrating over azimuth removes cross terms. For $m\ge0$ use the common
factor $F_m=(2-\delta_{m0})\,2\alpha/\pi$. The four columns satisfy

$$
\begin{aligned}
U_-&=-F_m\int_0^A uP_z(u,w_-)\,du,\\
U_+&= F_m\int_0^A uP_z(u,w_+)\,du,\\
U_r&= F_m A\int_{w_-}^{w_+}P_r(A,w)\,dw,\\
U_-+U_++U_r&=F_m\int_0^D\!dw\int_0^R\!u\,du\,\chi\operatorname{Im}(\mathbf e_m\cdot\mathbf e_{v,m}^*) .
\end{aligned}
$$

Positive-frequency Parseval gives $1/\pi$ and
$dU/dE_\gamma=(dU/d\omega)/\hbar$ in J/J, equivalently eV/eV.
The area element contributes $(\lambda/2\pi)^2$, canceling the inverse
lengths of both transforms. Azimuth contributes $2\pi$, so
$q^2Z_0=4\pi\alpha\hbar$ gives $2\alpha/\pi$ per signed order.
Reflection pairs the nonzero orders. The fourth column checks the sum
of the first three. Dividing by photon energy would convert this energy
spectrum to photon number per eV.

## Limits

At unit index the source vanishes and all columns are zero. A centered
crossing excites only order zero. Moving the closed cylinder through
vacuum encloses no additional work, so each order's net flux stays fixed
while the three surface terms can change. A discrete energy balance alone
cannot bound errors from mesh spacing, absorber reflections or omitted modes.

## Comparison with the staggered solver

The independent derivation preceded inspection of the implementation.
The solver scales the disk, offset and clearance by
$E_\gamma/(2\,\mathrm{eV})$ and uses step $h=2\pi/\text{resolution}$.
The source vector already includes the electric volume weights and
contrast. Conjugating that vector in the inner product gives the
required positive imaginary part. The common $F_m$ multiplies all four
columns.

Summing the staggered differences cancels interior pairs. The cap terms
average magnetic fields across each plane, integrate $e_rh_\phi^*$ at
radial midpoints and half-weight the outer node of $e_\phi h_r^*$.
The upstream sign reverses. At wall index $j=A/h$, the circulation
difference acts on $u e_\phi$, giving $j$ times the average of the two
adjacent $h_z$ traces. The radial difference of $e_z$ instead leaves the
magnetic volume weight on each side, giving
$[(j-1/2)h_{\phi,j-1/2}+(j+1/2)h_{\phi,j+1/2}]/2$ before conjugation.
Only the $e_\phi h_z^*$ term uses half weights at the axial endpoints.
Both surfaces carry $h^2$.

A synthetic constant trace $(e_r,e_\phi,e_z,h_r,h_\phi,h_z)=(1,i,-2,-i,1,i)$
has $P_z=2$ and $P_r=3$. For $A=1.5$ and cylinder height 2 the three
integrals before $F_m$ were exactly $(-2.25,2.25,9)$. At radius $L$,
offset $L/2$, index 1.46 and eight cells per wavelength, orders 0–2 at
1.5, 2 and 2.5 eV agreed with the work to within $3\times10^{-15}$
relative. Moving the cylinder by one cell from clearance $L/2$ to
4, 3 and 4 cells respectively changed the sums by less than
$2\times10^{-15}$ relative. These are measured discrete residuals.
Zero contrast and the centered order-one limit gave exact zeros.

**Verdict — rederived.** The surface weights, signs and work normalization
agree. The closed surface already counts the light escaping laterally.
Adding the guided energy of an infinite film would double count part of
the outgoing radiation.

## Paired aperture and energy study

Use `python -m checks.cherenkov_joint_692 --paired-disk` on a remote CPU.
For a disk of radius $2L$ with offset $0.25L$ and clearance $0.5L$,
use the [fixed physical mesh](cherenkov-offset-disk.md#fixed-physical-aperture-over-a-band)
over 1.5–2.5 eV. Here $s=kL$, so the cylinder radius in the surface
integrals is $A=2.5s$ and the end planes are $-0.5s$ and $1.5s$.
The same positive-frequency normalization $F_m$ applies at each energy.
The closed surface measures eV/eV. Only the annular photon spectra divide
by photon energy. Sum signed orders and integrate the two spectra
separately over photon energy. Check the surface sum against work before
integrating, since positive and negative residuals can cancel.

The earlier `--disk-energy` study instead fixed the cell count per
current wavelength. At 2 eV both meshes coincide for equal resolution.
Job 25271 at revision `91909b94da8e` used the same disk with $n=1.46$
and $\beta=0.8$. At 64 cells per wavelength the centered 17-node and
displaced 9-node band energies were 0.00505886 and 0.00505122 eV per
crossing. The corresponding infinite-film sums of both faces and guided
branches were 0.00501430 and 0.00501514 eV. On shared energy nodes,
the 32-cell disk totals exceeded the 64-cell totals by 2.35% and 2.20%
respectively. This mesh sensitivity exceeds the differences from the
film. The discrete work check alone cannot justify a feedback bound.

Job 25285 at revision `8d095372838d` used the
[displaced crossing and nine shared energies](cherenkov-offset-disk.md#displaced-finite-disk-over-the-band).
The signed sum of both caps and the wall gave 0.00517879, 0.00505492
and 0.00503237 eV per crossing at 32, 64 and 96 cells per $L$.
The last mesh change was 0.448% relative to 96 cells. At 64 cells the
17-node integral was 0.00505346 eV, a 0.029% energy-grid effect.
At 2 eV all four columns for each order matched job 25271 exactly at
32 and 64 cells. On the nine shared nodes the summed surface and work
agreed within $5\times10^{-14}$ relative for each of the three meshes
with absorber width $L$. Work checks conservation and adds no energy.

## Energy across the bulk threshold

Add `--film-energy` to the [displaced threshold replay](cherenkov-offset-disk.md#displaced-crossings-across-the-bulk-threshold)
for job 25552. The film calculation uses the logged speed, 128 polar
nodes and the same energy grid as the disk. Translation parallel to an
infinite film leaves its total energy unchanged. Sum both faces and the
guided branches once. Compare this sum $F$ to the closed disk energy
$D$ from both caps and the wall. Work and aperture readings contribute
nothing extra.

Energies in eV per crossing use 17 nodes over 1.5–2.5 eV. The disk has
radius $3L$ and the straight normal crossing has offset $0.5L$. Mesh
subscripts denote cells per $L$.

| $n\beta$ | $D_{64}$ | $D_{96}$ | Guided TM | $F$ | $100(F/D_{96}-1)$ |
|---|---|---|---|---|---|
| 0.98 | 0.000823178 | 0.000818411 | 0.000165944 | 0.000814639 | −0.461 |
| 1.00 | 0.001028959 | 0.001022971 | 0.000185840 | 0.001018237 | −0.463 |
| 1.02 | 0.001280329 | 0.001272959 | 0.000212813 | 0.001267134 | −0.458 |

Guided TE vanished by symmetry. Doubling the polar order changed $F$
by less than $10^{-12}$ relative. At 256 polar nodes, refining from
17 to 33 energies changed $F$ by less than 0.012%. The 64-cell disk
energies exceeded the 96-cell values by 0.579–0.585%, larger than
the film discrepancy at every speed. This comparison cannot establish
the sign of the continuum difference or bound feedback on a slowing
charge.

For the [112-cell repeat at threshold](cherenkov-offset-disk.md#mesh-refinement-at-the-displaced-threshold)
(job 25562), both caps and the wall gave 0.001021707 eV per crossing.
The 96-cell value was 0.124% higher. The nine-node integral at 112 cells
gave 0.001021871 eV. At all 17 energies the signed surface sum agreed
with the summed work to within $3.3\times10^{-13}$ relative. The film
total was 0.340% below the finer disk value. The work check tests discrete
conservation. It supplies no upper bound on the continuum energy.
