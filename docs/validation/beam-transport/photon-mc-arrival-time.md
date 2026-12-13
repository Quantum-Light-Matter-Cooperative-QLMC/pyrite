# Monte Carlo photon arrival time

## Independent derivation

The clock origin is the bunch reference at the target entrance. Let $u$ be the distance $ct$ expressed in Å. The signed per-primary bunch offset $u_0$ and the nonnegative transport age have this same unit. [Transport outputs](../../physics/beam-transport/transport-outputs.md)

The SI defines $c=299\,792\,458\ \mathrm{m\,s^{-1}}$ exactly. With straight, vacuum-speed photon legs in every medium, the elapsed time over a leg of path length $\ell_\gamma$ is $\ell_\gamma/c$. Immediate scattering and prompt creation of descendants carry the same event clock across each vertex. Thus the clock advance over each photon leg in Å is $\Delta u_\gamma=\ell_\gamma$. [NIST SP 330 §2.3.1](https://www.nist.gov/pml/special-publication-330/sp-330-section-2)

For a charged particle of kinetic energy $T$, the relativistic kinetic-energy relation gives $\gamma=1+T/(m_e c^2)$. Then $\beta=\sqrt{1-\gamma^{-2}}$ and $v=\beta c$. In a field-free gap with positive fixed $T$, integrating $dt=ds/v$ gives

$$
\Delta u_{\rm gap}=\frac{\ell_{\rm gap}}{\beta}.
$$

In a straight charged material row with midpoint $\mathbf r_m$, length $L$, and direction $\hat{\mathbf v}$, the position at sampled fraction $f\in[0,1]$ is $\mathbf r_m+(f-\tfrac12)L\hat{\mathbf v}$. The midpoint transport step supplies the start and end ages $u_a,u_b$. The unique linear interpolant that reproduces them yields

$$
u_{\rm emit}=u_0+(1-f)u_a+fu_b.
$$

A prompt emission at a row-end event uses $f=1$. Subsequent prompt descendants inherit the event clock. A continuation that stores transport age separately can recover that age by subtracting the same $u_0$ before handing the clock back to charged transport. At the aperture the clock includes every traversed leg up to the geometric intersection. An Å-valued numeric clock is converted to seconds by multiplying by $10^{-10}/299\,792\,458$.

## Filters and limiting cases

- Every term in the clock sum is a length, and $\beta$ and $f$ are dimensionless. Kinetic and rest energies in the ratio defining $\gamma$ must use the same units.
- All flight increments are nonnegative, including backward motion. A signed bunch offset can put an arrival before the bunch reference. Scattering adds each leg's path length, and subdividing a straight flight preserves the total delay. A zero-length flight leaves the clock unchanged.
- As $T/(m_e c^2)\to\infty$, the charged gap delay approaches its photon value. As $T/(m_e c^2)\to0$ at fixed positive gap length, the transit time grows as $1/\sqrt{T}$. A particle at rest cannot cross a positive gap in this model.
- The row endpoints reproduce $u_a+u_0$ and $u_b+u_0$. Changing the bunch offset shifts one history by the same amount at every descendant event. Summing all timing bins and their underflow and overflow recovers the energy marginal of the same detected hits.

## Comparison with the implementation

`segment_emission_clock` inverts the longitudinal position using the dot product with the unit row direction and clamps the result to the row endpoints. The continuum sampler emits on positive-length rows. For charged-impact relaxation, `impact_relaxation_emissions` takes the event position and the sum of endpoint age and row bunch offset. Prompt Auger launches inherit that clock. For the primary annihilation source, `primary_annihilation_sources` maps each photon to its recorded annihilation event and adds that event's original primary offset. The recorded age already includes the converting photon's flight and the positron's transport to its annihilation point, or the pair event age for immediate annihilation. Both photons from one event share the emission clock.

In `photon_histories`, collision distances are forward ray parameters from the current origin, including any vacuum between bodies. The aperture intersection computes the forward distance along the same unit ray. The smaller distance selects the event. Collision daughters inherit the advanced clock, and detection adds the distance to the aperture intersection. Translations and orthogonal changes of basis for slabs, boxes, and aperture poses preserve the path length.

For transport after a photon collision, the charged launch stores the inherited absolute clock in the launch age and uses zero as the separate bunch offset. The original offset therefore survives exactly once. Hard emissions and escaping charges use the endpoint clock. In-flight annihilation uses the truncated row's clock, and a below-cutoff positron that annihilates promptly uses its launch clock. `SceneFeedbackStage` applies `_cross_gap` before the next material launch. `_cross_gap` converts kinetic energy from eV to keV for `beta_from_keV` and adds the selected forward gap distance divided by $\beta$. The motion and clock are continuous when the distance is zero. The absolute clock then accompanies photons returned to the photon queue.

The arrival histogram selects the same detected exits and direct or redistributed category as the ordinary aperture spectrum. Each hit contributes its weight divided by the incident-primary count to one cell. The tally's final index on either axis holds the corresponding out-of-range hits. For an interior energy bin, summing over time equals the ordinary count density multiplied by the energy-bin width, up to accumulation roundoff. Each positive weight is summed once, and a comparison allowance that scales with the number of detected hits accounts for the different floating-point summation orders. Time edges, the clock reference, and the arrival model participate in the observation identity for live and replayed scoring.

The scattered-ray test starts with a clock of $5\ \mathrm{\AA}$, traverses $4\ \mathrm{\AA}$ to scatter, then covers a projected $8\ \mathrm{\AA}$ at a direction cosine of $0.8$. Its arrival clock is $19\ \mathrm{\AA}$. At $T=m_ec^2$, a $30\ \mathrm{\AA}$ charged gap advances the clock by $60/\sqrt{3}\ \mathrm{\AA}$. Both checks use analytic geometric expectations with floating-point tolerance. The row and histogram test checks the signed bunch offset, the Å-to-seconds conversion, and retention of out-of-range counts.
