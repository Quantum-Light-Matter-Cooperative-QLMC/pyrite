# Conditional disk counts for a synthetic escaped photon

**Claim `cxr-photon-detector-estimator`.** At fixed source and angular
discretization, conditioning on the first interaction and sampling the
detector face gives the same mean in every channel and energy bin as
stratified ordinary hits. The unit is photons crossing an ideal disk per
synthetic primary. The source assigns one already escaped photon to each
primary. This check cannot establish a physical CXR boundary distribution,
an electron-normalized yield or a detector response.

The interface is {source}`checks/cxr_detector_2080.py::score` with arguments
`control, refinement, draws, seed, *, conditional`. Each draw scores four
components (direct, Rayleigh, Compton, K fluorescence) in five bins with
edges $(250,288,400,750,1200,1500)$ eV. Averages over draws estimate
bin integrals. There is no division by bin width or detector solid angle.

## Independent derivation

### Source and first event

Use the [carbon fixture](../../research/physics/cxr-carbon-first-interaction-411.md)
in coordinates with the $119^\circ$ detector axis along $+z$. A disk of
radius $R=2.922$ mm at $D=20$ mm accepts rays from the origin with slope
at most $R/D$. Uniform solid angle through slope $s$ spans
$2\pi g(s)$, where $g(s)=1-(1+s^2)^{-1/2}$ follows by integrating over
polar cosine. For slope cutoff $0.35$ the direct cone has source mass
$g(R/D)/g(0.35)$. Assign it mass zero for the off-cone control and
$10^{-5}$ for the weak control. Distribute the complement over the outer
ring. Within each ring integrate uniformly in cosine and azimuth. Each
energy in $(290,500,1000,1450)$ eV has probability $1/4$.

Let $w_i$ be the resulting normalized source quadrature masses, including
energy, and $H_i$ the direct hit indicator. For carbon number density $n$
in Å⁻³ and channel cross sections $\sigma_k$ in Å² from
EPDL2025{cite:p}`epdl2025` ($1$ barn $=10^{-8}$ Å²), the rates are
$\mu_k=10^7 n\sigma_k$ in $\mathrm{mm}^{-1}$. Write $\mu=\sum_k\mu_k$.
Along a chord of length $L$ mm the surviving fraction solves
$dP/ds=-\mu P$ with $P(0)=1$. The first-event density in channel $k$
is $\mu_k P(s)$. Thus

$$
P_0=e^{-\mu L},\qquad
P_k=\frac{\mu_k}{\mu}(1-P_0),\qquad
p(s\mid k)=\frac{\mu e^{-\mu s}}{1-P_0},\quad 0<s<L.
$$

With zero optical depth only $P_0=1$ contributes. Otherwise the conditional
distance is $-\ln[1-U(1-P_0)]/\mu$ for uniform $U$ on $(0,1)$. The
probabilities are nonnegative, sum to unity and give $P_k\sim\mu_k L$
for a thin foil. Pair production is closed at these energies. For bin
indicator $B_b$, the direct expectation is

$$
D_b=\sum_i w_i H_i P_{0,i} B_b(E_i).
$$

### Daughters and energy

For Rayleigh and Compton use the first-event probabilities as branch
weights. For a K line $j$ the weight is
$P_{\rm pe}(\sigma_K/\sum_a\sigma_a) f_j$ where $a$ ranges over all
photoionized shells and $f_j$ is the line probability per K vacancy.
The [carbon EPDL record](https://nuclear.llnl.gov/EPICS/ENDF2025/EPDL.ELEMENTS/ZA006000)
uses MF=23 MT=534 for K and MT=522 for total photoionization. The
[carbon EADL record](https://nuclear.llnl.gov/EPICS/ENDF2025/EADL.ELEMENTS/ZA006000),
MF=28 MT=533, gives radiative K branches at $282.02$ and $282.03$ eV
with probabilities $0.000561488$ and $0.001120600$ respectively
(`SUBK` zero in [ENDF-102 §28.3](https://www.nndc.bnl.gov/endfdocs/ENDF-102-2005.pdf#page=191)).
Their sum $0.001682088$ retains competition with nonradiative decay.
Both isotropic lines enter the first bin.

For incident and outgoing directions $\hat{\mathbf u}$ and
$\hat{\mathbf v}$ let $t=\hat{\mathbf u}\cdot\hat{\mathbf v}$.
The unpolarized [Geant4 11.4 Livermore laws, §§7.2.2 and 7.4.5](https://geant4.web.cern.ch/documentation/dev/prm_pdf/PhysicsReferenceManual.pdf)
give the following shapes per unit cosine with atomic form factor $F$
and scattering function $S$ (EPDL MF=27 MT=502 and 504). Their table
argument is $x=\sqrt{(1-t)/2}/\lambda$ in Å⁻¹ for wavelength
$\lambda=hc/E$ in Å. Set $r=[1+E(1-t)/(m_ec^2)]^{-1}$ for free recoil.

$$
a_R(t)=(1+t^2)F(x)^2,\qquad
a_C(t)=r^2[r+r^{-1}-(1-t^2)]S(x).
$$

The polar sine in the Rayleigh law is absorbed by $\lvert dt\rvert$.
Changing the Klein–Nishina variable from $r$ to $t$ contributes
$dr/dt=Er^2/(m_ec^2)$. The respective exit energies are $E$ and
$rE\le E$. This approximation omits Rayleigh anomalous factors, Doppler
broadening and binding corrections to recoil. For piecewise constant
shape $a_m$ in cosine cell $m$ of width $\Delta t_m$, the per-steradian
density is $p=a_m/(2\pi\sum_l a_l\Delta t_l)$. Thus an ordinary ray
samples the cell with mass proportional to $a_m\Delta t_m$ and uniform
cosine within it. Isotropic fluorescence uses $p=1/(4\pi)$.

### Conditioning on the disk

At collision point $\mathbf x$ and disk point $\mathbf y$ set
$d=\lVert\mathbf y-\mathbf x\rVert$, $h=D-x_z>0$ and
$\hat{\mathbf v}=(\mathbf y-\mathbf x)/d$. Projecting area perpendicular
to the ray gives $d\Omega=(h/d)dA/d^2$. After emission the daughter
survives a remaining carbon chord $L'$ with probability
$T=\exp[-\mu(E')L']$. A second interaction removes it. For each branch
the mean of the ordinary direction, hit and survival indicators is

$$
\int_{\Omega_{\rm disk}} p(\hat{\mathbf v}) T B_b(E')\,d\Omega
=
\mathbb E_{\mathbf y\sim\mathrm{Unif}(A)}
\left[ A\frac{h}{d^3}p(\hat{\mathbf v}) T B_b(E') \right],
\qquad A=\pi R^2.
$$

The bracket is dimensionless and nonnegative. Uniform area requires
radius $R\sqrt U$ and uniform azimuth. Both sides use the same actual
scattering cosine for recoil and the same exit energy for removal and
binning. Multiply by the branch weight, average over the conditional
depth, then sum over **all** nodes with weights $w_i$. Sampling a node
with probability $w_i$ already supplies that factor. Only the direct
term uses $H_i$. This proves equality by total expectation even when
the direct cone is empty. It does not guarantee equality for finite
draws, convergence of either discretization or lower variance in every bin.

### Numerical limits

With removal disabled the direct sum is $0.187111224847195$, or
$0.046777806211799$ per occupied bin, and every daughter term vanishes.
Independently, an isotropic photon emitted on axis $10$ mm before the
disk with unit survival reaches it with probability
$g(2.922/10)/2=0.020068860893529$. Integration in disk polar coordinates
gives this same value from the area estimator. At the disk center its
single-point weight is $R^2/(4h^2)=0.02134521$, larger than the area
average as required by the falling projection factor.

## Comparison with the implementation

- **Source weights and normalization pass.** `_source` uses the two cone
  areas as quadrature boundaries. At fixed energy, if $m_i$ denotes the
  target angular mass and $q_i$ the proposal, `importance` is $m_i/q_i$.
  Every positive target mass has positive proposal probability in all
  controls. The direct conditional sum uses $m_i$ itself. The loop
  stratifies all four energies and divides once by four, giving
  $w_i=m_i/4$ for each angle–energy pair. Sharing one node and first
  depth across branches preserves the mean and correlates their errors.
- **Units and geometry pass.** The carbon fixture converts the EPDL areas
  with density $2.0$ g/cm³. Incident chord and conditional depth are
  distances in mm along the ray. The axial remainder in `score` is
  $0.0005-s\hat{u}_z$ mm for $s$ measured in mm. Both collision radius
  ($\le 0.35\times10.00025$ mm) and disk radius are below the plate
  radius of $4$ mm. Convexity excludes side exits on every scoring path.
  Thus `_daughter` divides the remainder by the **outgoing** axial
  cosine to get $L'$.
- **Signs, symmetry and binning pass.** Axial symmetry permits rotating
  the incident ray into the $xz$ plane. `_ordinary` rotates the sampled
  direction back into disk coordinates and requires a forward crossing.
  `_disk` instead uses the dot product for $t$ and $h/d$ for projection.
  For $M$ equal cosine cells, `_angular_mass` normalizes midpoint
  values and `_disk` multiplies cell probability by $M/(4\pi)$,
  exactly the density used by `_ordinary`. The same recoil sets outgoing
  attenuation in both. Even at $t=-1$, the four Compton energies exceed
  $289$, $499$, $996$ and $1441$ eV respectively, so the incident bin remains valid.
- **Reference data pass.** In `_lines`, the denominator of the
  conditional shell fraction is the sum of the interpolated shell
  cross sections (MT=534–537). The integrated MT=522 rate separately
  sets $P_{\rm pe}$. This keeps shell probabilities normalized even
  with interpolation differences. The EADL loader retains both tabulated
  line energies and probabilities per vacancy. Only the shell fraction
  multiplies these probabilities before the branch budget is applied.
- **Limits and tolerances pass.** At refinement one, `score` in conditional
  vacuum gave $0.04677780621179925$ per occupied bin. The off-cone
  direct product vanishes term by term. With one isotropic cell,
  $4096$ equal-area midpoints in `_disk` at $h=10$ mm gave
  $0.020068860892272$, within $1.26\times10^{-12}$ of the analytic
  integral. For squared fractional radius $u$ the integrand is
  $a(1+au)^{-3/2}/4$, where $a=(R/h)^2$. The composite midpoint
  error is bounded by $15a^3/(16\times24\times4096^2)$, below
  $1.45\times10^{-12}$. The regression tests in {source}`tests/checks/test_cxr_detector_2080.py`
  use synthetic rates for paired comparisons. Six standard errors of
  within-draw differences allow for multiple channel and bin checks.
  This is a sampling diagnostic, with no physical accuracy tolerance.

**Verdict — rederived.** The two means agree for this discrete,
single-interaction model. The checks make no claim of external transport
code agreement, hardware parity, experimental validation or human sign-off.
