# Two-depth transverse current in a film

The claim `cr-submev-current-correlation` concerns the relative optical
response of one secular bound $1\to0$ group at fixed speed $v=\beta c$.
It excludes capture and longitudinal current. The two functions in
`checks/channeling_submev_current.py` separate the electron dynamics
from the reciprocal optical fields.

## Independent derivation

`correlation(group, gaps_eV, populations, step_ang)` samples the
current at cell centres $z_i$ separated by a step in Å. In Bloch block
$k$ the gap is $\Delta_k>0$ in eV and $x_k$ is the transition dipole
length. At fixed speed the [dipole rate](cr-dipole-rate.md) gives a
complex emission amplitude $a_k\propto\Delta_k^{3/2}x_k$ in inverse
square root Å. The transverse velocity is $-i\Delta_k x_k/\hbar$.
A common complex factor cancels, so use $j_k=a_k/\sqrt{\Delta_k}$
as the relative current, retaining the dipole phase.

Let $J=\sum_k j_k\lvert0_k\rangle\langle1_k\rvert$ and let $P_k(z)$
be the upper population, including its block weight. At the earlier
depth $z_i$, projecting $J\rho(z_i)$ on the retained coherences gives
$s_k(z_i)=j_k P_k(z_i)$. By [quantum regression](cr-line-shape.md)
the coherence propagates with the full group generator $K$ in inverse
Å. The Hamiltonian contributes $+i\Delta_k/(\hbar v)$ because the ket
is the lower state. Tracing against $J^\dagger$ at $z_l\ge z_i$ gives

$$
N_0=\sum_k \lvert j_k\rvert^2 P_k(0),\qquad
C_{il}=\frac{j^\dagger e^{K(z_l-z_i)}s(z_i)}{N_0},
\qquad C_{li}=C_{il}^* .
$$

The entrance sample sets the scale and requires $N_0>0$. Each diagonal
entry is the local mean squared current divided by the entrance value.
A physical correlation is positive semidefinite since its quadratic
form is an expectation of a squared amplitude. This property merits a
numerical check when the propagation retains only selected coherences.

`weighted_overlap(energy_eV, eps, mu, beta, thickness_nm, matrix)`
uses the [film geometry](cr-submev-slab-overlap.md) and the reciprocal
field prescription of {cite:t}`schulz2018`, Eqs. (14) and (19).
For photon energy $E$ in eV, thickness $d$ in nm and external cosine
$\mu$, write $u=\sqrt{\epsilon-1+\mu^2}$ on the passive branch,
$q=Eu/(\hbar c)$ and $p=E/(\beta\hbar c)$ in inverse nm.
For polarization $\lambda=s,p$ take $(Y_0,Y,b)$ equal to
$(\mu,u,1)$ and $(1/\mu,\epsilon/u,\mu)$ respectively.
With $r=(Y-Y_0)/(Y+Y_0)$, the tangential reciprocal field is

$$
B_\lambda(z)=\frac{b(1-r)}{1-r^2 e^{2iqd}}
\left[e^{iq(d-z)}+r e^{iq(d+z)}\right].
$$

Hold the electronic current fixed within each cell $I_i$. The transit
phase remains inside the field integral. Squaring the unconjugated
field-current overlap, then averaging over azimuth, gives

$$
F_{\lambda i}=\frac{1}{d}\int_{I_i}B_\lambda(z)e^{ipz}\,dz,
\qquad
W=\frac12\sum_{\lambda,i,l}F_{\lambda i} C_{il} F_{\lambda l}^* .
$$

The factor $1/2$ is the azimuthal mean of each squared projection.
Both $C$ and $W$ are dimensionless. For independent collisionless
blocks, $P_k$ stays constant and each block contributes a phase
$e^{i\Delta_k(z_l-z_i)/(\hbar v)}$ weighted by
$\lvert j_k\rvert^2 P_k(0)/N_0$. In the continuum limit this subtracts
the gap from $E$ in the transit phase of each coherent overlap.
In vacuum the peak of a single block occurs at
$E(1-\beta\mu)=\Delta_k$ with weight $(1+\mu^2)/2$.

## Comparison with the implementation

The code divides the catalogue amplitude by the square root of the gap
and forms the seed at the earlier midpoint. With $K=V\Lambda V^{-1}$,
`group.left` applies $V^{-1}$ to the seed and `group.right` supplies
$V$ in $j^\dagger V$. The lag index gives the positive depth difference.
The diagonal and conjugate triangle match the expression above.

In the cell integrals the code uses phases $pd$ and $qd$, converting nm
to Å by a factor of ten. It integrates the direct term backwards from
the right edge and the reflected term forwards from the left edge.
Both choices keep the passive exponential bounded. Dividing each
integral by the cell count after averaging within the cell gives the
required path normalization. Conjugating the second field factor
preserves the vacuum resonance sign.

### Independent numerical checks

Use synthetic inputs $E=25$ eV, $\mu=0.8$, $\beta=0.86$, $d=80$ nm and
$\hbar c=197.3269804$ eV nm. For four cells of 200 Å, take
$j=(1,2i)^T$, gaps $(5,7)$ eV and the following generator and populations
(entrance first, then cell centres),

$$
K=\frac{i\operatorname{diag}(\Delta_k)}{\hbar v}
+10^{-3}\,\mathrm{Å}^{-1}
\begin{pmatrix}-3&i\\-i&-4\end{pmatrix},
\qquad
P=\begin{pmatrix}
0.40&0.20\\
0.35&0.18\\
0.31&0.16\\
0.27&0.14\\
0.23&0.12
\end{pmatrix}.
$$

Direct matrix exponentiation gives $N_0=1.2$ and
$C_{01}=0.25531029+0.23568148i$ with zero-based indices.
The Hermitian matrix has minimum eigenvalue $0.32129609$ and differs
from the mode calculation by at most $2.3\times10^{-16}$ per entry.
Using this independent matrix, integrate the
[boundary-matched electric field](cr-submev-slab-overlap.md)
in its sine and cosine form by adaptive quadrature in each cell.

| Relative permittivity | Independent $W$ |
| --- | ---: |
| $1$ | 0.254853835826764 |
| $2+0.1i$ | 0.081790886746157 |
| $0.1$ | 0.014307915947388 |

The largest absolute difference before rounding was below
$1.5\times10^{-17}$, within the $10^{-14}$ absolute quadrature target
for these smooth integrands. For a separate coherent vacuum check
at gap 6 eV, the exact weight is $0.771963294419738$.
With 32, 64 and 128 midpoint samples the absolute errors are
$8.04\times10^{-4}$, $2.01\times10^{-4}$ and $5.03\times10^{-5}$,
consistent with second-order convergence.

**Verdict** — `rederived` for the projected relative response.
These synthetic checks establish neither an absolute photon yield
nor a measured linewidth.
