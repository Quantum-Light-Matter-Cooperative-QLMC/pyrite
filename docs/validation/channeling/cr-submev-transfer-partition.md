# Orthogonal partition of thermal transfer

The claim `cr-submev-transfer-partition` concerns the finite
[Einstein phase covariance](cr-lindblad-jump-operators.md) resolved into
[absolute transfer bins](cr-submev-joint-transfer.md). The calculation
asks which fluctuations can be predicted linearly from the retained
orders. This distinction matters when the same atomic displacement
excites several orders.

## Independent derivation

Fix a residue and absolute bin $n$. The centered phase amplitudes have
a Hermitian positive semidefinite covariance $K$ per unit depth, in
inverse Å. Factor it as $K=FF^\dagger$. Each row of $F$ represents
one transfer order in a space of uncorrelated unit sources. Put orders
$\lvert\nu\rvert\le h$ first if $n\le b$, where $h,b$ are the inner
order and bin cutoffs. For $n>b$ the inner set is empty.

Write $U$ for the inner rows of $F$ and $V$ for the exterior rows.
The projector onto the span of the inner rows is
$P=U^\dagger(UU^\dagger)^+U$, where the superscript $+$ denotes
the Moore–Penrose inverse. The singular value decomposition of $U$
shows that $P$ retains exactly its nonzero right singular directions.
Since $U(I-P)=0$ and $P(I-P)=0$, the predicted and residual amplitudes
are uncorrelated. With $A=UU^\dagger$, $B=UV^\dagger$, $D=VV^\dagger$,
their covariances are

$$
K_{\rm pred}=FPF^\dagger=
\begin{pmatrix}A&B\\ B^\dagger&B^\dagger A^+ B\end{pmatrix},
\qquad
K_{\rm res}=F(I-P)F^\dagger=
\begin{pmatrix}0&0\\0&D-B^\dagger A^+ B\end{pmatrix}.
$$

Both are positive semidefinite and sum to $K$. The inverse contributes
one power of length, leaving both outputs in inverse Å. If $B=0$ the
split reduces to separate principal blocks. Empty and full inner sets
assign all fluctuations to the residual and prediction respectively.
A single source seen by any retained order leaves zero residual, even
when the exterior has large power.

Each covariance admits its own independent Markov jump channels.
Orthogonality alone need not imply statistical independence of the
underlying atomic amplitudes. Linear synthesis in position space and
the cosine weighting preserve the sum of the two gains. For each
channel use its own zero-frequency diagonal loss, half on each leg.
Each generator then vanishes on the diagonal at zero frequency, and
their sum recovers the original common screen generator. The screen
multipliers therefore multiply to the unsplit multiplier before any
intermediate projection. This identity does not constrain transfer
outside the finite window.

## Implementation comparison

In `checks/channeling_submev_joint.py`, `partition_bins` multiplies
the inner columns of $K$ by eigenvectors of $A$ scaled by inverse square
roots of the positive eigenvalues. The resulting Gram product is
$K_{:,I}A^+K_{I,:}$ for inner indices $I$, exactly the predicted
covariance above. Subtraction gives the residual. The numerical
inverse discards eigenvalues at or below the largest eigenvalue times
the inner dimension times double-precision machine epsilon. Any
unresolved directions stay in the residual, so strict exterior support
assumes the inner rank is resolved. Roundoff in subtraction can also
give tiny negative eigenvalues. `joint_generator` takes its loss from
the same bins as its gain.

## Independent numerical check

Choose $h=1$, $b=0$ and a five-order factor in inverse square root Å,

$$
F=\begin{pmatrix}
1+i&2&3\\
i&0&0\\
0&2&0\\
1+i&i&0\\
3&i&-i
\end{pmatrix}.
$$

In bin zero the central three rows span the first two source directions.
Only column three remains in the residual, giving exterior diagonal
entries $9,1$ and upper off-diagonal $3i$ in inverse Å. Bin one must
be entirely residual. Testing both bins with three residues formed
from $F$, its complex conjugate and zero gave a maximum absolute error
of $5.33\times10^{-15}$ in inverse Å across both outputs. The minimum
eigenvalue was $-2.13\times10^{-15}$ in inverse Å. Both errors are
within twice machine epsilon times the largest input entry magnitude
of $15$ in inverse Å. Bin one was exact.

**Verdict.** Rederived for the finite covariance. The comparison uses
synthetic source amplitudes and makes no experimental or hardware
parity claim.
