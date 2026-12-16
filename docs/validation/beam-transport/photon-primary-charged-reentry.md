# Primary electron continuation through filter bodies

## Independent derivation

Apply PENELOPE-2024 §§1.4.4 and 7.1 to `continue_primaries`. For an
electron exiting at sample position $\mathbf r$ with kinetic energy
$T>0$ in eV and direction $\hat{\mathbf u}$, intersect the forward ray
with each disjoint convex region, including the slab. Clip each interval
to $s\ge0$ and discard intervals of zero length. The smallest remaining
entry distance $g$ selects the next region. This admits contact directed
into a neighbour and excludes the outward face just left. A miss leaves
the electron's escape energy in the balance and adds no rows.

In field-free vacuum the momentum stays constant. With
$\gamma=1+T/(m_e c^2)$ and $\beta=\sqrt{1-\gamma^{-2}}$,
integrating $d\mathbf r/d(ct)=\beta\hat{\mathbf u}$ gives

$$
\mathbf r'=\mathbf r+g\hat{\mathbf u},\qquad (ct)'=ct+g/\beta.
$$

Both increments have units of Å and vanish at contact. Even on a
return flight the clock advances for $g>0$.

For each material visit $v$, including its local shell cascade, the incoming
energy equals deposits $D_v$, reserved binding $B_v$, hard radiation $H_v$
and the sum of all outgoing electron kinetic energies. Each continued exit
supplies exactly one next input at unchanged energy. Summing visits within
original history $i$ cancels internal transfers, even on repeated visits
to the same body, leaving

$$
T_{i,0}=\sum_{v\in i}(D_v+B_v+H_v)+\sum_{a\in \mathrm{final}(i)}T_a.
$$

All terms are in eV. If $W_j$ is the weighted aperture contribution of
material segment $j$ in the sample frame, the continuum per incident
electron is $N^{-1}\sum_{i=1}^N\sum_{j\in i}W_j$. Extra crossings and
shell offspring leave the original history count $N$ unchanged.

## Implementation comparison

The independent verifier confirmed that `escaped_charged_rows` reconstructs
the terminal endpoint and absolute clock. The next interval excludes the
previous convex body. Local coordinates are transformed back into the
sample frame and repeated owners accumulate with indexed addition.
The escape stream derives from the track lineage. The continuum sampler
uses target then box compositions and the original population. Hard
radiation is a ledger term only in this estimator.

For $\beta=0.6$ a reverse 3 Å drift advanced the clock from 7 to 12 Å
and contact preserved 7 Å. Weights 2, 3 and 1 over two primaries and a
2 eV bin gave 1.5 photons per primary per eV. The CPU regression in
`test_primary_reentry_capture_and_replay` checks forward and return visits
with synthetic silicon radiation tables. Its relative energy tolerance
of $2\times10^{-12}$ follows the existing charged cascade balance.

Verdict **rederived** for histories entering a single slab, with disjoint
catalog boxes or finite cylinders and midpoint CPU electron transport. This comparison covers
bookkeeping and navigation. It provides no external yield or device benchmark.

### Oriented cylinder filters

With sample centre $c$, local axes in the rows of $Q$ and half length
$h$ in Å, the entry in charged coordinates is
$Q(\mathbf r+g\hat{\mathbf u}-c)+h e_z$ with direction $Q\hat{\mathbf u}$.
The [photon interval](cylinder-scene-boundary.md#scene-filter-replay)
selects a positive chord before launch. The local charged core uses the
same radius. Independent review found the same gap clock and energy
cancellation as for a planar filter. In `test_primary_filter_admission`
the tilted silicon rod receives primary rows. Moving it by 0.45 mm on
each transverse axis leaves no rows in the rod and the downstream plate
still receives primaries.

## Saved translated box filters

Let $R$ take sample coordinates to lab coordinates and $c$ be the
front centre in lab Å. Local coordinates are $R x_s-c$ and the
direction is $R u_s$. The inverse rotation $R^T$ returns material
exits to the sample frame. Orthogonality preserves chord lengths.
Both queues use the [same cell union](photon-charged-reentry.md#connected-rectilinear-occurrences).
Each return keeps the original electron as owner and contributes
once to its continuum history.

The rotated reference slot at the centre of a 140,000 Å thick
filter gives two 60,000 Å material spans separated by 20,000 Å.
The production replay moves that slot toward the entrance, leaving
100 Å before the gap so primaries reach the far side. The saved
rows exclude the slot. Per-primary balance, target returns, a
forced capacity retry and replay without transport are checked.

## Curved and triangulated filters

Independent review rederived the [shared visit transform](photon-charged-reentry.md#general-cpu-material-visits).
A material segment ends at the first exit. A gap $g$ adds $g/\beta$ to
the flight clock in Å with no energy loss. The filter retains its
occurrence index across visits. The CPU aperture test follows four
primaries with a drilled plate and a reloaded sheared triangle shell.
The saved bore case also checks the vacuum gap, target returns, energy
balance, forced storage retry and replay. Synthetic radiation tables
check bookkeeping only.
