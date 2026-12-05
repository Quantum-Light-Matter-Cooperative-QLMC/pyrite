//! Planar MCWF per-electron loop (`montecarlo/channeling/mcwf.py::MCWFSolver.run`).
//!
//! Each electron owns a buffered Philox stream keyed on `(seed, electron)`
//! through the SplitMix64 mix of `mcwf_stream_key`, so its draws reproduce the
//! reference's NumPy `Generator(Philox(key=...))` bit for bit and in the same
//! order: entry momentum, entry collapse, then per jump a channel, a collapse
//! and the next threshold, and at each reprojection a collapse. Electrons are
//! therefore independent and run in parallel; every cross-electron reduction
//! (recorded statistics, final density) folds fixed-size chunks in index
//! order, so results do not depend on the thread count.
//!
//! Physics parity is bounded, not bit-exact: the norm, weights and jump
//! probabilities are recomputed here with sequential f64 sums where the
//! reference uses NumPy's pairwise reductions, so a draw landing within
//! rounding of a threshold can flip an event between the two backends.
//!
//! Stopping changes the Bloch basis mid-run at steps that are deterministic in
//! the step index, so the loop recomputes the new basis and half-step
//! propagators natively with [`bloch::basis`] and [`propagator::half_steps`]
//! at each reprojection instead of splitting the run into precomputed
//! segments: one call keeps the binding small and the per-segment bases
//! (cells x n x n complex each) are never all resident.
//!
//! Validation: cr-mcwf-unravelling, cr-entry-state-projection

use pyrite_rng::{counter, philox::Philox};

use crate::{Complex, QuantumError, bloch, parallel, propagator};

type C64 = Complex<f64>;

/// Salt of the per-electron Philox keys (`_MCWF_STREAM_SALT`).
const STREAM_SALT: u64 = 0x1F83_D9AB_5BE0_CD19;
/// Fixed electron count per recording chunk; chunk slots are folded in index
/// order, which keeps the reductions thread-count invariant.
const RECORD_CHUNK: usize = 1024;
/// Fixed partition count of the final-density accumulation.
const DENSITY_PARTS: usize = 16;

/// Philox key of electron `electron` under `seed` (`mcwf_stream_key`).
fn stream_key(seed: u64, electron: u64) -> u64 {
    counter::address(seed ^ STREAM_SALT, electron)
}

/// One MCWF run's inputs, all owned by the caller.
#[allow(non_snake_case)]
pub struct McwfInputs {
    /// Plane-wave orders `-H..H` of the kept band.
    pub orders: Vec<i64>,
    /// Fourier coefficients of the planar potential (`profile.potential_eV`).
    pub potential: Vec<C64>,
    /// Reciprocal period ``2 pi / d`` [angstrom^-1].
    pub g: f64,
    /// Bloch wavevectors `kappa_r = r g / n_cells` [angstrom^-1].
    pub kappa: Vec<f64>,
    /// Plane-wave loss Toeplitz of `C(x, x)`, row-major `(n, n)`.
    pub loss: Vec<C64>,
    /// Kept jump channels per residue.
    pub channel_counts: Vec<usize>,
    /// `sqrt(lambda)` of every kept channel, residue-major.
    pub channel_roots: Vec<f64>,
    /// Channel eigenvectors, per residue a row-major `(n, k)` block.
    pub channel_vectors: Vec<C64>,
    /// Entry form: 0 for the momentum lattice, 1 for an entry mixture.
    pub entry_mode: u8,
    /// Entry lattice momenta `l` (``k_x = l g / n_cells``).
    pub lattice: Vec<i64>,
    /// Entry lattice weights.
    pub lattice_weights: Vec<f64>,
    /// Mixture component blocks.
    pub mixture_blocks: Vec<usize>,
    /// Mixture component vectors, row-major `(m, n)`.
    pub mixture_vectors: Vec<C64>,
    /// Mixture weights, one longer than the components (last is outside).
    pub mixture_weights: Vec<f64>,
    /// Number of electrons.
    pub n_electrons: usize,
    /// Number of depth steps.
    pub steps: usize,
    /// Depth step [angstrom].
    pub dz: f64,
    /// Bit pattern of the run seed.
    pub seed: u64,
    /// Bit pattern of `first_electron`.
    pub first_electron: u64,
    /// Record every this many steps.
    pub record_every: usize,
    /// Entry kinetic energy [eV].
    pub energy_eV: f64,
    /// `hbar v` at the entry energy [eV angstrom].
    pub hbar_v0: f64,
    /// Constant stopping power [eV / angstrom].
    pub stopping: f64,
    /// Relative gamma drift that triggers a reprojection.
    pub reprojection_tolerance: f64,
    /// Subspace cutoff [eV].
    pub cutoff_eV: f64,
    /// Potential barrier [eV].
    pub barrier_eV: f64,
    /// Electron rest energy [eV] (`M_E_EV`).
    pub m_e_eV: f64,
    /// `hbar c` [eV angstrom] (`HBARC_EV_ANG`).
    pub hbarc_eV_ang: f64,
    /// `hbar^2 / 2 m_e` [eV angstrom^2] (`HBAR2_2M_EV_ANG2`).
    pub hbar2_2m_eV_ang2: f64,
    /// Rayon worker count.
    pub threads: usize,
}

/// One MCWF run's outputs, all owned.
pub struct McwfOutputs {
    /// Recorded depths [angstrom], starting at 0.
    pub z: Vec<f64>,
    /// Kinetic energy at each recorded depth [eV].
    pub energy: Vec<f64>,
    /// Band-population means, row-major `(n_rec, n)`.
    pub bands: Vec<f64>,
    /// Band-population standard errors, row-major `(n_rec, n)`.
    pub bands_sem: Vec<f64>,
    /// Bound-population means per record.
    pub bound: Vec<f64>,
    /// Bound-population standard errors per record.
    pub bound_sem: Vec<f64>,
    /// Channeled fraction per record.
    pub trace: Vec<f64>,
    /// Cumulative free-flux fraction per record.
    pub free: Vec<f64>,
    /// Cumulative overflow-flux fraction per record.
    pub overflow: Vec<f64>,
    /// Cumulative reprojection-flux fraction per record.
    pub reprojection: Vec<f64>,
    /// Fraction dechanneled at entry.
    pub entry_flux: f64,
    /// Total jump count.
    pub jumps: u64,
    /// `E_perp` of every dechanneling event [eV]; NaN for overflow.
    pub event_energy: Vec<f64>,
    /// Depth of every dechanneling event [angstrom].
    pub event_depth: Vec<f64>,
    /// Electron index (`first_electron` included) of every event.
    pub event_owner: Vec<i64>,
    /// Unnormalized final density sum, row-major `(cells, n, n)`.
    pub final_density: Vec<C64>,
}

/// The current Bloch basis, subspace mask and half-step propagators.
struct Basis {
    energies: Vec<f64>,
    vectors: Vec<C64>,
    keep: Vec<bool>,
    half: Vec<C64>,
}

/// One dechanneling event, ordered by `(step, kind, electron)` like the
/// reference's append order.
struct Event {
    step: u32,
    kind: u8,
    energy: f64,
    depth: f64,
}

/// One electron's trajectory state and its own Philox stream.
struct Electron {
    rng: Philox,
    block: usize,
    state: Vec<C64>,
    alive: bool,
    threshold: f64,
    jumps: u64,
    event: Option<Event>,
}

/// `|z|^2` as NumPy's `np.abs(z) ** 2` (hypot then square).
fn abs2(c: C64) -> f64 {
    let a = c.norm();
    a * a
}

/// `sum |v|^2` as `np.linalg.norm(v)^2` (real/imaginary squares).
fn norm_sqr(v: &[C64]) -> f64 {
    v.iter().map(|c| c.norm_sqr()).sum()
}

/// Row-major square matrix times vector.
fn matvec(matrix: &[C64], vector: &[C64]) -> Vec<C64> {
    let n = vector.len();
    let mut out = vec![C64::new(0.0, 0.0); n];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut acc = C64::new(0.0, 0.0);
        for j in 0..n {
            acc += matrix[i * n + j] * vector[j];
        }
        *slot = acc;
    }
    out
}

/// Sequential cumulative sum, matching `np.cumsum` bit for bit.
fn cumsum(values: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(values.len());
    let mut acc = 0.0;
    for &v in values {
        acc += v;
        out.push(acc);
    }
    out
}

/// `np.searchsorted(cum, draw, "right")`: the count of entries `<= draw`.
fn searchsorted_right(cum: &[f64], draw: f64) -> usize {
    cum.iter().filter(|&&c| c <= draw).count()
}

/// `(gamma, beta)` of `longitudinal_kinematics`.
fn kinematics(energy_ev: f64, m_e_ev: f64) -> (f64, f64) {
    let gamma = 1.0 + energy_ev / m_e_ev;
    let beta = (1.0 - 1.0 / (gamma * gamma)).sqrt();
    (gamma, beta)
}

/// Eigenvector coefficients and weights of a plane-wave state in one block.
fn project(block: usize, plane: &[C64], basis: &Basis, n: usize) -> (Vec<C64>, Vec<f64>) {
    let vectors = &basis.vectors[block * n * n..];
    let mut eigen = vec![C64::new(0.0, 0.0); n];
    for (col, slot) in eigen.iter_mut().enumerate() {
        let mut acc = C64::new(0.0, 0.0);
        for o in 0..n {
            acc += vectors[o * n + col].conj() * plane[o];
        }
        *slot = acc;
    }
    let weight: Vec<f64> = eigen.iter().map(|&c| abs2(c)).collect();
    (eigen, weight)
}

/// The collapse rule of `_collapse` on a plane-wave state.
enum Collapse {
    /// Survivor in the block's eigenbasis, normalized to unit `P_S` weight.
    Stay(Vec<C64>),
    /// Dechanneled with this `E_perp`.
    Free(f64),
}

/// `_collapse`: draw the stay decision, then the free-state index.
fn collapse(block: usize, plane: &[C64], basis: &Basis, n: usize, rng: &mut Philox) -> Collapse {
    let (eigen, weight) = project(block, plane, basis, n);
    let keep = &basis.keep[block * n..];
    let total: f64 = weight.iter().sum();
    let stay: f64 = weight
        .iter()
        .zip(keep)
        .map(|(&w, &k)| if k { w } else { 0.0 })
        .sum();
    if rng.next_double() * total < stay {
        let scale = stay.sqrt();
        let survivor = eigen
            .iter()
            .zip(keep)
            .map(|(&e, &k)| if k { e / scale } else { C64::new(0.0, 0.0) })
            .collect();
        Collapse::Stay(survivor)
    } else {
        let free: Vec<f64> = weight
            .iter()
            .zip(keep)
            .map(|(&w, &k)| if k { 0.0 } else { w })
            .collect();
        let free_cum = cumsum(&free);
        let draw = rng.next_double() * free.iter().sum::<f64>();
        let index = searchsorted_right(&free_cum, draw).min(n - 1);
        Collapse::Free(basis.energies[block * n + index])
    }
}

/// Shared immutable context of the per-electron operations.
struct Kernel<'a> {
    inp: &'a McwfInputs,
    basis: &'a Basis,
    n: usize,
    cells: usize,
    top: usize,
    vec_offsets: &'a [usize],
    root_offsets: &'a [usize],
}

/// `_entry`: sample an entry lattice momentum and collapse it onto `S`.
fn entry_lattice(e: &mut Electron, k: &Kernel, cum: &[f64]) {
    let inp = k.inp;
    let draw = e.rng.next_double();
    let pick = searchsorted_right(cum, draw).min(inp.lattice.len() - 1);
    let momentum = inp.lattice[pick];
    let block = momentum.rem_euclid(k.cells as i64) as usize;
    let order = (momentum - block as i64) / k.cells as i64;
    if order.abs() > k.top as i64 {
        // Keep the draw order fixed: the out-of-band draw.
        e.rng.next_double();
        e.event = Some(Event {
            step: 0,
            kind: 0,
            energy: f64::NAN,
            depth: 0.0,
        });
        e.alive = false;
        return;
    }
    let mut plane = vec![C64::new(0.0, 0.0); k.n];
    plane[(order + k.top as i64) as usize] = C64::new(1.0, 0.0);
    match collapse(block, &plane, k.basis, k.n, &mut e.rng) {
        Collapse::Stay(state) => {
            e.block = block;
            e.state = state;
            e.alive = true;
            e.threshold = e.rng.next_double();
        }
        Collapse::Free(energy) => {
            e.event = Some(Event {
                step: 0,
                kind: 0,
                energy,
                depth: 0.0,
            });
            e.alive = false;
        }
    }
}

/// `_entry_from_mixture`: sample one pure entry component and collapse it.
fn entry_mixture(e: &mut Electron, k: &Kernel, cum: &[f64]) {
    let inp = k.inp;
    let m = inp.mixture_blocks.len();
    let draw = e.rng.next_double();
    let pick = searchsorted_right(cum, draw).min(cum.len() - 1);
    if pick == m {
        // Keep the draw order fixed: the out-of-band draw.
        e.rng.next_double();
        e.event = Some(Event {
            step: 0,
            kind: 0,
            energy: f64::NAN,
            depth: 0.0,
        });
        e.alive = false;
        return;
    }
    let block = inp.mixture_blocks[pick];
    let plane = &inp.mixture_vectors[pick * k.n..(pick + 1) * k.n];
    match collapse(block, plane, k.basis, k.n, &mut e.rng) {
        Collapse::Stay(state) => {
            e.block = block;
            e.state = state;
            e.alive = true;
            e.threshold = e.rng.next_double();
        }
        Collapse::Free(energy) => {
            e.event = Some(Event {
                step: 0,
                kind: 0,
                energy,
                depth: 0.0,
            });
            e.alive = false;
        }
    }
}

/// `_jump` from normalized `psi` in the source block's eigenbasis.
fn jump(e: &mut Electron, psi: &[C64], step: usize, k: &Kernel) {
    let inp = k.inp;
    let basis = k.basis;
    let n = k.n;
    let block = e.block;
    let depth = (step as f64 - 0.5) * inp.dz;
    let vectors = &basis.vectors[block * n * n..];
    let plane = matvec(vectors, psi);
    // Kept-channel probabilities, residue-major like `_jump_candidates`. The
    // per-residue amplitudes are the row-major product `toep @ u` of the lag
    // Toeplitz with the channel eigenvectors, evaluated with faer's matmul.
    let mut probs: Vec<f64> = Vec::with_capacity(inp.channel_roots.len());
    for r in 0..k.cells {
        let count = inp.channel_counts[r];
        if count == 0 {
            continue;
        }
        let carry = (block + r) / k.cells;
        let u = faer::MatRef::from_row_major_slice(
            &inp.channel_vectors[k.vec_offsets[r]..k.vec_offsets[r] + n * count],
            n,
            count,
        );
        let toep = faer::Mat::from_fn(n, n, |o, h| {
            let lag = o as i64 - h as i64 - carry as i64 + k.top as i64;
            if lag >= 0 && (lag as usize) < n {
                plane[lag as usize]
            } else {
                C64::new(0.0, 0.0)
            }
        });
        let mut amps = faer::Mat::<C64>::zeros(n, count);
        faer::linalg::matmul::matmul(
            &mut amps,
            faer::Accum::Replace,
            &toep,
            u,
            C64::new(1.0, 0.0),
            faer::Par::Seq,
        );
        for s in 0..count {
            let root = inp.channel_roots[k.root_offsets[r] + s];
            let column: f64 = (0..n).map(|o| amps[(o, s)].norm_sqr()).sum();
            probs.push(root * root * column);
        }
    }
    // `_loss`: Re <plane| C(x, x) |plane>.
    let loss_plane = matvec(&inp.loss, &plane);
    let loss: f64 = plane
        .iter()
        .zip(&loss_plane)
        .map(|(&p, &t)| (p.conj() * t).re)
        .sum();
    let prob_sum: f64 = probs.iter().sum();
    let overflow = (loss - prob_sum).max(0.0);
    let pick = e.rng.next_double() * (prob_sum + overflow);
    let index = searchsorted_right(&cumsum(&probs), pick);
    if index >= probs.len() {
        // Keep the draw order fixed: the overflow draw.
        e.rng.next_double();
        e.event = Some(Event {
            step: step as u32,
            kind: 0,
            energy: f64::NAN,
            depth,
        });
        e.alive = false;
        e.state = vec![C64::new(0.0, 0.0); n];
        return;
    }
    // Locate the picked residue and channel.
    let mut rem = index;
    let mut r = 0;
    while rem >= inp.channel_counts[r] {
        rem -= inp.channel_counts[r];
        r += 1;
    }
    let count = inp.channel_counts[r];
    let carry = (block + r) / k.cells;
    let target = (block + r) % k.cells;
    let u = &inp.channel_vectors[k.vec_offsets[r]..];
    let root = inp.channel_roots[k.root_offsets[r] + rem];
    let mut column = vec![C64::new(0.0, 0.0); n];
    for (o, slot) in column.iter_mut().enumerate() {
        let mut acc = C64::new(0.0, 0.0);
        for h in 0..n {
            let lag = o as i64 - h as i64 - carry as i64 + k.top as i64;
            if lag >= 0 && (lag as usize) < n {
                acc += plane[lag as usize] * u[h * count + rem];
            }
        }
        *slot = acc * root;
    }
    match collapse(target, &column, basis, n, &mut e.rng) {
        Collapse::Stay(survivor) => {
            e.block = target;
            e.state = matvec(&basis.half[target * n * n..], &survivor);
            e.threshold = e.rng.next_double();
        }
        Collapse::Free(energy) => {
            e.event = Some(Event {
                step: step as u32,
                kind: 0,
                energy,
                depth,
            });
            e.alive = false;
            e.state = vec![C64::new(0.0, 0.0); n];
        }
    }
}

/// `_reproject`: move one electron onto the current basis, keeping its norm.
fn reproject(e: &mut Electron, old_vectors: &[C64], k: &Kernel, step: usize) {
    let basis = k.basis;
    let n = k.n;
    let block = e.block;
    let plane = matvec(&old_vectors[block * n * n..], &e.state);
    let (eigen, weight) = project(block, &plane, basis, n);
    let keep = &basis.keep[block * n..];
    let total: f64 = weight.iter().sum();
    let stay: f64 = weight
        .iter()
        .zip(keep)
        .map(|(&w, &k)| if k { w } else { 0.0 })
        .sum();
    if e.rng.next_double() * total < stay {
        let scale = (total / stay).sqrt();
        e.state = eigen
            .iter()
            .zip(keep)
            .map(|(&en, &k)| if k { en * scale } else { C64::new(0.0, 0.0) })
            .collect();
    } else {
        let free: Vec<f64> = weight
            .iter()
            .zip(keep)
            .map(|(&w, &k)| if k { 0.0 } else { w })
            .collect();
        let free_cum = cumsum(&free);
        let draw = e.rng.next_double() * free.iter().sum::<f64>();
        let index = searchsorted_right(&free_cum, draw).min(n - 1);
        e.event = Some(Event {
            step: step as u32,
            kind: 1,
            energy: basis.energies[block * n + index],
            depth: step as f64 * k.inp.dz,
        });
        e.alive = false;
        e.state = vec![C64::new(0.0, 0.0); n];
    }
}

/// Validate the input shapes; every failure names its argument.
fn validate(inp: &McwfInputs) -> Result<(usize, usize, usize), QuantumError> {
    let n = inp.orders.len();
    let cells = inp.kappa.len();
    let err = |message: &'static str| QuantumError::McwfInput(message);
    if n == 0 || cells == 0 {
        return Err(err("orders and kappa must be non-empty"));
    }
    let top = *inp.orders.last().expect("orders is non-empty");
    if inp.orders.first() != Some(&-top) || n != 2 * top as usize + 1 {
        return Err(err("orders must be the contiguous band -H..H"));
    }
    if inp.loss.len() != n * n {
        return Err(err("loss must hold n * n entries"));
    }
    if inp.channel_counts.len() != cells {
        return Err(err("channel_counts must hold one entry per Bloch block"));
    }
    let total: usize = inp
        .channel_counts
        .iter()
        .copied()
        .try_fold(0usize, |a, b| a.checked_add(b))
        .ok_or(err("channel_counts sum overflows"))?;
    if inp.channel_roots.len() != total {
        return Err(err("channel_roots must hold one entry per kept channel"));
    }
    let vectors = total
        .checked_mul(n)
        .ok_or(err("channel_vectors is too large"))?;
    if inp.channel_vectors.len() != vectors {
        return Err(err("channel_vectors must hold n entries per kept channel"));
    }
    if inp.entry_mode > 1 {
        return Err(err("entry_mode must be 0 (lattice) or 1 (mixture)"));
    }
    if inp.entry_mode == 0 {
        if inp.lattice.is_empty() || inp.lattice_weights.len() != inp.lattice.len() {
            return Err(err(
                "lattice and lattice_weights must be equal-length and non-empty",
            ));
        }
    } else {
        if inp.mixture_weights.len() != inp.mixture_blocks.len() + 1 {
            return Err(err(
                "mixture_weights must hold one entry per component plus the outside weight",
            ));
        }
        let mixture_len = inp
            .mixture_blocks
            .len()
            .checked_mul(n)
            .ok_or(err("mixture_vectors is too large"))?;
        if inp.mixture_vectors.len() != mixture_len {
            return Err(err("mixture_vectors must hold n entries per component"));
        }
        if inp.mixture_blocks.iter().any(|&b| b >= cells) {
            return Err(err("mixture_blocks must hold block indices below n_cells"));
        }
    }
    if inp.n_electrons == 0 {
        return Err(err("n_electrons must be positive"));
    }
    if inp.steps == 0 || inp.record_every == 0 {
        return Err(err("steps and record_every must be positive"));
    }
    let len = cells
        .checked_mul(n)
        .and_then(|x| x.checked_mul(n))
        .ok_or(err("the Bloch grid is too large"))?;
    if len > isize::MAX as usize / size_of::<C64>() {
        return Err(err("the Bloch grid is too large"));
    }
    Ok((n, cells, top as usize))
}

/// Per-residue offsets into `channel_vectors` and `channel_roots`.
fn channel_offsets(inp: &McwfInputs, n: usize) -> Result<(Vec<usize>, Vec<usize>), QuantumError> {
    let mut vec_offsets = Vec::with_capacity(inp.channel_counts.len());
    let mut root_offsets = Vec::with_capacity(inp.channel_counts.len());
    let mut vec_acc = 0usize;
    let mut root_acc = 0usize;
    for &k in &inp.channel_counts {
        vec_offsets.push(vec_acc);
        root_offsets.push(root_acc);
        vec_acc = vec_acc
            .checked_add(
                k.checked_mul(n)
                    .ok_or(QuantumError::McwfInput("channel_vectors is too large"))?,
            )
            .ok_or(QuantumError::McwfInput("channel_vectors is too large"))?;
        root_acc = root_acc
            .checked_add(k)
            .ok_or(QuantumError::McwfInput("channel_roots is too large"))?;
    }
    Ok((vec_offsets, root_offsets))
}

/// One recording point's per-chunk accumulator.
struct RecordAcc {
    pops: Vec<f64>,
    bound: f64,
    alive: usize,
}

/// Run the whole MCWF ensemble loop.
pub fn run(inp: &McwfInputs) -> Result<McwfOutputs, QuantumError> {
    let (n, cells, top) = validate(inp)?;
    let err = |message: &'static str| QuantumError::McwfInput(message);
    let (vec_offsets, root_offsets) = channel_offsets(inp, n)?;
    let lattice_cum = cumsum(&inp.lattice_weights);
    let mixture_cum = cumsum(&inp.mixture_weights);

    // Entry basis and half-step propagators at gamma0.
    let (gamma0, beta0) = kinematics(inp.energy_eV, inp.m_e_eV);
    let kinetic0 = inp.hbar2_2m_eV_ang2 / gamma0;
    let solved = bloch::basis(
        &inp.orders,
        &inp.potential,
        inp.g,
        kinetic0,
        &inp.kappa,
        inp.threads,
    )?;
    let mut basis = Basis {
        keep: solved.energies.iter().map(|&e| e < inp.cutoff_eV).collect(),
        energies: solved.energies,
        vectors: solved.vectors,
        half: Vec::new(),
    };
    basis.half = propagator::half_steps(
        propagator::PropagatorBasis {
            shape: [cells, n, n],
            energies: &basis.energies,
            vectors: &basis.vectors,
            keep: &basis.keep,
            loss: &inp.loss,
        },
        inp.dz,
        inp.hbar_v0,
        1.0,
        inp.threads,
    )?;

    let n_e = inp.n_electrons;
    let mut electrons: Vec<Electron> = (0..n_e)
        .map(|i| Electron {
            rng: Philox::from_key(u128::from(stream_key(
                inp.seed,
                inp.first_electron.wrapping_add(i as u64),
            ))),
            block: 0,
            state: vec![C64::new(0.0, 0.0); n],
            alive: false,
            threshold: 0.0,
            jumps: 0,
            event: None,
        })
        .collect();
    {
        let mode = inp.entry_mode;
        let lattice_cum = &lattice_cum;
        let mixture_cum = &mixture_cum;
        let kernel = Kernel {
            inp,
            basis: &basis,
            n,
            cells,
            top,
            vec_offsets: &vec_offsets,
            root_offsets: &root_offsets,
        };
        parallel::for_each_mut(inp.threads, &mut electrons, |_i, e| {
            if mode == 0 {
                entry_lattice(e, &kernel, lattice_cum);
            } else {
                entry_mixture(e, &kernel, mixture_cum);
            }
        });
    }

    // Recorded steps: 0, then every record_every-th and the last step.
    let mut rec_steps: Vec<usize> = Vec::new();
    rec_steps.push(0);
    for step in 1..=inp.steps {
        if step % inp.record_every == 0 || step == inp.steps {
            rec_steps.push(step);
        }
    }
    let n_rec = rec_steps.len();
    let record_len = n_rec.checked_mul(n).ok_or(err("recording is too large"))?;
    let mut z = vec![0.0; n_rec];
    let mut energy = vec![0.0; n_rec];
    let mut bands = vec![0.0; record_len];
    let mut bands_sem = vec![0.0; record_len];
    let mut bound = vec![0.0; n_rec];
    let mut bound_sem = vec![0.0; n_rec];
    let mut trace = vec![0.0; n_rec];
    let mut free = vec![0.0; n_rec];
    let mut overflow = vec![0.0; n_rec];
    let mut reprojection = vec![0.0; n_rec];

    let mut energy_ev = inp.energy_eV;
    let mut gamma_basis = gamma0;
    let mut rec_index = 0;

    // Record one point into the output arrays at `rec_index`.
    macro_rules! record {
        ($z_value:expr) => {{
            let n_chunks = n_e.div_ceil(RECORD_CHUNK);
            let mut accs: Vec<RecordAcc> = (0..n_chunks)
                .map(|_| RecordAcc {
                    pops: vec![0.0; n],
                    bound: 0.0,
                    alive: 0,
                })
                .collect();
            {
                let basis = &basis;
                let electrons = &electrons;
                parallel::for_each_mut(inp.threads, &mut accs, |ci, acc| {
                    let lo = ci * RECORD_CHUNK;
                    let hi = (lo + RECORD_CHUNK).min(n_e);
                    for e in &electrons[lo..hi] {
                        if !e.alive {
                            continue;
                        }
                        let norm: f64 = e.state.iter().map(|&c| abs2(c)).sum();
                        let denom = if norm > 0.0 { norm } else { 1.0 };
                        let bound_mask = &basis.energies[e.block * n..];
                        let mut b = 0.0;
                        for j in 0..n {
                            let p = abs2(e.state[j]) / denom;
                            acc.pops[j] += p;
                            if bound_mask[j] < inp.barrier_eV {
                                b += p;
                            }
                        }
                        acc.bound += b;
                        acc.alive += 1;
                    }
                });
            }
            let mut mean_pops = vec![0.0; n];
            let mut mean_bound = 0.0;
            let mut alive = 0usize;
            for acc in &accs {
                for j in 0..n {
                    mean_pops[j] += acc.pops[j];
                }
                mean_bound += acc.bound;
                alive += acc.alive;
            }
            for j in 0..n {
                mean_pops[j] /= n_e as f64;
            }
            mean_bound /= n_e as f64;
            let mut accs2: Vec<RecordAcc> = (0..n_chunks)
                .map(|_| RecordAcc {
                    pops: vec![0.0; n],
                    bound: 0.0,
                    alive: 0,
                })
                .collect();
            {
                let basis = &basis;
                let electrons = &electrons;
                let mean_pops = &mean_pops;
                parallel::for_each_mut(inp.threads, &mut accs2, |ci, acc| {
                    let lo = ci * RECORD_CHUNK;
                    let hi = (lo + RECORD_CHUNK).min(n_e);
                    for e in &electrons[lo..hi] {
                        // Dead electrons enter the variance as zero populations.
                        let (pops, b) = if e.alive {
                            let norm: f64 = e.state.iter().map(|&c| abs2(c)).sum();
                            let denom = if norm > 0.0 { norm } else { 1.0 };
                            let bound_mask = &basis.energies[e.block * n..];
                            let mut pops = vec![0.0; n];
                            let mut b = 0.0;
                            for j in 0..n {
                                pops[j] = abs2(e.state[j]) / denom;
                                if bound_mask[j] < inp.barrier_eV {
                                    b += pops[j];
                                }
                            }
                            (pops, b)
                        } else {
                            (vec![0.0; n], 0.0)
                        };
                        for j in 0..n {
                            acc.pops[j] += (pops[j] - mean_pops[j]) * (pops[j] - mean_pops[j]);
                        }
                        acc.bound += (b - mean_bound) * (b - mean_bound);
                    }
                });
            }
            let mut var_pops = vec![0.0; n];
            let mut var_bound = 0.0;
            for acc in &accs2 {
                for j in 0..n {
                    var_pops[j] += acc.pops[j];
                }
                var_bound += acc.bound;
            }
            let n_e_f = n_e as f64;
            let root_n = n_e_f.sqrt();
            let mut free_count = 0usize;
            let mut over_count = 0usize;
            let mut repro_count = 0usize;
            for e in &electrons {
                if let Some(ev) = &e.event {
                    if ev.step != 0 {
                        if ev.kind == 1 {
                            repro_count += 1;
                        } else if ev.energy.is_nan() {
                            over_count += 1;
                        } else {
                            free_count += 1;
                        }
                    }
                }
            }
            z[rec_index] = $z_value;
            energy[rec_index] = energy_ev;
            for j in 0..n {
                bands[rec_index * n + j] = mean_pops[j];
                bands_sem[rec_index * n + j] = (var_pops[j] / n_e_f).sqrt() / root_n;
            }
            bound[rec_index] = mean_bound;
            bound_sem[rec_index] = (var_bound / n_e_f).sqrt() / root_n;
            trace[rec_index] = alive as f64 / n_e_f;
            free[rec_index] = free_count as f64 / n_e_f;
            overflow[rec_index] = over_count as f64 / n_e_f;
            reprojection[rec_index] = repro_count as f64 / n_e_f;
            rec_index += 1;
        }};
    }

    record!(0.0);

    for step in 1..=inp.steps {
        {
            let kernel = Kernel {
                inp,
                basis: &basis,
                n,
                cells,
                top,
                vec_offsets: &vec_offsets,
                root_offsets: &root_offsets,
            };
            parallel::for_each_mut(inp.threads, &mut electrons, |_i, e| {
                if !e.alive {
                    return;
                }
                let h = &kernel.basis.half[e.block * n * n..];
                let middle = matvec(h, &e.state);
                let end = matvec(h, &middle);
                let norm_end: f64 = end.iter().map(|&c| abs2(c)).sum();
                e.state = end;
                if norm_end < e.threshold {
                    e.jumps += 1;
                    let norm_m = norm_sqr(&middle).sqrt();
                    let psi: Vec<C64> = middle.iter().map(|&c| c / norm_m).collect();
                    jump(e, &psi, step, &kernel);
                }
            });
        }
        if inp.stopping != 0.0 {
            energy_ev = inp.energy_eV - inp.stopping * step as f64 * inp.dz;
            let (gamma, beta) = kinematics(energy_ev, inp.m_e_eV);
            if (gamma / gamma_basis - 1.0).abs() > inp.reprojection_tolerance {
                let old_vectors = basis.vectors.clone();
                let kinetic = inp.hbar2_2m_eV_ang2 / gamma;
                let solved = bloch::basis(
                    &inp.orders,
                    &inp.potential,
                    inp.g,
                    kinetic,
                    &inp.kappa,
                    inp.threads,
                )?;
                basis.vectors = solved.vectors;
                basis.energies = solved.energies;
                basis.keep = basis.energies.iter().map(|&e| e < inp.cutoff_eV).collect();
                let ratio = beta0 / beta;
                let scale = ratio * ratio;
                basis.half = propagator::half_steps(
                    propagator::PropagatorBasis {
                        shape: [cells, n, n],
                        energies: &basis.energies,
                        vectors: &basis.vectors,
                        keep: &basis.keep,
                        loss: &inp.loss,
                    },
                    inp.dz,
                    inp.hbarc_eV_ang * beta,
                    scale,
                    inp.threads,
                )?;
                gamma_basis = gamma;
                let old_vectors = &old_vectors;
                let kernel = Kernel {
                    inp,
                    basis: &basis,
                    n,
                    cells,
                    top,
                    vec_offsets: &vec_offsets,
                    root_offsets: &root_offsets,
                };
                parallel::for_each_mut(inp.threads, &mut electrons, |_i, e| {
                    if e.alive {
                        reproject(e, old_vectors, &kernel, step);
                    }
                });
            }
        }
        if rec_index < n_rec && rec_steps[rec_index] == step {
            record!(step as f64 * inp.dz);
        }
    }

    // Dechanneling events in (step, kind, electron) order.
    let mut events: Vec<(u32, u8, usize, f64, f64)> = Vec::new();
    for (i, e) in electrons.iter().enumerate() {
        if let Some(ev) = &e.event {
            events.push((ev.step, ev.kind, i, ev.energy, ev.depth));
        }
    }
    events.sort_by_key(|ev| (ev.0, ev.1, ev.2));
    let mut event_energy = Vec::with_capacity(events.len());
    let mut event_depth = Vec::with_capacity(events.len());
    let mut event_owner = Vec::with_capacity(events.len());
    for (_, _, i, e, d) in &events {
        event_energy.push(*e);
        event_depth.push(*d);
        event_owner.push(inp.first_electron as i64 + *i as i64);
    }
    let jumps = electrons.iter().map(|e| e.jumps).sum();
    let entry_count = events.iter().filter(|ev| ev.0 == 0).count();

    // Final density: fixed partition, folded in order.
    let n_parts = DENSITY_PARTS.min(n_e);
    let cell_len = cells * n * n;
    let mut parts: Vec<Vec<C64>> = (0..n_parts)
        .map(|_| vec![C64::new(0.0, 0.0); cell_len])
        .collect();
    {
        let electrons = &electrons;
        parallel::for_each_mut(inp.threads, &mut parts, |pi, part| {
            let lo = pi * n_e / n_parts;
            let hi = (pi + 1) * n_e / n_parts;
            for e in &electrons[lo..hi] {
                if !e.alive {
                    continue;
                }
                let norm = norm_sqr(&e.state).sqrt();
                let psi: Vec<C64> = e.state.iter().map(|&c| c / norm).collect();
                let b = e.block;
                for a in 0..n {
                    for c in 0..n {
                        part[b * n * n + a * n + c] += psi[a] * psi[c].conj();
                    }
                }
            }
        });
    }
    let mut final_density = vec![C64::new(0.0, 0.0); cell_len];
    for part in &parts {
        for (slot, value) in final_density.iter_mut().zip(part) {
            *slot += *value;
        }
    }

    Ok(McwfOutputs {
        z,
        energy,
        bands,
        bands_sem,
        bound,
        bound_sem,
        trace,
        free,
        overflow,
        reprojection,
        entry_flux: entry_count as f64 / n_e as f64,
        jumps,
        event_energy,
        event_depth,
        event_owner,
        final_density,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_keys_match_the_pinned_python_values() {
        // `mcwf_stream_key(1, 0) == 6191235402434771598`,
        // `mcwf_stream_key(12345, 7) == 175377838144361247`.
        assert_eq!(stream_key(1, 0), 6_191_235_402_434_771_598);
        assert_eq!(stream_key(12345, 7), 175_377_838_144_361_247);
    }

    #[test]
    fn searchsorted_right_counts_entries_below_or_at_the_draw() {
        let cum = cumsum(&[0.2, 0.3, 0.5]);
        assert_eq!(searchsorted_right(&cum, 0.0), 0);
        assert_eq!(searchsorted_right(&cum, 0.2), 1);
        assert_eq!(searchsorted_right(&cum, 0.49), 1);
        assert_eq!(searchsorted_right(&cum, 0.5), 2);
        assert_eq!(searchsorted_right(&cum, 1.0), 3);
    }
}
