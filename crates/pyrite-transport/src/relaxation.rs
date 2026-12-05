//! EADL vacancy sampling from `montecarlo/transport/relaxation.py`.
//! The EADL loader and its table validation stay in Python.

use std::collections::HashMap;

use crate::photon_sampling::{PhotonError, UniformDraws, nextafter_zero};
use crate::radiative::py_min;

const BRANCHING_SUM_TOLERANCE: f64 = 1e-5;

/// Python exceptions from the sampled relaxation helpers.
#[derive(Debug)]
pub enum RelaxationError {
    /// Shared photon sampler error.
    Photon(PhotonError),
    /// `KeyError` from the binding map in `_sampled_energy_budget`.
    MissingBinding(i64),
    /// `OverflowError` from `math.fsum`.
    SumOverflow,
}

impl From<PhotonError> for RelaxationError {
    fn from(error: PhotonError) -> Self {
        Self::Photon(error)
    }
}

/// Daughter designators from `relaxation.RelaxationTransition`.
#[derive(Clone, Copy)]
pub enum Daughters {
    /// A radiative decay leaves one vacancy.
    Radiative(i64),
    /// An Auger decay leaves two vacancies, possibly in the same shell.
    Auger(i64, i64),
}

impl Daughters {
    fn is_radiative(self) -> bool {
        matches!(self, Self::Radiative(_))
    }

    fn designators(self) -> impl DoubleEndedIterator<Item = i64> {
        let (first, second) = match self {
            Self::Radiative(first) => (first, None),
            Self::Auger(first, second) => (first, Some(second)),
        };
        std::iter::once(first).chain(second)
    }
}

/// One row of the radiative or Auger arrays of `EADLSubshellRelaxation`.
#[derive(Clone, Copy)]
pub struct Branch {
    /// EADL final-shell indices as designators.
    pub daughters: Daughters,
    /// Tabulated emitted-particle energy (ETR).
    pub energy_ev: f64,
    /// Tabulated fractional transition probability (FTR).
    pub probability: f64,
}

/// The columns of `EADLSubshellRelaxation` used for sampled decay.
pub struct Shell {
    /// `shell_designator`.
    pub designator: i64,
    /// `binding_energy_eV`.
    pub binding_ev: f64,
    /// Radiative rows, in EADL order.
    pub radiative: Vec<Branch>,
    /// Auger rows, in EADL order.
    pub auger: Vec<Branch>,
}

/// `relaxation.RelaxationVacancy` fields (designator, parent transition).
pub type Vacancy = (i64, i64);

/// `relaxation.RelaxationTransition` fields, with kind implied by daughters.
pub struct Transition {
    /// Decaying vacancy and its parent ordinal.
    pub vacancy: Vacancy,
    /// Index within the shell's radiative or Auger rows.
    pub index: usize,
    /// Kind and daughter shells of the transition.
    pub daughters: Daughters,
    /// Emitted photon or electron energy, in eV.
    pub energy_ev: f64,
}

/// Sampled `eadl_relaxation.RelaxationEnergyBudget` fields in constructor order:
/// primary binding, photon energy, electron energy, terminal binding and defect.
pub type EnergyBudget = [f64; 5];

/// `relaxation.SampledRelaxationCascade` fields. The draw count is the number
/// of transitions.
pub struct Cascade {
    /// Decays, in depth-first replay order.
    pub transitions: Vec<Transition>,
    /// Vacancies below the cutoff or without a decay.
    pub terminal: Vec<Vacancy>,
    /// Energy ledger including the signed defect.
    pub budget: EnergyBudget,
}

/// `relaxation._sample_transition` for an EADL shell and one draw.
///
/// Validation: eadl-sampled-relaxation
pub fn sample_transition(
    shell: &Shell,
    draw: f64,
    vacancy: Vacancy,
) -> Result<Transition, PhotonError> {
    let mut branches = shell.radiative.iter().chain(&shell.auger);
    let first = branches.next().ok_or(PhotonError::Index(
        "index -1 is out of bounds for axis 0 with size 0",
    ))?;
    // np.cumsum copies the first value, then accumulates in order.
    let mut cumulative = vec![first.probability];
    let mut total = first.probability;
    for branch in branches {
        total += branch.probability;
        cumulative.push(total);
    }
    if !total.is_finite()
        || (total - 1.0).abs() > BRANCHING_SUM_TOLERANCE
        || shell
            .radiative
            .iter()
            .chain(&shell.auger)
            .any(|b| !b.probability.is_finite() || b.probability < 0.0)
    {
        return Err(PhotonError::Value(
            "EADL transition probabilities must be non-negative and sum to one",
        ));
    }
    let threshold = py_min(draw * total, nextafter_zero(total));
    let selected = cumulative.partition_point(|&weight| weight <= threshold || threshold.is_nan());
    let (index, branch) = if selected < shell.radiative.len() {
        (selected, shell.radiative.get(selected))
    } else {
        let index = selected - shell.radiative.len();
        (index, shell.auger.get(index))
    };
    let branch = branch.ok_or(PhotonError::Index("transition index is out of bounds"))?;
    Ok(Transition {
        vacancy,
        index,
        daughters: branch.daughters,
        energy_ev: branch.energy_ev,
    })
}

// CPython math.fsum keeps non-overlapping partials with a magnitude-ordered
// two-sum. Its final half-even correction uses the sign of the next partial.
fn fsum(
    values: impl IntoIterator<Item = Result<f64, RelaxationError>>,
) -> Result<f64, RelaxationError> {
    let mut partials = Vec::<f64>::new();
    let mut infinite = 0.0;
    let mut special = 0.0;
    for value in values {
        let original = value?;
        let mut x = original;
        let mut kept = 0;
        for i in 0..partials.len() {
            let mut y = partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        if !x.is_finite() {
            if original.is_finite() {
                return Err(RelaxationError::SumOverflow);
            }
            if original.is_infinite() {
                infinite += original;
            }
            special += original;
            partials.clear();
        } else if x != 0.0 {
            partials.push(x);
        }
    }
    if special != 0.0 {
        if infinite.is_nan() {
            return Err(PhotonError::Value("-inf + inf in fsum").into());
        }
        return Ok(special);
    }

    let mut hi = partials.pop().unwrap_or(0.0);
    while let Some(x) = partials.pop() {
        let previous = hi;
        hi = previous + x;
        let lo = x - (hi - previous);
        if lo != 0.0 {
            if partials
                .last()
                .is_some_and(|&next| (lo < 0.0 && next < 0.0) || (lo > 0.0 && next > 0.0))
            {
                let twice = lo * 2.0;
                let rounded = hi + twice;
                if rounded - hi == twice {
                    hi = rounded;
                }
            }
            break;
        }
    }
    Ok(hi)
}

/// `relaxation._sampled_energy_budget`: signed transition defects and reserved
/// bindings, using the same compensated sums as Python's `math.fsum`.
///
/// Validation: eadl-sampled-relaxation
pub fn sampled_energy_budget(
    binding: &HashMap<i64, f64>,
    primary: i64,
    transitions: &[Transition],
    terminal: &[Vacancy],
) -> Result<EnergyBudget, RelaxationError> {
    let energy = |shell| {
        binding
            .get(&shell)
            .copied()
            .ok_or(RelaxationError::MissingBinding(shell))
    };
    let emitted = |radiative| {
        fsum(
            transitions
                .iter()
                .filter(|t| t.daughters.is_radiative() == radiative)
                .map(|t| Ok(t.energy_ev)),
        )
    };
    Ok([
        energy(primary)?,
        emitted(true)?,
        emitted(false)?,
        fsum(terminal.iter().map(|&(shell, _)| energy(shell)))?,
        fsum(transitions.iter().map(|t| {
            Ok(energy(t.vacancy.0)? - fsum(t.daughters.designators().map(energy))? - t.energy_ev)
        }))?,
    ])
}

/// The finite positive cutoff check in `sample_relaxation_cascade` and
/// `sample_photoelectric`.
pub(crate) fn validate_cutoff(cutoff_ev: f64) -> Result<(), PhotonError> {
    if !cutoff_ev.is_finite() || cutoff_ev <= 0.0 {
        return Err(PhotonError::Value(
            "relaxation cutoff must be finite and positive",
        ));
    }
    Ok(())
}

fn cascade(
    shells: &[Shell],
    primary: i64,
    cutoff_ev: f64,
    mut draw: impl FnMut() -> Result<f64, PhotonError>,
) -> Result<Cascade, RelaxationError> {
    validate_cutoff(cutoff_ev)?;
    let index: HashMap<_, _> = shells
        .iter()
        .enumerate()
        .map(|(i, s)| (s.designator, i))
        .collect();
    let mut pending = vec![(primary, -1)];
    let mut transitions = Vec::new();
    let mut terminal = Vec::new();
    while let Some(vacancy) = pending.pop() {
        let &i = index
            .get(&vacancy.0)
            .ok_or(PhotonError::Value("designator is not an occupied subshell"))?;
        let shell = &shells[i];
        if shell.binding_ev <= cutoff_ev || (shell.radiative.is_empty() && shell.auger.is_empty()) {
            terminal.push(vacancy);
            continue;
        }
        let transition = sample_transition(shell, draw()?, vacancy)?;
        let ordinal = transitions.len() as i64;
        for daughter in transition.daughters.designators().rev() {
            if index.get(&daughter).is_none_or(|&j| j <= i) {
                return Err(PhotonError::Value(
                    "EADL daughters must lie strictly later in cascade order",
                )
                .into());
            }
            pending.push((daughter, ordinal));
        }
        transitions.push(transition);
    }
    let binding = shells
        .iter()
        .map(|s| (s.designator, s.binding_ev))
        .collect();
    let budget = sampled_energy_budget(&binding, primary, &transitions, &terminal)?;
    Ok(Cascade {
        transitions,
        terminal,
        budget,
    })
}

/// `relaxation.sample_relaxation_cascade` on a standalone uniform sequence.
///
/// Validation: eadl-sampled-relaxation
pub fn sample_relaxation_cascade(
    shells: &[Shell],
    primary: i64,
    cutoff_ev: f64,
    uniforms: &[f64],
) -> Result<Cascade, RelaxationError> {
    let mut draws = uniforms.iter().copied();
    cascade(shells, primary, cutoff_ev, || {
        let draw = draws.next().ok_or(PhotonError::Value(
            "uniform sequence exhausted before the relaxation cascade ended",
        ))?;
        if !(0.0..1.0).contains(&draw) {
            return Err(PhotonError::Value(
                "relaxation uniforms must be finite and in [0, 1)",
            ));
        }
        Ok(draw)
    })
}

// Photoelectric passes an already partially consumed UniformDraws iterator.
pub(crate) fn cascade_with_draws(
    shells: &[Shell],
    primary: i64,
    cutoff_ev: f64,
    draws: &mut UniformDraws<'_>,
) -> Result<Cascade, RelaxationError> {
    cascade(shells, primary, cutoff_ev, || draws.next_draw())
}
