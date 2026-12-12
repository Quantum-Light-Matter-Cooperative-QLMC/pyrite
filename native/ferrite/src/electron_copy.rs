//! Owned inputs for the detached, one-lane compatibility launch.

use ferrite_transport::{
    analytic_elastic::{Mott, ScreenedRutherford},
    electron::{BremsElement, ChannelTable, Elastic, Layer, Mixed, Radiative, Shell, Stack},
    elsepa::{Angles, Element},
    mixed_elastic::Split,
    moment_lookup::layer_tables,
};
use pyo3::{
    PyResult,
    exceptions::{PyMemoryError, PyValueError},
};

use crate::{
    arrays::contiguous,
    flight_oracle::{FloatRow, LayerInputs, brems_element, flight_tables, shell_model},
};

fn copy<T: Copy>(values: &[T]) -> PyResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(values.len())
        .map_err(|_| PyMemoryError::new_err("Ferrite electron input allocation failed"))?;
    out.extend_from_slice(values);
    Ok(out)
}

/// One analytic element from Python: model code (0 screened Rutherford,
/// 1 Mott), `[numer/J, J, 0, 0]` or `[numer, denom1, denom2, J]`, and the
/// optional Mott `(log10 E_eV, log10 alpha)` calibration.
pub(crate) type AnalyticInput = (u8, [f64; 4], Option<(Vec<f64>, Vec<f64>)>);

/// One element's mixed split rows: hard fraction per node, then the `ln T1`
/// and `ln T2` panel cubics.
pub(crate) type SplitInput<'py> = (FloatRow<'py>, FloatRow<'py>, FloatRow<'py>);

/// Mixed elastic transport from Python: `C2` and, per layer, the step limit
/// [Å] and one split per ELSEPA element.
pub(crate) type MixedInput<'py> = (f64, Vec<(f64, Vec<SplitInput<'py>>)>);

struct OwnedMixed {
    limit: f64,
    splits: Vec<[Vec<f64>; 3]>,
}

impl OwnedMixed {
    fn copy(
        (limit, splits): (f64, Vec<SplitInput<'_>>),
        elastic: &[OwnedElastic],
    ) -> PyResult<Self> {
        let invalid = || PyValueError::new_err("invalid Ferrite mixed elastic layer");
        if limit.is_nan() || limit <= 0.0 || splits.len() != elastic.len() {
            return Err(invalid());
        }
        let splits = splits
            .iter()
            .zip(elastic)
            .map(|((hard, first, second), element)| {
                let OwnedElastic::Elsepa { energy, .. } = element else {
                    return Err(invalid());
                };
                let rows = [
                    contiguous("mixed hard fraction", hard)?,
                    contiguous("mixed soft moment T1", first)?,
                    contiguous("mixed soft moment T2", second)?,
                ];
                Split::new(energy.len(), rows[0], rows[1], rows[2]).ok_or_else(invalid)?;
                if rows.iter().any(|row| row.iter().any(|v| v.is_nan())) {
                    return Err(invalid());
                }
                Ok([copy(rows[0])?, copy(rows[1])?, copy(rows[2])?])
            })
            .collect::<PyResult<_>>()?;
        Ok(Self { limit, splits })
    }
}

enum OwnedElastic {
    Elsepa {
        energy: Vec<f64>,
        rates: Vec<f64>,
        cdf: Vec<f64>,
        pdf: Vec<f64>,
        guide: Vec<i32>,
        guide_width: usize,
    },
    ScreenedRutherford(ScreenedRutherford),
    Mott {
        coefficients: [f64; 4],
        alpha: Option<(Vec<f64>, Vec<f64>)>,
    },
}

impl OwnedElastic {
    fn analytic((model, values, table): AnalyticInput) -> PyResult<Self> {
        let invalid = || PyValueError::new_err("invalid Ferrite analytic elastic element");
        if !values.iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        match (model, table) {
            (0, None) => Ok(Self::ScreenedRutherford(ScreenedRutherford {
                rate_over_joy: values[0],
                joy: values[1],
            })),
            (1, table) => {
                if table
                    .as_ref()
                    .is_some_and(|(nodes, alpha)| nodes.is_empty() || nodes.len() != alpha.len())
                {
                    return Err(invalid());
                }
                Ok(Self::Mott {
                    coefficients: values,
                    alpha: table,
                })
            }
            _ => Err(invalid()),
        }
    }

    fn borrow<'a>(&'a self, mu: &'a [f64]) -> Elastic<'a> {
        match self {
            Self::Elsepa {
                energy,
                rates,
                cdf,
                pdf,
                guide,
                guide_width,
            } => Elastic::Elsepa(Element {
                log_energy: energy,
                log_rate: rates,
                angles: Angles::new(energy, cdf, pdf, mu, guide, *guide_width)
                    .expect("elastic shapes were checked before copying"),
            }),
            Self::ScreenedRutherford(element) => Elastic::ScreenedRutherford(*element),
            Self::Mott {
                coefficients: [numer, denom1, denom2, joy],
                alpha,
            } => Elastic::Mott(Mott {
                numer: *numer,
                denom1: *denom1,
                denom2: *denom2,
                joy: *joy,
                alpha: alpha
                    .as_ref()
                    .map(|(nodes, values)| (nodes.as_slice(), values.as_slice())),
            }),
        }
    }
}

struct OwnedShell {
    grid: Vec<f64>,
    hard_rate: Vec<f64>,
    soft_variance: Vec<f64>,
    cutoff_ev: f64,
    stride: usize,
    rate: Vec<f64>,
    ionization: Vec<f64>,
    resonance: Vec<f64>,
    branch: Vec<i64>,
    code: Vec<i16>,
}

impl OwnedShell {
    fn copy(input: Shell<'_>) -> PyResult<Self> {
        let channels = input.channels;
        Ok(Self {
            grid: copy(input.grid)?,
            hard_rate: copy(input.hard_rate)?,
            soft_variance: copy(input.soft_variance)?,
            cutoff_ev: input.cutoff_ev,
            stride: channels.stride,
            rate: copy(channels.rate)?,
            ionization: copy(channels.ionization)?,
            resonance: copy(channels.resonance)?,
            branch: copy(channels.branch)?,
            code: copy(channels.code)?,
        })
    }

    fn borrow(&self) -> Shell<'_> {
        Shell {
            grid: &self.grid,
            hard_rate: &self.hard_rate,
            soft_variance: &self.soft_variance,
            cutoff_ev: self.cutoff_ev,
            channels: ChannelTable {
                stride: self.stride,
                rate: &self.rate,
                ionization: &self.ionization,
                resonance: &self.resonance,
                branch: &self.branch,
                code: &self.code,
            },
        }
    }
}

struct OwnedBrems {
    atomic_number: i32,
    density_cm3: f64,
    incident: Vec<f64>,
    nominal: Vec<f64>,
    top: Vec<f64>,
    sdcs: Vec<f64>,
}

impl OwnedBrems {
    fn copy(input: BremsElement<'_>) -> PyResult<Self> {
        Ok(Self {
            atomic_number: input.atomic_number,
            density_cm3: input.density_cm3,
            incident: copy(input.incident)?,
            nominal: copy(input.nominal)?,
            top: copy(input.top)?,
            sdcs: copy(input.sdcs)?,
        })
    }

    fn borrow(&self) -> BremsElement<'_> {
        BremsElement {
            atomic_number: self.atomic_number,
            density_cm3: self.density_cm3,
            incident: &self.incident,
            nominal: &self.nominal,
            top: &self.top,
            sdcs: &self.sdcs,
        }
    }
}

struct OwnedLayer {
    bounds: [f64; 2],
    stopping: (Vec<f64>, Vec<f64>),
    elastic: Vec<OwnedElastic>,
    shell: OwnedShell,
    brems: Vec<OwnedBrems>,
    mixed: Option<OwnedMixed>,
}

pub(crate) struct CopiedStack {
    layers: Vec<OwnedLayer>,
    interfaces: Vec<f64>,
    footprint: Option<[f64; 2]>,
    mu: Vec<f64>,
    plasma: Vec<f64>,
    rad_cutoff_ev: f64,
    cutoff_bounds: Option<Vec<f64>>,
    mixed_c2: f64,
}

impl CopiedStack {
    pub(crate) fn from_python(
        layers: &[LayerInputs<'_>],
        interfaces: Vec<f64>,
        footprint: Option<[f64; 2]>,
        mu: &FloatRow<'_>,
        (rad_cutoff_ev, plasma): (f64, FloatRow<'_>),
        cutoff_bounds: Option<Vec<f64>>,
        (analytic, mixed): (Option<Vec<Vec<AnalyticInput>>>, Option<MixedInput<'_>>),
    ) -> PyResult<Self> {
        let mut analytic = analytic.map(Vec::into_iter);
        let (mixed_c2, mut mixed) = match mixed {
            Some((c2, rows)) => (c2, Some(rows.into_iter())),
            None => (0.0, None),
        };
        if layers.is_empty()
            || interfaces.len() + 1 != layers.len()
            || analytic
                .as_ref()
                .is_some_and(|rows| rows.len() != layers.len())
            || mixed.as_ref().is_some_and(|rows| {
                rows.len() != layers.len() || !mixed_c2.is_finite() || mixed_c2 < 0.0
            })
            || (analytic.is_some() && mixed.is_some())
            || cutoff_bounds
                .as_ref()
                .is_some_and(|values| values.len() != layers.len())
        {
            return Err(PyValueError::new_err(
                "invalid Ferrite electron layer stack",
            ));
        }
        let plasma = contiguous("radiative plasma and moments", &plasma)?;
        if plasma.len() != layers.len() {
            layer_tables(plasma, layers.len()).map_err(PyValueError::new_err)?;
        }
        let owned = layers
            .iter()
            .map(|(bounds, stopping, elastic, shell, brems)| {
                let flight = flight_tables(stopping, mu, elastic)?;
                let analytic_row = analytic.as_mut().and_then(Iterator::next);
                if analytic_row.as_ref().is_some_and(|row| row.is_empty())
                    || (analytic_row.is_some() && !elastic.is_empty())
                {
                    return Err(PyValueError::new_err(
                        "analytic elastic layers replace the ELSEPA elements",
                    ));
                }
                let elsepa = elastic
                    .iter()
                    .zip(flight.elements)
                    .map(|((_, _, cdf, pdf, guide), element)| {
                        use numpy::PyUntypedArrayMethods;
                        Ok(OwnedElastic::Elsepa {
                            energy: copy(element.log_energy)?,
                            rates: copy(element.log_rate)?,
                            cdf: copy(contiguous("elastic CDF", cdf)?)?,
                            pdf: copy(contiguous("elastic PDF", pdf)?)?,
                            guide: copy(contiguous("elastic guide", guide)?)?,
                            guide_width: guide.shape()[1],
                        })
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                let elastic = match analytic_row {
                    Some(row) => row
                        .into_iter()
                        .map(OwnedElastic::analytic)
                        .collect::<PyResult<_>>()?,
                    None => elsepa,
                };
                let mixed = mixed
                    .as_mut()
                    .and_then(Iterator::next)
                    .map(|row| OwnedMixed::copy(row, &elastic))
                    .transpose()?;
                Ok(OwnedLayer {
                    bounds: *bounds,
                    stopping: (copy(flight.stopping.0)?, copy(flight.stopping.1)?),
                    elastic,
                    shell: OwnedShell::copy(shell_model(shell)?)?,
                    brems: brems
                        .iter()
                        .map(|element| OwnedBrems::copy(brems_element(element)?))
                        .collect::<PyResult<_>>()?,
                    mixed,
                })
            })
            .collect::<PyResult<_>>()?;
        Ok(Self {
            layers: owned,
            interfaces,
            footprint,
            mu: copy(contiguous("elastic mu", mu)?)?,
            plasma: copy(plasma)?,
            rad_cutoff_ev,
            cutoff_bounds,
            mixed_c2,
        })
    }

    pub(crate) fn with_stack<R>(&self, run: impl FnOnce(&Stack<'_>) -> R) -> R {
        let moments = (self.plasma.len() != self.layers.len()).then(|| {
            layer_tables(&self.plasma, self.layers.len())
                .expect("radiative moment layout was checked before copying")
        });
        let layers: Vec<_> = self
            .layers
            .iter()
            .enumerate()
            .map(|(i, layer)| Layer {
                bounds: layer.bounds,
                elastic: layer
                    .elastic
                    .iter()
                    .map(|element| element.borrow(&self.mu))
                    .collect(),
                stopping: (&layer.stopping.0, &layer.stopping.1),
                cutoff_bound: self.cutoff_bounds.as_ref().map(|values| values[i]),
                shell: layer.shell.borrow(),
                radiative: Radiative {
                    elements: layer.brems.iter().map(OwnedBrems::borrow).collect(),
                    cutoff_ev: self.rad_cutoff_ev,
                    plasma_ev: self.plasma[i],
                    prepared_moments: moments.as_ref().map(|tables| &tables[i]),
                },
                mixed: layer.mixed.as_ref().map(|mixed| Mixed {
                    c2: self.mixed_c2,
                    limit: mixed.limit,
                    splits: mixed
                        .splits
                        .iter()
                        .zip(&layer.elastic)
                        .map(|([hard, first, second], element)| {
                            let OwnedElastic::Elsepa { energy, .. } = element else {
                                unreachable!("mixed splits were checked against ELSEPA elements");
                            };
                            Split::new(energy.len(), hard, first, second)
                                .expect("mixed split shapes were checked before copying")
                        })
                        .collect(),
                }),
            })
            .collect();
        run(&Stack {
            thickness: layers.last().expect("nonempty copied stack").bounds[1],
            layers: &layers,
            interfaces: &self.interfaces,
            footprint: self.footprint,
        })
    }
}
