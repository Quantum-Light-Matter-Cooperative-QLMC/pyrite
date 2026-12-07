//! Owned inputs for the detached, one-lane compatibility launch.

use ferrite_transport::{
    electron::{BremsElement, ChannelTable, Layer, Radiative, Shell, Stack},
    elsepa::{Angles, Element},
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

struct OwnedElastic {
    energy: Vec<f64>,
    rates: Vec<f64>,
    cdf: Vec<f64>,
    pdf: Vec<f64>,
    guide: Vec<i32>,
    guide_width: usize,
}

impl OwnedElastic {
    fn borrow<'a>(&'a self, mu: &'a [f64]) -> Element<'a> {
        Element {
            log_energy: &self.energy,
            log_rate: &self.rates,
            angles: Angles::new(
                &self.energy,
                &self.cdf,
                &self.pdf,
                mu,
                &self.guide,
                self.guide_width,
            )
            .expect("elastic shapes were checked before copying"),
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
}

pub(crate) struct CopiedStack {
    layers: Vec<OwnedLayer>,
    interfaces: Vec<f64>,
    footprint: Option<[f64; 2]>,
    mu: Vec<f64>,
    plasma: Vec<f64>,
    rad_cutoff_ev: f64,
    cutoff_bounds: Option<Vec<f64>>,
}

impl CopiedStack {
    pub(crate) fn from_python(
        layers: &[LayerInputs<'_>],
        interfaces: Vec<f64>,
        footprint: Option<[f64; 2]>,
        mu: &FloatRow<'_>,
        (rad_cutoff_ev, plasma): (f64, FloatRow<'_>),
        cutoff_bounds: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        if layers.is_empty()
            || interfaces.len() + 1 != layers.len()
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
                let elastic = elastic
                    .iter()
                    .zip(flight.elements)
                    .map(|((_, _, cdf, pdf, guide), element)| {
                        use numpy::PyUntypedArrayMethods;
                        Ok(OwnedElastic {
                            energy: copy(element.log_energy)?,
                            rates: copy(element.log_rate)?,
                            cdf: copy(contiguous("elastic CDF", cdf)?)?,
                            pdf: copy(contiguous("elastic PDF", pdf)?)?,
                            guide: copy(contiguous("elastic guide", guide)?)?,
                            guide_width: guide.shape()[1],
                        })
                    })
                    .collect::<PyResult<_>>()?;
                Ok(OwnedLayer {
                    bounds: *bounds,
                    stopping: (copy(flight.stopping.0)?, copy(flight.stopping.1)?),
                    elastic,
                    shell: OwnedShell::copy(shell_model(shell)?)?,
                    brems: brems
                        .iter()
                        .map(|element| OwnedBrems::copy(brems_element(element)?))
                        .collect::<PyResult<_>>()?,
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
