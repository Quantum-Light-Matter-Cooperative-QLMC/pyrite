//! Partition per-electron buffers without sharing any writable slots.

use rayon::prelude::*;

use super::{
    Batch, CoreError, Counts, Groove, Kernel, PerElectronOutput, Schedule, Segments, Split, State,
    Straggling,
};

const BLOCK_SIZE: usize = 16;

/// Run ordered blocks on the shared process-wide pool capped by the requested
/// thread count (`pyrite_parallel::pool`).
pub(super) fn run(
    kernel: &Kernel<'_>,
    batch: Batch<'_>,
    threads: usize,
) -> Result<Option<Counts>, CoreError> {
    let Batch {
        schedule:
            Schedule::PerElectron {
                start,
                count,
                capacity,
                keys,
                mut out,
            },
        mut groove,
        mut split,
        mut state,
        mut segments,
        mut written,
        mut straggling,
        ..
    } = batch
    else {
        return Err(CoreError::UnsupportedAxes(
            "parallel transport requires per-electron streams",
        ));
    };
    if count <= BLOCK_SIZE {
        return kernel.run(Batch {
            schedule: Schedule::PerElectron {
                start,
                count,
                capacity,
                keys,
                out,
            },
            groove,
            split,
            state,
            segments,
            written,
            straggling,
            electron_base: 0,
        });
    }

    let ne = state.alive.len();
    state.check(ne)?;
    let end = start
        .checked_add(count)
        .filter(|&end| end <= ne)
        .ok_or(CoreError::Index("run electron range"))?;
    if keys.len() != ne || written.len() != count {
        return Err(CoreError::Index("batch keys or written segment counts"));
    }
    if out.segment_count.len() != count
        || out.exit_code.len() != count
        || out.vac_count.as_ref().is_some_and(|vac| vac.len() != count)
    {
        return Err(CoreError::Index("pe_out"));
    }
    if let Some(groove) = &groove {
        groove.check()?;
    }
    if let Some(split) = &split {
        split.check(ne)?;
    }
    let _ = state.take(start);
    if let Some(split) = &mut split {
        let _ = split.take(start);
    }
    if straggling.enabled {
        take(&mut straggling.loss, start);
    }

    let n_blocks = count.div_ceil(BLOCK_SIZE);
    // The shared process-wide pool cache of `pyrite-parallel`, at the same
    // worker count as before (`threads.min(n_blocks)`); a build failure maps
    // to `CoreError::ThreadPool` as the per-call pool did.
    let workers = threads.min(n_blocks);
    let pool = pyrite_parallel::pool_built(workers).map_err(CoreError::ThreadPool)?;
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(n_blocks)
        .map_err(CoreError::Allocation)?;
    for base in (start..end).step_by(BLOCK_SIZE) {
        let len = BLOCK_SIZE.min(end - base);
        blocks.push(Batch {
            schedule: Schedule::PerElectron {
                start: 0,
                count: len,
                capacity,
                keys: &keys[base..base + len],
                out: PerElectronOutput {
                    segment_count: take(&mut out.segment_count, len),
                    exit_code: take(&mut out.exit_code, len),
                    vac_count: out.vac_count.as_mut().map(|vac| take(vac, len)),
                },
            },
            groove: groove.as_mut().map(|groove| groove.take(len)),
            split: split.as_mut().map(|split| split.take(len)),
            state: state.take(len),
            segments: segments.take(len.saturating_mul(capacity)),
            written: take(&mut written, len),
            straggling: Straggling {
                loss: take(&mut straggling.loss, len),
                ..straggling
            },
            electron_base: base,
        });
    }

    let results: Vec<_> = match pool {
        Some(pool) => pool.install(|| {
            blocks
                .into_par_iter()
                .map(|block| kernel.run(block))
                .collect()
        }),
        // `workers <= 1` is unreachable here (`threads > 1` and
        // `n_blocks >= 2` at the call site); inline is bit-identical.
        None => blocks.into_iter().map(|block| kernel.run(block)).collect(),
    };
    for result in results {
        result?;
    }
    Ok(None)
}

// A short output column stays short in its block. The kernel reports the
// original bounds error when it attempts the first write past that column.
fn take<'a, T>(remaining: &mut &'a mut [T], len: usize) -> &'a mut [T] {
    let len = len.min(remaining.len());
    let (block, tail) = std::mem::take(remaining).split_at_mut(len);
    *remaining = tail;
    block
}

impl<'a> State<'a> {
    fn take(&mut self, len: usize) -> State<'a> {
        let (cutoff, rest) = self.cutoff.split_at(len);
        self.cutoff = rest;
        State {
            alive: take(&mut self.alive, len),
            clock: take(&mut self.clock, len),
            pos: take(&mut self.pos, len),
            dirs: take(&mut self.dirs, len),
            energy: take(&mut self.energy, len),
            cutoff,
        }
    }
}

impl<'a> Segments<'a> {
    fn take(&mut self, len: usize) -> Segments<'a> {
        Segments {
            dir: take(&mut self.dir, len),
            mid: take(&mut self.mid, len),
            len: take(&mut self.len, len),
            energy: take(&mut self.energy, len),
            t0: take(&mut self.t0, len),
            id: take(&mut self.id, len),
            layer: take(&mut self.layer, len),
            energy_end: take(&mut self.energy_end, len),
            t_end: take(&mut self.t_end, len),
            flight: take(&mut self.flight, len),
            substep: take(&mut self.substep, len),
            event: take(&mut self.event, len),
            hard_w: take(&mut self.hard_w, len),
            hard_ch: take(&mut self.hard_ch, len),
            hard_dir: take(&mut self.hard_dir, len),
            secondaries: self.secondaries,
            rad_k: take(&mut self.rad_k, len),
            rad_z: take(&mut self.rad_z, len),
        }
    }
}

impl<'a> Groove<'a> {
    fn take(&mut self, len: usize) -> Groove<'a> {
        let rows = len.saturating_mul(usize::try_from(self.max_vac).unwrap_or(0));
        Groove {
            vac_start: take(&mut self.vac_start, rows),
            vac_end: take(&mut self.vac_end, rows),
            vac_energy: take(&mut self.vac_energy, rows),
            vac_t0: take(&mut self.vac_t0, rows),
            vac_id: take(&mut self.vac_id, rows),
            ..*self
        }
    }
}

impl<'a> Split<'a> {
    fn take(&mut self, len: usize) -> Split<'a> {
        let rows = len.saturating_mul(usize::try_from(self.capacity).unwrap_or(0));
        let (keys, rest) = self.keys.split_at(len);
        self.keys = rest;
        Split {
            keys,
            count: take(&mut self.count, len),
            killed: take(&mut self.killed, len),
            pos: take(&mut self.pos, rows),
            dir: take(&mut self.dir, rows),
            energy: take(&mut self.energy, rows),
            time: take(&mut self.time, rows),
            weight: take(&mut self.weight, rows),
            flight: take(&mut self.flight, rows),
            ..*self
        }
    }
}
