use std::{env, error::Error, fs, mem::size_of, path::Path, time::Instant};

use cubecl::{cuda::CudaRuntime, future::block_on, prelude::*, server::Handle};

const WORKGROUP: u32 = 128;
const WARMUPS: usize = 5;
const REPEATS: usize = 25;

// Ferrite formation_parts plus the existing PyRITE formation_argument and cutoff.
// Validation: coherent-formation-absorption
#[cube(launch_unchecked)]
fn formation_profile(
    grid: &Array<f64>,
    pieces: &Array<f64>,
    output: &mut Array<f64>,
    bins: usize,
    cutoff: f64,
    #[comptime] windowed: bool,
) {
    let index = ABSOLUTE_POS as usize;
    if index >= output.len() / 2 {
        terminate!();
    }
    let bin = index % bins;
    let row = index / bins;
    let rows = pieces.len() / 6;
    let v =
        pieces[rows + row] * (grid[bin] - pieces[row]) - pieces[2 * rows + row] * grid[bins + bin];

    let mut re = 0.0f64;
    let mut im = 0.0f64;
    if !windowed || v.abs() <= cutoff {
        let apb = pieces[3 * rows + row];
        let bma = pieces[4 * rows + row];
        let q = pieces[5 * rows + row];
        let w2 = q * q + v * v;
        if w2 < 1.0e-6f64 {
            let half = 0.5f64 * apb;
            re = half * (1.0f64 - q * q / 3.0f64 - v * v / 6.0f64);
            im = -half * q * v / 3.0f64;
        } else {
            let safe = 2.0f64 * w2;
            let sv = v.sin();
            let cv = v.cos();
            re = (v * apb * sv - q * bma * cv) / safe;
            im = -(v * bma * cv + q * apb * sv) / safe;
        }
    }
    output[2 * index] = re;
    output[2 * index + 1] = im;
}

type Client = ComputeClient<CudaRuntime>;

struct Workload {
    grid: Vec<u8>,
    pieces: Vec<u8>,
    bins: usize,
    cells: u32,
    cutoff: Option<f64>,
}

impl Workload {
    fn read(input: &Path, bins: usize, cutoff: Option<f64>) -> Result<Self, Box<dyn Error>> {
        let bytes = fs::read(input)?;
        let grid_bytes = bins
            .checked_mul(2 * size_of::<f64>())
            .ok_or("grid size overflow")?;
        if bins == 0 || bytes.len() <= grid_bytes {
            return Err("expected two grid columns followed by six piece columns".into());
        }
        let (grid, pieces) = bytes.split_at(grid_bytes);
        let piece_bytes = 6 * size_of::<f64>();
        if pieces.len() % piece_bytes != 0 {
            return Err("expected six float64 values per piece".into());
        }
        let cells = (pieces.len() / piece_bytes)
            .checked_mul(bins)
            .ok_or("output size overflow")?;
        // Keep the interleaved output indices and padded launch within u32.
        let cells = u32::try_from(cells)
            .ok()
            .filter(|&n| n <= u32::MAX / 2)
            .ok_or("grid too large for the pilot kernel")?;
        Ok(Self {
            grid: grid.to_vec(),
            pieces: pieces.to_vec(),
            bins,
            cells,
            cutoff,
        })
    }

    fn upload(&self, client: &Client) -> (Handle, Handle, Handle) {
        (
            client.create_from_slice(&self.grid),
            client.create_from_slice(&self.pieces),
            client.empty(self.cells as usize * 2 * size_of::<f64>()),
        )
    }

    fn launch(&self, client: &Client, buffers: &(Handle, Handle, Handle)) {
        let (grid, pieces, output) = buffers;
        // The buffers have the lengths described by the arguments. Each valid
        // index writes its own pair and the kernel returns for padded indices.
        unsafe {
            formation_profile::launch_unchecked(
                client,
                CubeCount::Static(self.cells.div_ceil(WORKGROUP), 1, 1),
                CubeDim::new_1d(WORKGROUP),
                ArrayArg::from_raw_parts(grid.clone(), self.grid.len() / size_of::<f64>()),
                ArrayArg::from_raw_parts(pieces.clone(), self.pieces.len() / size_of::<f64>()),
                ArrayArg::from_raw_parts(output.clone(), self.cells as usize * 2),
                self.bins,
                self.cutoff.unwrap_or(0.0),
                self.cutoff.is_some(),
            );
        }
    }
}

fn sample(mut measure: impl FnMut(), name: &str) {
    let mut samples = Vec::with_capacity(REPEATS);
    for index in 0..(WARMUPS + REPEATS) {
        let start = Instant::now();
        measure();
        if index >= WARMUPS {
            samples.push(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    println!("{name} {samples:?}");
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    let [_, input, output, bins, cutoff] = args.as_slice() else {
        return Err("usage: ferrite-gpu-pilot INPUT OUTPUT BIN_COUNT CUTOFF|none".into());
    };
    let cutoff = if cutoff == "none" {
        None
    } else {
        Some(cutoff.parse::<f64>()?)
    };
    let workload = Workload::read(Path::new(input), bins.parse()?, cutoff)?;
    let client = CudaRuntime::client(&Default::default());
    {
        let buffers = workload.upload(&client);
        block_on(client.sync())?;
        sample(
            || {
                workload.launch(&client, &buffers);
                block_on(client.sync()).expect("resident synchronization failed");
            },
            "resident",
        );
        fs::write(output, &*client.read_one(buffers.2)?)?;
    }
    sample(
        || {
            let buffers = workload.upload(&client);
            workload.launch(&client, &buffers);
            drop(client.read_one(buffers.2).expect("host readback failed"));
        },
        "host",
    );
    Ok(())
}
