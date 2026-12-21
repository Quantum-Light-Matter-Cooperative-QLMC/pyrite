//! Isolate the cost of ordering finite photon nodes. No cross sections or sampling.
use ferrite_transport::radiative::photon_nodes;
use std::{hint::black_box, time::Instant};

const GRID: [f64; 18] = [
    0., 0.004, 0.01, 0.02, 0.035, 0.06, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    0.95, 0.975, 1.,
];

fn stream(energy: f64, cutoff: f64, tips: [f64; 2]) -> impl Iterator<Item = f64> {
    let reduced = cutoff / energy;
    let mut extra = [tips[0], tips[1], reduced, 1.0];
    extra.sort_by(f64::total_cmp);
    let mut fixed = black_box(&GRID)[..GRID.len() - 1].iter().copied().peekable();
    let mut extra = extra.into_iter().peekable();
    let mut previous = None;
    std::iter::from_fn(move || loop {
        let x = match (fixed.peek(), extra.peek()) {
            (Some(a), Some(b)) if a <= b => fixed.next(),
            (_, Some(_)) => extra.next(),
            _ => fixed.next(),
        }?;
        if previous != Some(x) {
            previous = Some(x);
            return Some(if x == reduced { cutoff } else { x * energy });
        }
    })
}

fn main() {
    let inputs: Vec<_> = (0..4096)
        .map(|i| {
            let energy = 2000. + 298000. * i as f64 / 4095.;
            let tips = [[0.9999, 0.9999], [0.9999, 0.9998]][i % 2];
            let expected = photon_nodes(energy, 1000., 0, &GRID, &tips);
            assert!(stream(energy, 1000., tips)
                .map(f64::to_bits)
                .eq(expected.into_iter().map(f64::to_bits)));
            (energy, tips)
        })
        .collect();
    for round in 0..=9 {
        for index in 0..2 {
            let streaming = (round + index) % 2 == 1;
            let start = Instant::now();
            let mut sum = 0.;
            for _ in 0..16 {
                for &(energy, tips) in black_box(&inputs) {
                    sum += if streaming {
                        stream(energy, 1000., tips).sum::<f64>()
                    } else {
                        photon_nodes(energy, 1000., 0, &GRID, &tips).iter().sum::<f64>()
                    };
                }
            }
            let elapsed = start.elapsed().as_nanos();
            println!("{round} {streaming} {elapsed} {}", black_box(sum));
        }
    }
}
