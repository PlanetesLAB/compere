//! Autocorrelation analysis and convergence diagnostics on synthetic chains.
//!
//! Demonstrates `compere::autocorr` on an ensemble of AR(1) processes
//! $x_{t} = a x_{t-1} + \epsilon_{t}$ with $a = 0.9$, whose exact integrated
//! autocorrelation time is $\tau = (1 + a) / (1 - a) = 19$.

use ndarray::s;
use planetes_ext::types::RTensor;
use rand::RngExt;
use rand::SeedableRng;

use compere::Error;
use compere::autocorr::{function_1d, integrated_time};
use compere::{AutocorrOptions, SamplerRng};

fn generate_ar1_ensemble(
    seed: u64,
    nsteps: usize,
    nwalkers: usize,
    ndim: usize,
    a: f64,
) -> RTensor {
    let mut rng = SamplerRng::seed_from_u64(seed);
    let mut chain = RTensor::zeros((nsteps, nwalkers, ndim));
    for step in 1..nsteps {
        for walker in 0..nwalkers {
            for dim in 0..ndim {
                let noise = rng.random::<f64>() - 0.5;
                chain[(step, walker, dim)] = a * chain[(step - 1, walker, dim)] + noise;
            }
        }
    }
    chain
}

fn main() {
    let a = 0.9;
    let true_tau = (1.0 + a) / (1.0 - a);
    let nsteps = 50_000;
    let nwalkers = 16;
    let ndim = 2;

    println!(
        "Generating AR(1) ensemble (a = {a:.1}, exact tau = {true_tau:.1}): \
         ({nsteps}, {nwalkers}, {ndim})"
    );
    let chain = generate_ar1_ensemble(42, nsteps, nwalkers, ndim, a);

    // 1. Inspect the normalized autocorrelation function for a single walker.
    let single = chain.slice(s![.., 0, 0]);
    let acf = function_1d(single).expect("non-empty series");
    println!("\nSingle-walker autocorrelation function rho(k) vs exact a^k:");
    for lag in [0usize, 1, 5, 10, 20] {
        let exact = a.powi(i32::try_from(lag).expect("small lag"));
        println!(
            "  lag {lag:>2}: estimated = {:>7.4}, exact = {:>7.4}",
            acf[lag], exact
        );
    }

    // 2. Track integrated autocorrelation time convergence as chain length grows.
    println!("\nIntegrated autocorrelation time vs chain length (tol = 50):");
    let opts = AutocorrOptions::default();
    for &n in &[100usize, 500, 2_000, 10_000, 50_000] {
        let sub = chain.slice(s![..n, .., ..]);
        match integrated_time(sub, opts) {
            Ok(tau) => println!(
                "  N = {n:>6}: converged  tau = [{:.2}, {:.2}]",
                tau[0], tau[1]
            ),
            Err(Error::Autocorr(err)) => println!(
                "  N = {n:>6}: too short  tau = [{:.2}, {:.2}] (need N >= {:.0})",
                err.tau[0],
                err.tau[1],
                err.tol * err.tau[0].max(err.tau[1])
            ),
            Err(err) => panic!("unexpected error: {err}"),
        }
    }
}
