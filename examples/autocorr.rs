//! Autocorrelation analysis and convergence diagnostics.
//!
//! Part 1 demonstrates `compere::autocorr` on a synthetic AR(1) ensemble
//! $x_{t} = a x_{t-1} + \epsilon_{t}$ ($a = 0.9$, exact $\tau = 19$).
//! Part 2 runs `EnsembleSampler` on a correlated 3-D Gaussian and checks
//! convergence via `EnsembleSampler::get_autocorr_time`.

use ndarray::s;
use planetes_ext::types::{RMatrix, RTensor};
use rand::RngExt;
use rand::SeedableRng;
use rand_distr::StandardNormal;

use compere::Error;
use compere::autocorr::{function_1d, integrated_time};
use compere::{AutocorrOptions, ChainQuery, EnsembleSampler, SampleOptions, SamplerRng};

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
        "Part 1 — AR(1) ensemble (a = {a:.1}, exact tau = {true_tau:.1}): \
         ({nsteps}, {nwalkers}, {ndim})"
    );
    let chain = generate_ar1_ensemble(42, nsteps, nwalkers, ndim, a);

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

    println!("\nPart 2 — EnsembleSampler on a 3-D Gaussian (32 walkers, 3000 steps):");
    let mut rng = SamplerRng::seed_from_u64(7);
    let p0 = RMatrix::from_shape_fn((32, 3), |_| rng.sample(StandardNormal));
    let mut sampler = EnsembleSampler::new(32, 3, |x: &[f64]| {
        -0.5 * (x[0] * x[0] + (x[1] - 0.5 * x[0]).powi(2) + x[2] * x[2])
    })
    .expect("create sampler")
    .with_seed(7);

    sampler
        .run_mcmc(p0, 3_000, SampleOptions::default())
        .expect("run sampler");
    let tau = sampler
        .get_autocorr_time(ChainQuery::default().with_discard(200), opts)
        .expect("converged 3-D Gaussian chain");
    println!(
        "  Converged tau = [{:.1}, {:.1}, {:.1}]",
        tau[0], tau[1], tau[2]
    );
}
