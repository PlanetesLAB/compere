//! Parallel sampling with `RayonPool` vs `Serial` execution.
//!
//! Verifies that serial and parallel chains are bit-for-bit identical for a
//! deterministic target function while measuring parallel speedup.

use std::time::Instant;

use planetes_ext::types::RMatrix;
use rand::RngExt;
use rand::SeedableRng;
use rand_distr::StandardNormal;

#[cfg(feature = "rayon")]
use compere::RayonPool;
use compere::{ChainQuery, EnsembleSampler, SampleOptions, SamplerRng};

fn expensive_log_prob(theta: &[f64]) -> f64 {
    // Artificial deterministic workload per walker evaluation.
    let mut acc = 0.0f64;
    for k in 0..2_000u32 {
        let s = f64::from(k) * 1e-4;
        acc += (theta[0] + s).sin().powi(2) * 1e-12;
    }
    -0.5 * theta.iter().map(|v| v * v).sum::<f64>() + acc
}

fn main() {
    let nwalkers = 32;
    let ndim = 4;
    let nsteps = 150;

    let mut init_rng = SamplerRng::seed_from_u64(42);
    let p0 = RMatrix::from_shape_fn((nwalkers, ndim), |_| init_rng.sample(StandardNormal));

    let t0 = Instant::now();
    let mut serial = EnsembleSampler::new(nwalkers, ndim, expensive_log_prob)
        .expect("serial sampler")
        .with_seed(99);
    serial
        .run_mcmc(p0.clone(), nsteps, SampleOptions::default())
        .expect("serial run");
    let serial_dt = t0.elapsed();
    let serial_chain = serial
        .get_chain(ChainQuery::default())
        .expect("serial chain");
    println!("Serial:    {serial_dt:.2?}");

    #[cfg(feature = "rayon")]
    {
        let t1 = Instant::now();
        let mut parallel = EnsembleSampler::new(nwalkers, ndim, expensive_log_prob)
            .expect("parallel sampler")
            .with_seed(99)
            .with_executor(RayonPool::global());
        parallel
            .run_mcmc(p0, nsteps, SampleOptions::default())
            .expect("parallel run");
        let parallel_dt = t1.elapsed();
        let parallel_chain = parallel
            .get_chain(ChainQuery::default())
            .expect("parallel chain");

        println!("RayonPool: {parallel_dt:.2?}");
        println!(
            "Speedup:   {:.2}x",
            serial_dt.as_secs_f64() / parallel_dt.as_secs_f64()
        );
        assert_eq!(serial_chain, parallel_chain);
        println!("Chains match bit-for-bit.");
    }

    #[cfg(not(feature = "rayon"))]
    {
        let _ = serial_chain;
        println!("Rebuild with `--features rayon` (default) to benchmark RayonPool.");
    }
}
