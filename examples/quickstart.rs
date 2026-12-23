//! Quickstart example: sampling a 5-D anisotropic Gaussian with blobs.

use planetes_ext::types::{RMatrix, RVector};
use rand::RngExt;
use rand::SeedableRng;
use rand_distr::StandardNormal;

use compere::{AutocorrOptions, ChainQuery, EnsembleSampler, SampleOptions, SamplerRng};

fn main() {
    let ndim = 5;
    let nwalkers = 32;

    let mut rng = SamplerRng::seed_from_u64(42);
    let mean = RVector::from_shape_fn(ndim, |_| 2.0 * rng.random::<f64>() - 1.0);
    let ivar = RVector::from_shape_fn(ndim, |_| 1.0 / (0.1 + rng.random::<f64>()));

    let target = |x: &[f64]| {
        let mut chi2 = 0.0f64;
        for d in 0..ndim {
            let diff = x[d] - mean[d];
            chi2 += diff * diff * ivar[d];
        }
        let log_p = -0.5 * chi2;
        // Return log-prior (0) and chi^2 as per-walker blobs.
        (log_p, chi2)
    };

    let p0 = RMatrix::from_shape_fn((nwalkers, ndim), |_| rng.sample(StandardNormal));

    let mut sampler = EnsembleSampler::new(nwalkers, ndim, target)
        .expect("create sampler")
        .with_seed(1234);

    // Burn-in phase: discard chain after advancing state.
    let burn_state = sampler
        .run_mcmc(p0, 200, SampleOptions::default())
        .expect("burn-in");
    sampler.reset().expect("reset after burn-in");

    // Production run starting from the post-burn-in State.
    sampler
        .run_mcmc(burn_state, 4_000, SampleOptions::default())
        .expect("production run");

    let acc = sampler.acceptance_fraction().expect("acceptance fraction");
    let mean_acc = acc.mean().unwrap_or(f64::NAN);
    println!("Mean acceptance fraction: {mean_acc:.3}");

    let tau = sampler
        .get_autocorr_time(
            ChainQuery::default(),
            AutocorrOptions::default().with_quiet(true),
        )
        .expect("autocorr time");
    println!("Autocorrelation times:    {tau:.1}");

    let flat = sampler
        .get_chain_flat(ChainQuery::default().with_thin(15))
        .expect("flat chain");
    let blobs = sampler
        .get_blobs_flat(ChainQuery::default().with_thin(15))
        .expect("blobs")
        .expect("model emits blobs");

    #[allow(clippy::cast_precision_loss)]
    let mean_chi2 = blobs.iter().copied().sum::<f64>() / (blobs.len() as f64);
    println!("Mean blob chi^2:          {mean_chi2:.2} (expected ~{ndim}.0)\n");

    println!("Recovered parameter means and stds vs truth:");
    #[allow(clippy::cast_precision_loss)]
    let nsamp = flat.nrows() as f64;
    for d in 0..ndim {
        let col = flat.column(d);
        let est_mean = col.iter().copied().sum::<f64>() / nsamp;
        let est_var = col
            .iter()
            .map(|&v| (v - est_mean) * (v - est_mean))
            .sum::<f64>()
            / nsamp;
        let true_std = (1.0 / ivar[d]).sqrt();
        println!(
            "  dim {d}: mean = {:>7.3} (true {:>7.3}), std = {:>6.3} (true {:>6.3})",
            est_mean,
            mean[d],
            est_var.sqrt(),
            true_std
        );
    }
}
