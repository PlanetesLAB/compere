//! Saving chains incrementally to HDF5 and monitoring autocorrelation time.

use std::path::Path;

use planetes_ext::types::RMatrix;
use rand::RngExt;
use rand::SeedableRng;
use rand_distr::StandardNormal;

use compere::Backend;
use compere::{
    AutocorrOptions, ChainQuery, EnsembleSampler, HDFBackend, SampleOptions, SamplerRng,
    TempHDFBackend,
};

fn log_prob(theta: &[f64]) -> (f64, f64) {
    let log_prior = -0.5
        * theta
            .iter()
            .map(|&t| (t - 1.0).powi(2) / 100.0)
            .sum::<f64>();
    let lp = -0.5 * theta.iter().map(|&t| t * t).sum::<f64>() + log_prior;
    (lp, log_prior)
}

fn log_prob_second_prior(theta: &[f64]) -> (f64, f64) {
    let log_prior = -0.5
        * theta
            .iter()
            .map(|&t| (t - 2.0).powi(2) / 100.0)
            .sum::<f64>();
    let lp = -0.5 * theta.iter().map(|&t| t * t).sum::<f64>() + log_prior;
    (lp, log_prior)
}

fn inspect_saved_chain(path: &Path) {
    let reader = HDFBackend::<f64>::new(path).with_read_only(true);
    let tau = reader
        .get_autocorr_time(ChainQuery::default(), AutocorrOptions::default())
        .expect("final autocorr time");
    let max_tau = tau.iter().copied().fold(0.0_f64, f64::max);
    let min_tau = tau.iter().copied().fold(f64::INFINITY, f64::min);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let burnin = (2.0 * max_tau) as usize;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let thin = ((0.5 * min_tau) as usize).max(1);

    let query = ChainQuery::default().with_discard(burnin).with_thin(thin);
    let flat_chain = reader.get_chain_flat(query).expect("flat chain");
    let log_prob_samples = reader.get_log_prob_flat(query).expect("flat log_prob");
    let log_prior_samples = reader
        .get_blobs_flat(query)
        .expect("flat blobs")
        .expect("blobs present");

    println!("burn-in: {burnin}");
    println!("thin: {thin}");
    println!("flat chain shape: {:?}", flat_chain.dim());
    println!("flat log_prob len: {}", log_prob_samples.len());
    println!("flat log_prior len: {}", log_prior_samples.len());
}

fn main() {
    let nwalkers = 32;
    let ndim = 5;
    let max_n = 100_000;

    let mut init_rng = SamplerRng::seed_from_u64(42);
    let coords = RMatrix::from_shape_fn((nwalkers, ndim), |_| {
        init_rng.sample::<f64, _>(StandardNormal)
    });

    // Keep the temporary HDF5 backend alive until the end of `main` so we can
    // inspect, resume, and append a second named group to the same file.
    let mut sampler = EnsembleSampler::new(nwalkers, ndim, log_prob)
        .expect("create sampler")
        .with_backend(TempHDFBackend::new())
        .expect("attach HDF5 backend")
        .with_seed(42);
    let path = sampler.backend().filename().to_path_buf();

    let mut old_tau = vec![f64::INFINITY; ndim];
    let mut iter = sampler
        .sample(
            coords,
            SampleOptions::default().with_iterations(Some(max_n)),
        )
        .expect("start sampling");

    while let Some(step) = iter.next() {
        let _state = step.expect("sampling step");
        let n = iter.sampler().iteration();
        if n % 100 != 0 {
            continue;
        }

        let tau = iter
            .sampler()
            .get_autocorr_time(
                ChainQuery::default(),
                AutocorrOptions::default().with_tol(0.0),
            )
            .expect("estimate autocorr time");
        let mean_tau = tau.mean().unwrap_or(f64::NAN);
        if n % 1_000 == 0 {
            println!("step {n:>6}: mean tau = {mean_tau:.2}");
        }

        #[allow(clippy::cast_precision_loss)]
        let n_f64 = n as f64;
        let converged = tau
            .iter()
            .zip(old_tau.iter())
            .all(|(&t, &old)| t * 100.0 < n_f64 && (old - t).abs() / t < 0.01);
        if converged {
            println!("Converged at step {n} (mean tau = {mean_tau:.2})");
            break;
        }
        old_tau.copy_from_slice(tau.as_slice().expect("contiguous tau"));
    }
    drop(iter);

    // Inspect the saved file independently via a read-only HDFBackend.
    inspect_saved_chain(&path);

    // Resume from the last saved step without resetting the backend.
    let resume_backend = HDFBackend::<f64>::new(&path);
    println!("Initial size before resume: {}", resume_backend.iteration());
    let mut resumed = EnsembleSampler::new(nwalkers, ndim, log_prob)
        .expect("create resumed sampler")
        .with_backend(resume_backend)
        .expect("reopen HDF5 backend");
    resumed
        .resume_mcmc(100, SampleOptions::default())
        .expect("resume MCMC");
    println!("Final size after resume: {}", resumed.iteration());

    // Store a second independent run inside the same HDF5 file under a new group.
    let coords2 = RMatrix::from_shape_fn((nwalkers, ndim), |_| {
        init_rng.sample::<f64, _>(StandardNormal)
    });
    let second_backend = HDFBackend::<f64>::new(&path).with_name("mcmc_second_prior");
    let mut sampler2 = EnsembleSampler::new(nwalkers, ndim, log_prob_second_prior)
        .expect("create second sampler")
        .with_backend(second_backend)
        .expect("attach second group")
        .with_seed(99);
    sampler2
        .run_mcmc(coords2, 500, SampleOptions::default())
        .expect("run second chain");

    println!(
        "Groups in HDF5 file: {:?} ({} steps), {:?} ({} steps)",
        resumed.backend().name(),
        resumed.iteration(),
        sampler2.backend().name(),
        sampler2.iteration(),
    );
}
