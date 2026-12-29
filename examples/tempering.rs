//! Tempered ensemble sampling of a bimodal 2D posterior with thermodynamic
//! integration log-evidence estimation.

use std::f64::consts::TAU;

use planetes_ext::types::RTensor;
use rand::RngExt;
use rand::SeedableRng;

use compere::make_ladder;
use compere::{AutocorrOptions, ChainQuery, SampleOptions, SamplerRng, TemperedSampler};

fn log_sum_exp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn bimodal_log_likelihood(theta: &[f64]) -> f64 {
    let sigma = 0.5_f64;
    let inv_2var = 0.5 / (sigma * sigma);
    let log_norm = -(TAU * sigma * sigma).ln() - 2.0_f64.ln();

    let d1 = (theta[0] + 4.0).powi(2) + (theta[1] + 4.0).powi(2);
    let d2 = (theta[0] - 4.0).powi(2) + (theta[1] - 4.0).powi(2);
    log_norm + log_sum_exp(-d1 * inv_2var, -d2 * inv_2var)
}

fn box_log_prior(theta: &[f64]) -> f64 {
    if theta.iter().all(|&v| (-10.0..=10.0).contains(&v)) {
        0.0
    } else {
        f64::NEG_INFINITY
    }
}

fn main() {
    let ntemps = 16;
    let nwalkers = 32;
    let ndim = 2;
    let nsteps = 1_500;
    let discard = 400;

    let betas = make_ladder(ndim, Some(ntemps), Some(1_000.0)).expect("temperature ladder");

    let mut init_rng = SamplerRng::seed_from_u64(42);
    let p0 = RTensor::from_shape_fn((ntemps, nwalkers, ndim), |_| {
        init_rng.random_range(-9.5..9.5)
    });

    let mut sampler = TemperedSampler::new(
        nwalkers,
        ndim,
        bimodal_log_likelihood,
        box_log_prior,
        betas.view(),
    )
    .expect("create tempered sampler")
    .with_adaptive(true)
    .with_seed(1234);

    let last = sampler
        .run_mcmc(p0, nsteps, SampleOptions::default())
        .expect("run tempered MCMC");

    let flat_cold = sampler
        .get_cold_chain_flat(ChainQuery::default().with_discard(discard))
        .expect("cold chain");
    let pos_mode = flat_cold
        .rows()
        .into_iter()
        .filter(|r| r[0] > 0.0 && r[1] > 0.0)
        .count();
    let neg_mode = flat_cold
        .rows()
        .into_iter()
        .filter(|r| r[0] < 0.0 && r[1] < 0.0)
        .count();
    #[allow(clippy::cast_precision_loss)]
    let total = flat_cold.nrows() as f64;

    let (log_z, dlog_z) = sampler
        .log_evidence_estimate(discard)
        .expect("log evidence estimate");
    let exact_log_z = -(400.0_f64).ln();

    let jump_mean = sampler
        .jump_acceptance_fraction()
        .expect("jump acc")
        .mean()
        .unwrap_or(f64::NAN);
    let swap_mean = sampler
        .swap_acceptance_fraction()
        .expect("swap acc")
        .mean()
        .unwrap_or(f64::NAN);
    let cold_tau = sampler
        .get_cold_autocorr_time(
            ChainQuery::default().with_discard(discard),
            AutocorrOptions::default().with_tol(0.0),
        )
        .expect("cold autocorr time");

    println!("Mean jump acceptance fraction: {jump_mean:.3}");
    println!("Mean swap acceptance fraction: {swap_mean:.3}");
    #[allow(clippy::cast_precision_loss)]
    {
        println!(
            "Cold-chain mode occupancy: (+4,+4) = {:.1}%, (-4,-4) = {:.1}%",
            100.0 * (pos_mode as f64) / total,
            100.0 * (neg_mode as f64) / total,
        );
    }
    println!(
        "Cold-chain autocorr time: [{:.1}, {:.1}]",
        cold_tau[0], cold_tau[1]
    );
    println!("Final inverse temperatures: {:?}", last.betas.to_vec());
    println!("Thermodynamic log Z: {log_z:.3} +/- {dlog_z:.3}  (exact = {exact_log_z:.3})");
}
