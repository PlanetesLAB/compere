//! Comparing proposal moves on a bimodal 1-D Gaussian mixture target.
//!
//! Compares the default `StretchMove` against a weighted mixture of
//! `DEMove` (80%) and `DESnookerMove` (20%) on two well-separated modes.

use planetes_ext::types::RMatrix;
use rand::RngExt;
use rand::SeedableRng;
use rand_distr::StandardNormal;

use compere::{
    AutocorrOptions, ChainQuery, DEMove, DESnookerMove, EnsembleSampler, MoveSchedule,
    SampleOptions, SamplerRng, StretchMove,
};

fn bimodal_log_prob(x: &[f64]) -> f64 {
    let a = -0.5 * (x[0] + 4.0).powi(2) / 0.25;
    let b = -0.5 * (x[0] - 4.0).powi(2) / 0.25;
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn summarize(label: &str, moves: MoveSchedule) {
    let nwalkers = 32;
    let nsteps = 4_000;
    let mut init_rng = SamplerRng::seed_from_u64(42);
    // Start 75% of walkers near -4 and 25% near +4 so mode-hopping is required
    // to recover the true 50/50 mixture weights.
    let p0 = RMatrix::from_shape_fn((nwalkers, 1), |(w, _)| {
        let center = if w % 4 == 0 { 4.0 } else { -4.0 };
        center + 0.2 * init_rng.sample::<f64, _>(StandardNormal)
    });

    let mut sampler = EnsembleSampler::new(nwalkers, 1, bimodal_log_prob)
        .expect("create sampler")
        .with_moves(moves)
        .with_seed(1234);
    sampler
        .run_mcmc(p0, nsteps, SampleOptions::default())
        .expect("run MCMC");

    let acc = sampler
        .acceptance_fraction()
        .expect("acceptance")
        .mean()
        .unwrap_or(f64::NAN);
    let tau = sampler
        .get_autocorr_time(
            ChainQuery::default().with_discard(400),
            AutocorrOptions::default().with_quiet(true),
        )
        .expect("tau")[0];
    let flat = sampler
        .get_chain_flat(ChainQuery::default().with_discard(400))
        .expect("flat chain");
    #[allow(clippy::cast_precision_loss)]
    let pos_frac = flat.column(0).iter().filter(|&&v| v > 0.0).count() as f64 / flat.nrows() as f64;

    println!(
        "{label:<28} acc = {acc:.3}, tau = {tau:>6.1}, P(x > 0) = {pos_frac:.3} (expected 0.500)"
    );
}

fn main() {
    println!("Bimodal mixture N(-4, 0.25) + N(+4, 0.25) with 32 walkers, 4000 steps:\n");

    summarize("StretchMove (default)", StretchMove::default().into());

    let de_mix = MoveSchedule::builder()
        .add(DEMove::default(), 0.8)
        .add(DESnookerMove::default(), 0.2)
        .build()
        .expect("valid move mixture");
    summarize("0.8 DEMove + 0.2 DESnooker", de_mix);
}
