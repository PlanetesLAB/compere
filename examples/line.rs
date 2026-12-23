//! Fitting a linear model $y = m x + b$ with underestimated fractional variance.

use planetes_ext::types::{RMatrix, RVector};
use rand::RngExt;
use rand::SeedableRng;
use rand_distr::StandardNormal;

use compere::{ChainQuery, EnsembleSampler, SampleOptions, SamplerRng};

fn quantile(sorted: &[f64], q: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let pos = q * ((sorted.len() - 1) as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    #[allow(clippy::cast_precision_loss)]
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn main() {
    let m_true = -0.9594;
    let b_true = 4.294;
    let f_true = 0.534;
    let n_data = 50;

    let mut rng = SamplerRng::seed_from_u64(123);
    let mut xs: Vec<f64> = (0..n_data).map(|_| 10.0 * rng.random::<f64>()).collect();
    xs.sort_by(f64::total_cmp);
    let x = RVector::from_vec(xs);
    let yerr = RVector::from_shape_fn(n_data, |_| 0.1 + 0.5 * rng.random::<f64>());

    let mut y = RVector::zeros(n_data);
    for i in 0..n_data {
        let model = m_true * x[i] + b_true;
        let noise_model = f_true * model.abs() * rng.sample::<f64, _>(StandardNormal);
        let noise_obs = yerr[i] * rng.sample::<f64, _>(StandardNormal);
        y[i] = model + noise_model + noise_obs;
    }

    let log_probability = |theta: &[f64]| {
        let (m, b, log_f) = (theta[0], theta[1], theta[2]);
        if !(-5.0..0.5).contains(&m) || !(0.0..10.0).contains(&b) || !(-10.0..1.0).contains(&log_f)
        {
            return f64::NEG_INFINITY;
        }
        let f2 = (2.0 * log_f).exp();
        let mut lp = 0.0f64;
        for i in 0..n_data {
            let model = m * x[i] + b;
            let sigma2 = yerr[i] * yerr[i] + model * model * f2;
            let resid = y[i] - model;
            lp += -0.5 * (resid * resid / sigma2 + sigma2.ln());
        }
        lp
    };

    let nwalkers = 32;
    let ndim = 3;
    let init_center = [m_true, b_true, f_true.ln()];
    let p0 = RMatrix::from_shape_fn((nwalkers, ndim), |(_, d)| {
        init_center[d] + 1e-4 * rng.sample::<f64, _>(StandardNormal)
    });

    let mut sampler = EnsembleSampler::new(nwalkers, ndim, log_probability)
        .expect("create sampler")
        .with_seed(42);
    sampler
        .run_mcmc(p0, 3_000, SampleOptions::default())
        .expect("run MCMC");

    let flat = sampler
        .get_chain_flat(ChainQuery::default().with_discard(300).with_thin(15))
        .expect("flat chain");

    let names = ["m", "b", "ln(f)"];
    let truths = [m_true, b_true, f_true.ln()];

    println!(
        "Posterior 16th / 50th / 84th percentiles ({} flattened samples):",
        flat.nrows()
    );
    for (d, (&name, &truth)) in names.iter().zip(truths.iter()).enumerate() {
        let mut vals: Vec<f64> = flat.column(d).iter().copied().collect();
        vals.sort_by(f64::total_cmp);
        let q16 = quantile(&vals, 0.16);
        let q50 = quantile(&vals, 0.50);
        let q84 = quantile(&vals, 0.84);
        println!(
            "  {name:>5} = {:>7.3} (+{:.3} / -{:.3})   [true = {:>7.3}]",
            q50,
            q84 - q50,
            q50 - q16,
            truth
        );
    }
}
