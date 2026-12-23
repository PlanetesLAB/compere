//! Statistical integration tests ported from `emcee/tests/integration/`.

use planetes_ext::types::{RMatrix, RVector};
use rand::RngExt;
use rand::SeedableRng;
use rand_distr::StandardNormal;

use compere::Move;
use compere::{AutocorrOptions, ChainQuery, EnsembleSampler, SampleOptions, SamplerRng};
use compere::{DEMove, DESnookerMove, GaussianMove, KDEMove, RedBlueConfig, StretchMove, WalkMove};
use compere::{Error, GaussianCov, GaussianMode};

fn normal_log_prob(params: &[f64]) -> f64 {
    -0.5 * params.iter().map(|v| v * v).sum::<f64>()
}

fn normal_log_prob_blobs(params: &[f64]) -> (f64, Vec<f64>) {
    (normal_log_prob(params), params.to_vec())
}

fn uniform_log_prob(params: &[f64]) -> f64 {
    if params.iter().any(|&v| !(0.0..=1.0).contains(&v)) {
        f64::NEG_INFINITY
    } else {
        0.0
    }
}

fn check_normal<M: Move + 'static>(
    proposal: M,
    ndim: usize,
    nwalkers: usize,
    nsteps: usize,
    seed: u64,
    with_blobs: bool,
) {
    let mut init_rng = SamplerRng::seed_from_u64(seed);
    let coords = RMatrix::from_shape_fn((nwalkers, ndim), |_| init_rng.sample(StandardNormal));

    let (acc, samps) = if with_blobs {
        let mut sampler = EnsembleSampler::new(nwalkers, ndim, normal_log_prob_blobs)
            .unwrap()
            .with_moves(proposal)
            .with_seed(seed + 1);
        sampler
            .run_mcmc(coords, nsteps, SampleOptions::default())
            .unwrap();
        let blobs = sampler
            .get_blobs(ChainQuery::default())
            .unwrap()
            .expect("blobs stored");
        assert_eq!(blobs.dim(), (nsteps, nwalkers));
        (
            sampler.acceptance_fraction().unwrap(),
            sampler.get_chain_flat(ChainQuery::default()).unwrap(),
        )
    } else {
        let mut sampler = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
            .unwrap()
            .with_moves(proposal)
            .with_seed(seed + 1);
        sampler
            .run_mcmc(coords, nsteps, SampleOptions::default())
            .unwrap();
        assert!(sampler.get_blobs(ChainQuery::default()).unwrap().is_none());
        (
            sampler.acceptance_fraction().unwrap(),
            sampler.get_chain_flat(ChainQuery::default()).unwrap(),
        )
    };

    assert!(
        acc.iter().all(|&a| a > 0.1 && a < 0.9),
        "invalid acceptance fraction: {acc:?}"
    );

    #[allow(clippy::cast_precision_loss)]
    let n = samps.nrows() as f64;
    for d in 0..ndim {
        let col = samps.column(d);
        let mean = col.iter().copied().sum::<f64>() / n;
        let var = col.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let std = var.sqrt();
        assert!(mean.abs() < 0.08, "dim {d}: mean={mean} out of tolerance");
        assert!(
            (std - 1.0).abs() < 0.05,
            "dim {d}: std={std} out of tolerance"
        );
    }
}

fn check_uniform<M: Move + 'static>(proposal: M, nwalkers: usize, nsteps: usize, seed: u64) {
    let mut init_rng = SamplerRng::seed_from_u64(seed);
    let coords = RMatrix::from_shape_fn((nwalkers, 1), |_| init_rng.random::<f64>());

    let mut sampler = EnsembleSampler::new(nwalkers, 1, uniform_log_prob)
        .unwrap()
        .with_moves(proposal)
        .with_seed(seed + 1);
    sampler
        .run_mcmc(coords, nsteps, SampleOptions::default())
        .unwrap();

    let acc = sampler.acceptance_fraction().unwrap();
    assert!(
        acc.iter().all(|&a| a > 0.1 && a < 0.9),
        "invalid acceptance fraction on uniform target: {acc:?}"
    );

    let samps = sampler.get_chain_flat(ChainQuery::default()).unwrap();
    #[allow(clippy::cast_precision_loss)]
    let n = samps.nrows() as f64;
    let mean = samps.column(0).iter().copied().sum::<f64>() / n;
    let var = samps
        .column(0)
        .iter()
        .map(|&v| (v - mean) * (v - mean))
        .sum::<f64>()
        / n;
    assert!((mean - 0.5).abs() < 0.05, "uniform mean={mean}");
    assert!((var - 1.0 / 12.0).abs() < 0.02, "uniform var={var}");
}

#[test]
fn stretch_normal_uniform_blobs_and_nsplits() {
    check_normal(StretchMove::default(), 1, 32, 2000, 1234, false);
    check_normal(StretchMove::default(), 1, 32, 2000, 1234, true);
    check_uniform(StretchMove::default(), 32, 2000, 1234);
    check_normal(
        StretchMove::default().with_config(RedBlueConfig::new().with_nsplits(5)),
        1,
        32,
        2000,
        1234,
        false,
    );
    check_normal(
        StretchMove::default().with_config(RedBlueConfig::new().with_randomize_split(true)),
        1,
        32,
        2000,
        1234,
        false,
    );
}

#[test]
fn de_normal_fixed_gamma_and_uniform() {
    check_normal(DEMove::default(), 1, 32, 2000, 1234, false);
    check_normal(DEMove::new(1e-5, Some(1.0)), 1, 32, 2000, 1234, false);
    check_uniform(DEMove::default(), 32, 2000, 1234);
}

#[test]
fn de_snooker_normal_and_uniform() {
    check_normal(DESnookerMove::default(), 1, 32, 4000, 1234, false);
    check_uniform(DESnookerMove::default(), 32, 2000, 1234);
}

#[test]
fn walk_normal_and_uniform() {
    check_normal(WalkMove::new(Some(3)), 1, 32, 2000, 1234, false);
    check_uniform(WalkMove::new(Some(3)), 32, 2000, 1234);
}

#[test]
fn kde_normal_uniform_and_nsplits() {
    check_normal(KDEMove::default(), 1, 32, 1500, 1234, false);
    check_uniform(KDEMove::default(), 32, 1500, 1234);
    check_normal(
        KDEMove::default().with_config(RedBlueConfig::new().with_nsplits(5)),
        1,
        32,
        1500,
        1234,
        false,
    );
}

#[test]
fn gaussian_1d_and_nd_modes_and_factors() {
    for &factor in &[None, Some(2.0), Some(5.0)] {
        let mv =
            GaussianMove::new(GaussianCov::Isotropic(0.5), GaussianMode::Vector, factor).unwrap();
        check_normal(mv, 1, 32, 2000, 1234, false);

        let mv_u =
            GaussianMove::new(GaussianCov::Isotropic(0.5), GaussianMode::Vector, factor).unwrap();
        check_uniform(mv_u, 32, 2000, 1234);
    }

    let ndim = 3;
    for &mode in &[
        GaussianMode::Vector,
        GaussianMode::Random,
        GaussianMode::Sequential,
    ] {
        let iso = GaussianMove::new(GaussianCov::Isotropic(0.5), mode, Some(2.0)).unwrap();
        check_normal(iso, ndim, 32, 5000, 1234, false);

        let diag = GaussianMove::new(
            GaussianCov::Diagonal(RVector::from_elem(ndim, 0.5)),
            mode,
            None,
        )
        .unwrap();
        check_normal(diag, ndim, 32, 5000, 1234, false);

        // Wrong diagonal dimension fails during sampling.
        let bad_diag = GaussianMove::new(
            GaussianCov::Diagonal(RVector::from_elem(ndim - 1, 0.5)),
            mode,
            None,
        )
        .unwrap();
        let mut rng = SamplerRng::seed_from_u64(1);
        let coords = RMatrix::from_shape_fn((32, ndim), |_| rng.sample(StandardNormal));
        let mut s = EnsembleSampler::new(32, ndim, normal_log_prob)
            .unwrap()
            .with_moves(bad_diag)
            .with_seed(1);
        assert!(matches!(
            s.run_mcmc(coords, 10, SampleOptions::default()),
            Err(Error::ShapeMismatch { .. })
        ));
    }

    // Full covariance in Vector mode.
    let mut full_cov = RMatrix::zeros((ndim, ndim));
    for i in 0..ndim {
        full_cov[(i, i)] = 0.5;
    }
    let full =
        GaussianMove::new(GaussianCov::Full(full_cov), GaussianMode::Vector, Some(2.0)).unwrap();
    check_normal(full, ndim, 32, 5000, 1234, false);

    // Check autocorr convergence on a standard 3D StretchMove run.
    let mut rng = SamplerRng::seed_from_u64(42);
    let coords = RMatrix::from_shape_fn((32, 3), |_| rng.sample(StandardNormal));
    let mut sampler = EnsembleSampler::new(32, 3, normal_log_prob)
        .unwrap()
        .with_seed(42);
    sampler
        .run_mcmc(coords, 3000, SampleOptions::default())
        .unwrap();
    let tau = sampler
        .get_autocorr_time(
            ChainQuery::default().with_discard(200),
            AutocorrOptions::default(),
        )
        .expect("3000-step 3D Gaussian should converge");
    assert_eq!(tau.len(), 3);
    assert!(tau.iter().all(|&t| t > 5.0 && t < 60.0));
}
