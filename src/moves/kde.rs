//! Kernel density estimation (KDE) ensemble move.

use std::f64::consts::TAU;

use planetes_ext::linalg::DenseMatrix;
use planetes_ext::types::{RMatView, RMatrix, RVector};
use rand::RngExt;
use rand_distr::StandardNormal;

use crate::error::Error;
use crate::error::Result;
use crate::rng::SamplerRng;

use super::RedBlueConfig;
use super::RedBlueMove;
use super::concat_complements;

/// Bandwidth selection rule for [`GaussianKde`] and [`KDEMove`].
#[derive(Default)]
pub enum BandwidthMethod {
    /// Scott's rule: $h = n^{-1 / (d + 4)}$.
    #[default]
    Scott,
    /// Silverman's rule: $h = \left( n (d + 2) / 4 \right)^{-1 / (d + 4)}$.
    Silverman,
    /// Fixed positive scalar bandwidth factor $h$.
    Scalar(f64),
    /// User-provided function receiving `(n_samples, ndim)` and returning $h > 0$.
    Custom(Box<dyn Fn(usize, usize) -> f64>),
}

impl BandwidthMethod {
    /// Evaluates the bandwidth factor $h$ for `n_samples` points in `ndim`
    /// dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if the resulting factor is not finite
    /// and strictly positive.
    #[allow(clippy::cast_precision_loss)]
    pub fn factor(&self, n_samples: usize, ndim: usize) -> Result<f64> {
        let n = n_samples as f64;
        let d = ndim as f64;
        let exponent = -1.0 / (d + 4.0);
        let h = match self {
            Self::Scott => n.powf(exponent),
            Self::Silverman => (n * (d + 2.0) * 0.25).powf(exponent),
            Self::Scalar(val) => *val,
            Self::Custom(func) => func(n_samples, ndim),
        };
        if !(h > 0.0 && h.is_finite()) {
            return Err(Error::InvalidArgument(format!(
                "KDE bandwidth factor must be finite and positive, got {h}"
            )));
        }
        Ok(h)
    }
}

/// Multivariate Gaussian kernel density estimator fitted to `(n_samples, ndim)`
/// points via Cholesky whitening.
#[derive(Debug, Clone)]
pub struct GaussianKde {
    dataset: RMatrix,
    whitened_dataset: RMatrix,
    cholesky_cov: RMatrix,
    log_norm_const: f64,
    bandwidth: f64,
}

impl GaussianKde {
    /// Fits a Gaussian KDE to `dataset` of shape `(n_samples, ndim)`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidArgument`] if `n_samples < 2`, `ndim == 0`,
    ///   or the bandwidth factor is invalid.
    /// - Returns [`Error::NotPositiveDefinite`] if the scaled sample covariance
    ///   matrix is singular or not positive definite.
    #[allow(clippy::cast_precision_loss, clippy::needless_pass_by_value)]
    pub fn fit(dataset: RMatView<'_>, bw_method: &BandwidthMethod) -> Result<Self> {
        let (n_samples, ndim) = dataset.dim();
        if n_samples < 2 || ndim == 0 {
            return Err(Error::InvalidArgument(
                "GaussianKde requires at least 2 samples and ndim >= 1".to_owned(),
            ));
        }

        let bandwidth = bw_method.factor(n_samples, ndim)?;
        let mut cov = dataset.sample_cov();
        let h2 = bandwidth * bandwidth;
        cov *= h2;

        let cholesky_cov = cov.cholesky().ok_or(Error::NotPositiveDefinite)?;
        let mut log_det_half = 0.0f64;
        for d in 0..ndim {
            log_det_half += cholesky_cov[(d, d)].ln();
        }
        let log_norm_const =
            -(n_samples as f64).ln() - 0.5 * (ndim as f64) * TAU.ln() - log_det_half;

        let mut whitened_dataset = RMatrix::zeros((n_samples, ndim));
        for i in 0..n_samples {
            let w = cholesky_cov.solve_lower_triangular(&dataset.row(i));
            for d in 0..ndim {
                whitened_dataset[(i, d)] = w[d];
            }
        }

        Ok(Self {
            dataset: dataset.to_owned(),
            whitened_dataset,
            cholesky_cov,
            log_norm_const,
            bandwidth,
        })
    }

    /// Returns the scalar bandwidth factor $h$ used to scale the covariance.
    #[must_use]
    pub const fn bandwidth_factor(&self) -> f64 {
        self.bandwidth
    }

    /// Draws `size` independent samples from the fitted KDE, returning a matrix
    /// of shape `(size, ndim)`.
    pub fn resample(&self, size: usize, rng: &mut SamplerRng) -> RMatrix {
        let (n_samples, ndim) = self.dataset.dim();
        let mut out = RMatrix::zeros((size, ndim));
        let mut z = vec![0.0f64; ndim];

        for i in 0..size {
            let idx = rng.random_range(0..n_samples);
            for zk in &mut z {
                *zk = rng.sample(StandardNormal);
            }
            for r in 0..ndim {
                let mut offset = 0.0f64;
                for (c, &zc) in z.iter().enumerate().take(r + 1) {
                    offset += self.cholesky_cov[(r, c)] * zc;
                }
                out[(i, r)] = self.dataset[(idx, r)] + offset;
            }
        }
        out
    }

    /// Evaluates $\ln \hat{p}(x)$ at every row of `points` `(n_points, ndim)`.
    #[allow(clippy::needless_pass_by_value)]
    #[must_use]
    pub fn logpdf(&self, points: RMatView<'_>) -> RVector {
        let (n_points, ndim) = points.dim();
        let n_samples = self.whitened_dataset.nrows();
        debug_assert_eq!(ndim, self.whitened_dataset.ncols());

        let mut out = RVector::zeros(n_points);
        let mut exponents = vec![0.0f64; n_samples];

        for p in 0..n_points {
            let wp = self.cholesky_cov.solve_lower_triangular(&points.row(p));
            let mut max_exp = f64::NEG_INFINITY;
            for (j, slot) in exponents.iter_mut().enumerate() {
                let mut dist_sq = 0.0f64;
                for d in 0..ndim {
                    let diff = wp[d] - self.whitened_dataset[(j, d)];
                    dist_sq += diff * diff;
                }
                let val = -0.5 * dist_sq;
                *slot = val;
                max_exp = max_exp.max(val);
            }

            let sum_exp: f64 = exponents.iter().map(|&v| (v - max_exp).exp()).sum();
            out[p] = self.log_norm_const + max_exp + sum_exp.ln();
        }

        out
    }
}

/// Proposal move drawing new walker positions from a Gaussian KDE of the
/// complementary sub-ensemble.
#[derive(Default)]
pub struct KDEMove {
    /// Bandwidth selection rule (default [`BandwidthMethod::Scott`]).
    pub bw_method: BandwidthMethod,
    /// Shared red-blue split configuration.
    pub config: RedBlueConfig,
}

impl KDEMove {
    /// Creates a KDE move using the specified [`BandwidthMethod`].
    #[must_use]
    pub const fn new(bw_method: BandwidthMethod) -> Self {
        Self {
            bw_method,
            config: RedBlueConfig::new(),
        }
    }

    /// Replaces the [`RedBlueConfig`] for this move.
    #[must_use]
    pub const fn with_config(mut self, config: RedBlueConfig) -> Self {
        self.config = config;
        self
    }
}

impl RedBlueMove for KDEMove {
    fn config(&self) -> RedBlueConfig {
        self.config
    }

    #[allow(clippy::needless_pass_by_value)]
    fn get_proposal(
        &mut self,
        sample: RMatView<'_>,
        complements: &[RMatrix],
        rng: &mut SamplerRng,
    ) -> Result<(RMatrix, RVector)> {
        let comp = concat_complements(complements);
        let kde = GaussianKde::fit(comp.view(), &self.bw_method)?;
        let q = kde.resample(sample.nrows(), rng);
        let factors = kde.logpdf(sample) - kde.logpdf(q.view());
        Ok((q, factors))
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use ndarray::array;
    use planetes_ext::types::{RMatView, RMatrix, RVector};
    use rand::RngExt;
    use rand::SeedableRng;

    use crate::moves::Move;
    use crate::moves::test_util::MockContext;
    use crate::rng::SamplerRng;

    use super::BandwidthMethod;
    use super::{GaussianKde, KDEMove};

    #[test]
    fn bandwidth_rules_match_scott_and_silverman() {
        let scott = BandwidthMethod::Scott.factor(100, 3).unwrap();
        assert!((scott - 100.0f64.powf(-1.0 / 7.0)).abs() < 1e-14);

        let silverman = BandwidthMethod::Silverman.factor(100, 3).unwrap();
        assert!((silverman - (100.0f64 * 5.0 / 4.0).powf(-1.0 / 7.0)).abs() < 1e-14);

        let scalar = BandwidthMethod::Scalar(0.5).factor(100, 3).unwrap();
        assert!((scalar - 0.5).abs() < 1e-14);

        let custom = BandwidthMethod::Custom(Box::new(|n, d| {
            1.0 / f64::from(u32::try_from(n + d).unwrap())
        }))
        .factor(97, 3)
        .unwrap();
        assert!((custom - 0.01).abs() < 1e-14);
    }

    #[test]
    fn gaussian_kde_logpdf_matches_exact_1d_mixture() {
        // Two 1D points {-1, +1}: sample variance = 2.0.
        // With scalar bandwidth h = 1.0, kernel variance = 2.0 (sigma = sqrt(2)).
        let data = array![[-1.0], [1.0]];
        let kde = GaussianKde::fit(data.view(), &BandwidthMethod::Scalar(1.0)).unwrap();

        let query = array![[0.0], [1.0]];
        let lp = kde.logpdf(query.view());

        // At x = 0: both components have (x - c_j)^2 / (2 * 2) = 1/4, average = exp(-1/4).
        let norm = -0.5 * (TAU * 2.0).ln();
        let expected_0 = norm - 0.25;
        let expected_1 = norm + f64::midpoint(1.0, (-1.0f64).exp()).ln();

        assert!((lp[0] - expected_0).abs() < 1e-13);
        assert!((lp[1] - expected_1).abs() < 1e-13);
    }

    #[test]
    fn kde_move_proposes_finite_updates() {
        let mut rng = SamplerRng::seed_from_u64(19);
        let coords = RMatrix::from_shape_fn((20, 2), |_| rng.random::<f64>());
        let mut ctx = MockContext::new(coords, |c: RMatView<'_>| {
            RVector::from_iter(c.rows().into_iter().map(|r| -0.5 * r.mapv(|v| v * v).sum()))
        });

        let mut mv = KDEMove::default();
        let accepted = mv.propose(&mut ctx, &mut rng).expect("KDEMove succeeds");
        assert_eq!(accepted.len(), 20);
        assert!(ctx.coords.iter().all(|v| v.is_finite()));
    }
}
