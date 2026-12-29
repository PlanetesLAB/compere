//! Gaussian Metropolis-Hastings proposal move.

use planetes_ext::linalg::DenseMatrix;
use planetes_ext::types::{RMatView, RMatrix, RVector};
use rand::RngExt;
use rand_distr::StandardNormal;

use crate::error::Error;
use crate::error::Result;
use crate::rng::SamplerRng;

use super::Move;
use super::MoveContext;
use super::mh_accept_and_commit;

/// Covariance specification for [`GaussianMove`].
#[derive(Debug, Clone, PartialEq)]
pub enum GaussianCov {
    /// Isotropic variance $\sigma^{2} I_{d}$ shared across all dimensions.
    Isotropic(f64),
    /// Axis-aligned variances $\mathrm{diag}(\sigma_{1}^{2}, \dots, \sigma_{d}^{2})$.
    Diagonal(RVector),
    /// General symmetric positive-semidefinite covariance matrix $\Sigma$.
    Full(RMatrix),
}

/// Dimension update strategy for [`GaussianMove`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GaussianMode {
    /// Update all parameter dimensions simultaneously.
    #[default]
    Vector,
    /// Randomly choose a single dimension to update independently for each walker.
    Random,
    /// Cycle sequentially through parameter dimensions across successive steps.
    Sequential,
}

#[derive(Debug, Clone)]
enum ProposalScale {
    Isotropic(f64),
    Diagonal(RVector),
    Full { sqrt_evals: RVector, evecs: RMatrix },
}

/// Symmetric Metropolis-Hastings move with a Gaussian proposal distribution.
#[derive(Debug, Clone)]
pub struct GaussianMove {
    scale: ProposalScale,
    ndim: Option<usize>,
    mode: GaussianMode,
    log_factor: Option<f64>,
    seq_index: usize,
}

impl GaussianMove {
    /// Creates a Gaussian proposal move.
    ///
    /// When `factor` is `Some(f)` (requiring $f \ge 1$), the proposal standard
    /// deviation on each step is multiplied by $\exp(u)$ with
    /// $u \sim U(-\ln f, \ln f)$.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidArgument`] if `factor < 1.0`, if any variance
    ///   is negative or non-finite, or if [`GaussianCov::Full`] is combined
    ///   with [`GaussianMode::Random`] or [`GaussianMode::Sequential`].
    /// - Returns [`Error::ShapeMismatch`] if a [`GaussianCov::Full`] matrix is
    ///   not square.
    pub fn new(cov: GaussianCov, mode: GaussianMode, factor: Option<f64>) -> Result<Self> {
        let log_factor = match factor {
            None => None,
            Some(f) if f >= 1.0 && f.is_finite() => Some(f.ln()),
            Some(f) => {
                return Err(Error::InvalidArgument(format!(
                    "GaussianMove factor must be finite and >= 1.0, got {f}"
                )));
            }
        };

        let (scale, ndim) = match cov {
            GaussianCov::Isotropic(var) => {
                if !(var >= 0.0 && var.is_finite()) {
                    return Err(Error::InvalidArgument(
                        "isotropic variance must be finite and non-negative".to_owned(),
                    ));
                }
                (ProposalScale::Isotropic(var.sqrt()), None)
            }
            GaussianCov::Diagonal(vars) => {
                if vars.is_empty() || vars.iter().any(|&v| !(v >= 0.0 && v.is_finite())) {
                    return Err(Error::InvalidArgument(
                        "diagonal variances must be non-empty, finite, and non-negative".to_owned(),
                    ));
                }
                let nd = vars.len();
                let scales = vars.mapv(f64::sqrt);
                (ProposalScale::Diagonal(scales), Some(nd))
            }
            GaussianCov::Full(mat) => {
                if mode != GaussianMode::Vector {
                    return Err(Error::InvalidArgument(
                        "GaussianCov::Full only supports GaussianMode::Vector".to_owned(),
                    ));
                }
                let (nrows, ncols) = mat.dim();
                if nrows == 0 {
                    return Err(Error::InvalidArgument(
                        "full covariance matrix must be non-empty".to_owned(),
                    ));
                }
                if nrows != ncols {
                    return Err(Error::ShapeMismatch {
                        expected: format!("({nrows}, {nrows})"),
                        actual: format!("({nrows}, {ncols})"),
                    });
                }
                if mat.iter().any(|v| !v.is_finite()) {
                    return Err(Error::InvalidArgument(
                        "full covariance matrix must contain only finite entries".to_owned(),
                    ));
                }
                let (evals, evecs) = mat.symmetric_eigen();
                let sqrt_evals = evals.mapv(|e| e.max(0.0).sqrt());
                (ProposalScale::Full { sqrt_evals, evecs }, Some(nrows))
            }
        };

        Ok(Self {
            scale,
            ndim,
            mode,
            log_factor,
            seq_index: 0,
        })
    }

    /// Generates proposed walker coordinates and zero Hastings log-factors for
    /// `coords` `(nwalkers, ndim)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMismatch`] if `coords.ncols()` does not match the
    /// covariance dimensionality.
    #[allow(clippy::needless_pass_by_value)]
    pub fn get_proposal(
        &mut self,
        coords: RMatView<'_>,
        rng: &mut SamplerRng,
    ) -> Result<(RMatrix, RVector)> {
        let (nwalkers, ndim) = coords.dim();
        if let Some(expected) = self.ndim
            && expected != ndim
        {
            return Err(Error::ShapeMismatch {
                expected: format!("({nwalkers}, {expected})"),
                actual: format!("({nwalkers}, {ndim})"),
            });
        }

        let step_factor = match self.log_factor {
            None | Some(0.0) => 1.0,
            Some(lf) => rng.random_range(-lf..lf).exp(),
        };

        let mut xnew = RMatrix::zeros((nwalkers, ndim));
        match &self.scale {
            ProposalScale::Isotropic(sigma) => {
                let mult = step_factor * sigma;
                for w in 0..nwalkers {
                    for d in 0..ndim {
                        let eps: f64 = rng.sample(StandardNormal);
                        xnew[(w, d)] = coords[(w, d)] + mult * eps;
                    }
                }
            }
            ProposalScale::Diagonal(sigmas) => {
                for w in 0..nwalkers {
                    for d in 0..ndim {
                        let eps: f64 = rng.sample(StandardNormal);
                        xnew[(w, d)] = coords[(w, d)] + step_factor * sigmas[d] * eps;
                    }
                }
            }
            ProposalScale::Full { sqrt_evals, evecs } => {
                let mut z = vec![0.0f64; ndim];
                for w in 0..nwalkers {
                    for k in 0..ndim {
                        let eps: f64 = rng.sample(StandardNormal);
                        z[k] = sqrt_evals[k] * eps;
                    }
                    for d in 0..ndim {
                        let mut delta = 0.0f64;
                        for (k, &zk) in z.iter().enumerate() {
                            delta += evecs[(d, k)] * zk;
                        }
                        xnew[(w, d)] = coords[(w, d)] + step_factor * delta;
                    }
                }
            }
        }

        let proposed = match self.mode {
            GaussianMode::Vector => xnew,
            GaussianMode::Random => {
                let mut x = coords.to_owned();
                for w in 0..nwalkers {
                    let dim = rng.random_range(0..ndim);
                    x[(w, dim)] = xnew[(w, dim)];
                }
                x
            }
            GaussianMode::Sequential => {
                let mut x = coords.to_owned();
                let dim = self.seq_index % ndim;
                self.seq_index = (self.seq_index + 1) % ndim;
                for w in 0..nwalkers {
                    x[(w, dim)] = xnew[(w, dim)];
                }
                x
            }
        };

        Ok((proposed, RVector::zeros(nwalkers)))
    }
}

impl Move for GaussianMove {
    fn propose(&mut self, ctx: &mut dyn MoveContext, rng: &mut SamplerRng) -> Result<Vec<bool>> {
        let (proposed, factors) = self.get_proposal(ctx.coords(), rng)?;
        mh_accept_and_commit(ctx, &proposed, &factors, rng)
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use planetes_ext::types::RMatrix;
    use rand::RngExt;
    use rand::SeedableRng;

    use crate::error::Error;
    use crate::rng::SamplerRng;

    use super::GaussianMove;
    use super::{GaussianCov, GaussianMode};

    #[test]
    fn full_covariance_proposal_is_independent_per_walker() {
        let cov = array![[1.0, 0.3], [0.3, 1.0]];
        let mut mv = GaussianMove::new(GaussianCov::Full(cov), GaussianMode::Vector, None).unwrap();

        let mut rng = SamplerRng::seed_from_u64(0);
        let mut init_rng = SamplerRng::seed_from_u64(1);
        let x0 = RMatrix::from_shape_fn((8, 2), |_| init_rng.random::<f64>());

        let (xnew, factors) = mv.get_proposal(x0.view(), &mut rng).unwrap();
        assert_eq!(xnew.dim(), x0.dim());
        assert!(factors.iter().all(|&f| f == 0.0));

        let deltas = &xnew - &x0;
        let first_delta = deltas.row(0);
        let any_different = (1..8).any(|w| {
            let row = deltas.row(w);
            (row[0] - first_delta[0]).abs() > 1e-12 || (row[1] - first_delta[1]).abs() > 1e-12
        });
        assert!(
            any_different,
            "each walker must receive an independent draw"
        );
    }

    #[test]
    fn full_covariance_rejects_random_and_sequential_modes() {
        let cov = array![[1.0, 0.2], [0.2, 1.0]];
        assert!(matches!(
            GaussianMove::new(GaussianCov::Full(cov.clone()), GaussianMode::Random, None),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            GaussianMove::new(GaussianCov::Full(cov), GaussianMode::Sequential, None),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn factor_valid_in_vector_mode_and_rejects_below_one() {
        assert!(matches!(
            GaussianMove::new(GaussianCov::Isotropic(1.0), GaussianMode::Vector, Some(0.5)),
            Err(Error::InvalidArgument(_))
        ));
        let mut mv =
            GaussianMove::new(GaussianCov::Isotropic(0.5), GaussianMode::Vector, Some(2.0))
                .expect("factor >= 1.0 allowed in Vector mode");
        let x0 = array![[0.0, 0.0], [1.0, -1.0]];
        let mut rng = SamplerRng::seed_from_u64(3);
        let (q, _) = mv.get_proposal(x0.view(), &mut rng).unwrap();
        assert_eq!(q.dim(), x0.dim());

        // Factor == 1.0 must not panic on empty range.
        let mut mv1 =
            GaussianMove::new(GaussianCov::Isotropic(0.5), GaussianMode::Vector, Some(1.0))
                .unwrap();
        let (q1, _) = mv1.get_proposal(x0.view(), &mut rng).unwrap();
        assert_eq!(q1.dim(), x0.dim());
    }

    #[test]
    fn random_and_sequential_modes_update_single_coordinate() {
        let x0 = array![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]];
        let mut rng = SamplerRng::seed_from_u64(99);

        let mut seq = GaussianMove::new(
            GaussianCov::Diagonal(array![1.0, 1.0, 1.0]),
            GaussianMode::Sequential,
            None,
        )
        .unwrap();
        for expected_dim in 0..3 {
            let (q, _) = seq.get_proposal(x0.view(), &mut rng).unwrap();
            for w in 0..3 {
                for d in 0..3 {
                    if d == expected_dim {
                        assert!((q[(w, d)] - x0[(w, d)]).abs() > 0.0);
                    } else {
                        assert!((q[(w, d)] - x0[(w, d)]).abs() < f64::EPSILON);
                    }
                }
            }
        }

        let mut rand_mv =
            GaussianMove::new(GaussianCov::Isotropic(1.0), GaussianMode::Random, None).unwrap();
        let (q, _) = rand_mv.get_proposal(x0.view(), &mut rng).unwrap();
        for w in 0..3 {
            let changed = (0..3)
                .filter(|&d| (q[(w, d)] - x0[(w, d)]).abs() > 0.0)
                .count();
            assert_eq!(changed, 1);
        }
    }
}
