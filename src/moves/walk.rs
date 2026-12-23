//! Affine-invariant walk move (Goodman & Weare 2010; Foreman-Mackey et al. 2013).

use planetes_ext::types::{RMatView, RMatrix, RVector};
use rand::RngExt;
use rand_distr::StandardNormal;

use crate::error::Error;
use crate::error::Result;
use crate::linalg;
use crate::rng::SamplerRng;

use super::RedBlueConfig;
use super::RedBlueMove;
use super::concat_complements;

/// Goodman & Weare (2010) walk move.
///
/// For each active walker $s_{k}$, samples `s` distinct complementary walkers
/// without replacement (defaulting to the full complement size $N_{c}$),
/// computes their sample covariance $\Sigma$, and proposes
/// $q_{k} \sim \mathcal{N}(s_{k}, \Sigma)$ using a symmetric eigendecomposition
/// so rank-deficient subsets are handled cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WalkMove {
    /// Number of helper walkers sampled without replacement per proposal
    /// (`None` uses all complementary walkers).
    pub s: Option<usize>,
    /// Shared red-blue split configuration.
    pub config: RedBlueConfig,
}

impl WalkMove {
    /// Creates a walk move sampling `s` helper walkers without replacement.
    #[must_use]
    pub const fn new(s: Option<usize>) -> Self {
        Self {
            s,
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

impl RedBlueMove for WalkMove {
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
        let (ns, ndim) = sample.dim();
        let nc = comp.nrows();
        let s0 = self.s.unwrap_or(nc);

        if s0 < 2 || s0 > nc {
            return Err(Error::InvalidArgument(format!(
                "WalkMove helper count s={s0} must satisfy 2 <= s <= {nc}"
            )));
        }

        let mut pool: Vec<usize> = (0..nc).collect();
        let mut sub = RMatrix::zeros((s0, ndim));
        let mut q = RMatrix::zeros((ns, ndim));
        let mut z = vec![0.0f64; ndim];

        for i in 0..ns {
            // Partial Fisher-Yates draws s0 distinct complement indices without replacement.
            for k in 0..s0 {
                let pick = rng.random_range(k..nc);
                pool.swap(k, pick);
            }
            for (dst, &src) in pool[..s0].iter().enumerate() {
                for d in 0..ndim {
                    sub[(dst, d)] = comp[(src, d)];
                }
            }

            let cov = linalg::sample_cov(sub.view());
            let (evals, evecs) = linalg::symmetric_eigen(cov.view());

            for k in 0..ndim {
                let eps: f64 = rng.sample(StandardNormal);
                z[k] = evals[k].max(0.0).sqrt() * eps;
            }
            for d in 0..ndim {
                let mut delta = 0.0f64;
                for (k, &zk) in z.iter().enumerate() {
                    delta += evecs[(d, k)] * zk;
                }
                q[(i, d)] = sample[(i, d)] + delta;
            }
        }

        Ok((q, RVector::zeros(ns)))
    }
}

#[cfg(test)]
mod tests {
    use planetes_ext::types::{RMatView, RMatrix, RVector};
    use rand::RngExt;
    use rand::SeedableRng;

    use crate::error::Error;
    use crate::moves::Move;
    use crate::moves::test_util::MockContext;
    use crate::rng::SamplerRng;

    use super::WalkMove;

    #[test]
    fn walk_move_handles_full_and_rank_deficient_subsets() {
        let mut rng = SamplerRng::seed_from_u64(5);
        let coords = RMatrix::from_shape_fn((12, 3), |_| rng.random::<f64>());
        let mut ctx = MockContext::new(coords, |c: RMatView<'_>| {
            RVector::from_iter(c.rows().into_iter().map(|r| -0.5 * r.mapv(|v| v * v).sum()))
        });

        // Full complement.
        let mut full = WalkMove::default();
        assert_eq!(full.propose(&mut ctx, &mut rng).unwrap().len(), 12);

        // Rank-deficient helper subset (s = 2 < ndim = 3) must remain finite.
        let mut small = WalkMove::new(Some(2));
        assert_eq!(small.propose(&mut ctx, &mut rng).unwrap().len(), 12);
        assert!(ctx.coords.iter().all(|v| v.is_finite()));

        // Invalid s = 1 rejected.
        let mut bad = WalkMove::new(Some(1));
        assert!(matches!(
            bad.propose(&mut ctx, &mut rng),
            Err(Error::InvalidArgument(_))
        ));
    }
}
