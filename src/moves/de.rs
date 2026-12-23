//! Differential evolution ensemble move (Nelson, Ford & Payne 2014).

use planetes_ext::types::{RMatView, RMatrix, RVector};
use rand::RngExt;
use rand_distr::StandardNormal;

use crate::error::Error;
use crate::error::Result;
use crate::rng::SamplerRng;

use super::RedBlueConfig;
use super::RedBlueMove;
use super::concat_complements;

/// Differential evolution proposal move (Nelson, Ford & Payne 2014).
///
/// For each active walker $s_{k}$, draws a uniform ordered pair of distinct
/// complementary walkers $(c_{i}, c_{j})$ with $i \ne j$ and proposes
///
/// $$q_{k} = s_{k} + \gamma (c_{j} - c_{i}), \qquad \gamma = \gamma_{0} (1 + \sigma \epsilon), \quad \epsilon \sim \mathcal{N}(0, 1)$$
///
/// where $\gamma_{0} = 2.38 / \sqrt{2 d}$ by default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DEMove {
    /// Relative jitter standard deviation $\sigma$ applied to $\gamma_{0}$ (default `1e-5`).
    pub sigma: f64,
    /// Optional fixed mean step factor $\gamma_{0}$; when `None`, uses $2.38 / \sqrt{2 d}$.
    pub gamma0: Option<f64>,
    /// Shared red-blue split configuration.
    pub config: RedBlueConfig,
    resolved_g0: f64,
}

impl Default for DEMove {
    fn default() -> Self {
        Self {
            sigma: 1.0e-5,
            gamma0: None,
            config: RedBlueConfig::new(),
            resolved_g0: 0.0,
        }
    }
}

impl DEMove {
    /// Creates a differential evolution move with relative jitter `sigma` and
    /// optional `gamma0`.
    #[must_use]
    pub const fn new(sigma: f64, gamma0: Option<f64>) -> Self {
        Self {
            sigma,
            gamma0,
            config: RedBlueConfig::new(),
            resolved_g0: 0.0,
        }
    }

    /// Replaces the [`RedBlueConfig`] for this move.
    #[must_use]
    pub const fn with_config(mut self, config: RedBlueConfig) -> Self {
        self.config = config;
        self
    }
}

impl RedBlueMove for DEMove {
    fn config(&self) -> RedBlueConfig {
        self.config
    }

    #[allow(clippy::cast_precision_loss, clippy::needless_pass_by_value)]
    fn setup(&mut self, coords: RMatView<'_>) {
        let ndim = coords.ncols() as f64;
        self.resolved_g0 = self.gamma0.unwrap_or_else(|| 2.38 / (2.0 * ndim).sqrt());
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

        if nc < 2 {
            return Err(Error::TooFewWalkers {
                nwalkers: ns + nc,
                min_required: 4,
            });
        }

        let mut q = RMatrix::zeros((ns, ndim));
        for w in 0..ns {
            let idx1 = rng.random_range(0..nc);
            let mut idx2 = rng.random_range(0..(nc - 1));
            if idx2 >= idx1 {
                idx2 += 1;
            }

            let eps: f64 = rng.sample(StandardNormal);
            let gamma = self.resolved_g0 * (1.0 + self.sigma * eps);
            for d in 0..ndim {
                let diff = comp[(idx2, d)] - comp[(idx1, d)];
                q[(w, d)] = sample[(w, d)] + gamma * diff;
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

    use crate::moves::Move;
    use crate::moves::test_util::MockContext;
    use crate::rng::SamplerRng;

    use super::DEMove;

    #[test]
    fn de_move_updates_ensemble_and_resolves_default_gamma0() {
        let mut rng = SamplerRng::seed_from_u64(42);
        let coords = RMatrix::from_shape_fn((12, 3), |_| rng.random::<f64>());
        let mut ctx = MockContext::new(coords, |c: RMatView<'_>| {
            RVector::from_iter(c.rows().into_iter().map(|r| -0.5 * r.mapv(|v| v * v).sum()))
        });

        let mut mv = DEMove::default();
        let accepted = mv.propose(&mut ctx, &mut rng).expect("DE move succeeds");
        assert_eq!(accepted.len(), 12);
        let expected_g0 = 2.38 / (6.0f64).sqrt();
        assert!((mv.resolved_g0 - expected_g0).abs() < 1e-13);
    }
}
