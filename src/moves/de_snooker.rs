//! Differential evolution snooker move (Ter Braak & Vrugt 2008).

use planetes_ext::types::{RMatView, RMatrix, RVector};
use rand::RngExt;
use rand::seq::SliceRandom;

use crate::error::Error;
use crate::error::Result;
use crate::rng::SamplerRng;

use super::RedBlueConfig;
use super::RedBlueMove;

/// Differential evolution snooker proposal move (Ter Braak & Vrugt 2008).
///
/// Always partitions the ensemble into 4 splits so that three independent
/// complementary walkers $(z, z_{1}, z_{2})$ are drawn from distinct
/// sub-ensembles. Projects $z_{1} - z_{2}$ along the unit vector
/// $u = (s_{k} - z) / \|s_{k} - z\|$ with scale $\gamma_{s}$ (default `1.7`)
/// and Hastings log-factor $(d - 1) (\ln \|q_{k} - z\| - \ln \|s_{k} - z\|)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DESnookerMove {
    /// Snooker stretch scale $\gamma_{s}$ (default `1.7`).
    pub gammas: f64,
    /// Shared red-blue split configuration (`nsplits` is always forced to `4`).
    pub config: RedBlueConfig,
}

impl Default for DESnookerMove {
    fn default() -> Self {
        Self {
            gammas: 1.7,
            config: RedBlueConfig::default().with_nsplits(4),
        }
    }
}

impl DESnookerMove {
    /// Creates a snooker move with stretch scale `gammas`.
    #[must_use]
    pub const fn new(gammas: f64) -> Self {
        Self {
            gammas,
            config: RedBlueConfig {
                nsplits: 4,
                randomize_split: true,
                live_dangerously: false,
            },
        }
    }

    /// Updates split options while enforcing `nsplits = 4`.
    #[must_use]
    pub const fn with_config(mut self, config: RedBlueConfig) -> Self {
        self.config = config.with_nsplits(4);
        self
    }
}

impl RedBlueMove for DESnookerMove {
    fn config(&self) -> RedBlueConfig {
        self.config.with_nsplits(4)
    }

    #[allow(clippy::cast_precision_loss, clippy::needless_pass_by_value)]
    fn get_proposal(
        &mut self,
        sample: RMatView<'_>,
        complements: &[RMatrix],
        rng: &mut SamplerRng,
    ) -> Result<(RMatrix, RVector)> {
        if complements.len() != 3 || complements.iter().any(|c| c.nrows() == 0) {
            return Err(Error::InvalidArgument(
                "DESnookerMove requires 3 non-empty complement splits".to_owned(),
            ));
        }

        let (ns, ndim) = sample.dim();
        let mut q = RMatrix::zeros((ns, ndim));
        let mut factors = RVector::zeros(ns);
        let dim_factor = (ndim as f64) - 1.0;

        for i in 0..ns {
            let r0 = rng.random_range(0..complements[0].nrows());
            let r1 = rng.random_range(0..complements[1].nrows());
            let r2 = rng.random_range(0..complements[2].nrows());

            let mut picks = [
                complements[0].row(r0),
                complements[1].row(r1),
                complements[2].row(r2),
            ];
            picks.shuffle(rng);
            let [z, z1, z2] = picks;

            let mut norm_sq = 0.0f64;
            for d in 0..ndim {
                let delta = sample[(i, d)] - z[d];
                norm_sq += delta * delta;
            }
            let norm = norm_sq.sqrt();
            if norm == 0.0 {
                for d in 0..ndim {
                    q[(i, d)] = sample[(i, d)];
                }
                factors[i] = f64::NEG_INFINITY;
                continue;
            }

            let inv_norm = 1.0 / norm;
            let mut dot1 = 0.0f64;
            let mut dot2 = 0.0f64;
            for d in 0..ndim {
                let u = (sample[(i, d)] - z[d]) * inv_norm;
                dot1 += u * z1[d];
                dot2 += u * z2[d];
            }
            let step = self.gammas * (dot1 - dot2);

            let mut new_norm_sq = 0.0f64;
            for d in 0..ndim {
                let u = (sample[(i, d)] - z[d]) * inv_norm;
                let proposed = sample[(i, d)] + u * step;
                q[(i, d)] = proposed;
                let diff = proposed - z[d];
                new_norm_sq += diff * diff;
            }
            let new_norm = new_norm_sq.sqrt();
            factors[i] = dim_factor * (new_norm.ln() - norm.ln());
        }

        Ok((q, factors))
    }
}

#[cfg(test)]
mod tests {
    use planetes_ext::types::{RMatView, RMatrix, RVector};
    use rand::RngExt;
    use rand::SeedableRng;

    use crate::moves::RedBlueConfig;
    use crate::moves::test_util::MockContext;
    use crate::moves::{Move, RedBlueMove};
    use crate::rng::SamplerRng;

    use super::DESnookerMove;

    #[test]
    fn snooker_forces_four_splits_and_updates_ensemble() {
        let mut mv = DESnookerMove::default().with_config(RedBlueConfig::default().with_nsplits(2));
        assert_eq!(mv.config().nsplits, 4);

        let mut rng = SamplerRng::seed_from_u64(77);
        let coords = RMatrix::from_shape_fn((16, 3), |_| rng.random::<f64>());
        let mut ctx = MockContext::new(coords, |c: RMatView<'_>| {
            RVector::from_iter(c.rows().into_iter().map(|r| -0.5 * r.mapv(|v| v * v).sum()))
        });

        let accepted = mv
            .propose(&mut ctx, &mut rng)
            .expect("DESnookerMove succeeds");
        assert_eq!(accepted.len(), 16);
        assert!(ctx.coords.iter().all(|v| v.is_finite()));
    }
}
