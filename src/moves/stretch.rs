//! Affine-invariant stretch move (Goodman & Weare 2010; Foreman-Mackey et al. 2013).

use planetes_ext::types::{RMatView, RMatrix, RVector};
use rand::RngExt;

use crate::error::Error;
use crate::error::Result;
use crate::rng::SamplerRng;

use super::RedBlueConfig;
use super::RedBlueMove;
use super::concat_complements;

/// Goodman & Weare (2010) stretch proposal move.
///
/// For each walker $s_{k}$ in the active sub-ensemble, selects a random
/// complementary walker $c_{j}$ and proposes
///
/// $$q_{k} = c_{j} + z \left( s_{k} - c_{j} \right), \qquad z = \frac{((a - 1) u + 1)^{2}}{a}, \quad u \sim U(0, 1)$$
///
/// with Hastings log-factor $(d - 1) \ln z$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StretchMove {
    /// Stretch scale parameter $a \ge 1$ (default `2.0`).
    pub a: f64,
    /// Shared red-blue split configuration.
    pub config: RedBlueConfig,
}

impl Default for StretchMove {
    fn default() -> Self {
        Self {
            a: 2.0,
            config: RedBlueConfig::default(),
        }
    }
}

impl StretchMove {
    /// Creates a stretch move with stretch scale `a` (must be finite and $\ge 1$).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `a < 1.0` or `a` is not finite.
    pub fn new(a: f64) -> Result<Self> {
        if !(a >= 1.0 && a.is_finite()) {
            return Err(Error::InvalidArgument(
                "StretchMove scale parameter 'a' must be finite and >= 1.0".to_owned(),
            ));
        }
        Ok(Self {
            a,
            config: RedBlueConfig::default(),
        })
    }

    /// Replaces the [`RedBlueConfig`] for this move.
    #[must_use]
    pub const fn with_config(mut self, config: RedBlueConfig) -> Self {
        self.config = config;
        self
    }

    /// Sets `live_dangerously` on this move's [`RedBlueConfig`].
    #[must_use]
    pub const fn with_live_dangerously(mut self, live_dangerously: bool) -> Self {
        self.config.live_dangerously = live_dangerously;
        self
    }
}

impl RedBlueMove for StretchMove {
    fn config(&self) -> RedBlueConfig {
        self.config
    }

    #[allow(clippy::cast_precision_loss, clippy::needless_pass_by_value)]
    fn get_proposal(
        &mut self,
        sample: RMatView<'_>,
        complements: &[RMatrix],
        rng: &mut SamplerRng,
    ) -> Result<(RMatrix, RVector)> {
        let comp = concat_complements(complements);
        let (ns, ndim) = sample.dim();
        let nc = comp.nrows();

        let mut q = RMatrix::zeros((ns, ndim));
        let mut factors = RVector::zeros(ns);
        let dim_factor = (ndim as f64) - 1.0;

        for i in 0..ns {
            let u: f64 = rng.random();
            let root = (self.a - 1.0) * u + 1.0;
            let z = (root * root) / self.a;
            factors[i] = dim_factor * z.ln();

            let rint = rng.random_range(0..nc);
            for d in 0..ndim {
                let c_val = comp[(rint, d)];
                q[(i, d)] = c_val - (c_val - sample[(i, d)]) * z;
            }
        }

        Ok((q, factors))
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

    use super::StretchMove;

    #[test]
    fn test_live_dangerously() {
        let nwalkers = 32;
        let ndim = 2 * nwalkers;
        let mut rng = SamplerRng::seed_from_u64(1234);
        let coords = RMatrix::from_shape_fn((nwalkers, ndim), |_| rng.random::<f64>());
        let mut ctx = MockContext::new(coords, |c: RMatView<'_>| RVector::zeros(c.nrows()));

        let mut mv = StretchMove::default();
        assert!(matches!(
            mv.propose(&mut ctx, &mut rng),
            Err(Error::TooFewWalkers {
                nwalkers: 32,
                min_required: 128
            })
        ));

        mv.config.live_dangerously = true;
        let accepted = mv
            .propose(&mut ctx, &mut rng)
            .expect("live_dangerously should bypass walker count check");
        assert_eq!(accepted.len(), nwalkers);
    }

    #[test]
    fn rejects_invalid_scale_parameter() {
        assert!(matches!(
            StretchMove::new(0.5),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            StretchMove::new(f64::NAN),
            Err(Error::InvalidArgument(_))
        ));
        assert!(StretchMove::new(2.0).is_ok());
    }
}
