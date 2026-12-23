//! Ensemble state snapshot passed into and yielded by samplers.

use planetes_ext::types::{RMatrix, RVector};
#[cfg(feature = "serde")]
use serde::Deserialize;
#[cfg(feature = "serde")]
use serde::Serialize;

use crate::rng::RngState;

/// Snapshot of an ensemble at a single MCMC step.
///
/// `coords` has shape `(nwalkers, ndim)`. When populated, `log_prob` and
/// `blobs` each have length `nwalkers`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct State<B = ()> {
    /// Current walker coordinates with shape `(nwalkers, ndim)`.
    pub coords: RMatrix,
    /// Log-probability values $\ln p(\theta_{k})$ for each walker.
    pub log_prob: Option<RVector>,
    /// Optional per-walker auxiliary metadata ("blobs").
    pub blobs: Option<Vec<B>>,
    /// Snapshot of the sampler RNG state at this step.
    pub random_state: Option<RngState>,
}

impl<B> State<B> {
    /// Creates a new state from initial walker coordinates with unset
    /// `log_prob`, `blobs`, and `random_state`.
    #[must_use]
    pub const fn new(coords: RMatrix) -> Self {
        Self {
            coords,
            log_prob: None,
            blobs: None,
            random_state: None,
        }
    }

    /// Attaches precomputed log-probability values to this state.
    #[must_use]
    pub fn with_log_prob(mut self, log_prob: RVector) -> Self {
        self.log_prob = Some(log_prob);
        self
    }

    /// Attaches per-walker metadata blobs to this state.
    #[must_use]
    pub fn with_blobs(mut self, blobs: Vec<B>) -> Self {
        self.blobs = Some(blobs);
        self
    }

    /// Attaches a sampler RNG snapshot to this state.
    #[must_use]
    pub const fn with_random_state(mut self, random_state: RngState) -> Self {
        self.random_state = Some(random_state);
        self
    }
}

impl<B> From<RMatrix> for State<B> {
    fn from(coords: RMatrix) -> Self {
        Self::new(coords)
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use rand::SeedableRng;

    use crate::rng::{RngState, SamplerRng};

    use super::State;

    #[test]
    fn state_builders_and_from_coords_preserve_fields() {
        let coords = array![[1.0, 2.0], [3.0, 4.0]];
        let state: State = coords.clone().into();
        assert_eq!(state.coords, coords);
        assert!(state.log_prob.is_none());
        assert!(state.blobs.is_none());
        assert!(state.random_state.is_none());

        let rng = SamplerRng::seed_from_u64(7);
        let rstate = RngState::from_rng(&rng);
        let lp = array![-0.5, -1.5];
        let full = State::new(coords.clone())
            .with_log_prob(lp.clone())
            .with_blobs(vec![10i32, 20])
            .with_random_state(rstate);

        assert_eq!(full.coords, coords);
        assert_eq!(full.log_prob, Some(lp));
        assert_eq!(full.blobs, Some(vec![10, 20]));
        assert_eq!(full.random_state, Some(rstate));

        // Cloning creates an independent copy of coordinates.
        let mut cloned = full.clone();
        cloned.coords[(0, 0)] = -99.0;
        assert!((full.coords[(0, 0)] - 1.0).abs() < f64::EPSILON);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn state_implements_serde_traits() {
        fn assert_serde<T: serde::Serialize + serde::de::DeserializeOwned>() {}
        assert_serde::<State<()>>();
        assert_serde::<State<(f64, i32)>>();
    }
}
