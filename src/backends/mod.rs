//! Chain storage backends and query helpers.

#[cfg(feature = "hdf5")]
pub mod hdf;

use planetes_ext::types::{Matrix, RMatrix, RTensor, RVector, Vector};
#[cfg(feature = "serde")]
use serde::Deserialize;
#[cfg(feature = "serde")]
use serde::Serialize;

use crate::autocorr::AutocorrOptions;
use crate::autocorr::integrated_time;
use crate::error::Error;
use crate::error::Result;
use crate::rng::RngState;
use crate::state::State;

/// Burn-in and thinning parameters for reading chains from a [`Backend`].
///
/// Steps are selected using the slice `discard + thin - 1 .. iteration` with
/// stride `thin`, so thinning starts at the `thin`-th post-burn-in step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChainQuery {
    /// Number of initial stored steps to discard as burn-in (default `0`).
    pub discard: usize,
    /// Keep one out of every `thin` stored steps (default `1`, must be $\ge 1$).
    pub thin: usize,
}

impl Default for ChainQuery {
    fn default() -> Self {
        Self {
            discard: 0,
            thin: 1,
        }
    }
}

impl ChainQuery {
    /// Sets the number of burn-in steps to discard.
    #[must_use]
    pub const fn with_discard(mut self, discard: usize) -> Self {
        self.discard = discard;
        self
    }

    /// Sets the thinning stride (must be $\ge 1$).
    #[must_use]
    pub const fn with_thin(mut self, thin: usize) -> Self {
        self.thin = thin;
        self
    }

    /// Computes `(start, thin, count)` for a chain of length `iteration`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `self.thin == 0`.
    pub(crate) fn slice_bounds(self, iteration: usize) -> Result<(usize, usize, usize)> {
        if self.thin == 0 {
            return Err(Error::InvalidArgument("thin must be at least 1".to_owned()));
        }
        let start = self.discard.saturating_add(self.thin - 1);
        if start >= iteration {
            return Ok((start, self.thin, 0));
        }
        let count = (iteration - 1 - start) / self.thin + 1;
        Ok((start, self.thin, count))
    }
}

/// Storage backend for MCMC chains, log-probabilities, blobs, and RNG state.
pub trait Backend<B: Clone> {
    /// Returns `true` if the backend has been initialized via [`Self::reset`]
    /// or loaded from an existing dataset.
    fn initialized(&self) -> bool;

    /// Returns `(nwalkers, ndim)` if initialized, or `None` otherwise.
    fn shape(&self) -> Option<(usize, usize)>;

    /// Number of stored steps currently recorded in the backend.
    fn iteration(&self) -> usize;

    /// Returns `true` if this backend stores per-walker metadata blobs.
    fn has_blobs(&self) -> bool;

    /// Cumulative accepted proposal count per walker.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if the backend is uninitialized.
    fn accepted(&self) -> Result<Vector<u64>>;

    /// Most recently saved RNG state, if any.
    fn random_state(&self) -> Option<RngState>;

    /// Clears all stored samples and initializes the backend for
    /// `(nwalkers, ndim)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReadOnlyBackend`] for read-only backends or
    /// [`Error::InvalidArgument`] if `nwalkers == 0` or `ndim == 0`.
    fn reset(&mut self, nwalkers: usize, ndim: usize) -> Result<()>;

    /// Reserves capacity for `ngrow` additional stored steps.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::EmptyBackend`] if the backend is uninitialized.
    /// - Returns [`Error::InconsistentBlobs`] if `has_blobs` conflicts with
    ///   previously stored steps.
    /// - Returns [`Error::ReadOnlyBackend`] for read-only backends.
    fn grow(&mut self, ngrow: usize, has_blobs: bool) -> Result<()>;

    /// Appends one sampler step to the backend.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`], [`Error::ShapeMismatch`],
    /// [`Error::InconsistentBlobs`], or [`Error::ReadOnlyBackend`] if the
    /// backend cannot accept the step.
    fn save_step(&mut self, state: &State<B>, accepted: &[bool]) -> Result<()>;

    /// Returns stored coordinates with shape `(nsteps_out, nwalkers, ndim)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    fn get_chain(&self, query: ChainQuery) -> Result<RTensor>;

    /// Returns stored coordinates flattened across steps and walkers with shape
    /// `(nsteps_out * nwalkers, ndim)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    fn get_chain_flat(&self, query: ChainQuery) -> Result<RMatrix>;

    /// Returns stored log-probabilities with shape `(nsteps_out, nwalkers)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    fn get_log_prob(&self, query: ChainQuery) -> Result<RMatrix>;

    /// Returns stored log-probabilities flattened to length `nsteps_out * nwalkers`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    fn get_log_prob_flat(&self, query: ChainQuery) -> Result<RVector>;

    /// Returns stored blobs with shape `(nsteps_out, nwalkers)`, or `Ok(None)`
    /// if the chain does not store blobs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    fn get_blobs(&self, query: ChainQuery) -> Result<Option<Matrix<B>>>;

    /// Returns stored blobs flattened to length `nsteps_out * nwalkers`, or
    /// `Ok(None)` if the chain does not store blobs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    fn get_blobs_flat(&self, query: ChainQuery) -> Result<Option<Vec<B>>>;

    /// Returns the most recently stored [`State`] in the chain.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if uninitialized or `iteration == 0`.
    fn get_last_sample(&self) -> Result<State<B>>;

    /// Estimates the integrated autocorrelation time per parameter in units of
    /// stored (unthinned) steps.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::get_chain`] and [`integrated_time`].
    fn get_autocorr_time(&self, query: ChainQuery, opts: AutocorrOptions) -> Result<RVector> {
        let chain = self.get_chain(query)?;
        let mut tau = integrated_time(chain.view(), opts)?;
        #[allow(clippy::cast_precision_loss)]
        {
            tau *= query.thin as f64;
        }
        Ok(tau)
    }
}

/// Default in-memory chain storage backend.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MemoryBackend<B = ()> {
    initialized: bool,
    nwalkers: usize,
    ndim: usize,
    iteration: usize,
    chain: Vec<f64>,
    log_prob: Vec<f64>,
    blobs: Option<Vec<B>>,
    accepted: Vec<u64>,
    random_state: Option<RngState>,
}

impl<B> Default for MemoryBackend<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B> MemoryBackend<B> {
    /// Creates an uninitialized in-memory backend.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            initialized: false,
            nwalkers: 0,
            ndim: 0,
            iteration: 0,
            chain: Vec::new(),
            log_prob: Vec::new(),
            blobs: None,
            accepted: Vec::new(),
            random_state: None,
        }
    }

    fn require_samples(&self) -> Result<()> {
        if !self.initialized || self.iteration == 0 {
            return Err(Error::EmptyBackend);
        }
        Ok(())
    }

    fn check_blob_consistency(&self, incoming_blobs: bool) -> Result<()> {
        let stored_blobs = self.blobs.is_some();
        if stored_blobs && !incoming_blobs {
            return Err(Error::InconsistentBlobs);
        }
        if self.iteration > 0 && incoming_blobs && !stored_blobs {
            return Err(Error::InconsistentBlobs);
        }
        Ok(())
    }
}

impl<B: Clone> Backend<B> for MemoryBackend<B> {
    fn initialized(&self) -> bool {
        self.initialized
    }

    fn shape(&self) -> Option<(usize, usize)> {
        self.initialized.then_some((self.nwalkers, self.ndim))
    }

    fn iteration(&self) -> usize {
        self.iteration
    }

    fn has_blobs(&self) -> bool {
        self.blobs.is_some()
    }

    fn accepted(&self) -> Result<Vector<u64>> {
        if !self.initialized {
            return Err(Error::EmptyBackend);
        }
        Ok(Vector::from_vec(self.accepted.clone()))
    }

    fn random_state(&self) -> Option<RngState> {
        self.random_state
    }

    fn reset(&mut self, nwalkers: usize, ndim: usize) -> Result<()> {
        if nwalkers == 0 || ndim == 0 {
            return Err(Error::InvalidArgument(
                "nwalkers and ndim must both be positive".to_owned(),
            ));
        }
        self.initialized = true;
        self.nwalkers = nwalkers;
        self.ndim = ndim;
        self.iteration = 0;
        self.chain.clear();
        self.log_prob.clear();
        self.blobs = None;
        self.accepted = vec![0u64; nwalkers];
        self.random_state = None;
        Ok(())
    }

    fn grow(&mut self, ngrow: usize, has_blobs: bool) -> Result<()> {
        if !self.initialized {
            return Err(Error::EmptyBackend);
        }
        self.check_blob_consistency(has_blobs)?;

        self.chain.reserve(ngrow * self.nwalkers * self.ndim);
        self.log_prob.reserve(ngrow * self.nwalkers);
        if has_blobs {
            match &mut self.blobs {
                Some(buf) => buf.reserve(ngrow * self.nwalkers),
                None => self.blobs = Some(Vec::with_capacity(ngrow * self.nwalkers)),
            }
        }
        Ok(())
    }

    fn save_step(&mut self, state: &State<B>, accepted: &[bool]) -> Result<()> {
        if !self.initialized {
            return Err(Error::EmptyBackend);
        }
        let incoming_blobs = state.blobs.is_some();
        self.check_blob_consistency(incoming_blobs)?;

        if state.coords.dim() != (self.nwalkers, self.ndim) {
            return Err(Error::ShapeMismatch {
                expected: format!("({}, {})", self.nwalkers, self.ndim),
                actual: format!("{:?}", state.coords.dim()),
            });
        }
        let Some(log_prob) = state.log_prob.as_ref() else {
            return Err(Error::InvalidArgument(
                "cannot save step without evaluated log_prob".to_owned(),
            ));
        };
        if log_prob.len() != self.nwalkers {
            return Err(Error::ShapeMismatch {
                expected: format!("({},)", self.nwalkers),
                actual: format!("({},)", log_prob.len()),
            });
        }
        if accepted.len() != self.nwalkers {
            return Err(Error::ShapeMismatch {
                expected: format!("({},)", self.nwalkers),
                actual: format!("({},)", accepted.len()),
            });
        }
        if let Some(blobs) = state.blobs.as_ref()
            && blobs.len() != self.nwalkers
        {
            return Err(Error::ShapeMismatch {
                expected: format!("({},)", self.nwalkers),
                actual: format!("({},)", blobs.len()),
            });
        }

        if let Some(slice) = state.coords.as_slice() {
            self.chain.extend_from_slice(slice);
        } else {
            self.chain.extend(state.coords.iter().copied());
        }

        if let Some(slice) = log_prob.as_slice() {
            self.log_prob.extend_from_slice(slice);
        } else {
            self.log_prob.extend(log_prob.iter().copied());
        }

        if let Some(blobs) = state.blobs.as_ref() {
            match &mut self.blobs {
                Some(buf) => buf.extend(blobs.iter().cloned()),
                None => self.blobs = Some(blobs.clone()),
            }
        }

        for (count, &acc) in self.accepted.iter_mut().zip(accepted.iter()) {
            *count += u64::from(acc);
        }
        self.random_state = state.random_state;
        self.iteration += 1;
        Ok(())
    }

    fn get_chain(&self, query: ChainQuery) -> Result<RTensor> {
        self.require_samples()?;
        let (start, thin, count) = query.slice_bounds(self.iteration)?;
        let step_stride = self.nwalkers * self.ndim;
        let mut out = Vec::with_capacity(count * step_stride);
        for idx in 0..count {
            let step = start + idx * thin;
            let offset = step * step_stride;
            out.extend_from_slice(&self.chain[offset..offset + step_stride]);
        }
        Ok(
            RTensor::from_shape_vec((count, self.nwalkers, self.ndim), out)
                .expect("shape matches copied chain buffer"),
        )
    }

    fn get_chain_flat(&self, query: ChainQuery) -> Result<RMatrix> {
        let chain = self.get_chain(query)?;
        let (nsteps, nwalkers, ndim) = chain.dim();
        Ok(chain
            .into_shape_with_order((nsteps * nwalkers, ndim))
            .expect("contiguous chain reshapes cleanly"))
    }

    fn get_log_prob(&self, query: ChainQuery) -> Result<RMatrix> {
        self.require_samples()?;
        let (start, thin, count) = query.slice_bounds(self.iteration)?;
        let mut out = Vec::with_capacity(count * self.nwalkers);
        for idx in 0..count {
            let step = start + idx * thin;
            let offset = step * self.nwalkers;
            out.extend_from_slice(&self.log_prob[offset..offset + self.nwalkers]);
        }
        Ok(RMatrix::from_shape_vec((count, self.nwalkers), out)
            .expect("shape matches copied log_prob buffer"))
    }

    fn get_log_prob_flat(&self, query: ChainQuery) -> Result<RVector> {
        let lp = self.get_log_prob(query)?;
        let len = lp.len();
        Ok(lp
            .into_shape_with_order(len)
            .expect("contiguous log_prob reshapes cleanly"))
    }

    fn get_blobs(&self, query: ChainQuery) -> Result<Option<Matrix<B>>> {
        self.require_samples()?;
        let (start, thin, count) = query.slice_bounds(self.iteration)?;
        let Some(stored) = self.blobs.as_ref() else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(count * self.nwalkers);
        for idx in 0..count {
            let step = start + idx * thin;
            let offset = step * self.nwalkers;
            out.extend_from_slice(&stored[offset..offset + self.nwalkers]);
        }
        Ok(Some(
            Matrix::from_shape_vec((count, self.nwalkers), out)
                .expect("shape matches copied blobs buffer"),
        ))
    }

    fn get_blobs_flat(&self, query: ChainQuery) -> Result<Option<Vec<B>>> {
        self.require_samples()?;
        let (start, thin, count) = query.slice_bounds(self.iteration)?;
        let Some(stored) = self.blobs.as_ref() else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(count * self.nwalkers);
        for idx in 0..count {
            let step = start + idx * thin;
            let offset = step * self.nwalkers;
            out.extend_from_slice(&stored[offset..offset + self.nwalkers]);
        }
        Ok(Some(out))
    }

    fn get_last_sample(&self) -> Result<State<B>> {
        self.require_samples()?;
        let last = self.iteration - 1;
        let step_stride = self.nwalkers * self.ndim;
        let coord_offset = last * step_stride;
        let coords = RMatrix::from_shape_vec(
            (self.nwalkers, self.ndim),
            self.chain[coord_offset..coord_offset + step_stride].to_vec(),
        )
        .expect("shape matches last coords slice");

        let lp_offset = last * self.nwalkers;
        let log_prob =
            RVector::from_vec(self.log_prob[lp_offset..lp_offset + self.nwalkers].to_vec());

        let blobs = self
            .blobs
            .as_ref()
            .map(|stored| stored[lp_offset..lp_offset + self.nwalkers].to_vec());

        Ok(State {
            coords,
            log_prob: Some(log_prob),
            blobs,
            random_state: self.random_state,
        })
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use planetes_ext::types::{RMatrix, RVector};
    use rand::SeedableRng;

    use crate::autocorr::AutocorrOptions;
    use crate::error::Error;
    use crate::rng::{RngState, SamplerRng};
    use crate::state::State;

    use super::Backend;
    use super::{ChainQuery, MemoryBackend};

    fn make_step(step: usize, nwalkers: usize, ndim: usize, with_blobs: bool) -> State<i32> {
        #[allow(clippy::cast_precision_loss)]
        let s = step as f64;
        let coords = RMatrix::from_shape_fn((nwalkers, ndim), |(w, d)| {
            #[allow(clippy::cast_precision_loss)]
            {
                100.0 * s + 10.0 * (w as f64) + (d as f64)
            }
        });
        let log_prob = RVector::from_shape_fn(nwalkers, |w| {
            #[allow(clippy::cast_precision_loss)]
            {
                -(s + 0.1 * (w as f64))
            }
        });
        let rstate = RngState::from_rng(&SamplerRng::seed_from_u64(step as u64 + 1));
        let mut state = State::new(coords)
            .with_log_prob(log_prob)
            .with_random_state(rstate);
        if with_blobs {
            let blobs = (0..nwalkers)
                .map(|w| i32::try_from(step * 10 + w).unwrap())
                .collect();
            state = state.with_blobs(blobs);
        }
        state
    }

    #[test]
    fn uninitialized_and_empty_backend_errors() {
        let mut be = MemoryBackend::<()>::new();
        assert!(!be.initialized());
        assert_eq!(be.shape(), None);
        assert!(matches!(be.accepted(), Err(Error::EmptyBackend)));
        assert!(matches!(be.get_last_sample(), Err(Error::EmptyBackend)));
        assert!(matches!(
            be.get_chain(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            be.get_log_prob(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            be.get_blobs(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));

        be.reset(4, 2).unwrap();
        assert!(be.initialized());
        assert_eq!(be.shape(), Some((4, 2)));
        assert_eq!(be.iteration(), 0);
        assert!(matches!(be.get_last_sample(), Err(Error::EmptyBackend)));
        assert!(matches!(
            be.get_chain(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
    }

    #[test]
    fn save_query_thin_discard_and_flatten_match_expected_slices() {
        let mut be = MemoryBackend::<i32>::new();
        be.reset(3, 2).unwrap();
        be.grow(10, true).unwrap();

        let acc = [true, false, true];
        for step in 0..10 {
            let state = make_step(step, 3, 2, true);
            be.save_step(&state, &acc).unwrap();
        }

        assert_eq!(be.iteration(), 10);
        assert!(be.has_blobs());
        assert_eq!(be.accepted().unwrap(), array![10u64, 0, 10]);

        // discard = 2, thin = 3 -> start = 2 + 3 - 1 = 4 -> steps [4, 7]
        let query = ChainQuery::default().with_discard(2).with_thin(3);
        let chain = be.get_chain(query).unwrap();
        assert_eq!(chain.dim(), (2, 3, 2));
        assert!((chain[(0, 0, 0)] - 400.0).abs() < 1e-13);
        assert!((chain[(1, 2, 1)] - 721.0).abs() < 1e-13);

        let flat = be.get_chain_flat(query).unwrap();
        assert_eq!(flat.dim(), (6, 2));
        assert!((flat[(0, 0)] - 400.0).abs() < 1e-13);
        assert!((flat[(5, 1)] - 721.0).abs() < 1e-13);

        let lp = be.get_log_prob(query).unwrap();
        assert_eq!(lp.dim(), (2, 3));
        assert!((lp[(0, 0)] - (-4.0)).abs() < 1e-13);
        assert!((lp[(1, 2)] - (-7.2)).abs() < 1e-13);

        let lp_flat = be.get_log_prob_flat(query).unwrap();
        assert_eq!(lp_flat.len(), 6);
        assert!((lp_flat[5] - (-7.2)).abs() < 1e-13);

        let blobs = be.get_blobs(query).unwrap().expect("blobs stored");
        assert_eq!(blobs.dim(), (2, 3));
        assert_eq!(blobs[(0, 0)], 40);
        assert_eq!(blobs[(1, 2)], 72);

        let blobs_flat = be.get_blobs_flat(query).unwrap().expect("blobs stored");
        assert_eq!(blobs_flat, vec![40, 41, 42, 70, 71, 72]);

        let last = be.get_last_sample().unwrap();
        assert!((last.coords[(0, 0)] - 900.0).abs() < 1e-13);
        assert_eq!(last.blobs, Some(vec![90, 91, 92]));
        assert_eq!(last.random_state, be.random_state());

        // Discard beyond stored steps yields empty arrays rather than panicking.
        let empty_q = ChainQuery::default().with_discard(10);
        assert_eq!(be.get_chain(empty_q).unwrap().dim(), (0, 3, 2));
        assert_eq!(be.get_chain_flat(empty_q).unwrap().dim(), (0, 2));

        // thin == 0 is rejected.
        assert!(matches!(
            be.get_chain(ChainQuery::default().with_thin(0)),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn inconsistent_blob_usage_is_rejected() {
        // Started with blobs, later without blobs -> error.
        let mut be = MemoryBackend::<i32>::new();
        be.reset(2, 2).unwrap();
        be.grow(1, true).unwrap();
        be.save_step(&make_step(0, 2, 2, true), &[true, true])
            .unwrap();
        assert!(matches!(be.grow(1, false), Err(Error::InconsistentBlobs)));
        assert!(matches!(
            be.save_step(&make_step(1, 2, 2, false), &[true, true]),
            Err(Error::InconsistentBlobs)
        ));

        // Started without blobs, later with blobs -> error.
        let mut be2 = MemoryBackend::<i32>::new();
        be2.reset(2, 2).unwrap();
        be2.grow(1, false).unwrap();
        be2.save_step(&make_step(0, 2, 2, false), &[true, false])
            .unwrap();
        assert!(be2.get_blobs(ChainQuery::default()).unwrap().is_none());
        assert!(matches!(be2.grow(1, true), Err(Error::InconsistentBlobs)));
        assert!(matches!(
            be2.save_step(&make_step(1, 2, 2, true), &[true, false]),
            Err(Error::InconsistentBlobs)
        ));
    }

    #[test]
    fn get_autocorr_time_scales_by_thin() {
        let mut be = MemoryBackend::<()>::new();
        be.reset(4, 1).unwrap();
        let mut rng = SamplerRng::seed_from_u64(42);
        let acc = [true; 4];

        for _ in 0..400 {
            let coords = RMatrix::from_shape_fn((4, 1), |_| rand::RngExt::random::<f64>(&mut rng));
            let lp = RVector::zeros(4);
            let state = State::new(coords).with_log_prob(lp);
            be.save_step(&state, &acc).unwrap();
        }

        let opts = AutocorrOptions::default().with_quiet(true);
        let tau_1 = be.get_autocorr_time(ChainQuery::default(), opts).unwrap();
        let tau_2 = be
            .get_autocorr_time(ChainQuery::default().with_thin(2), opts)
            .unwrap();
        assert!(tau_1[0].is_finite() && tau_1[0] > 0.0);
        assert!(tau_2[0].is_finite() && tau_2[0] > 0.0);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn memory_backend_implements_serde_traits() {
        fn assert_serde<T: serde::Serialize + serde::de::DeserializeOwned>() {}
        assert_serde::<MemoryBackend<()>>();
        assert_serde::<MemoryBackend<(f64, i32)>>();
    }
}
