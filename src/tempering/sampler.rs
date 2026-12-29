//! Tempered ensemble MCMC sampler integrated with `compere`'s executors,
//! diagnostics, and query interface.

use ndarray::{Array2, Array4, ArrayView2};
use planetes_ext::types::{Matrix, RMatrix, RTensor, RVecView, RVector, Vector};
use rand::{RngExt, SeedableRng};

use crate::autocorr::AutocorrOptions;
use crate::autocorr::integrated_time;
use crate::backends::ChainQuery;
use crate::ensemble::SampleOptions;
use crate::error::Error;
use crate::error::Result;
use crate::model::Serial;
use crate::model::{Executor, LogProb};
use crate::rng::{RngState, SamplerRng};
use crate::tempering::evidence::thermodynamic_integration_log_evidence;
use crate::tempering::ladder::normalize_ladder;

/// Combined log-likelihood and log-prior target for [`TemperedSampler`].
///
/// Implements [`LogProb`] with `Blob = f64` (storing `(log_likelihood,
/// log_prior)`), so any [`Executor`] (including [`Serial`] and
/// [`crate::RayonPool`]) works directly with [`TemperedSampler`].
#[derive(Debug, Clone, Copy)]
pub struct LikePrior<L, P> {
    log_likelihood: L,
    log_prior: P,
}

impl<L, P> LikePrior<L, P> {
    /// Combines a log-likelihood callable and a log-prior callable.
    #[must_use]
    pub const fn new(log_likelihood: L, log_prior: P) -> Self {
        Self {
            log_likelihood,
            log_prior,
        }
    }
}

impl<L, P> LogProb for LikePrior<L, P>
where
    L: Fn(&[f64]) -> f64,
    P: Fn(&[f64]) -> f64,
{
    type Blob = f64;
    const HAS_BLOBS: bool = true;
    const IS_VECTORIZED: bool = false;

    fn ln_prob(&self, coords: &[f64]) -> (f64, f64) {
        let lp = (self.log_prior)(coords);
        if lp.is_nan() {
            return (f64::NAN, lp);
        }
        if lp == f64::NEG_INFINITY {
            // Avoid evaluating the likelihood outside prior support so
            // beta == 0 never encounters 0 * (-inf).
            return (0.0, lp);
        }
        let ll = (self.log_likelihood)(coords);
        (ll, lp)
    }
}

/// Snapshot of a tempered ensemble at a single iteration.
#[derive(Debug, Clone, PartialEq)]
pub struct TemperedState {
    /// Walker coordinates of shape `(ntemps, nwalkers, ndim)`.
    pub coords: RTensor,
    /// Tempered log-posterior values $\beta_{k} \ln \mathcal{L} + \ln p$ of
    /// shape `(ntemps, nwalkers)`.
    pub log_prob: RMatrix,
    /// Untempered log-likelihood values $\ln \mathcal{L}$ of shape
    /// `(ntemps, nwalkers)`.
    pub log_likelihood: RMatrix,
    /// Current inverse-temperature ladder $\beta_{k}$ of length `ntemps`.
    pub betas: RVector,
    /// Total proposal steps elapsed since initialization.
    pub time: usize,
    /// Accepted within-temperature proposals in the last step `(ntemps, nwalkers)`.
    pub jumps_accepted: Matrix<u64>,
    /// Accepted swaps between adjacent temperatures in the last step `(ntemps - 1,)`.
    pub swaps_accepted: Vector<u64>,
    /// Snapshot of the sampler RNG state after this step.
    pub random_state: RngState,
}

#[derive(Debug, Clone)]
struct TemperedStorage {
    ntemps: usize,
    nwalkers: usize,
    ndim: usize,
    iteration: usize,
    coords: Vec<f64>,
    log_prob: Vec<f64>,
    log_likelihood: Vec<f64>,
    betas: Vec<f64>,
    jumps_proposed: Matrix<u64>,
    jumps_accepted: Matrix<u64>,
    swaps_proposed: Vector<u64>,
    swaps_accepted: Vector<u64>,
}

impl TemperedStorage {
    fn new(ntemps: usize, nwalkers: usize, ndim: usize) -> Self {
        Self {
            ntemps,
            nwalkers,
            ndim,
            iteration: 0,
            coords: Vec::new(),
            log_prob: Vec::new(),
            log_likelihood: Vec::new(),
            betas: Vec::new(),
            jumps_proposed: Matrix::zeros((ntemps, nwalkers)),
            jumps_accepted: Matrix::zeros((ntemps, nwalkers)),
            swaps_proposed: Vector::zeros(ntemps.saturating_sub(1)),
            swaps_accepted: Vector::zeros(ntemps.saturating_sub(1)),
        }
    }

    fn clear(&mut self) {
        self.iteration = 0;
        self.coords.clear();
        self.log_prob.clear();
        self.log_likelihood.clear();
        self.betas.clear();
        self.jumps_proposed.fill(0);
        self.jumps_accepted.fill(0);
        self.swaps_proposed.fill(0);
        self.swaps_accepted.fill(0);
    }

    fn reserve(&mut self, ngrow: usize) {
        self.coords
            .reserve(ngrow * self.ntemps * self.nwalkers * self.ndim);
        self.log_prob.reserve(ngrow * self.ntemps * self.nwalkers);
        self.log_likelihood
            .reserve(ngrow * self.ntemps * self.nwalkers);
        self.betas.reserve(ngrow * self.ntemps);
    }

    fn record_acceptance(&mut self, jumps: &Matrix<u64>, swaps: &Vector<u64>) {
        self.jumps_proposed += 1;
        self.jumps_accepted += jumps;
        if self.ntemps > 1 {
            let nw = self.nwalkers as u64;
            for v in &mut self.swaps_proposed {
                *v += nw;
            }
            self.swaps_accepted += swaps;
        }
    }

    fn push_state(&mut self, state: &TemperedState) {
        self.coords.extend(state.coords.iter().copied());
        self.log_prob.extend(state.log_prob.iter().copied());
        self.log_likelihood
            .extend(state.log_likelihood.iter().copied());
        self.betas.extend(state.betas.iter().copied());
        self.iteration += 1;
    }
}

/// Tempered ensemble MCMC sampler with optional dynamic ladder adaptation
/// (Vousden, Farr & Mandel 2016).
///
/// Mirrors [`crate::EnsembleSampler`] by sharing [`Serial`],
/// [`crate::RayonPool`], [`SampleOptions`], [`ChainQuery`],
/// [`AutocorrOptions`], and [`SamplerRng`].
pub struct TemperedSampler<L, P, E = Serial>
where
    L: Fn(&[f64]) -> f64,
    P: Fn(&[f64]) -> f64,
    E: Executor<LikePrior<L, P>>,
{
    ntemps: usize,
    nwalkers: usize,
    ndim: usize,
    initial_betas: RVector,
    model: LikePrior<L, P>,
    executor: E,
    rng: SamplerRng,
    adaptive: bool,
    adaptation_lag: f64,
    adaptation_time: f64,
    scale_factor: f64,
    storage: TemperedStorage,
    previous_state: Option<TemperedState>,
}

impl<L, P> TemperedSampler<L, P, Serial>
where
    L: Fn(&[f64]) -> f64,
    P: Fn(&[f64]) -> f64,
{
    /// Creates a tempered ensemble sampler with [`Serial`] execution,
    /// non-adaptive ladder (`adaptive = false`), stretch scale `a = 2.0`,
    /// `adaptation_lag = 10_000`, `adaptation_time = 100`, and an OS-seeded
    /// [`SamplerRng`].
    ///
    /// `betas` is validated and sorted in descending order via
    /// [`normalize_ladder`].
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidArgument`] if `ndim == 0`, `nwalkers` is zero
    ///   or odd, or `betas` is invalid.
    /// - Returns [`Error::TooFewWalkers`] if `nwalkers < 2 * ndim`.
    #[allow(clippy::needless_pass_by_value)]
    pub fn new(
        nwalkers: usize,
        ndim: usize,
        log_likelihood: L,
        log_prior: P,
        betas: RVecView<'_>,
    ) -> Result<Self> {
        if ndim == 0 {
            return Err(Error::InvalidArgument("ndim must be at least 1".to_owned()));
        }
        if nwalkers == 0 || !nwalkers.is_multiple_of(2) {
            return Err(Error::InvalidArgument(format!(
                "nwalkers must be positive and even, got {nwalkers}"
            )));
        }
        if nwalkers < 2 * ndim {
            return Err(Error::TooFewWalkers {
                nwalkers,
                min_required: 2 * ndim,
            });
        }

        let sorted_betas = normalize_ladder(betas)?;
        let ntemps = sorted_betas.len();

        Ok(Self {
            ntemps,
            nwalkers,
            ndim,
            initial_betas: sorted_betas,
            model: LikePrior::new(log_likelihood, log_prior),
            executor: Serial,
            rng: rand::make_rng(),
            adaptive: false,
            adaptation_lag: 10_000.0,
            adaptation_time: 100.0,
            scale_factor: 2.0,
            storage: TemperedStorage::new(ntemps, nwalkers, ndim),
            previous_state: None,
        })
    }
}

impl<L, P, E> TemperedSampler<L, P, E>
where
    L: Fn(&[f64]) -> f64,
    P: Fn(&[f64]) -> f64,
    E: Executor<LikePrior<L, P>>,
{
    /// Replaces the [`Executor`] (for example, switching to
    /// `RayonPool::global()`).
    #[must_use]
    pub fn with_executor<E2: Executor<LikePrior<L, P>>>(
        self,
        executor: E2,
    ) -> TemperedSampler<L, P, E2> {
        TemperedSampler {
            ntemps: self.ntemps,
            nwalkers: self.nwalkers,
            ndim: self.ndim,
            initial_betas: self.initial_betas,
            model: self.model,
            executor,
            rng: self.rng,
            adaptive: self.adaptive,
            adaptation_lag: self.adaptation_lag,
            adaptation_time: self.adaptation_time,
            scale_factor: self.scale_factor,
            storage: self.storage,
            previous_state: self.previous_state,
        }
    }

    /// Replaces the internal [`SamplerRng`].
    #[must_use]
    pub const fn with_rng(mut self, rng: SamplerRng) -> Self {
        self.rng = rng;
        self
    }

    /// Seeds the internal [`SamplerRng`] deterministically from `seed`.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng = SamplerRng::seed_from_u64(seed);
        self
    }

    /// Enables or disables dynamic temperature ladder adaptation during
    /// sampling (default `false`).
    #[must_use]
    pub const fn with_adaptive(mut self, adaptive: bool) -> Self {
        self.adaptive = adaptive;
        self
    }

    /// Sets the stretch-move proposal scale factor $a > 1$ (default `2.0`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `scale_factor` is not finite or
    /// $\le 1$.
    pub fn with_scale_factor(mut self, scale_factor: f64) -> Result<Self> {
        if !scale_factor.is_finite() || scale_factor <= 1.0 {
            return Err(Error::InvalidArgument(format!(
                "scale_factor must be finite and greater than 1, got {scale_factor}"
            )));
        }
        self.scale_factor = scale_factor;
        Ok(self)
    }

    /// Configures hyperbolic adaptation decay parameters `adaptation_lag`
    /// ($t_{0} > 0$, default `10_000`) and `adaptation_time` ($\nu > 0$,
    /// default `100`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if either parameter is not finite or
    /// $\le 0$.
    pub fn with_adaptation_params(
        mut self,
        adaptation_lag: f64,
        adaptation_time: f64,
    ) -> Result<Self> {
        if !adaptation_lag.is_finite() || adaptation_lag <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "adaptation_lag must be finite and positive, got {adaptation_lag}"
            )));
        }
        if !adaptation_time.is_finite() || adaptation_time <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "adaptation_time must be finite and positive, got {adaptation_time}"
            )));
        }
        self.adaptation_lag = adaptation_lag;
        self.adaptation_time = adaptation_time;
        Ok(self)
    }

    /// Number of temperatures in the ladder.
    #[must_use]
    pub const fn ntemps(&self) -> usize {
        self.ntemps
    }

    /// Number of walkers per temperature.
    #[must_use]
    pub const fn nwalkers(&self) -> usize {
        self.nwalkers
    }

    /// Dimensionality of the parameter space.
    #[must_use]
    pub const fn ndim(&self) -> usize {
        self.ndim
    }

    /// Number of stored steps currently recorded.
    #[must_use]
    pub const fn iteration(&self) -> usize {
        self.storage.iteration
    }

    /// Initial inverse-temperature ladder configured on this sampler.
    #[must_use]
    pub fn initial_betas(&self) -> RVecView<'_> {
        self.initial_betas.view()
    }

    /// Snapshot of the sampler's current [`RngState`].
    #[must_use]
    pub fn random_state(&self) -> RngState {
        RngState::from_rng(&self.rng)
    }

    /// Restores the sampler's internal RNG to `state`.
    pub fn set_random_state(&mut self, state: RngState) {
        self.rng = state.to_rng();
    }

    /// Clears all stored samples, acceptance counters, and cached state.
    pub fn reset(&mut self) {
        self.storage.clear();
        self.previous_state = None;
    }

    /// Starts streaming tempered MCMC steps from `initial_coords` of shape
    /// `(ntemps, nwalkers, ndim)`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InvalidArgument`] if `opts.thin_by == 0` or
    ///   `opts.iterations.is_none() && opts.store`.
    /// - Returns [`Error::ShapeMismatch`] if `initial_coords` does not match
    ///   `(ntemps, nwalkers, ndim)`.
    /// - Returns [`Error::NonFiniteState`] if any coordinate is non-finite, if
    ///   the target returns `NaN`, or if any walker starts outside posterior
    ///   support ($\ln \pi_{\beta} = -\infty$).
    pub fn sample<'a>(
        &'a mut self,
        initial_coords: RTensor,
        opts: SampleOptions<'a>,
    ) -> Result<TemperedSampleIter<'a, L, P, E>> {
        validate_sample_opts(&opts)?;

        if initial_coords.dim() != (self.ntemps, self.nwalkers, self.ndim) {
            return Err(Error::ShapeMismatch {
                expected: format!("({}, {}, {})", self.ntemps, self.nwalkers, self.ndim),
                actual: format!("{:?}", initial_coords.dim()),
            });
        }

        let (log_likelihood, log_prior) =
            eval_grid(&self.model, &self.executor, &initial_coords, self.ndim)?;
        let betas = self.initial_betas.clone();
        let mut log_prob = RMatrix::zeros((self.ntemps, self.nwalkers));
        for t in 0..self.ntemps {
            let beta = betas[t];
            for w in 0..self.nwalkers {
                let lp_val =
                    tempered_log_likelihood(log_likelihood[(t, w)], beta) + log_prior[(t, w)];
                if lp_val == f64::NEG_INFINITY {
                    return Err(Error::NonFiniteState(
                        "initial walkers lie outside posterior support",
                    ));
                }
                log_prob[(t, w)] = lp_val;
            }
        }

        let state = TemperedState {
            coords: initial_coords,
            log_prob,
            log_likelihood,
            betas,
            time: 0,
            jumps_accepted: Matrix::zeros((self.ntemps, self.nwalkers)),
            swaps_accepted: Vector::zeros(self.ntemps.saturating_sub(1)),
            random_state: RngState::from_rng(&self.rng),
        };

        Ok(self.start_iter(state, opts))
    }

    /// Runs `nsteps` tempered MCMC steps from `initial_coords` and returns the
    /// final [`TemperedState`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `nsteps == 0` or propagates any
    /// error from [`Self::sample`].
    pub fn run_mcmc(
        &mut self,
        initial_coords: RTensor,
        nsteps: usize,
        opts: SampleOptions<'_>,
    ) -> Result<TemperedState> {
        if nsteps == 0 {
            return Err(Error::InvalidArgument(
                "nsteps must be at least 1".to_owned(),
            ));
        }
        let opts = opts.with_iterations(Some(nsteps));
        let mut last = None;
        for step in self.sample(initial_coords, opts)? {
            last = Some(step?);
        }
        last.ok_or(Error::EmptyBackend)
    }

    /// Continues sampling for `nsteps` additional steps from the previous
    /// [`TemperedState`], preserving the adapted temperature ladder and elapsed
    /// step count.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no previous state exists,
    /// [`Error::InvalidArgument`] if `nsteps == 0` or `opts` are invalid, or
    /// any evaluation error.
    pub fn resume_mcmc(&mut self, nsteps: usize, opts: SampleOptions<'_>) -> Result<TemperedState> {
        if nsteps == 0 {
            return Err(Error::InvalidArgument(
                "nsteps must be at least 1".to_owned(),
            ));
        }
        let Some(prev) = self.previous_state.clone() else {
            return Err(Error::EmptyBackend);
        };
        let opts = opts.with_iterations(Some(nsteps));
        validate_sample_opts(&opts)?;
        let mut last = None;
        for step in self.start_iter(prev, opts) {
            last = Some(step?);
        }
        last.ok_or(Error::EmptyBackend)
    }

    fn start_iter<'a>(
        &'a mut self,
        state: TemperedState,
        opts: SampleOptions<'a>,
    ) -> TemperedSampleIter<'a, L, P, E> {
        if opts.store
            && let Some(nsteps) = opts.iterations
        {
            self.storage.reserve(nsteps);
        }
        let total_proposals = opts.iterations.and_then(|n| n.checked_mul(opts.thin_by));
        TemperedSampleIter {
            sampler: self,
            state,
            opts,
            yielded: 0,
            proposals_done: 0,
            total_proposals,
        }
    }

    /// Mean within-temperature jump acceptance fraction with shape
    /// `(ntemps, nwalkers)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no proposals have been executed.
    #[allow(clippy::cast_precision_loss)]
    pub fn jump_acceptance_fraction(&self) -> Result<RMatrix> {
        if self.storage.jumps_proposed.iter().all(|&v| v == 0) {
            return Err(Error::EmptyBackend);
        }
        Ok(RMatrix::from_shape_fn(
            (self.ntemps, self.nwalkers),
            |idx| self.storage.jumps_accepted[idx] as f64 / self.storage.jumps_proposed[idx] as f64,
        ))
    }

    /// Adjacent-temperature swap acceptance fraction of length `ntemps - 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no swaps have been proposed.
    #[allow(clippy::cast_precision_loss)]
    pub fn swap_acceptance_fraction(&self) -> Result<RVector> {
        if self.ntemps <= 1 || self.storage.swaps_proposed.iter().all(|&v| v == 0) {
            return Err(Error::EmptyBackend);
        }
        Ok(RVector::from_shape_fn(self.ntemps - 1, |i| {
            self.storage.swaps_accepted[i] as f64 / self.storage.swaps_proposed[i] as f64
        }))
    }

    /// Stored coordinates of shape `(nsteps_out, ntemps, nwalkers, ndim)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    pub fn get_chain(&self, query: ChainQuery) -> Result<Array4<f64>> {
        if self.storage.iteration == 0 {
            return Err(Error::EmptyBackend);
        }
        let (start, thin, count) = query.slice_bounds(self.storage.iteration)?;
        let step_len = self.ntemps * self.nwalkers * self.ndim;
        let mut out = Vec::with_capacity(count * step_len);
        for k in 0..count {
            let idx = start + k * thin;
            let off = idx * step_len;
            out.extend_from_slice(&self.storage.coords[off..off + step_len]);
        }
        Array4::from_shape_vec((count, self.ntemps, self.nwalkers, self.ndim), out).map_err(|e| {
            Error::InvalidArgument(format!("internal tempered chain reshape failed: {e}"))
        })
    }

    /// Cold-chain ($\beta_{0}$) coordinates of shape `(nsteps_out, nwalkers, ndim)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    pub fn get_cold_chain(&self, query: ChainQuery) -> Result<RTensor> {
        if self.storage.iteration == 0 {
            return Err(Error::EmptyBackend);
        }
        let (start, thin, count) = query.slice_bounds(self.storage.iteration)?;
        let step_len = self.ntemps * self.nwalkers * self.ndim;
        let temp_len = self.nwalkers * self.ndim;
        let mut out = Vec::with_capacity(count * temp_len);
        for k in 0..count {
            let idx = start + k * thin;
            let off = idx * step_len;
            out.extend_from_slice(&self.storage.coords[off..off + temp_len]);
        }
        RTensor::from_shape_vec((count, self.nwalkers, self.ndim), out)
            .map_err(|e| Error::InvalidArgument(format!("internal cold chain reshape failed: {e}")))
    }

    /// Flattened cold-chain ($\beta_{0}$) coordinates of shape
    /// `(nsteps_out * nwalkers, ndim)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    pub fn get_cold_chain_flat(&self, query: ChainQuery) -> Result<RMatrix> {
        let cold = self.get_cold_chain(query)?;
        let (nsteps, nwalkers, ndim) = cold.dim();
        cold.into_shape_with_order((nsteps * nwalkers, ndim))
            .map_err(|e| Error::InvalidArgument(format!("internal flat chain reshape failed: {e}")))
    }

    /// Stored tempered log-posterior values of shape `(nsteps_out, ntemps, nwalkers)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    pub fn get_log_prob(&self, query: ChainQuery) -> Result<RTensor> {
        slice_scalar_grid(
            &self.storage.log_prob,
            self.storage.iteration,
            self.ntemps,
            self.nwalkers,
            query,
        )
    }

    /// Stored untempered log-likelihood values of shape `(nsteps_out, ntemps, nwalkers)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    pub fn get_log_likelihood(&self, query: ChainQuery) -> Result<RTensor> {
        slice_scalar_grid(
            &self.storage.log_likelihood,
            self.storage.iteration,
            self.ntemps,
            self.nwalkers,
            query,
        )
    }

    /// Stored inverse-temperature ladder history of shape `(nsteps_out, ntemps)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no steps are stored, or
    /// [`Error::InvalidArgument`] if `query.thin == 0`.
    pub fn get_betas(&self, query: ChainQuery) -> Result<RMatrix> {
        if self.storage.iteration == 0 {
            return Err(Error::EmptyBackend);
        }
        let (start, thin, count) = query.slice_bounds(self.storage.iteration)?;
        let mut out = Vec::with_capacity(count * self.ntemps);
        for k in 0..count {
            let idx = start + k * thin;
            let off = idx * self.ntemps;
            out.extend_from_slice(&self.storage.betas[off..off + self.ntemps]);
        }
        RMatrix::from_shape_vec((count, self.ntemps), out)
            .map_err(|e| Error::InvalidArgument(format!("internal betas reshape failed: {e}")))
    }

    /// Most recently stored [`TemperedState`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no state has been recorded.
    pub fn get_last_sample(&self) -> Result<TemperedState> {
        self.previous_state.clone().ok_or(Error::EmptyBackend)
    }

    /// Integrated autocorrelation time per temperature and dimension with shape
    /// `(ntemps, ndim)`, scaled by `query.thin`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::get_chain`] or
    /// [`crate::autocorr::integrated_time`].
    #[allow(clippy::cast_precision_loss)]
    pub fn get_autocorr_time(&self, query: ChainQuery, opts: AutocorrOptions) -> Result<RMatrix> {
        let chain = self.get_chain(query)?;
        let mut out = RMatrix::zeros((self.ntemps, self.ndim));
        let scale = query.thin as f64;
        for t in 0..self.ntemps {
            let sub = chain.index_axis(ndarray::Axis(1), t);
            let tau = integrated_time(sub, opts)?;
            for d in 0..self.ndim {
                out[(t, d)] = tau[d] * scale;
            }
        }
        Ok(out)
    }

    /// Integrated autocorrelation time for the cold ($\beta_{0}$) chain of
    /// length `ndim`, scaled by `query.thin`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::get_cold_chain`] or
    /// [`crate::autocorr::integrated_time`].
    #[allow(clippy::cast_precision_loss)]
    pub fn get_cold_autocorr_time(
        &self,
        query: ChainQuery,
        opts: AutocorrOptions,
    ) -> Result<RVector> {
        let cold = self.get_cold_chain(query)?;
        let tau = integrated_time(cold.view(), opts)?;
        Ok(tau * (query.thin as f64))
    }

    /// Estimates the Bayesian log-evidence $(\ln Z, \Delta \ln Z)$ via
    /// thermodynamic integration after discarding `discard` initial stored
    /// steps, using the final temperature ladder.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::EmptyBackend`] if no steps remain after `discard`.
    /// - Propagates any error from [`thermodynamic_integration_log_evidence`].
    #[allow(clippy::cast_precision_loss)]
    pub fn log_evidence_estimate(&self, discard: usize) -> Result<(f64, f64)> {
        if self.storage.iteration == 0 || discard >= self.storage.iteration {
            return Err(Error::EmptyBackend);
        }

        let n_used = self.storage.iteration - discard;
        let step_len = self.ntemps * self.nwalkers;
        let mut mean_ll = RVector::zeros(self.ntemps);
        let inv_count = 1.0 / ((n_used * self.nwalkers) as f64);

        for step in discard..self.storage.iteration {
            let step_off = step * step_len;
            for t in 0..self.ntemps {
                let row_off = step_off + t * self.nwalkers;
                let mut sum = 0.0;
                for w in 0..self.nwalkers {
                    sum += self.storage.log_likelihood[row_off + w];
                }
                mean_ll[t] += sum * inv_count;
            }
        }

        let last_beta_off = (self.storage.iteration - 1) * self.ntemps;
        let last_betas =
            RVecView::from(&self.storage.betas[last_beta_off..last_beta_off + self.ntemps]);
        thermodynamic_integration_log_evidence(last_betas, mean_ll.view())
    }

    fn step_state(&mut self, state: &mut TemperedState) -> Result<()> {
        self.stretch_step(state)?;
        self.swap_step(state);

        if self.adaptive && self.ntemps > 1 {
            self.adapt_ladder(state);
        }

        state.time += 1;
        state.random_state = RngState::from_rng(&self.rng);
        Ok(())
    }

    #[allow(clippy::cast_precision_loss)]
    fn stretch_step(&mut self, state: &mut TemperedState) -> Result<()> {
        state.jumps_accepted.fill(0);
        let half = self.nwalkers / 2;
        let ln_a = self.scale_factor.ln();
        let ndim_f64 = self.ndim as f64;
        let batch_rows = self.ntemps * half;

        let mut z_vals = vec![0.0_f64; batch_rows];
        let mut proposed = Array2::<f64>::zeros((batch_rows, self.ndim));

        for half_idx in 0..2 {
            let comp_idx = 1 - half_idx;

            for t in 0..self.ntemps {
                for k in 0..half {
                    let row = t * half + k;
                    let w_upd = 2 * k + half_idx;
                    let partner_k = self.rng.random_range(0..half);
                    let w_comp = 2 * partner_k + comp_idx;

                    let u = self.rng.random_range(-ln_a..ln_a);
                    let z = u.exp();
                    z_vals[row] = z;

                    for d in 0..self.ndim {
                        let c = state.coords[(t, w_comp, d)];
                        let x = state.coords[(t, w_upd, d)];
                        proposed[(row, d)] = c + z * (x - c);
                    }
                }
            }

            let results = eval_flat(&self.model, &self.executor, proposed.view())?;

            for t in 0..self.ntemps {
                let beta = state.betas[t];
                for k in 0..half {
                    let row = t * half + k;
                    let w_upd = 2 * k + half_idx;
                    let (log_like, log_prior) = results[row];
                    let y_log_prob = tempered_log_likelihood(log_like, beta) + log_prior;
                    let z = z_vals[row];
                    let log_accept = ndim_f64 * z.ln() + y_log_prob - state.log_prob[(t, w_upd)];

                    let u: f64 = self.rng.random();
                    if u.ln() < log_accept {
                        for d in 0..self.ndim {
                            state.coords[(t, w_upd, d)] = proposed[(row, d)];
                        }
                        state.log_prob[(t, w_upd)] = y_log_prob;
                        state.log_likelihood[(t, w_upd)] = log_like;
                        state.jumps_accepted[(t, w_upd)] = 1;
                    }
                }
            }
        }

        Ok(())
    }

    fn swap_step(&mut self, state: &mut TemperedState) {
        state.swaps_accepted.fill(0);
        if self.ntemps <= 1 {
            return;
        }

        let mut hot_perm: Vec<usize> = (0..self.nwalkers).collect();
        let mut cold_perm: Vec<usize> = (0..self.nwalkers).collect();

        for i in (1..self.ntemps).rev() {
            let dbeta = state.betas[i - 1] - state.betas[i];
            shuffle_indices(&mut hot_perm, &mut self.rng);
            shuffle_indices(&mut cold_perm, &mut self.rng);

            let mut accepted_count = 0_u64;
            for k in 0..self.nwalkers {
                let w_hot = hot_perm[k];
                let w_cold = cold_perm[k];

                let like_hot = state.log_likelihood[(i, w_hot)];
                let like_cold = state.log_likelihood[(i - 1, w_cold)];
                let p_accept = dbeta * (like_hot - like_cold);
                let r_accept = self.rng.random::<f64>().ln();

                if p_accept > r_accept {
                    accepted_count += 1;

                    for d in 0..self.ndim {
                        let tmp = state.coords[(i, w_hot, d)];
                        state.coords[(i, w_hot, d)] = state.coords[(i - 1, w_cold, d)];
                        state.coords[(i - 1, w_cold, d)] = tmp;
                    }

                    let post_hot = state.log_prob[(i, w_hot)];
                    let post_cold = state.log_prob[(i - 1, w_cold)];

                    state.log_likelihood[(i, w_hot)] = like_cold;
                    state.log_likelihood[(i - 1, w_cold)] = like_hot;
                    state.log_prob[(i, w_hot)] = post_cold - dbeta * like_cold;
                    state.log_prob[(i - 1, w_cold)] = post_hot + dbeta * like_hot;
                }
            }

            state.swaps_accepted[i - 1] = accepted_count;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn adapt_ladder(&self, state: &mut TemperedState) {
        if self.ntemps <= 2 {
            return;
        }

        let nw = self.nwalkers as f64;
        let decay = self.adaptation_lag / (state.time as f64 + self.adaptation_lag);
        let kappa = decay / self.adaptation_time;

        let mut new_betas = state.betas.clone();
        let mut temp_accum = 1.0 / state.betas[0];

        for k in 0..(self.ntemps - 2) {
            let r_lo = state.swaps_accepted[k] as f64 / nw;
            let r_hi = state.swaps_accepted[k + 1] as f64 / nw;
            let ds = kappa * (r_lo - r_hi);
            let delta_t = (1.0 / state.betas[k + 1] - 1.0 / state.betas[k]) * ds.exp();
            temp_accum += delta_t;
            new_betas[k + 1] = 1.0 / temp_accum;
        }

        for t in 1..(self.ntemps - 1) {
            let dbeta = new_betas[t] - state.betas[t];
            state.betas[t] = new_betas[t];
            for w in 0..self.nwalkers {
                let ll = state.log_likelihood[(t, w)];
                state.log_prob[(t, w)] += tempered_log_likelihood(ll, dbeta);
            }
        }
    }
}

/// Lazy iterator returned by [`TemperedSampler::sample`].
pub struct TemperedSampleIter<'a, L, P, E>
where
    L: Fn(&[f64]) -> f64,
    P: Fn(&[f64]) -> f64,
    E: Executor<LikePrior<L, P>>,
{
    sampler: &'a mut TemperedSampler<L, P, E>,
    state: TemperedState,
    opts: SampleOptions<'a>,
    yielded: usize,
    proposals_done: usize,
    total_proposals: Option<usize>,
}

impl<L, P, E> TemperedSampleIter<'_, L, P, E>
where
    L: Fn(&[f64]) -> f64,
    P: Fn(&[f64]) -> f64,
    E: Executor<LikePrior<L, P>>,
{
    /// Shared reference to the underlying [`TemperedSampler`] for live
    /// convergence monitoring while streaming steps.
    #[must_use]
    pub const fn sampler(&self) -> &TemperedSampler<L, P, E> {
        self.sampler
    }
}

impl<L, P, E> Iterator for TemperedSampleIter<'_, L, P, E>
where
    L: Fn(&[f64]) -> f64,
    P: Fn(&[f64]) -> f64,
    E: Executor<LikePrior<L, P>>,
{
    type Item = Result<TemperedState>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(limit) = self.opts.iterations
            && self.yielded >= limit
        {
            return None;
        }

        for sub_step in 0..self.opts.thin_by {
            if let Err(err) = self.sampler.step_state(&mut self.state) {
                return Some(Err(err));
            }
            self.sampler
                .storage
                .record_acceptance(&self.state.jumps_accepted, &self.state.swaps_accepted);
            self.proposals_done += 1;

            if self.opts.store && sub_step + 1 == self.opts.thin_by {
                self.sampler.storage.push_state(&self.state);
            }

            if let Some(cb) = self.opts.progress.as_mut() {
                cb(self.proposals_done, self.total_proposals);
            }
        }

        self.yielded += 1;
        let snapshot = self.state.clone();
        self.sampler.previous_state = Some(snapshot.clone());
        Some(Ok(snapshot))
    }
}

fn validate_sample_opts(opts: &SampleOptions<'_>) -> Result<()> {
    if opts.iterations.is_none() && opts.store {
        return Err(Error::InvalidArgument(
            "store must be false when iterations is None".to_owned(),
        ));
    }
    if opts.thin_by == 0 {
        return Err(Error::InvalidArgument(
            "thin_by must be at least 1".to_owned(),
        ));
    }
    Ok(())
}

#[inline]
fn tempered_log_likelihood(log_likelihood: f64, beta: f64) -> f64 {
    let prod = log_likelihood * beta;
    if prod.is_nan() {
        f64::NEG_INFINITY
    } else {
        prod
    }
}

fn shuffle_indices(indices: &mut [usize], rng: &mut SamplerRng) {
    for i in (1..indices.len()).rev() {
        let j = rng.random_range(0..=i);
        indices.swap(i, j);
    }
}

#[allow(clippy::needless_pass_by_value)]
fn eval_flat<L, P, E>(
    model: &LikePrior<L, P>,
    executor: &E,
    coords: ArrayView2<'_, f64>,
) -> Result<Vec<(f64, f64)>>
where
    L: Fn(&[f64]) -> f64,
    P: Fn(&[f64]) -> f64,
    E: Executor<LikePrior<L, P>>,
{
    if coords.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFiniteState(
            "walker coordinates contain non-finite values",
        ));
    }

    let results = executor.eval_batch(model, coords);
    if results.len() != coords.nrows() {
        return Err(Error::ShapeMismatch {
            expected: format!("({},)", coords.nrows()),
            actual: format!("({},)", results.len()),
        });
    }

    for &(ll, lp) in &results {
        if lp.is_nan() {
            return Err(Error::NonFiniteState("log-prior returned NaN"));
        }
        if ll.is_nan() {
            return Err(Error::NonFiniteState("log-likelihood returned NaN"));
        }
    }

    Ok(results)
}

fn eval_grid<L, P, E>(
    model: &LikePrior<L, P>,
    executor: &E,
    coords: &RTensor,
    ndim: usize,
) -> Result<(RMatrix, RMatrix)>
where
    L: Fn(&[f64]) -> f64,
    P: Fn(&[f64]) -> f64,
    E: Executor<LikePrior<L, P>>,
{
    let (ntemps, nwalkers, _) = coords.dim();
    let owned = coords.as_standard_layout();
    let flat = owned
        .to_shape((ntemps * nwalkers, ndim))
        .expect("contiguous 3D coords reshape cleanly");
    let results = eval_flat(model, executor, flat.view())?;

    let mut log_likelihood = RMatrix::zeros((ntemps, nwalkers));
    let mut log_prior = RMatrix::zeros((ntemps, nwalkers));
    for t in 0..ntemps {
        for w in 0..nwalkers {
            let (ll, lp) = results[t * nwalkers + w];
            log_likelihood[(t, w)] = ll;
            log_prior[(t, w)] = lp;
        }
    }
    Ok((log_likelihood, log_prior))
}

fn slice_scalar_grid(
    buf: &[f64],
    iteration: usize,
    ntemps: usize,
    nwalkers: usize,
    query: ChainQuery,
) -> Result<RTensor> {
    if iteration == 0 {
        return Err(Error::EmptyBackend);
    }
    let (start, thin, count) = query.slice_bounds(iteration)?;
    let step_len = ntemps * nwalkers;
    let mut out = Vec::with_capacity(count * step_len);
    for k in 0..count {
        let idx = start + k * thin;
        let off = idx * step_len;
        out.extend_from_slice(&buf[off..off + step_len]);
    }
    Ok(RTensor::from_shape_vec((count, ntemps, nwalkers), out)
        .expect("scalar grid buffer matches 3D shape"))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use planetes_ext::linalg::DenseMatrix;
    use planetes_ext::types::{RMatrix, RTensor, RVector};
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_distr::StandardNormal;

    use super::TemperedSampler;
    use crate::autocorr::AutocorrOptions;
    use crate::backends::ChainQuery;
    use crate::ensemble::SampleOptions;
    use crate::error::Error;
    #[cfg(feature = "rayon")]
    use crate::model::RayonPool;
    use crate::rng::SamplerRng;
    use crate::tempering::ladder::make_ladder;

    fn log_unit_ball_volume(ndim: usize) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        if ndim.is_multiple_of(2) {
            let log_fact: f64 = (1..=(ndim / 2)).map(|i| (i as f64).ln()).sum();
            0.5 * (ndim as f64) * PI.ln() - log_fact
        } else {
            let log_double_fact: f64 = (1..=ndim).step_by(2).map(|i| (i as f64).ln()).sum();
            0.5 * ((ndim + 1) as f64) * 2.0_f64.ln() + 0.5 * ((ndim - 1) as f64) * PI.ln()
                - log_double_fact
        }
    }

    fn uniform_ball_coords(
        seed: u64,
        ntemps: usize,
        nwalkers: usize,
        ndim: usize,
        radius: f64,
    ) -> RTensor {
        let mut rng = SamplerRng::seed_from_u64(seed);
        let mut out = RTensor::zeros((ntemps, nwalkers, ndim));
        #[allow(clippy::cast_precision_loss)]
        let inv_d = 1.0 / (ndim as f64);
        for t in 0..ntemps {
            for w in 0..nwalkers {
                let mut v = vec![0.0_f64; ndim];
                let mut norm2 = 0.0;
                for val in &mut v {
                    let g: f64 = rng.sample(StandardNormal);
                    *val = g;
                    norm2 += g * g;
                }
                let r = radius * rng.random::<f64>().powf(inv_d) / norm2.sqrt();
                for d in 0..ndim {
                    out[(t, w, d)] = v[d] * r;
                }
            }
        }
        out
    }

    fn isotropic_log_like(x: &[f64]) -> f64 {
        -0.5 * x.iter().map(|v| v * v).sum::<f64>()
    }

    fn flat_prior(_x: &[f64]) -> f64 {
        0.0
    }

    #[test]
    fn constructor_and_option_validation() {
        let betas = make_ladder(3, Some(4), Some(50.0)).expect("ladder");

        assert!(matches!(
            TemperedSampler::new(8, 0, isotropic_log_like, flat_prior, betas.view()),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            TemperedSampler::new(7, 3, isotropic_log_like, flat_prior, betas.view()),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            TemperedSampler::new(4, 3, isotropic_log_like, flat_prior, betas.view()),
            Err(Error::TooFewWalkers {
                nwalkers: 4,
                min_required: 6
            })
        ));

        let sampler = TemperedSampler::new(8, 3, isotropic_log_like, flat_prior, betas.view())
            .expect("sampler");
        assert!(matches!(
            sampler.with_scale_factor(1.0),
            Err(Error::InvalidArgument(_))
        ));

        let sampler = TemperedSampler::new(8, 3, isotropic_log_like, flat_prior, betas.view())
            .expect("sampler");
        assert!(matches!(
            sampler.with_adaptation_params(0.0, 100.0),
            Err(Error::InvalidArgument(_))
        ));

        let mut sampler = TemperedSampler::new(8, 3, isotropic_log_like, flat_prior, betas.view())
            .expect("sampler");
        let q = ChainQuery::default();
        assert!(matches!(sampler.get_chain(q), Err(Error::EmptyBackend)));
        assert!(matches!(
            sampler.get_cold_chain(q),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(sampler.get_log_prob(q), Err(Error::EmptyBackend)));
        assert!(matches!(sampler.get_betas(q), Err(Error::EmptyBackend)));
        assert!(matches!(
            sampler.get_last_sample(),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            sampler.jump_acceptance_fraction(),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            sampler.swap_acceptance_fraction(),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            sampler.resume_mcmc(2, SampleOptions::default()),
            Err(Error::EmptyBackend)
        ));

        let wrong_shape = RTensor::zeros((3, 8, 3));
        assert!(matches!(
            sampler.sample(wrong_shape, SampleOptions::default()),
            Err(Error::ShapeMismatch { .. })
        ));

        let p0 = uniform_ball_coords(1, 4, 8, 3, 2.0);
        assert!(matches!(
            sampler.sample(
                p0.clone(),
                SampleOptions::default()
                    .with_iterations(None)
                    .with_store(true)
            ),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            sampler.sample(p0, SampleOptions::default().with_thin_by(0)),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn rejects_outside_prior_and_likelihood_support_and_nan_inf() {
        let betas = make_ladder(3, Some(4), Some(50.0)).expect("ladder");
        let base_p0 = uniform_ball_coords(2, 4, 8, 3, 2.0);

        // Outside prior support
        let prior_cutoff = |x: &[f64]| {
            if x.iter().map(|v| v * v).sum::<f64>() > 9.0 {
                f64::NEG_INFINITY
            } else {
                0.0
            }
        };
        let mut s_prior =
            TemperedSampler::new(8, 3, isotropic_log_like, prior_cutoff, betas.view())
                .expect("sampler");
        let mut bad_prior = base_p0.clone();
        bad_prior[(0, 0, 0)] = 100.0;
        assert!(matches!(
            s_prior.run_mcmc(bad_prior, 2, SampleOptions::default()),
            Err(Error::NonFiniteState(_))
        ));

        // Outside likelihood support
        let pos_like = |x: &[f64]| {
            if x.iter().any(|&v| v < 0.0) {
                f64::NEG_INFINITY
            } else {
                isotropic_log_like(x)
            }
        };
        let mut s_like =
            TemperedSampler::new(8, 3, pos_like, flat_prior, betas.view()).expect("sampler");
        let mut bad_like = base_p0.mapv(f64::abs);
        bad_like[(0, 0, 0)] = -1.0;
        assert!(matches!(
            s_like.run_mcmc(bad_like, 2, SampleOptions::default()),
            Err(Error::NonFiniteState(_))
        ));

        // NaN from likelihood
        let nan_like = |x: &[f64]| {
            if x.iter().all(|&v| v == 0.0) {
                f64::NAN
            } else {
                isotropic_log_like(x)
            }
        };
        let mut s_nan =
            TemperedSampler::new(8, 3, nan_like, flat_prior, betas.view()).expect("sampler");
        let mut bad_nan = base_p0.clone();
        for d in 0..3 {
            bad_nan[(3, 0, d)] = 0.0;
        }
        assert!(matches!(
            s_nan.run_mcmc(bad_nan, 2, SampleOptions::default()),
            Err(Error::NonFiniteState(_))
        ));

        // NaN / +inf / -inf in initial coordinates
        let mut s_coords = TemperedSampler::new(8, 3, isotropic_log_like, flat_prior, betas.view())
            .expect("sampler");
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut p = base_p0.clone();
            p[(3, 0, 0)] = bad_val;
            assert!(matches!(
                s_coords.run_mcmc(p, 2, SampleOptions::default()),
                Err(Error::NonFiniteState(_))
            ));
        }
    }

    #[test]
    fn handles_neg_inf_likelihood_with_infinite_temperature_chain() {
        let betas = make_ladder(3, Some(4), Some(f64::INFINITY)).expect("inf ladder");
        assert_eq!(betas[3].to_bits(), 0.0_f64.to_bits());

        let pos_like = |x: &[f64]| {
            if x.iter().any(|&v| v < 0.0) {
                f64::NEG_INFINITY
            } else {
                isotropic_log_like(x)
            }
        };
        let cutoff_prior = |x: &[f64]| {
            if x.iter().map(|v| v * v).sum::<f64>() > 100.0 {
                f64::NEG_INFINITY
            } else {
                0.0
            }
        };

        let p0 = uniform_ball_coords(5, 4, 12, 3, 5.0).mapv(|v| v.abs() + 0.05);
        let mut sampler = TemperedSampler::new(12, 3, pos_like, cutoff_prior, betas.view())
            .expect("sampler")
            .with_seed(11);

        let last = sampler
            .run_mcmc(p0, 60, SampleOptions::default())
            .expect("run with beta=0 and -inf likelihood");
        assert!(last.log_prob.iter().all(|v| v.is_finite()));
        assert!(last.coords.iter().all(|&v| v.is_finite() && v >= 0.0));
        let swap_acc = sampler.swap_acceptance_fraction().expect("swaps");
        assert!(swap_acc.iter().all(|&r| (0.0..=1.0).contains(&r)));
        for pair in last.betas.as_slice().unwrap().windows(2) {
            assert!(pair[0] > pair[1]);
        }
    }

    #[test]
    fn resume_and_streaming_match_single_run_bit_for_bit() {
        let betas = make_ladder(3, Some(4), Some(80.0)).expect("ladder");
        let p0 = uniform_ball_coords(7, 4, 12, 3, 3.0);
        let q = ChainQuery::default();

        // Single run
        let mut single = TemperedSampler::new(12, 3, isotropic_log_like, flat_prior, betas.view())
            .expect("single")
            .with_adaptive(true)
            .with_seed(42);
        single
            .run_mcmc(p0.clone(), 20, SampleOptions::default().with_thin_by(2))
            .expect("single run");

        // Split run + resume
        let mut split = TemperedSampler::new(12, 3, isotropic_log_like, flat_prior, betas.view())
            .expect("split")
            .with_adaptive(true)
            .with_seed(42);
        split
            .run_mcmc(p0.clone(), 10, SampleOptions::default().with_thin_by(2))
            .expect("split part 1");
        split
            .resume_mcmc(10, SampleOptions::default().with_thin_by(2))
            .expect("split part 2");

        // Streaming sample iterator with live monitoring via `.sampler()`
        let mut stream = TemperedSampler::new(12, 3, isotropic_log_like, flat_prior, betas.view())
            .expect("stream")
            .with_adaptive(true)
            .with_seed(42);
        let mut iter = stream
            .sample(
                p0,
                SampleOptions::default()
                    .with_iterations(Some(20))
                    .with_thin_by(2),
            )
            .expect("sample iter");
        let mut seen = 0;
        while let Some(step) = iter.next() {
            let _state = step.expect("step");
            seen += 1;
            assert_eq!(iter.sampler().iteration(), seen);
        }
        drop(iter);

        assert_eq!(single.get_chain(q).unwrap(), split.get_chain(q).unwrap());
        assert_eq!(single.get_chain(q).unwrap(), stream.get_chain(q).unwrap());
        assert_eq!(
            single.get_cold_chain(q).unwrap(),
            split.get_cold_chain(q).unwrap()
        );
        assert_eq!(
            single.get_cold_chain_flat(q).unwrap(),
            split.get_cold_chain_flat(q).unwrap()
        );
        assert_eq!(
            single.get_log_prob(q).unwrap(),
            split.get_log_prob(q).unwrap()
        );
        assert_eq!(
            single.get_log_likelihood(q).unwrap(),
            split.get_log_likelihood(q).unwrap()
        );
        assert_eq!(single.get_betas(q).unwrap(), split.get_betas(q).unwrap());
        assert_eq!(
            single.jump_acceptance_fraction().unwrap(),
            split.jump_acceptance_fraction().unwrap()
        );
        assert_eq!(
            single.swap_acceptance_fraction().unwrap(),
            split.swap_acceptance_fraction().unwrap()
        );
        assert_eq!(single.random_state(), split.random_state());
        assert_eq!(single.random_state(), stream.random_state());
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn serial_and_rayon_are_bit_for_bit_identical() {
        let betas = make_ladder(3, Some(4), Some(80.0)).expect("ladder");
        let p0 = uniform_ball_coords(19, 4, 12, 3, 3.0);
        let q = ChainQuery::default();

        let mut serial = TemperedSampler::new(12, 3, isotropic_log_like, flat_prior, betas.view())
            .expect("serial")
            .with_adaptive(true)
            .with_seed(123);
        serial
            .run_mcmc(p0.clone(), 25, SampleOptions::default())
            .expect("serial run");

        let mut parallel =
            TemperedSampler::new(12, 3, isotropic_log_like, flat_prior, betas.view())
                .expect("parallel")
                .with_adaptive(true)
                .with_executor(RayonPool::global())
                .with_seed(123);
        parallel
            .run_mcmc(p0, 25, SampleOptions::default())
            .expect("parallel run");

        assert_eq!(serial.get_chain(q).unwrap(), parallel.get_chain(q).unwrap());
        assert_eq!(
            serial.get_log_prob(q).unwrap(),
            parallel.get_log_prob(q).unwrap()
        );
        assert_eq!(
            serial.get_log_likelihood(q).unwrap(),
            parallel.get_log_likelihood(q).unwrap()
        );
        assert_eq!(serial.get_betas(q).unwrap(), parallel.get_betas(q).unwrap());
        assert_eq!(
            serial.jump_acceptance_fraction().unwrap(),
            parallel.jump_acceptance_fraction().unwrap()
        );
        assert_eq!(
            serial.swap_acceptance_fraction().unwrap(),
            parallel.swap_acceptance_fraction().unwrap()
        );
        assert_eq!(serial.random_state(), parallel.random_state());
    }

    #[test]
    fn recovers_truncated_gaussian_posterior_and_thermodynamic_log_evidence() {
        let ndim = 3;
        let ntemps = 8;
        let nwalkers = 24;
        let cutoff = 8.0_f64;

        let cov =
            RMatrix::from_shape_vec((3, 3), vec![1.0, 0.3, -0.2, 0.3, 1.5, 0.1, -0.2, 0.1, 0.8])
                .unwrap();
        let det = 1.046_f64;
        let icov = RMatrix::from_shape_vec(
            (3, 3),
            vec![1.19, -0.26, 0.33, -0.26, 0.76, -0.16, 0.33, -0.16, 1.41],
        )
        .unwrap()
            / det;

        let quad_form = |x: &[f64]| -> f64 {
            let mut sum = 0.0;
            for i in 0..ndim {
                for j in 0..ndim {
                    sum += x[i] * icov[(i, j)] * x[j];
                }
            }
            sum
        };

        let log_like = |x: &[f64]| -0.5 * quad_form(x);
        let log_prior = |x: &[f64]| {
            if quad_form(x) > cutoff * cutoff {
                f64::NEG_INFINITY
            } else {
                0.0
            }
        };

        let betas = make_ladder(ndim, Some(ntemps), Some(200.0)).expect("ladder");
        let p0 = uniform_ball_coords(31, ntemps, nwalkers, ndim, 0.5);
        let mut sampler = TemperedSampler::new(nwalkers, ndim, log_like, log_prior, betas.view())
            .expect("sampler")
            .with_adaptive(true)
            .with_seed(31415);
        sampler
            .run_mcmc(p0, 350, SampleOptions::default())
            .expect("run tempered gaussian");

        let jump_mean = sampler.jump_acceptance_fraction().unwrap().mean().unwrap();
        let swap_mean = sampler.swap_acceptance_fraction().unwrap().mean().unwrap();
        assert!(jump_mean > 0.15, "jump acceptance too low: {jump_mean}");
        assert!(swap_mean > 0.10, "swap acceptance too low: {swap_mean}");

        let flat = sampler
            .get_cold_chain_flat(ChainQuery::default().with_discard(100))
            .expect("flat cold chain");
        let emp_mean = flat.mean_axis(ndarray::Axis(0)).unwrap();
        let emp_cov = flat.sample_cov();
        for d in 0..ndim {
            assert!(emp_mean[d].abs() < 0.15, "dim {d} mean: {}", emp_mean[d]);
            for d2 in 0..ndim {
                let err = (emp_cov[(d, d2)] - cov[(d, d2)]).abs();
                assert!(err < 0.25, "cov[{d},{d2}] err {err}");
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let exact_log_z = 0.5 * (ndim as f64) * (2.0 * PI).ln()
            - (ndim as f64) * cutoff.ln()
            - log_unit_ball_volume(ndim);
        let (log_z, dlog_z) = sampler.log_evidence_estimate(100).expect("log evidence");
        let tol = (3.0 * dlog_z).max(0.35);
        assert!(
            (log_z - exact_log_z).abs() < tol,
            "logZ={log_z:.3} +/- {dlog_z:.3} vs exact {exact_log_z:.3}"
        );

        let q50 = ChainQuery::default().with_discard(50);
        let opts0 = AutocorrOptions::default().with_tol(0.0);
        let all_tau = sampler.get_autocorr_time(q50, opts0).expect("all tau");
        assert_eq!(all_tau.dim(), (ntemps, ndim));
        assert!(all_tau.iter().all(|&t| t > 0.0 && t.is_finite()));

        let cold_tau: RVector = sampler
            .get_cold_autocorr_time(q50, opts0)
            .expect("cold tau");
        assert_eq!(cold_tau.len(), ndim);
        for d in 0..ndim {
            assert!((cold_tau[d] - all_tau[(0, d)]).abs() < 1e-14);
        }
    }
}
