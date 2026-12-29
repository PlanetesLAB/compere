//! Affine-invariant ensemble MCMC sampler and initial-state diagnostics.

use planetes_ext::linalg::DenseMatrix;
use planetes_ext::types::{Matrix, RMatView, RMatrix, RTensor, RVecView, RVector};

use crate::autocorr::AutocorrOptions;
use crate::backends::Backend;
use crate::backends::{ChainQuery, MemoryBackend};
use crate::error::Error;
use crate::error::Result;
use crate::model::Serial;
use crate::model::{Executor, LogProb};
use crate::moves::MoveContext;
use crate::moves::MoveSchedule;
use crate::rng::{RngState, SamplerRng};
use crate::state::State;

/// Progress callback receiving `(completed_proposals, total_proposals)`.
pub type ProgressCallback<'a> = Box<dyn FnMut(usize, Option<usize>) + 'a>;

/// Checks whether initial walker positions span the parameter space with an
/// acceptable 2-norm condition number ($\kappa_{2} \le 10^{8}$).
///
/// Coordinates are centered per column and rescaled by each column's maximum
/// absolute value before computing Euclidean column norms, avoiding overflow
/// across extreme parameter scales (e.g. $10^{-200}$ to $10^{200}$).
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::needless_pass_by_value)]
pub fn walkers_independent(coords: RMatView<'_>) -> bool {
    let (nwalkers, ndim) = coords.dim();
    if nwalkers == 0 || ndim == 0 {
        return false;
    }
    if coords.iter().any(|v| !v.is_finite()) {
        return false;
    }

    let inv_n = 1.0 / (nwalkers as f64);
    let mut centered = RMatrix::zeros((nwalkers, ndim));

    for d in 0..ndim {
        let mut mean = 0.0f64;
        for w in 0..nwalkers {
            mean += coords[(w, d)];
        }
        mean *= inv_n;

        let mut col_max = 0.0f64;
        for w in 0..nwalkers {
            let val = coords[(w, d)] - mean;
            centered[(w, d)] = val;
            col_max = col_max.max(val.abs());
        }
        if col_max == 0.0 || !col_max.is_finite() {
            return false;
        }

        let inv_max = 1.0 / col_max;
        let mut norm_sq = 0.0f64;
        for w in 0..nwalkers {
            let scaled = centered[(w, d)] * inv_max;
            centered[(w, d)] = scaled;
            norm_sq += scaled * scaled;
        }

        let norm = norm_sq.sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return false;
        }
        let inv_norm = 1.0 / norm;
        for w in 0..nwalkers {
            centered[(w, d)] *= inv_norm;
        }
    }

    centered.condition_number_2() <= 1e8
}

/// Options controlling [`EnsembleSampler::sample`], [`EnsembleSampler::run_mcmc`],
/// and [`EnsembleSampler::resume_mcmc`].
pub struct SampleOptions<'a> {
    /// Number of yielded steps (`None` streams indefinitely and requires `store == false`).
    pub iterations: Option<usize>,
    /// Invoke [`crate::moves::Move::tune`] after each proposal (default `false`).
    pub tune: bool,
    /// Bypass the [`walkers_independent`] initial-state check (default `false`).
    pub skip_initial_state_check: bool,
    /// Number of proposal steps executed per yielded/stored sample (default `1`).
    pub thin_by: usize,
    /// Whether yielded steps are recorded into the backend (default `true`).
    pub store: bool,
    /// Optional progress callback called after each proposal step.
    pub progress: Option<ProgressCallback<'a>>,
}

impl Default for SampleOptions<'_> {
    fn default() -> Self {
        Self {
            iterations: Some(1),
            tune: false,
            skip_initial_state_check: false,
            thin_by: 1,
            store: true,
            progress: None,
        }
    }
}

impl<'a> SampleOptions<'a> {
    /// Sets the number of yielded iterations (`None` for an infinite stream).
    #[must_use]
    pub const fn with_iterations(mut self, iterations: Option<usize>) -> Self {
        self.iterations = iterations;
        self
    }

    /// Enables or disables move tuning on each proposal.
    #[must_use]
    pub const fn with_tune(mut self, tune: bool) -> Self {
        self.tune = tune;
        self
    }

    /// Enables or disables the [`walkers_independent`] initial-state check.
    #[must_use]
    pub const fn with_skip_initial_state_check(mut self, skip: bool) -> Self {
        self.skip_initial_state_check = skip;
        self
    }

    /// Sets the thinning stride between yielded/stored steps (must be $\ge 1$).
    #[must_use]
    pub const fn with_thin_by(mut self, thin_by: usize) -> Self {
        self.thin_by = thin_by;
        self
    }

    /// Controls whether yielded samples are written to the backend.
    #[must_use]
    pub const fn with_store(mut self, store: bool) -> Self {
        self.store = store;
        self
    }

    /// Registers a progress callback called after every proposal with
    /// `(completed_proposals, total_proposals)`.
    #[must_use]
    pub fn with_progress(mut self, callback: impl FnMut(usize, Option<usize>) + 'a) -> Self {
        self.progress = Some(Box::new(callback));
        self
    }
}

/// Affine-invariant ensemble Markov chain Monte Carlo sampler.
pub struct EnsembleSampler<P, K = MemoryBackend<<P as LogProb>::Blob>, E = Serial>
where
    P: LogProb,
    K: Backend<P::Blob>,
    E: Executor<P>,
{
    nwalkers: usize,
    ndim: usize,
    model: P,
    moves: MoveSchedule,
    backend: K,
    executor: E,
    rng: SamplerRng,
    previous_state: Option<State<P::Blob>>,
}

impl<P: LogProb> EnsembleSampler<P, MemoryBackend<P::Blob>, Serial> {
    /// Creates a sampler with a fresh [`MemoryBackend`], [`Serial`] executor,
    /// default [`crate::moves::StretchMove`], and an OS-seeded [`SamplerRng`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `nwalkers == 0` or `ndim == 0`.
    pub fn new(nwalkers: usize, ndim: usize, model: P) -> Result<Self> {
        Self::with_parts(
            nwalkers,
            ndim,
            model,
            MoveSchedule::default(),
            MemoryBackend::new(),
            Serial,
        )
    }
}

impl<P, K, E> EnsembleSampler<P, K, E>
where
    P: LogProb,
    K: Backend<P::Blob>,
    E: Executor<P>,
{
    /// Creates a sampler with explicit moves, storage backend, and executor.
    ///
    /// If `backend` is already initialized, its shape is checked against
    /// `(nwalkers, ndim)`, its saved [`RngState`] (if any) is restored, and
    /// its last sample (if `iteration > 0`) is cached for [`Self::resume_mcmc`].
    /// Otherwise `backend.reset(nwalkers, ndim)` is called.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `nwalkers == 0` or `ndim == 0`,
    /// [`Error::ShapeMismatch`] if an initialized backend has a different
    /// shape, or any backend error.
    pub fn with_parts(
        nwalkers: usize,
        ndim: usize,
        model: P,
        moves: impl Into<MoveSchedule>,
        mut backend: K,
        executor: E,
    ) -> Result<Self> {
        if nwalkers == 0 || ndim == 0 {
            return Err(Error::InvalidArgument(
                "nwalkers and ndim must both be positive".to_owned(),
            ));
        }

        let (rng, previous_state) = init_backend(&mut backend, nwalkers, ndim)?;

        Ok(Self {
            nwalkers,
            ndim,
            model,
            moves: moves.into(),
            backend,
            executor,
            rng,
            previous_state,
        })
    }

    /// Replaces the proposal [`MoveSchedule`].
    #[must_use]
    pub fn with_moves(mut self, moves: impl Into<MoveSchedule>) -> Self {
        self.moves = moves.into();
        self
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
        self.rng = <SamplerRng as rand::SeedableRng>::seed_from_u64(seed);
        self
    }

    /// Replaces the [`Executor`] (for example, switching to `RayonPool::global()`).
    #[must_use]
    pub fn with_executor<E2: Executor<P>>(self, executor: E2) -> EnsembleSampler<P, K, E2> {
        EnsembleSampler {
            nwalkers: self.nwalkers,
            ndim: self.ndim,
            model: self.model,
            moves: self.moves,
            backend: self.backend,
            executor,
            rng: self.rng,
            previous_state: self.previous_state,
        }
    }

    /// Replaces the storage [`Backend`], restoring RNG and last state if the
    /// new backend is already initialized.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMismatch`] if an initialized backend does not
    /// match `(nwalkers, ndim)`, or any backend error.
    pub fn with_backend<K2: Backend<P::Blob>>(
        self,
        mut backend: K2,
    ) -> Result<EnsembleSampler<P, K2, E>> {
        let (rng, previous_state) = if backend.initialized() {
            init_backend(&mut backend, self.nwalkers, self.ndim)?
        } else {
            backend.reset(self.nwalkers, self.ndim)?;
            (self.rng, None)
        };

        Ok(EnsembleSampler {
            nwalkers: self.nwalkers,
            ndim: self.ndim,
            model: self.model,
            moves: self.moves,
            backend,
            executor: self.executor,
            rng,
            previous_state,
        })
    }

    /// Number of walkers in the ensemble.
    #[must_use]
    pub const fn nwalkers(&self) -> usize {
        self.nwalkers
    }

    /// Dimensionality of the parameter space.
    #[must_use]
    pub const fn ndim(&self) -> usize {
        self.ndim
    }

    /// Number of stored iterations recorded in the backend.
    #[must_use]
    pub fn iteration(&self) -> usize {
        self.backend.iteration()
    }

    /// Shared reference to the underlying backend.
    #[must_use]
    pub const fn backend(&self) -> &K {
        &self.backend
    }

    /// Mutable reference to the underlying backend.
    pub const fn backend_mut(&mut self) -> &mut K {
        &mut self.backend
    }

    /// Returns a snapshot of the sampler's current [`RngState`].
    #[must_use]
    pub fn random_state(&self) -> RngState {
        RngState::from_rng(&self.rng)
    }

    /// Restores the sampler's internal RNG to `state`.
    pub fn set_random_state(&mut self, state: RngState) {
        self.rng = state.to_rng();
    }

    /// Clears stored samples in the backend and resets the cached previous state.
    ///
    /// # Errors
    ///
    /// Returns any error produced by [`Backend::reset`].
    pub fn reset(&mut self) -> Result<()> {
        self.backend.reset(self.nwalkers, self.ndim)?;
        self.previous_state = None;
        Ok(())
    }

    /// Evaluates the target log-probability (and optional blobs) for `coords`
    /// of shape `(n, ndim)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteState`] if `coords` contains non-finite
    /// values or the target returns `NaN`, or [`Error::ShapeMismatch`] if a
    /// vectorized target returns the wrong batch length.
    #[allow(clippy::needless_pass_by_value)]
    pub fn compute_log_prob(
        &self,
        coords: RMatView<'_>,
    ) -> Result<(RVector, Option<Vec<P::Blob>>)> {
        eval_model(&self.model, &self.executor, coords)
    }

    /// Advances the chain lazily as an iterator yielding each thinned [`State`].
    ///
    /// The input coordinates are owned/cloned so caller arrays are never
    /// mutated.
    ///
    /// # Errors
    ///
    /// Validates `opts`, coordinate shape, finiteness, linear independence
    /// (unless `opts.skip_initial_state_check`), initial `log_prob`, and
    /// backend growth before returning the iterator.
    pub fn sample<'a>(
        &'a mut self,
        initial_state: impl Into<State<P::Blob>>,
        opts: SampleOptions<'a>,
    ) -> Result<SampleIter<'a, P, K, E>> {
        if opts.iterations.is_none() && opts.store {
            return Err(Error::InvalidArgument(
                "'store' must be false when 'iterations' is None".to_owned(),
            ));
        }
        if opts.thin_by == 0 {
            return Err(Error::InvalidArgument(
                "'thin_by' must be at least 1".to_owned(),
            ));
        }

        let mut state: State<P::Blob> = initial_state.into();
        if state.coords.dim() != (self.nwalkers, self.ndim) {
            return Err(Error::ShapeMismatch {
                expected: format!("({}, {})", self.nwalkers, self.ndim),
                actual: format!("{:?}", state.coords.dim()),
            });
        }
        if state.coords.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFiniteState(
                "initial coordinates contain non-finite values",
            ));
        }
        if !opts.skip_initial_state_check && !walkers_independent(state.coords.view()) {
            return Err(Error::DependentWalkers);
        }

        if let Some(rstate) = state.random_state {
            self.set_random_state(rstate);
        }

        if let Some(lp) = state.log_prob.as_ref() {
            if lp.len() != self.nwalkers {
                return Err(Error::ShapeMismatch {
                    expected: format!("({},)", self.nwalkers),
                    actual: format!("({},)", lp.len()),
                });
            }
            if lp.iter().any(|v| v.is_nan()) {
                return Err(Error::NonFiniteState("initial log_prob contains NaN"));
            }
            if P::HAS_BLOBS {
                match state.blobs.as_ref() {
                    Some(blobs) if blobs.len() == self.nwalkers => {}
                    Some(blobs) => {
                        return Err(Error::ShapeMismatch {
                            expected: format!("({},)", self.nwalkers),
                            actual: format!("({},)", blobs.len()),
                        });
                    }
                    None => return Err(Error::InconsistentBlobs),
                }
            }
        } else {
            let (lp, blobs) = eval_model(&self.model, &self.executor, state.coords.view())?;
            state.log_prob = Some(lp);
            state.blobs = blobs;
        }

        if opts.store
            && let Some(ngrow) = opts.iterations
        {
            self.backend.grow(ngrow, state.blobs.is_some())?;
        }

        let total_proposals = opts.iterations.map(|n| n * opts.thin_by);
        Ok(SampleIter {
            sampler: self,
            state,
            opts,
            yielded: 0,
            proposals_done: 0,
            total_proposals,
        })
    }

    /// Runs `nsteps` yielded steps starting from `initial_state` and returns
    /// the final [`State`].
    ///
    /// When `nsteps > 0`, the final state is cached internally so subsequent
    /// calls to [`Self::resume_mcmc`] continue seamlessly even when
    /// `opts.store` is `false`.
    ///
    /// # Errors
    ///
    /// Propagates any validation, proposal, or backend error.
    pub fn run_mcmc(
        &mut self,
        initial_state: impl Into<State<P::Blob>>,
        nsteps: usize,
        opts: SampleOptions<'_>,
    ) -> Result<State<P::Blob>> {
        let opts = opts.with_iterations(Some(nsteps));
        if nsteps == 0 {
            let state = {
                let iter = self.sample(initial_state, opts)?;
                iter.state
            };
            self.previous_state = None;
            return Ok(state);
        }

        let mut last = None;
        for step in self.sample(initial_state, opts)? {
            last = Some(step?);
        }
        let Some(final_state) = last else {
            return Err(Error::NoInitialState);
        };
        self.previous_state = Some(final_state.clone());
        Ok(final_state)
    }

    /// Resumes sampling for `nsteps` iterations from the last cached state.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoInitialState`] if no prior state has been produced or
    /// restored from an initialized backend, or any sampling error.
    pub fn resume_mcmc(
        &mut self,
        nsteps: usize,
        opts: SampleOptions<'_>,
    ) -> Result<State<P::Blob>> {
        let prev = self.previous_state.clone().ok_or(Error::NoInitialState)?;
        self.run_mcmc(prev, nsteps, opts)
    }

    /// Fraction of stored proposals accepted by each walker.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyBackend`] if no stored steps exist.
    #[allow(clippy::cast_precision_loss)]
    pub fn acceptance_fraction(&self) -> Result<RVector> {
        let it = self.backend.iteration();
        if it == 0 {
            return Err(Error::EmptyBackend);
        }
        let acc = self.backend.accepted()?;
        let denom = it as f64;
        Ok(acc.mapv(|c| (c as f64) / denom))
    }

    /// Returns stored coordinates with shape `(nsteps_out, nwalkers, ndim)`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Backend::get_chain`].
    pub fn get_chain(&self, query: ChainQuery) -> Result<RTensor> {
        self.backend.get_chain(query)
    }

    /// Returns flattened stored coordinates with shape `(nsteps_out * nwalkers, ndim)`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Backend::get_chain_flat`].
    pub fn get_chain_flat(&self, query: ChainQuery) -> Result<RMatrix> {
        self.backend.get_chain_flat(query)
    }

    /// Returns stored log-probabilities with shape `(nsteps_out, nwalkers)`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Backend::get_log_prob`].
    pub fn get_log_prob(&self, query: ChainQuery) -> Result<RMatrix> {
        self.backend.get_log_prob(query)
    }

    /// Returns flattened stored log-probabilities of length `nsteps_out * nwalkers`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Backend::get_log_prob_flat`].
    pub fn get_log_prob_flat(&self, query: ChainQuery) -> Result<RVector> {
        self.backend.get_log_prob_flat(query)
    }

    /// Returns stored blobs with shape `(nsteps_out, nwalkers)`, or `Ok(None)`
    /// when the model does not emit blobs.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Backend::get_blobs`].
    pub fn get_blobs(&self, query: ChainQuery) -> Result<Option<Matrix<P::Blob>>> {
        self.backend.get_blobs(query)
    }

    /// Returns flattened stored blobs, or `Ok(None)` when no blobs were stored.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Backend::get_blobs_flat`].
    pub fn get_blobs_flat(&self, query: ChainQuery) -> Result<Option<Vec<P::Blob>>> {
        self.backend.get_blobs_flat(query)
    }

    /// Returns the most recently stored [`State`] from the backend.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Backend::get_last_sample`].
    pub fn get_last_sample(&self) -> Result<State<P::Blob>> {
        self.backend.get_last_sample()
    }

    /// Estimates the integrated autocorrelation time per parameter.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Backend::get_autocorr_time`].
    pub fn get_autocorr_time(&self, query: ChainQuery, opts: AutocorrOptions) -> Result<RVector> {
        self.backend.get_autocorr_time(query, opts)
    }
}

/// Lazy iterator returned by [`EnsembleSampler::sample`].
pub struct SampleIter<'a, P, K, E>
where
    P: LogProb,
    K: Backend<P::Blob>,
    E: Executor<P>,
{
    sampler: &'a mut EnsembleSampler<P, K, E>,
    state: State<P::Blob>,
    opts: SampleOptions<'a>,
    yielded: usize,
    proposals_done: usize,
    total_proposals: Option<usize>,
}

impl<P, K, E> SampleIter<'_, P, K, E>
where
    P: LogProb,
    K: Backend<P::Blob>,
    E: Executor<P>,
{
    /// Shared reference to the underlying [`EnsembleSampler`], allowing
    /// convergence checks (such as [`EnsembleSampler::iteration`] or
    /// [`EnsembleSampler::get_autocorr_time`]) while streaming steps.
    #[must_use]
    pub const fn sampler(&self) -> &EnsembleSampler<P, K, E> {
        self.sampler
    }
}

impl<P, K, E> Iterator for SampleIter<'_, P, K, E>
where
    P: LogProb,
    K: Backend<P::Blob>,
    E: Executor<P>,
{
    type Item = Result<State<P::Blob>>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(limit) = self.opts.iterations
            && self.yielded >= limit
        {
            return None;
        }

        for sub_step in 0..self.opts.thin_by {
            let sampler = &mut *self.sampler;
            let mv = sampler.moves.select_mut(&mut sampler.rng);

            let accepted = {
                let mut ctx = SamplerMoveContext {
                    model: &sampler.model,
                    executor: &sampler.executor,
                    state: &mut self.state,
                    pending_blobs: None,
                };
                match mv.propose(&mut ctx, &mut sampler.rng) {
                    Ok(acc) => acc,
                    Err(err) => return Some(Err(err)),
                }
            };

            self.state.random_state = Some(RngState::from_rng(&sampler.rng));

            if self.opts.tune {
                let lp = self
                    .state
                    .log_prob
                    .as_ref()
                    .expect("state log_prob initialized");
                mv.tune(self.state.coords.view(), lp.view(), &accepted);
            }

            self.proposals_done += 1;

            if self.opts.store
                && sub_step + 1 == self.opts.thin_by
                && let Err(err) = sampler.backend.save_step(&self.state, &accepted)
            {
                return Some(Err(err));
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

struct SamplerMoveContext<'a, P: LogProb, E: Executor<P>> {
    model: &'a P,
    executor: &'a E,
    state: &'a mut State<P::Blob>,
    pending_blobs: Option<Vec<P::Blob>>,
}

impl<P: LogProb, E: Executor<P>> MoveContext for SamplerMoveContext<'_, P, E> {
    fn coords(&self) -> RMatView<'_> {
        self.state.coords.view()
    }

    fn log_prob(&self) -> RVecView<'_> {
        self.state
            .log_prob
            .as_ref()
            .expect("state log_prob initialized")
            .view()
    }

    #[allow(clippy::needless_pass_by_value)]
    fn eval_proposals(&mut self, proposed: RMatView<'_>) -> Result<RVector> {
        let (lp, blobs) = eval_model(self.model, self.executor, proposed)?;
        self.pending_blobs = blobs;
        Ok(lp)
    }

    #[allow(clippy::needless_pass_by_value)]
    fn commit_accepted(
        &mut self,
        subset: &[usize],
        proposed: RMatView<'_>,
        proposed_log_prob: RVecView<'_>,
        accepted: &[bool],
    ) -> Result<()> {
        let ndim = self.state.coords.ncols();
        let state_lp = self
            .state
            .log_prob
            .as_mut()
            .expect("state log_prob initialized");

        for (local_i, &walker_j) in subset.iter().enumerate() {
            if accepted[local_i] {
                for d in 0..ndim {
                    self.state.coords[(walker_j, d)] = proposed[(local_i, d)];
                }
                state_lp[walker_j] = proposed_log_prob[local_i];
            }
        }

        if let Some(new_blobs) = self.pending_blobs.take() {
            let Some(old_blobs) = self.state.blobs.as_mut() else {
                return Err(Error::InconsistentBlobs);
            };
            for (local_i, &walker_j) in subset.iter().enumerate() {
                if accepted[local_i] {
                    old_blobs[walker_j] = new_blobs[local_i].clone();
                }
            }
        }

        Ok(())
    }
}

fn init_backend<B: Clone, K: Backend<B>>(
    backend: &mut K,
    nwalkers: usize,
    ndim: usize,
) -> Result<(SamplerRng, Option<State<B>>)> {
    if !backend.initialized() {
        backend.reset(nwalkers, ndim)?;
        return Ok((rand::make_rng(), None));
    }

    if backend.shape() != Some((nwalkers, ndim)) {
        return Err(Error::ShapeMismatch {
            expected: format!("({nwalkers}, {ndim})"),
            actual: format!("{:?}", backend.shape()),
        });
    }

    let rng = backend
        .random_state()
        .map_or_else(rand::make_rng, RngState::to_rng);
    let prev = if backend.iteration() > 0 {
        Some(backend.get_last_sample()?)
    } else {
        None
    };
    Ok((rng, prev))
}

#[allow(clippy::needless_pass_by_value)]
fn eval_model<P: LogProb, E: Executor<P>>(
    model: &P,
    executor: &E,
    coords: RMatView<'_>,
) -> Result<(RVector, Option<Vec<P::Blob>>)> {
    if coords.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFiniteState(
            "walker coordinates contain non-finite values",
        ));
    }

    let n = coords.nrows();
    let results = executor.eval_batch(model, coords);
    if results.len() != n {
        return Err(Error::ShapeMismatch {
            expected: format!("({n},)"),
            actual: format!("({},)", results.len()),
        });
    }

    let mut lps = Vec::with_capacity(n);
    let mut blobs = P::HAS_BLOBS.then(|| Vec::with_capacity(n));

    for (lp, blob) in results {
        if lp.is_nan() {
            return Err(Error::NonFiniteState("log-probability returned NaN"));
        }
        lps.push(lp);
        if let Some(buf) = blobs.as_mut() {
            buf.push(blob);
        }
    }

    Ok((RVector::from_vec(lps), blobs))
}

#[cfg(test)]
mod tests {
    use ndarray::Axis;
    use planetes_ext::types::{RMatView, RMatrix, RVector};
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_distr::StandardNormal;

    use crate::autocorr::AutocorrOptions;
    use crate::backends::{ChainQuery, MemoryBackend};
    use crate::error::Error;
    #[cfg(feature = "rayon")]
    use crate::model::RayonPool;
    use crate::model::Vectorized;
    use crate::moves::{GaussianCov, GaussianMode};
    use crate::moves::{GaussianMove, MoveSchedule, StretchMove};
    use crate::rng::SamplerRng;

    use super::walkers_independent;
    use super::{EnsembleSampler, SampleOptions};

    fn normal_log_prob(params: &[f64]) -> f64 {
        -0.5 * params.iter().map(|v| v * v).sum::<f64>()
    }

    fn randn_matrix(seed: u64, nrows: usize, ncols: usize) -> RMatrix {
        let mut rng = SamplerRng::seed_from_u64(seed);
        RMatrix::from_shape_fn((nrows, ncols), |_| rng.sample(StandardNormal))
    }

    #[test]
    fn test_shapes_across_move_schedules() {
        let nwalkers = 32;
        let ndim = 3;
        let nsteps = 10;

        let schedules: Vec<MoveSchedule> = vec![
            MoveSchedule::default(),
            GaussianMove::new(GaussianCov::Isotropic(0.5), GaussianMode::Vector, None)
                .unwrap()
                .into(),
            MoveSchedule::uniform(vec![
                Box::new(StretchMove::default()),
                Box::new(
                    GaussianMove::new(GaussianCov::Isotropic(0.5), GaussianMode::Vector, None)
                        .unwrap(),
                ),
            ])
            .unwrap(),
            MoveSchedule::builder()
                .add(StretchMove::default(), 0.3)
                .add(
                    GaussianMove::new(GaussianCov::Isotropic(0.5), GaussianMode::Vector, None)
                        .unwrap(),
                    0.1,
                )
                .build()
                .unwrap(),
        ];

        for schedule in schedules {
            let coords = randn_matrix(1234, nwalkers, ndim);
            let mut sampler = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
                .unwrap()
                .with_moves(schedule)
                .with_seed(1234);

            sampler
                .run_mcmc(coords, nsteps, SampleOptions::default())
                .unwrap();

            assert_eq!(sampler.iteration(), nsteps);
            assert_eq!(
                sampler.get_chain(ChainQuery::default()).unwrap().dim(),
                (nsteps, nwalkers, ndim)
            );
            assert_eq!(
                sampler.get_log_prob(ChainQuery::default()).unwrap().dim(),
                (nsteps, nwalkers)
            );
            assert_eq!(
                sampler.get_chain_flat(ChainQuery::default()).unwrap().dim(),
                (nsteps * nwalkers, ndim)
            );
            assert_eq!(
                sampler
                    .get_log_prob_flat(ChainQuery::default())
                    .unwrap()
                    .len(),
                nsteps * nwalkers
            );
            assert_eq!(sampler.acceptance_fraction().unwrap().len(), nwalkers);

            let tau = sampler
                .get_autocorr_time(
                    ChainQuery::default(),
                    AutocorrOptions::default().with_quiet(true),
                )
                .unwrap();
            assert_eq!(tau.len(), ndim);
        }
    }

    #[test]
    fn test_errors_and_initial_state_checks() {
        let nwalkers = 32;
        let ndim = 3;
        let coords = randn_matrix(1234, nwalkers, ndim);
        let mut sampler = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
            .unwrap()
            .with_seed(1234);

        // Accessing before running fails.
        assert!(matches!(
            sampler.get_chain(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            sampler.get_log_prob(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));

        // Running with store=false leaves backend empty.
        sampler
            .run_mcmc(
                coords.clone(),
                5,
                SampleOptions::default().with_store(false),
            )
            .unwrap();
        assert!(matches!(
            sampler.get_chain(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));

        // Wrong dimensionality fails.
        let bad_coords = randn_matrix(1, nwalkers, ndim + 1);
        assert!(matches!(
            sampler.run_mcmc(bad_coords, 5, SampleOptions::default()),
            Err(Error::ShapeMismatch { .. })
        ));

        // Dependent walkers fail unless skipped.
        let ones = RMatrix::ones((nwalkers, ndim));
        assert!(matches!(
            sampler.run_mcmc(ones.clone(), 5, SampleOptions::default()),
            Err(Error::DependentWalkers)
        ));
        sampler
            .run_mcmc(
                ones,
                5,
                SampleOptions::default().with_skip_initial_state_check(true),
            )
            .unwrap();
        sampler
            .run_mcmc(coords, 5, SampleOptions::default())
            .unwrap();
    }

    #[test]
    fn test_thin_by_and_progress_callback() {
        let nwalkers = 32;
        let ndim = 3;
        let nsteps = 25;
        let thin_by = 3;
        let coords = randn_matrix(1234, nwalkers, ndim);

        // thin_by == 0 rejected.
        let mut bad = EnsembleSampler::new(nwalkers, ndim, normal_log_prob).unwrap();
        assert!(matches!(
            bad.run_mcmc(coords.clone(), 5, SampleOptions::default().with_thin_by(0)),
            Err(Error::InvalidArgument(_))
        ));

        let mut ticks = 0usize;
        let mut s1 = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
            .unwrap()
            .with_seed(99);
        s1.run_mcmc(
            coords.clone(),
            nsteps * thin_by,
            SampleOptions::default().with_progress(|done, total| {
                ticks += 1;
                assert_eq!(done, ticks);
                assert_eq!(total, Some(nsteps * thin_by));
            }),
        )
        .unwrap();
        assert_eq!(ticks, nsteps * thin_by);

        let mut s2 = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
            .unwrap()
            .with_seed(99);
        s2.run_mcmc(
            coords,
            nsteps,
            SampleOptions::default().with_thin_by(thin_by),
        )
        .unwrap();

        assert_eq!(s1.iteration(), s2.iteration() * thin_by);

        let c1 = s1
            .get_chain(ChainQuery::default().with_thin(thin_by))
            .unwrap();
        let c2 = s2.get_chain(ChainQuery::default()).unwrap();
        assert_eq!(c1, c2);

        let lp1 = s1
            .get_log_prob(ChainQuery::default().with_thin(thin_by))
            .unwrap();
        let lp2 = s2.get_log_prob(ChainQuery::default()).unwrap();
        assert_eq!(lp1, lp2);
    }

    #[test]
    fn test_restart_and_backend_reload() {
        let nwalkers = 16;
        let ndim = 2;
        let coords = randn_matrix(1234, nwalkers, ndim);

        // nsteps == 0 does not populate previous_state.
        let mut s0 = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
            .unwrap()
            .with_seed(7);
        s0.run_mcmc(coords.clone(), 0, SampleOptions::default())
            .unwrap();
        assert!(matches!(
            s0.resume_mcmc(10, SampleOptions::default()),
            Err(Error::NoInitialState)
        ));

        // Resume with store=true and store=false.
        let mut s1 = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
            .unwrap()
            .with_seed(7);
        s1.run_mcmc(coords.clone(), 10, SampleOptions::default())
            .unwrap();
        s1.resume_mcmc(10, SampleOptions::default()).unwrap();
        assert_eq!(s1.iteration(), 20);

        let mut s2 = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
            .unwrap()
            .with_seed(7);
        s2.run_mcmc(
            coords.clone(),
            10,
            SampleOptions::default().with_store(false),
        )
        .unwrap();
        s2.resume_mcmc(10, SampleOptions::default()).unwrap();
        assert_eq!(s2.iteration(), 10);

        // Reusing an initialized MemoryBackend restores RNG and resumes bit-for-bit.
        let mut be = MemoryBackend::new();
        let mut split_a = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
            .unwrap()
            .with_seed(7)
            .with_backend(be)
            .unwrap();
        split_a
            .run_mcmc(coords, 10, SampleOptions::default())
            .unwrap();
        be = split_a.backend().clone();

        let mut split_b = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
            .unwrap()
            .with_backend(be)
            .unwrap();
        split_b.resume_mcmc(10, SampleOptions::default()).unwrap();

        assert_eq!(
            s1.get_chain(ChainQuery::default()).unwrap(),
            split_b.get_chain(ChainQuery::default()).unwrap()
        );
    }

    #[test]
    fn test_vectorize_and_input_immutability() {
        let nwalkers = 32;
        let ndim = 3;
        let coords = randn_matrix(42, nwalkers, ndim);
        let original = coords.clone();

        let model = Vectorized::new(|p: RMatView<'_>| p.mapv(|v| -0.5 * v * v).sum_axis(Axis(1)));
        let mut sampler = EnsembleSampler::new(nwalkers, ndim, model)
            .unwrap()
            .with_seed(42);
        sampler
            .run_mcmc(coords.clone(), 10, SampleOptions::default())
            .unwrap();

        assert_eq!(coords, original);
        assert_eq!(
            sampler.get_chain(ChainQuery::default()).unwrap().dim(),
            (10, nwalkers, ndim)
        );
    }

    #[test]
    fn test_infinite_iterations_store_and_stream() {
        let nwalkers = 16;
        let ndim = 2;
        let coords = randn_matrix(12, nwalkers, ndim);
        let mut sampler = EnsembleSampler::new(nwalkers, ndim, normal_log_prob)
            .unwrap()
            .with_seed(12);

        assert!(matches!(
            sampler.sample(
                coords.clone(),
                SampleOptions::default()
                    .with_iterations(None)
                    .with_store(true)
            ),
            Err(Error::InvalidArgument(_))
        ));

        let streamed: Vec<_> = sampler
            .sample(
                coords,
                SampleOptions::default()
                    .with_iterations(None)
                    .with_store(false),
            )
            .unwrap()
            .take(10)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(streamed.len(), 10);
    }

    #[test]
    fn test_walkers_independent_suite() {
        assert!(!walkers_independent(RMatrix::ones((10, 2)).view()));
        assert!(!walkers_independent(RMatrix::ones((20, 5)).view()));

        assert!(!walkers_independent(randn_matrix(1, 10, 11).view()));
        assert!(!walkers_independent(randn_matrix(2, 2, 3).view()));

        assert!(walkers_independent(randn_matrix(3, 10, 2).view()));
        assert!(walkers_independent(randn_matrix(4, 20, 5).view()));

        for &(nw, nd, offset) in &[(10, 2, 1e5), (20, 5, 1e10), (30, 10, 1e14)] {
            let mut w = randn_matrix(5, nw, nd);
            w += offset;
            assert!(
                walkers_independent(w.view()),
                "expected independent for offset={offset}"
            );
        }

        // Big offset where floating-point precision destroys all variation.
        let mut big = randn_matrix(6, 30, 10);
        big += 10.0 / f64::EPSILON;
        assert!(!walkers_independent(big.view()));

        // Subtle rank deficiency: project out a random unit vector and shift.
        let (nw, nd) = (30, 10);
        let mut w = randn_matrix(7, nw, nd);
        assert!(walkers_independent(w.view()));
        let mut rng = SamplerRng::seed_from_u64(8);
        let mut p = RVector::from_shape_fn(nd, |_| rng.sample(StandardNormal));
        let p_norm = p.dot(&p).sqrt();
        p /= p_norm;
        for row in 0..nw {
            let proj = (0..nd).map(|d| w[(row, d)] * p[d]).sum::<f64>();
            for d in 0..nd {
                w[(row, d)] -= proj * p[d];
            }
        }
        assert!(!walkers_independent(w.view()));
        for row in 0..nw {
            for d in 0..nd {
                w[(row, d)] += p[d];
            }
        }
        assert!(!walkers_independent(w.view()));

        // Almost dependent: squash one direction by 1e-8.
        let mut w2 = randn_matrix(9, nw, nd);
        assert!(walkers_independent(w2.view()));
        for row in 0..nw {
            let proj = (0..nd).map(|d| w2[(row, d)] * p[d]).sum::<f64>();
            for d in 0..nd {
                w2[(row, d)] -= (1.0 - 1e-8) * proj * p[d];
            }
        }
        assert!(!walkers_independent(w2.view()));

        // Extreme per-dimension scales (1e-200 to 1e200).
        let scales = [1.0, 1e10, 1e100, 1e200, 1e-10, 1e-100, 1e-200];
        let mut coords_scaled = randn_matrix(10, 5 * scales.len(), scales.len());
        for row in 0..coords_scaled.nrows() {
            for (d, &sc) in scales.iter().enumerate() {
                coords_scaled[(row, d)] *= sc;
            }
        }
        assert!(walkers_independent(coords_scaled.view()));
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn test_serial_and_rayon_are_bit_for_bit_identical() {
        let nwalkers = 32;
        let ndim = 4;
        let coords = randn_matrix(77, nwalkers, ndim);
        let target = |x: &[f64]| {
            let lp = -0.5 * x.iter().map(|v| v * v).sum::<f64>();
            (lp, x[0] + 2.0 * x[1])
        };

        let mut serial = EnsembleSampler::new(nwalkers, ndim, target)
            .unwrap()
            .with_seed(12345);
        serial
            .run_mcmc(coords.clone(), 40, SampleOptions::default())
            .unwrap();

        let mut parallel = EnsembleSampler::new(nwalkers, ndim, target)
            .unwrap()
            .with_seed(12345)
            .with_executor(RayonPool::global());
        parallel
            .run_mcmc(coords, 40, SampleOptions::default())
            .unwrap();

        assert_eq!(
            serial.get_chain(ChainQuery::default()).unwrap(),
            parallel.get_chain(ChainQuery::default()).unwrap()
        );
        assert_eq!(
            serial.get_log_prob(ChainQuery::default()).unwrap(),
            parallel.get_log_prob(ChainQuery::default()).unwrap()
        );
        assert_eq!(
            serial.get_blobs(ChainQuery::default()).unwrap(),
            parallel.get_blobs(ChainQuery::default()).unwrap()
        );
        assert_eq!(serial.random_state(), parallel.random_state());
        assert_eq!(
            serial.acceptance_fraction().unwrap(),
            parallel.acceptance_fraction().unwrap()
        );
    }

    #[test]
    fn test_sample_iter_exposes_sampler_for_monitoring() {
        let coords = randn_matrix(9, 12, 2);
        let mut sampler = EnsembleSampler::new(12, 2, normal_log_prob)
            .unwrap()
            .with_seed(9);

        let mut stopped_at = 0;
        let mut iter = sampler
            .sample(coords, SampleOptions::default().with_iterations(Some(50)))
            .unwrap();
        while let Some(step) = iter.next() {
            let _state = step.unwrap();
            let current = iter.sampler().iteration();
            if current == 10 {
                stopped_at = current;
                assert_eq!(
                    iter.sampler()
                        .get_chain(ChainQuery::default())
                        .unwrap()
                        .dim(),
                    (10, 12, 2)
                );
                break;
            }
        }
        drop(iter);
        assert_eq!(stopped_at, 10);
        assert_eq!(sampler.iteration(), 10);
    }
}
