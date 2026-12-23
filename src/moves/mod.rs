//! Ensemble and Metropolis-Hastings proposal moves.

pub mod de;
pub mod de_snooker;
pub mod gaussian;
pub mod kde;
pub mod stretch;
pub mod walk;

use planetes_ext::types::{RMatView, RMatrix, RVecView, RVector};
use rand::RngExt;
use rand::seq::SliceRandom;

use crate::error::Error;
use crate::error::Result;
use crate::rng::SamplerRng;

pub use self::de::DEMove;
pub use self::de_snooker::DESnookerMove;
pub use self::gaussian::GaussianMove;
pub use self::gaussian::{GaussianCov, GaussianMode};
pub use self::kde::BandwidthMethod;
pub use self::kde::GaussianKde;
pub use self::kde::KDEMove;
pub use self::stretch::StretchMove;
pub use self::walk::WalkMove;

/// Opaque bridge between a non-generic [`Move`] and the sampler's ensemble state.
///
/// Implementations hold the pending blobs returned by [`Self::eval_proposals`]
/// and commit accepted coordinates, log-probabilities, and blobs atomically in
/// [`Self::commit_accepted`].
pub trait MoveContext {
    /// Returns a view of the current ensemble coordinates `(nwalkers, ndim)`.
    fn coords(&self) -> RMatView<'_>;

    /// Returns a view of the current log-probabilities `(nwalkers,)`.
    fn log_prob(&self) -> RVecView<'_>;

    /// Evaluates the target log-probability (and caches any pending blobs) for
    /// `proposed` coordinates of shape `(subset_len, ndim)`.
    ///
    /// # Errors
    ///
    /// Returns an error if evaluation fails or yields invalid dimensions.
    fn eval_proposals(&mut self, proposed: RMatView<'_>) -> Result<RVector>;

    /// Applies accepted proposals to the ensemble state.
    ///
    /// `subset` lists the global walker indices corresponding to the rows of
    /// `proposed`, entries of `proposed_log_prob`, and flags in `accepted`.
    ///
    /// # Errors
    ///
    /// Returns an error if the ensemble state cannot be updated consistently.
    fn commit_accepted(
        &mut self,
        subset: &[usize],
        proposed: RMatView<'_>,
        proposed_log_prob: RVecView<'_>,
        accepted: &[bool],
    ) -> Result<()>;
}

/// Proposal move operating on an ensemble of walkers.
pub trait Move {
    /// Proposes updates for the ensemble and commits accepted walkers via `ctx`.
    ///
    /// Returns a per-walker acceptance flag vector of length `nwalkers`.
    ///
    /// # Errors
    ///
    /// Returns an error if the ensemble dimensions are incompatible with the
    /// move or if proposal evaluation fails.
    fn propose(&mut self, ctx: &mut dyn MoveContext, rng: &mut SamplerRng) -> Result<Vec<bool>>;

    /// Optional hook invoked after each step when tuning is enabled.
    #[allow(clippy::needless_pass_by_value)]
    fn tune(&mut self, _coords: RMatView<'_>, _log_prob: RVecView<'_>, _accepted: &[bool]) {}
}

/// Configuration shared by all red-blue split ensemble moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RedBlueConfig {
    /// Number of sub-ensembles updated sequentially (default `2`).
    pub nsplits: usize,
    /// Whether to randomly reassign walkers across splits on each step (default `true`).
    pub randomize_split: bool,
    /// Suppress the `nwalkers >= 2 * ndim` safety check (default `false`).
    pub live_dangerously: bool,
}

impl Default for RedBlueConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl RedBlueConfig {
    /// Creates the default red-blue split configuration (`nsplits = 2`,
    /// `randomize_split = true`, `live_dangerously = false`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nsplits: 2,
            randomize_split: true,
            live_dangerously: false,
        }
    }
    /// Sets the number of sub-ensemble splits.
    #[must_use]
    pub const fn with_nsplits(mut self, nsplits: usize) -> Self {
        self.nsplits = nsplits;
        self
    }

    /// Sets whether walker split assignments are shuffled each step.
    #[must_use]
    pub const fn with_randomize_split(mut self, randomize_split: bool) -> Self {
        self.randomize_split = randomize_split;
        self
    }

    /// Sets whether to bypass the `nwalkers >= 2 * ndim` guard.
    #[must_use]
    pub const fn with_live_dangerously(mut self, live_dangerously: bool) -> Self {
        self.live_dangerously = live_dangerously;
        self
    }
}

/// Ensemble move updating disjoint sub-ensembles conditioned on their
/// complementary walkers (Foreman-Mackey et al. 2013).
pub trait RedBlueMove {
    /// Returns the split configuration for this move.
    fn config(&self) -> RedBlueConfig;

    /// Optional per-step setup hook invoked once with the full `(nwalkers, ndim)`
    /// coordinates before iterating over splits.
    #[allow(clippy::needless_pass_by_value)]
    fn setup(&mut self, _coords: RMatView<'_>) {}

    /// Generates proposed coordinates and log-Jacobian proposal factors for a
    /// sub-ensemble `sample` `(ns, ndim)` given the `complements` sub-ensembles.
    ///
    /// # Errors
    ///
    /// Returns an error if the complement sub-ensembles cannot produce a valid
    /// proposal.
    fn get_proposal(
        &mut self,
        sample: RMatView<'_>,
        complements: &[RMatrix],
        rng: &mut SamplerRng,
    ) -> Result<(RMatrix, RVector)>;
}

impl<T: RedBlueMove> Move for T {
    fn propose(&mut self, ctx: &mut dyn MoveContext, rng: &mut SamplerRng) -> Result<Vec<bool>> {
        let (nwalkers, ndim) = ctx.coords().dim();
        let cfg = self.config();

        if cfg.nsplits < 2 {
            return Err(Error::InvalidArgument(
                "nsplits must be at least 2 for a RedBlueMove".to_owned(),
            ));
        }
        if nwalkers < cfg.nsplits {
            return Err(Error::TooFewWalkers {
                nwalkers,
                min_required: cfg.nsplits,
            });
        }
        if nwalkers < 2 * ndim && !cfg.live_dangerously {
            return Err(Error::TooFewWalkers {
                nwalkers,
                min_required: 2 * ndim,
            });
        }

        self.setup(ctx.coords());

        let mut accepted = vec![false; nwalkers];
        let mut split_of: Vec<usize> = (0..nwalkers).map(|i| i % cfg.nsplits).collect();
        if cfg.randomize_split {
            split_of.shuffle(rng);
        }

        for split in 0..cfg.nsplits {
            let (sample, complements, subset_indices) = {
                let coords = ctx.coords();
                let mut split_indices: Vec<Vec<usize>> = vec![Vec::new(); cfg.nsplits];
                for (walker, &assigned) in split_of.iter().enumerate() {
                    split_indices[assigned].push(walker);
                }

                let sample = gather_rows(coords, &split_indices[split]);
                let mut complements = Vec::with_capacity(cfg.nsplits - 1);
                for (j, indices) in split_indices.iter().enumerate() {
                    if j != split {
                        complements.push(gather_rows(coords, indices));
                    }
                }
                let subset = split_indices.swap_remove(split);
                (sample, complements, subset)
            };

            let (proposed, factors) = self.get_proposal(sample.view(), &complements, rng)?;
            let proposed_lp = ctx.eval_proposals(proposed.view())?;

            let mut local_accepted = vec![false; subset_indices.len()];
            {
                let current_lp = ctx.log_prob();
                for (local_i, &walker_j) in subset_indices.iter().enumerate() {
                    let lnpdiff = factors[local_i] + proposed_lp[local_i] - current_lp[walker_j];
                    let u: f64 = rng.random();
                    if lnpdiff > u.ln() {
                        local_accepted[local_i] = true;
                        accepted[walker_j] = true;
                    }
                }
            }

            ctx.commit_accepted(
                &subset_indices,
                proposed.view(),
                proposed_lp.view(),
                &local_accepted,
            )?;
        }

        Ok(accepted)
    }
}

/// General Metropolis-Hastings proposal move wrapping a user-supplied proposal
/// function.
///
/// The proposal closure maps `(coords, rng)` to `(proposed_coords, log_factors)`
/// where `log_factors[k]` is the Hastings log-ratio
/// $\ln q(x_{k} \mid x'_{k}) - \ln q(x'_{k} \mid x_{k})$.
pub struct MHMove<F> {
    proposal: F,
    ndim: Option<usize>,
}

impl<F> MHMove<F>
where
    F: FnMut(RMatView<'_>, &mut SamplerRng) -> Result<(RMatrix, RVector)>,
{
    /// Creates a new Metropolis-Hastings move from a proposal function.
    #[must_use]
    pub const fn new(proposal: F) -> Self {
        Self {
            proposal,
            ndim: None,
        }
    }

    /// Restricts this move to parameter spaces with dimensionality `ndim`.
    #[must_use]
    pub const fn with_ndim(mut self, ndim: usize) -> Self {
        self.ndim = Some(ndim);
        self
    }
}

impl<F> Move for MHMove<F>
where
    F: FnMut(RMatView<'_>, &mut SamplerRng) -> Result<(RMatrix, RVector)>,
{
    fn propose(&mut self, ctx: &mut dyn MoveContext, rng: &mut SamplerRng) -> Result<Vec<bool>> {
        let (nwalkers, ndim) = ctx.coords().dim();
        if let Some(expected) = self.ndim
            && expected != ndim
        {
            return Err(Error::ShapeMismatch {
                expected: format!("({nwalkers}, {expected})"),
                actual: format!("({nwalkers}, {ndim})"),
            });
        }

        let (proposed, factors) = (self.proposal)(ctx.coords(), rng)?;
        mh_accept_and_commit(ctx, &proposed, &factors, rng)
    }
}

/// Shared Metropolis-Hastings evaluation, acceptance, and commit step.
pub(crate) fn mh_accept_and_commit(
    ctx: &mut dyn MoveContext,
    proposed: &RMatrix,
    factors: &RVector,
    rng: &mut SamplerRng,
) -> Result<Vec<bool>> {
    let nwalkers = ctx.coords().nrows();
    let proposed_lp = ctx.eval_proposals(proposed.view())?;

    let mut accepted = vec![false; nwalkers];
    {
        let current_lp = ctx.log_prob();
        for w in 0..nwalkers {
            let lnpdiff = proposed_lp[w] - current_lp[w] + factors[w];
            let u: f64 = rng.random();
            if lnpdiff > u.ln() {
                accepted[w] = true;
            }
        }
    }

    let subset: Vec<usize> = (0..nwalkers).collect();
    ctx.commit_accepted(&subset, proposed.view(), proposed_lp.view(), &accepted)?;
    Ok(accepted)
}

/// Weighted mixture of proposal moves selected randomly on each sampler step.
pub struct MoveSchedule {
    moves: Vec<Box<dyn Move>>,
    cdf: Vec<f64>,
}

impl Default for MoveSchedule {
    fn default() -> Self {
        Self::single(StretchMove::default())
    }
}

impl MoveSchedule {
    /// Creates a schedule containing a single move with weight `1.0`.
    #[must_use]
    pub fn single(mv: impl Move + 'static) -> Self {
        Self {
            moves: vec![Box::new(mv)],
            cdf: vec![1.0],
        }
    }

    /// Starts building a weighted mixture of moves without manual boxing.
    #[must_use]
    pub fn builder() -> MoveScheduleBuilder {
        MoveScheduleBuilder {
            entries: Vec::new(),
        }
    }

    /// Creates a weighted schedule from `(move, weight)` pairs, normalizing
    /// weights to sum to $1$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `entries` is empty or any weight
    /// is non-finite or non-positive.
    pub fn new(entries: Vec<(Box<dyn Move>, f64)>) -> Result<Self> {
        if entries.is_empty() {
            return Err(Error::InvalidArgument(
                "move schedule must contain at least one move".to_owned(),
            ));
        }

        let mut total = 0.0f64;
        for (_, w) in &entries {
            if !(*w > 0.0 && w.is_finite()) {
                return Err(Error::InvalidArgument(
                    "move weights must be finite and positive".to_owned(),
                ));
            }
            total += *w;
        }

        let mut moves = Vec::with_capacity(entries.len());
        let mut cdf = Vec::with_capacity(entries.len());
        let mut acc = 0.0f64;
        for (mv, w) in entries {
            moves.push(mv);
            acc += w / total;
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }

        Ok(Self { moves, cdf })
    }

    /// Creates an equally weighted schedule from a list of moves.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `moves` is empty.
    pub fn uniform(moves: Vec<Box<dyn Move>>) -> Result<Self> {
        let entries = moves.into_iter().map(|mv| (mv, 1.0)).collect();
        Self::new(entries)
    }

    /// Returns the number of moves in this schedule.
    #[must_use]
    pub fn len(&self) -> usize {
        self.moves.len()
    }

    /// Returns `true` if the schedule has no moves (always `false` for valid
    /// schedules).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }

    /// Randomly selects a move according to the normalized weights.
    pub fn select_mut(&mut self, rng: &mut SamplerRng) -> &mut dyn Move {
        if self.moves.len() == 1 {
            return self.moves[0].as_mut();
        }
        let u: f64 = rng.random();
        let idx = self
            .cdf
            .iter()
            .position(|&p| u < p)
            .unwrap_or(self.moves.len() - 1);
        self.moves[idx].as_mut()
    }
}

impl<M: Move + 'static> From<M> for MoveSchedule {
    fn from(mv: M) -> Self {
        Self::single(mv)
    }
}

/// Builder for assembling a heterogeneous [`MoveSchedule`].
pub struct MoveScheduleBuilder {
    entries: Vec<(Box<dyn Move>, f64)>,
}

impl MoveScheduleBuilder {
    /// Adds a move with relative selection weight `weight`.
    #[must_use]
    pub fn add(mut self, mv: impl Move + 'static, weight: f64) -> Self {
        self.entries.push((Box::new(mv), weight));
        self
    }

    /// Normalizes weights and builds the [`MoveSchedule`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if no moves were added or any weight
    /// is non-positive or non-finite.
    pub fn build(self) -> Result<MoveSchedule> {
        MoveSchedule::new(self.entries)
    }
}

#[allow(clippy::needless_pass_by_value)]
pub(crate) fn gather_rows(coords: RMatView<'_>, indices: &[usize]) -> RMatrix {
    let ndim = coords.ncols();
    let mut out = RMatrix::zeros((indices.len(), ndim));
    for (dst, &src) in indices.iter().enumerate() {
        for d in 0..ndim {
            out[(dst, d)] = coords[(src, d)];
        }
    }
    out
}

pub(crate) fn concat_complements(complements: &[RMatrix]) -> RMatrix {
    let total_rows: usize = complements.iter().map(RMatrix::nrows).sum();
    let ndim = complements.first().map_or(0, RMatrix::ncols);
    let mut out = RMatrix::zeros((total_rows, ndim));
    let mut row_cursor = 0;
    for mat in complements {
        let nrows = mat.nrows();
        for r in 0..nrows {
            for d in 0..ndim {
                out[(row_cursor + r, d)] = mat[(r, d)];
            }
        }
        row_cursor += nrows;
    }
    out
}

#[cfg(test)]
pub(crate) mod test_util {
    use planetes_ext::types::{RMatView, RMatrix, RVecView, RVector};

    use crate::error::Result;

    use super::MoveContext;

    pub(crate) struct MockContext<F> {
        pub coords: RMatrix,
        pub log_prob: RVector,
        eval_fn: F,
    }

    impl<F: Fn(RMatView<'_>) -> RVector> MockContext<F> {
        pub(crate) fn new(coords: RMatrix, eval_fn: F) -> Self {
            let log_prob = eval_fn(coords.view());
            Self {
                coords,
                log_prob,
                eval_fn,
            }
        }
    }

    impl<F: Fn(RMatView<'_>) -> RVector> MoveContext for MockContext<F> {
        fn coords(&self) -> RMatView<'_> {
            self.coords.view()
        }

        fn log_prob(&self) -> RVecView<'_> {
            self.log_prob.view()
        }

        fn eval_proposals(&mut self, proposed: RMatView<'_>) -> Result<RVector> {
            Ok((self.eval_fn)(proposed))
        }

        fn commit_accepted(
            &mut self,
            subset: &[usize],
            proposed: RMatView<'_>,
            proposed_log_prob: RVecView<'_>,
            accepted: &[bool],
        ) -> Result<()> {
            let ndim = self.coords.ncols();
            for (local_i, &walker_j) in subset.iter().enumerate() {
                if accepted[local_i] {
                    for d in 0..ndim {
                        self.coords[(walker_j, d)] = proposed[(local_i, d)];
                    }
                    self.log_prob[walker_j] = proposed_log_prob[local_i];
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use planetes_ext::types::{RMatView, RMatrix, RVector};
    use rand::SeedableRng;

    use crate::error::Error;
    use crate::rng::SamplerRng;

    use super::Move;
    use super::test_util::MockContext;
    use super::{DEMove, DESnookerMove, MHMove, MoveSchedule, StretchMove};

    #[test]
    fn move_schedule_validates_weights_and_builds_mixtures() {
        assert!(matches!(
            MoveSchedule::new(vec![]),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            MoveSchedule::builder()
                .add(StretchMove::default(), 0.0)
                .build(),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            MoveSchedule::builder()
                .add(StretchMove::default(), -1.0)
                .build(),
            Err(Error::InvalidArgument(_))
        ));

        let mut schedule = MoveSchedule::builder()
            .add(DEMove::default(), 0.8)
            .add(DESnookerMove::default(), 0.2)
            .build()
            .expect("valid weighted schedule");
        assert_eq!(schedule.len(), 2);

        let mut rng = SamplerRng::seed_from_u64(11);
        let _ = schedule.select_mut(&mut rng);

        let single: MoveSchedule = StretchMove::default().into();
        assert_eq!(single.len(), 1);
    }

    #[test]
    fn mh_move_enforces_optional_ndim_and_accepts_higher_prob() {
        let coords = array![[2.0, 2.0], [-2.0, -2.0]];
        let mut ctx = MockContext::new(coords, |c: RMatView<'_>| {
            RVector::from_iter(
                c.rows()
                    .into_iter()
                    .map(|r| -0.5 * (r[0] * r[0] + r[1] * r[1])),
            )
        });
        let mut rng = SamplerRng::seed_from_u64(7);

        let mut wrong_dim =
            MHMove::new(|c: RMatView<'_>, _| Ok((c.to_owned(), RVector::zeros(c.nrows()))))
                .with_ndim(3);
        assert!(matches!(
            wrong_dim.propose(&mut ctx, &mut rng),
            Err(Error::ShapeMismatch { .. })
        ));

        // Proposal that moves directly to the mode (0, 0) must always be accepted.
        let mut to_origin = MHMove::new(|c: RMatView<'_>, _| {
            Ok((RMatrix::zeros(c.dim()), RVector::zeros(c.nrows())))
        })
        .with_ndim(2);
        let accepted = to_origin.propose(&mut ctx, &mut rng).unwrap();
        assert_eq!(accepted, vec![true, true]);
        assert!((ctx.coords[(0, 0)]).abs() < f64::EPSILON);
        assert!((ctx.coords[(1, 1)]).abs() < f64::EPSILON);
    }
}
