//! Target log-probability traits, vectorized wrappers, and execution pools.

use ndarray::ArrayView2;
use planetes_ext::types::{RMatView, RVector};
#[cfg(feature = "rayon")]
use rayon::ThreadPool;
#[cfg(feature = "rayon")]
use rayon::prelude::{IntoParallelIterator, ParallelIterator};

/// Return type of a per-walker log-probability function.
///
/// Implemented for `f64` (no blobs) and `(f64, B)` (with per-walker blobs of
/// type `B`), allowing ordinary closures to be passed directly to a sampler.
pub trait LogProbOutput {
    /// Auxiliary metadata type attached to each walker evaluation.
    type Blob: Clone;

    /// Whether this output carries user blobs (`false` for `f64`, `true` for `(f64, B)`).
    const HAS_BLOBS: bool;

    /// Splits the output into `(log_prob, blob)`.
    fn into_parts(self) -> (f64, Self::Blob);
}

impl LogProbOutput for f64 {
    type Blob = ();
    const HAS_BLOBS: bool = false;

    #[inline]
    fn into_parts(self) -> (f64, ()) {
        (self, ())
    }
}

impl<B: Clone> LogProbOutput for (f64, B) {
    type Blob = B;
    const HAS_BLOBS: bool = true;

    #[inline]
    fn into_parts(self) -> (f64, B) {
        self
    }
}

/// Target log-probability density $\ln p(\theta)$ evaluated by a sampler.
///
/// Any closure `Fn(&[f64]) -> f64` or `Fn(&[f64]) -> (f64, B)` implements
/// `LogProb` automatically. Use [`Vectorized`] to wrap a function that
/// evaluates an entire `(nwalkers, ndim)` batch at once.
pub trait LogProb {
    /// Auxiliary metadata type returned alongside each log-probability.
    type Blob: Clone;

    /// Whether this target produces user blobs.
    const HAS_BLOBS: bool = true;

    /// Whether [`Self::ln_prob_batch`] performs its own vectorized evaluation
    /// and should bypass per-walker thread parallelism.
    const IS_VECTORIZED: bool = false;

    /// Evaluates the log-probability (and optional blob) for a single walker
    /// coordinate slice of length `ndim`.
    fn ln_prob(&self, coords: &[f64]) -> (f64, Self::Blob);

    /// Evaluates the log-probability for every row of `coords` `(nwalkers, ndim)`.
    #[allow(clippy::needless_pass_by_value)]
    fn ln_prob_batch(&self, coords: RMatView<'_>) -> Vec<(f64, Self::Blob)> {
        let nwalkers = coords.nrows();
        let mut out = Vec::with_capacity(nwalkers);
        let mut scratch = Vec::new();
        for row in coords.rows() {
            if let Some(slice) = row.as_slice() {
                out.push(self.ln_prob(slice));
            } else {
                scratch.clear();
                scratch.extend(row.iter().copied());
                out.push(self.ln_prob(&scratch));
            }
        }
        out
    }
}

impl<F, O> LogProb for F
where
    F: Fn(&[f64]) -> O,
    O: LogProbOutput,
{
    type Blob = O::Blob;
    const HAS_BLOBS: bool = O::HAS_BLOBS;
    const IS_VECTORIZED: bool = false;

    #[inline]
    fn ln_prob(&self, coords: &[f64]) -> (f64, Self::Blob) {
        (self)(coords).into_parts()
    }
}

/// Return type of a batch-evaluated target function wrapped in [`Vectorized`].
pub trait VectorizedOutput {
    /// Auxiliary metadata type per walker.
    type Blob: Clone;

    /// Whether this batch output carries user blobs.
    const HAS_BLOBS: bool;

    /// Converts the batch output into one `(log_prob, blob)` entry per walker.
    fn into_batch(self) -> Vec<(f64, Self::Blob)>;
}

impl VectorizedOutput for RVector {
    type Blob = ();
    const HAS_BLOBS: bool = false;

    fn into_batch(self) -> Vec<(f64, ())> {
        self.into_iter().map(|lp| (lp, ())).collect()
    }
}

impl VectorizedOutput for Vec<f64> {
    type Blob = ();
    const HAS_BLOBS: bool = false;

    fn into_batch(self) -> Vec<(f64, ())> {
        self.into_iter().map(|lp| (lp, ())).collect()
    }
}

impl<B: Clone> VectorizedOutput for (RVector, Vec<B>) {
    type Blob = B;
    const HAS_BLOBS: bool = true;

    fn into_batch(self) -> Vec<(f64, B)> {
        let (lps, blobs) = self;
        assert_eq!(
            lps.len(),
            blobs.len(),
            "vectorized log_prob length ({}) does not match blobs length ({})",
            lps.len(),
            blobs.len()
        );
        lps.into_iter().zip(blobs).collect()
    }
}

impl<B: Clone> VectorizedOutput for (Vec<f64>, Vec<B>) {
    type Blob = B;
    const HAS_BLOBS: bool = true;

    fn into_batch(self) -> Vec<(f64, B)> {
        let (lps, blobs) = self;
        assert_eq!(
            lps.len(),
            blobs.len(),
            "vectorized log_prob length ({}) does not match blobs length ({})",
            lps.len(),
            blobs.len()
        );
        lps.into_iter().zip(blobs).collect()
    }
}

impl<B: Clone> VectorizedOutput for Vec<(f64, B)> {
    type Blob = B;
    const HAS_BLOBS: bool = true;

    fn into_batch(self) -> Vec<(f64, B)> {
        self
    }
}

/// Wrapper marking a batch target function `Fn(RMatView<'_>) -> O` as vectorized.
///
/// When used with a parallel [`Executor`] such as [`RayonPool`], vectorized
/// targets bypass per-walker parallelism and receive the full `(nwalkers, ndim)`
/// matrix in one call.
#[derive(Debug, Clone, Copy)]
pub struct Vectorized<F>(pub F);

impl<F> Vectorized<F> {
    /// Wraps a batch-evaluating log-probability function.
    #[must_use]
    pub const fn new(func: F) -> Self {
        Self(func)
    }
}

impl<F, O> LogProb for Vectorized<F>
where
    F: Fn(RMatView<'_>) -> O,
    O: VectorizedOutput,
{
    type Blob = O::Blob;
    const HAS_BLOBS: bool = O::HAS_BLOBS;
    const IS_VECTORIZED: bool = true;

    fn ln_prob(&self, coords: &[f64]) -> (f64, Self::Blob) {
        let view = ArrayView2::from_shape((1, coords.len()), coords)
            .expect("1-row view matches slice length");
        let mut batch = (self.0)(view).into_batch();
        assert_eq!(
            batch.len(),
            1,
            "vectorized target returned {} values for a 1-walker batch",
            batch.len()
        );
        batch.pop().expect("checked length 1")
    }

    #[allow(clippy::needless_pass_by_value)]
    fn ln_prob_batch(&self, coords: RMatView<'_>) -> Vec<(f64, Self::Blob)> {
        (self.0)(coords).into_batch()
    }
}

/// Strategy for evaluating a batch of proposed walker coordinates.
pub trait Executor<P: LogProb> {
    /// Evaluates `model` on every row of `coords` `(nwalkers, ndim)`, returning
    /// results in exact walker order.
    fn eval_batch(&self, model: &P, coords: RMatView<'_>) -> Vec<(f64, P::Blob)>;
}

/// Default sequential executor imposing no `Sync` or `Send` bounds on the
/// target model or its blobs.
#[derive(Debug, Clone, Copy, Default)]
pub struct Serial;

impl<P: LogProb> Executor<P> for Serial {
    #[allow(clippy::needless_pass_by_value)]
    fn eval_batch(&self, model: &P, coords: RMatView<'_>) -> Vec<(f64, P::Blob)> {
        model.ln_prob_batch(coords)
    }
}

/// Parallel walker executor backed by `rayon`.
///
/// Results are collected in deterministic walker order, so serial and parallel
/// runs with the same RNG seed produce bit-for-bit identical chains for
/// deterministic target functions. Vectorized targets (`P::IS_VECTORIZED`)
/// bypass per-walker parallelism automatically.
#[cfg(feature = "rayon")]
#[derive(Debug, Clone, Copy, Default)]
pub struct RayonPool<'a> {
    pool: Option<&'a ThreadPool>,
}

#[cfg(feature = "rayon")]
impl<'a> RayonPool<'a> {
    /// Executes walker evaluations on the global `rayon` thread pool.
    #[must_use]
    pub const fn global() -> Self {
        Self { pool: None }
    }

    /// Executes walker evaluations on a caller-supplied `rayon::ThreadPool`.
    #[must_use]
    pub const fn with_pool(pool: &'a ThreadPool) -> Self {
        Self { pool: Some(pool) }
    }
}

#[cfg(feature = "rayon")]
impl<P> Executor<P> for RayonPool<'_>
where
    P: LogProb + Sync,
    P::Blob: Send,
{
    #[allow(clippy::needless_pass_by_value)]
    fn eval_batch(&self, model: &P, coords: RMatView<'_>) -> Vec<(f64, P::Blob)> {
        if P::IS_VECTORIZED {
            return model.ln_prob_batch(coords);
        }

        let nwalkers = coords.nrows();
        let eval_row = |idx: usize| {
            let row = coords.row(idx);
            if let Some(slice) = row.as_slice() {
                model.ln_prob(slice)
            } else {
                let buf: Vec<f64> = row.iter().copied().collect();
                model.ln_prob(&buf)
            }
        };

        if let Some(pool) = self.pool {
            pool.install(|| (0..nwalkers).into_par_iter().map(eval_row).collect())
        } else {
            (0..nwalkers).into_par_iter().map(eval_row).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use ndarray::Axis;
    use ndarray::array;
    use planetes_ext::types::RMatView;

    #[cfg(feature = "rayon")]
    use super::RayonPool;
    use super::{Executor, LogProb};
    use super::{Serial, Vectorized};

    #[test]
    fn closure_without_and_with_blobs_implements_log_prob() {
        let coords = array![[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5]];

        let plain = |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>();
        const { assert!(!<fn(&[f64]) -> f64 as LogProb>::HAS_BLOBS) };
        let res = Serial.eval_batch(&plain, coords.view());
        assert_eq!(res.len(), 3);
        assert!((res[0].0 - (-2.5)).abs() < 1e-13);
        assert!((res[1].0 - (-12.5)).abs() < 1e-13);
        assert!((res[2].0 - (-0.625)).abs() < 1e-13);

        let with_blobs = |x: &[f64]| {
            let lp = -0.5 * x.iter().map(|v| v * v).sum::<f64>();
            (lp, x[0] + x[1])
        };
        let blob_res = Serial.eval_batch(&with_blobs, coords.view());
        assert_eq!(blob_res.len(), 3);
        assert!((blob_res[0].1 - 3.0).abs() < 1e-13);
        assert!((blob_res[1].1 - 7.0).abs() < 1e-13);
        assert!((blob_res[2].1 - (-0.5)).abs() < 1e-13);
    }

    #[test]
    fn serial_executor_allows_non_sync_model() {
        let counter = Cell::new(0usize);
        let model = |x: &[f64]| {
            counter.set(counter.get() + 1);
            -0.5 * x[0] * x[0]
        };
        let coords = array![[1.0], [2.0], [3.0]];
        let res = Serial.eval_batch(&model, coords.view());
        assert_eq!(res.len(), 3);
        assert_eq!(counter.get(), 3);
    }

    #[test]
    fn vectorized_wrapper_handles_rvector_and_blobs() {
        let coords = array![[1.0, 2.0], [3.0, 4.0]];

        let vec_model =
            Vectorized::new(|c: RMatView<'_>| c.mapv(|v| -0.5 * v * v).sum_axis(Axis(1)));
        const {
            assert!(
                <Vectorized<fn(RMatView<'_>) -> planetes_ext::types::RVector> as LogProb>::IS_VECTORIZED
            );
        };
        let out = Serial.eval_batch(&vec_model, coords.view());
        assert!((out[0].0 - (-2.5)).abs() < 1e-13);
        assert!((out[1].0 - (-12.5)).abs() < 1e-13);

        let single = vec_model.ln_prob(&[1.0, 2.0]);
        assert!((single.0 - (-2.5)).abs() < 1e-13);

        let vec_blobs = Vectorized::new(|c: RMatView<'_>| {
            let lps = c.mapv(|v| -0.5 * v * v).sum_axis(Axis(1));
            let blobs: Vec<i32> = (0..c.nrows()).map(|i| i32::try_from(i).unwrap()).collect();
            (lps, blobs)
        });
        let out_b = Serial.eval_batch(&vec_blobs, coords.view());
        assert_eq!(out_b[0].1, 0);
        assert_eq!(out_b[1].1, 1);
    }

    #[test]
    fn non_contiguous_strided_view_evaluates_correctly() {
        let coords = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let transposed = coords.t(); // (2, 3), non-contiguous rows
        let model = |x: &[f64]| x.iter().sum::<f64>();
        let out = Serial.eval_batch(&model, transposed);
        assert_eq!(out.len(), 2);
        assert!((out[0].0 - 9.0).abs() < 1e-13);
        assert!((out[1].0 - 12.0).abs() < 1e-13);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn rayon_pool_matches_serial_bit_for_bit() {
        let coords = array![[1.0, -2.0], [3.5, 4.25], [-1.1, 0.7], [0.0, 9.5]];
        let model = |x: &[f64]| (-0.5 * (x[0] * x[0] + x[1] * x[1]), x[0] * x[1]);

        let serial = Serial.eval_batch(&model, coords.view());
        let global = RayonPool::global().eval_batch(&model, coords.view());
        assert_eq!(serial, global);

        let custom = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("build 2-thread pool");
        let pooled = RayonPool::with_pool(&custom).eval_batch(&model, coords.view());
        assert_eq!(serial, pooled);

        // Vectorized target bypasses per-walker parallelism and still matches.
        let vec_model = Vectorized::new(|c: RMatView<'_>| {
            c.rows()
                .into_iter()
                .map(|r| (-0.5 * (r[0] * r[0] + r[1] * r[1]), r[0] * r[1]))
                .collect::<Vec<_>>()
        });
        let vec_parallel = RayonPool::global().eval_batch(&vec_model, coords.view());
        assert_eq!(serial, vec_parallel);
    }
}
