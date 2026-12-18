//! Integrated autocorrelation time diagnostics for MCMC chains.

use std::sync::Arc;

use ndarray::ArrayView3;
use ndarray::Axis;
use planetes_ext::types::{RMatView, RVecView, RVector};
use rustfft::Fft;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::error::AutocorrError;
use crate::error::Error;
use crate::error::Result;

/// Configuration for integrated autocorrelation time estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutocorrOptions {
    /// Window search multiplier $c$ for Sokal's automatic windowing condition
    /// $m \ge c \, \hat{\tau}(m)$ (default `5.0`).
    pub c: f64,
    /// Minimum chain length in units of $\hat{\tau}$ required before the
    /// estimate is considered reliable (default `50.0`).
    pub tol: f64,
    /// When `true`, return the estimate even when $N < \mathrm{tol} \cdot \hat{\tau}$
    /// instead of returning [`Error::Autocorr`].
    pub quiet: bool,
}

impl Default for AutocorrOptions {
    fn default() -> Self {
        Self {
            c: 5.0,
            tol: 50.0,
            quiet: false,
        }
    }
}

impl AutocorrOptions {
    /// Sets the automatic windowing multiplier $c$.
    #[must_use]
    pub const fn with_c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }

    /// Sets the minimum required ratio $N / \hat{\tau}$.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Controls whether short-chain warnings return `Ok` (`true`) or
    /// [`Error::Autocorr`] (`false`).
    #[must_use]
    pub const fn with_quiet(mut self, quiet: bool) -> Self {
        self.quiet = quiet;
        self
    }
}

/// Returns the smallest power of two greater than or equal to `n`.
#[must_use]
pub const fn next_pow_two(n: usize) -> usize {
    if n <= 1 { 1 } else { n.next_power_of_two() }
}

/// Estimates the normalized autocorrelation function $\hat{\rho}(k)$ of a
/// one-dimensional time series via a zero-padded FFT.
///
/// The input is mean-subtracted and zero-padded to $2 \cdot \mathrm{next\_pow\_two}(N)$,
/// then normalized so that $\hat{\rho}(0) = 1$.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] if `x` is empty.
#[allow(clippy::needless_pass_by_value)]
pub fn function_1d(x: RVecView<'_>) -> Result<RVector> {
    let n = x.len();
    if n == 0 {
        return Err(Error::InvalidArgument(
            "input series for function_1d must be non-empty".to_owned(),
        ));
    }

    let n_fft = 2 * next_pow_two(n);
    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft);
    let fft_inv = planner.plan_fft_inverse(n_fft);

    let scratch_len = fft_fwd
        .get_inplace_scratch_len()
        .max(fft_inv.get_inplace_scratch_len());
    let mut buf = vec![Complex::new(0.0, 0.0); n_fft];
    let mut scratch = vec![Complex::new(0.0, 0.0); scratch_len];
    let mut out = vec![0.0f64; n];

    function_1d_into(x, &fft_fwd, &fft_inv, &mut buf, &mut scratch, &mut out);

    Ok(RVector::from_vec(out))
}

#[allow(clippy::cast_precision_loss, clippy::needless_pass_by_value)]
fn function_1d_into(
    x: RVecView<'_>,
    fft_fwd: &Arc<dyn Fft<f64>>,
    fft_inv: &Arc<dyn Fft<f64>>,
    buf: &mut [Complex<f64>],
    scratch: &mut [Complex<f64>],
    out: &mut [f64],
) {
    let n = x.len();
    let mean = x.iter().copied().sum::<f64>() / (n as f64);

    for (slot, &val) in buf.iter_mut().zip(x.iter()) {
        *slot = Complex::new(val - mean, 0.0);
    }
    buf[n..].fill(Complex::new(0.0, 0.0));

    fft_fwd.process_with_scratch(buf, scratch);
    for val in buf.iter_mut() {
        *val = Complex::new(val.norm_sqr(), 0.0);
    }
    fft_inv.process_with_scratch(buf, scratch);

    let norm = buf[0].re;
    for (slot, val) in out.iter_mut().zip(buf.iter()) {
        *slot = val.re / norm;
    }
}

/// Applies Sokal's automatic windowing criterion to cumulative autocorrelation
/// times `taus`.
///
/// Returns the first lag index $m$ satisfying $m \ge c \, \tau(m)$, or
/// `taus.len().saturating_sub(1)` if no lag satisfies the condition.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn auto_window(taus: &[f64], c: f64) -> usize {
    for (idx, &tau) in taus.iter().enumerate() {
        if (idx as f64) >= c * tau {
            return idx;
        }
    }
    taus.len().saturating_sub(1)
}

/// Estimates the integrated autocorrelation time $\hat{\tau}$ per parameter
/// for a chain of shape `(nsteps, nwalkers, ndim)`.
///
/// The normalized autocorrelation function is averaged across walkers for each
/// parameter dimension before applying Sokal's automatic windowing procedure.
///
/// # Errors
///
/// - Returns [`Error::InvalidArgument`] if any chain dimension is zero.
/// - Returns [`Error::Autocorr`] carrying the estimated `tau` if
///   $\mathrm{tol} \cdot \hat{\tau} > N$ for any parameter and `!opts.quiet`.
#[allow(clippy::cast_precision_loss, clippy::needless_pass_by_value)]
pub fn integrated_time(chain: ArrayView3<'_, f64>, opts: AutocorrOptions) -> Result<RVector> {
    let (nsteps, nwalkers, ndim) = chain.dim();
    if nsteps == 0 || nwalkers == 0 || ndim == 0 {
        return Err(Error::InvalidArgument(
            "chain dimensions (nsteps, nwalkers, ndim) must all be positive".to_owned(),
        ));
    }

    let n_fft = 2 * next_pow_two(nsteps);
    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft);
    let fft_inv = planner.plan_fft_inverse(n_fft);
    let scratch_len = fft_fwd
        .get_inplace_scratch_len()
        .max(fft_inv.get_inplace_scratch_len());

    let mut buf = vec![Complex::new(0.0, 0.0); n_fft];
    let mut scratch = vec![Complex::new(0.0, 0.0); scratch_len];
    let mut acf_walker = vec![0.0f64; nsteps];
    let mut acf_mean = vec![0.0f64; nsteps];
    let mut taus = vec![0.0f64; nsteps];

    let mut tau_est = RVector::zeros(ndim);
    let inv_walkers = 1.0 / (nwalkers as f64);

    for dim in 0..ndim {
        acf_mean.fill(0.0);
        for walker in 0..nwalkers {
            let series = chain
                .index_axis(Axis(2), dim)
                .index_axis_move(Axis(1), walker);
            function_1d_into(
                series,
                &fft_fwd,
                &fft_inv,
                &mut buf,
                &mut scratch,
                &mut acf_walker,
            );
            for (acc, &val) in acf_mean.iter_mut().zip(acf_walker.iter()) {
                *acc += val;
            }
        }

        let mut cumsum = 0.0f64;
        for (slot, &val) in taus.iter_mut().zip(acf_mean.iter()) {
            cumsum += val * inv_walkers;
            *slot = 2.0 * cumsum - 1.0;
        }

        let window = auto_window(&taus, opts.c);
        tau_est[dim] = taus[window];
    }

    let nsteps_f = nsteps as f64;
    if !opts.quiet && tau_est.iter().any(|&tau| opts.tol * tau > nsteps_f) {
        return Err(Error::Autocorr(AutocorrError {
            tau: tau_est,
            tol: opts.tol,
            nsteps,
        }));
    }

    Ok(tau_est)
}

/// Estimates the integrated autocorrelation time of a single one-dimensional
/// chain of length `nsteps`.
///
/// # Errors
///
/// Returns the same errors as [`integrated_time`].
#[allow(clippy::needless_pass_by_value)]
pub fn integrated_time_1d(series: RVecView<'_>, opts: AutocorrOptions) -> Result<f64> {
    let view = series.insert_axis(Axis(1)).insert_axis(Axis(2));
    Ok(integrated_time(view, opts)?[0])
}

/// Estimates the integrated autocorrelation time of a two-dimensional chain.
///
/// When `has_walkers` is `true`, `chain` is interpreted as `(nsteps, nwalkers)`
/// for a single parameter (returning a length-1 vector). When `false`, `chain`
/// is interpreted as `(nsteps, ndim)` for a single walker (returning a vector
/// of length `ndim`).
///
/// # Errors
///
/// Returns the same errors as [`integrated_time`].
#[allow(clippy::needless_pass_by_value)]
pub fn integrated_time_2d(
    chain: RMatView<'_>,
    has_walkers: bool,
    opts: AutocorrOptions,
) -> Result<RVector> {
    let view = if has_walkers {
        chain.insert_axis(Axis(2))
    } else {
        chain.insert_axis(Axis(1))
    };
    integrated_time(view, opts)
}

#[cfg(test)]
mod tests {
    use ndarray::Axis;
    use planetes_ext::types::RMatrix;
    use rand::RngExt;
    use rand::SeedableRng;

    use crate::error::Error;
    use crate::rng::SamplerRng;

    use super::AutocorrOptions;
    use super::{
        auto_window, function_1d, integrated_time, integrated_time_1d, integrated_time_2d,
        next_pow_two,
    };

    fn ar1_chain(seed: u64, nsteps: usize, ncols: usize) -> RMatrix {
        let mut rng = SamplerRng::seed_from_u64(seed);
        let a = 0.9f64;
        let mut x = RMatrix::zeros((nsteps, ncols));
        for i in 1..nsteps {
            for j in 0..ncols {
                x[(i, j)] = a * x[(i - 1, j)] + rng.random::<f64>();
            }
        }
        x
    }

    #[test]
    fn next_pow_two_matches_expected_bounds() {
        assert_eq!(next_pow_two(0), 1);
        assert_eq!(next_pow_two(1), 1);
        assert_eq!(next_pow_two(2), 2);
        assert_eq!(next_pow_two(3), 4);
        assert_eq!(next_pow_two(4), 4);
        assert_eq!(next_pow_two(5), 8);
        assert_eq!(next_pow_two(1000), 1024);
    }

    #[test]
    fn function_1d_matches_ar1_decay_and_rejects_empty() {
        let empty = [0.0f64; 0];
        assert!(matches!(
            function_1d(ndarray::ArrayView1::from(&empty)),
            Err(Error::InvalidArgument(_))
        ));

        let chain = ar1_chain(1234, 100_000, 1);
        let acf = function_1d(chain.column(0)).expect("non-empty series");
        assert!((acf[0] - 1.0).abs() < 1e-13);
        // For AR(1) with a = 0.9, theoretical rho(k) = 0.9^k.
        for &(lag, tol) in &[(1usize, 0.02), (5, 0.05), (10, 0.08)] {
            let expected = 0.9f64.powi(i32::try_from(lag).unwrap());
            assert!(
                (acf[lag] - expected).abs() < tol,
                "lag={lag}: got={}, expected={expected}",
                acf[lag]
            );
        }
    }

    #[test]
    fn auto_window_selects_first_crossing_or_last_index() {
        // c = 5: crossing occurs at index 10 when taus = [1, 2, 2, ...]
        let taus = vec![2.0f64; 20];
        assert_eq!(auto_window(&taus, 5.0), 10);

        // No crossing within array -> last index.
        let big_taus = vec![100.0f64; 10];
        assert_eq!(auto_window(&big_taus, 5.0), 9);

        // Empty slice -> 0 without underflow.
        assert_eq!(auto_window(&[], 5.0), 0);
    }

    #[test]
    fn test_1d_ar1_chain() {
        let x = ar1_chain(1234, 250_000, 1);
        let tau = integrated_time_1d(x.column(0), AutocorrOptions::default())
            .expect("long AR(1) chain should converge");
        assert!((tau - 19.0).abs() / 19.0 < 0.2, "got tau={tau}");
    }

    #[test]
    fn test_nd_with_walkers() {
        let x = ar1_chain(1234, 150_000, 3);
        let tau = integrated_time_2d(x.view(), true, AutocorrOptions::default())
            .expect("3-walker AR(1) chain should converge");
        assert_eq!(tau.len(), 1);
        assert!((tau[0] - 19.0).abs() / 19.0 < 0.2, "got tau={}", tau[0]);
    }

    #[test]
    fn test_nd_without_walkers_matches_3d() {
        let x = ar1_chain(1234, 10_000, 3);
        let opts = AutocorrOptions::default();
        let tau_3d = integrated_time(x.view().insert_axis(Axis(1)), opts).unwrap();
        let tau_2d = integrated_time_2d(x.view(), false, opts).unwrap();
        assert_eq!(tau_3d.len(), 3);
        assert_eq!(tau_2d.len(), 3);
        for (&a, &b) in tau_3d.iter().zip(tau_2d.iter()) {
            assert!((a - b).abs() < 1e-13);
        }
    }

    #[test]
    fn test_too_short_errors_and_quiet_mode() {
        let x = ar1_chain(1234, 100, 3);
        let err = integrated_time_2d(x.view(), true, AutocorrOptions::default())
            .expect_err("100-step AR(1) chain should trigger AutocorrError");
        let err_tau = match err {
            Error::Autocorr(e) => {
                assert_eq!(e.nsteps, 100);
                assert!((e.tol - 50.0).abs() < f64::EPSILON);
                e.tau
            }
            other => panic!("expected Error::Autocorr, got {other:?}"),
        };

        let quiet_tau =
            integrated_time_2d(x.view(), true, AutocorrOptions::default().with_quiet(true))
                .expect("quiet mode should return Ok");
        assert_eq!(err_tau, quiet_tau);
    }

    #[test]
    fn test_autocorr_multi_matches_single_dimension() {
        let mut rng = SamplerRng::seed_from_u64(42);
        let nsteps = 16_384;
        let mut xs = RMatrix::zeros((nsteps, 2));
        for val in &mut xs {
            *val = rng.random::<f64>() - 0.5;
        }

        let opts = AutocorrOptions::default();
        let acls_multi = integrated_time(xs.view().insert_axis(Axis(1)), opts).unwrap();
        let acls_single_0 = integrated_time_1d(xs.column(0), opts).unwrap();
        let acls_single_1 = integrated_time_1d(xs.column(1), opts).unwrap();

        assert!((acls_multi[0] - acls_single_0).abs() < 1e-13);
        assert!((acls_multi[1] - acls_single_1).abs() < 1e-13);
    }
}
