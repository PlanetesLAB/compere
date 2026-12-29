//! Thermodynamic integration estimate of the Bayesian log-evidence.

use planetes_ext::types::RVecView;

use crate::error::Error;
use crate::error::Result;

fn trapezoidal_descending(betas: &[f64], logls: &[f64]) -> f64 {
    let mut integral = 0.0;
    for i in 0..betas.len().saturating_sub(1) {
        let dbeta = betas[i] - betas[i + 1];
        integral += f64::midpoint(logls[i], logls[i + 1]) * dbeta;
    }
    integral
}

/// Estimates the log-evidence $\ln Z$ and quadrature uncertainty $\Delta \ln Z$
/// via thermodynamic integration:
///
/// $$
/// \ln Z = \int_{0}^{1} \langle \ln \mathcal{L} \rangle_{\beta}\,\mathrm{d}\beta
/// $$
///
/// `betas` and `mean_log_likelihoods` may be supplied in any order and are
/// sorted descending by $\beta$. If $\beta = 0$ is absent from `betas`, it is
/// appended by duplicating the hottest chain's mean log-likelihood. The
/// uncertainty $\Delta \ln Z = |\ln Z - \ln Z_{\mathrm{coarse}}|$ is estimated
/// by comparing the full trapezoidal rule against the every-second-temperature
/// ladder.
///
/// # Errors
///
/// - Returns [`Error::ShapeMismatch`] if `betas.len() != mean_log_likelihoods.len()`.
/// - Returns [`Error::InvalidArgument`] if `betas` is empty or contains
///   negative or non-finite values.
#[allow(clippy::needless_pass_by_value)]
pub fn thermodynamic_integration_log_evidence(
    betas: RVecView<'_>,
    mean_log_likelihoods: RVecView<'_>,
) -> Result<(f64, f64)> {
    if betas.len() != mean_log_likelihoods.len() {
        return Err(Error::ShapeMismatch {
            expected: format!("({},)", betas.len()),
            actual: format!("({},)", mean_log_likelihoods.len()),
        });
    }
    if betas.is_empty() {
        return Err(Error::InvalidArgument(
            "temperature ladder must contain at least one inverse temperature".to_owned(),
        ));
    }

    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(betas.len());
    for (&b, &ll) in betas.iter().zip(mean_log_likelihoods.iter()) {
        if !b.is_finite() || b < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "inverse temperatures must be finite and non-negative, got {b}"
            )));
        }
        pairs.push((b, ll));
    }

    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let n = pairs.len();
    let has_zero = pairs[n - 1].0 == 0.0;

    let mut full_betas = Vec::with_capacity(n + usize::from(!has_zero));
    let mut full_logls = Vec::with_capacity(n + usize::from(!has_zero));
    for &(b, ll) in &pairs {
        full_betas.push(b);
        full_logls.push(ll);
    }

    let mut coarse_betas = Vec::with_capacity(n / 2 + 2);
    let mut coarse_logls = Vec::with_capacity(n / 2 + 2);

    if has_zero {
        for &(b, ll) in pairs[..n - 1].iter().step_by(2) {
            coarse_betas.push(b);
            coarse_logls.push(ll);
        }
        coarse_betas.push(0.0);
        coarse_logls.push(pairs[n - 1].1);
    } else {
        let hottest_ll = pairs[n - 1].1;
        full_betas.push(0.0);
        full_logls.push(hottest_ll);

        for &(b, ll) in pairs.iter().step_by(2) {
            coarse_betas.push(b);
            coarse_logls.push(ll);
        }
        coarse_betas.push(0.0);
        coarse_logls.push(hottest_ll);
    }

    let log_z = trapezoidal_descending(&full_betas, &full_logls);
    let log_z_coarse = trapezoidal_descending(&coarse_betas, &coarse_logls);
    Ok((log_z, (log_z - log_z_coarse).abs()))
}

#[cfg(test)]
mod tests {
    use planetes_ext::types::RVector;

    use super::thermodynamic_integration_log_evidence;
    use crate::error::Error;

    #[test]
    fn integrates_linear_expectation_exactly() {
        // For <ln L>_beta = 2 * beta + 3, integral_0^1 = 4.0 exactly under
        // both the full and coarse trapezoidal rules.
        let betas = RVector::from_vec(vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        let logls = betas.mapv(|b| 2.0 * b + 3.0);

        let (log_z, dlog_z) =
            thermodynamic_integration_log_evidence(betas.view(), logls.view()).expect("evidence");
        assert!((log_z - 4.0).abs() < 1e-14);
        assert!(dlog_z < 1e-14);
    }

    #[test]
    fn integrates_smooth_curve_and_estimates_error() {
        // For <ln L>_beta = -beta^2, integral_0^1 = -1/3.
        let n = 41;
        let betas = RVector::linspace(1.0, 0.0, n);
        let logls = betas.mapv(|b| -b * b);

        let (log_z, dlog_z) =
            thermodynamic_integration_log_evidence(betas.view(), logls.view()).expect("evidence");
        let exact = -1.0 / 3.0;
        assert!((log_z - exact).abs() < 2e-4);
        assert!(dlog_z > 0.0);
        assert!((log_z - exact).abs() <= dlog_z);
    }

    #[test]
    fn duplicates_hottest_chain_when_beta_zero_is_absent() {
        let betas = RVector::from_vec(vec![1.0, 0.5, 0.25]);
        let logls = RVector::from_vec(vec![-1.0, -2.0, -4.0]);

        // Full ladder with appended (0.0, -4.0):
        // 0.5*(-1 + -2)*(1.0 - 0.5) + 0.5*(-2 + -4)*(0.5 - 0.25) + 0.5*(-4 + -4)*(0.25 - 0.0)
        // = -0.75 - 0.75 - 1.0 = -2.5
        // Coarse ladder: [(1.0, -1.0), (0.25, -4.0), (0.0, -4.0)]
        // = 0.5*(-1 + -4)*(0.75) + 0.5*(-4 + -4)*(0.25) = -1.875 - 1.0 = -2.875
        let (log_z, dlog_z) =
            thermodynamic_integration_log_evidence(betas.view(), logls.view()).expect("evidence");
        assert!((log_z - (-2.5)).abs() < 1e-15);
        assert!((dlog_z - 0.375).abs() < 1e-15);
    }

    #[test]
    fn validates_inputs() {
        let b = RVector::from_vec(vec![1.0, 0.5]);
        let l = RVector::from_vec(vec![-1.0]);
        assert!(matches!(
            thermodynamic_integration_log_evidence(b.view(), l.view()),
            Err(Error::ShapeMismatch { .. })
        ));

        let empty = RVector::from_vec(vec![]);
        assert!(matches!(
            thermodynamic_integration_log_evidence(empty.view(), empty.view()),
            Err(Error::InvalidArgument(_))
        ));

        let neg = RVector::from_vec(vec![1.0, -0.5]);
        let ll = RVector::from_vec(vec![-1.0, -2.0]);
        assert!(matches!(
            thermodynamic_integration_log_evidence(neg.view(), ll.view()),
            Err(Error::InvalidArgument(_))
        ));
    }
}
