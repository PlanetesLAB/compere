//! Geometric inverse-temperature ladders for tempered ensemble sampling.

use planetes_ext::types::{RVecView, RVector};

use crate::error::Error;
use crate::error::Result;

/// Precomputed temperature step factors yielding an approximate 25% swap
/// acceptance rate on an isotropic Gaussian posterior for dimensions
/// $d \in \{1, \dots, 100\}$ (Vousden, Farr & Mandel 2016).
const TSTEP_TABLE: [f64; 100] = [
    25.2741, 7.0, 4.47502, 3.5236, 3.0232, 2.71225, 2.49879, 2.34226, 2.22198, 2.12628, 2.04807,
    1.98276, 1.92728, 1.87946, 1.83774, 1.80096, 1.76826, 1.73895, 1.7125, 1.68849, 1.66657,
    1.64647, 1.62795, 1.61083, 1.59494, 1.58014, 1.56632, 1.55338, 1.54123, 1.5298, 1.51901,
    1.50881, 1.49916, 1.49, 1.4813, 1.47302, 1.46512, 1.45759, 1.45039, 1.4435, 1.4369, 1.43056,
    1.42448, 1.41864, 1.41302, 1.40761, 1.40239, 1.39736, 1.3925, 1.38781, 1.38327, 1.37888,
    1.37463, 1.37051, 1.36652, 1.36265, 1.35889, 1.35524, 1.3517, 1.34825, 1.3449, 1.34164,
    1.33847, 1.33538, 1.33236, 1.32943, 1.32656, 1.32377, 1.32104, 1.31838, 1.31578, 1.31325,
    1.31076, 1.30834, 1.30596, 1.30364, 1.30137, 1.29915, 1.29697, 1.29484, 1.29275, 1.29071,
    1.2887, 1.28673, 1.2848, 1.28291, 1.28106, 1.27923, 1.27745, 1.27569, 1.27397, 1.27227,
    1.27061, 1.26898, 1.26737, 1.26579, 1.26424, 1.26271, 1.26121, 1.25973,
];

/// Constructs a geometrically spaced ladder of inverse temperatures
/// $\beta_{k} = 1 / T_{k}$ in descending order starting at $\beta_{0} = 1$.
///
/// Spacing rules:
/// - `ntemps = Some(n), t_max = None`: $n$ temperatures spaced for an
///   approximate 25% Gaussian swap acceptance rate.
/// - `ntemps = None, t_max = Some(t)` (finite $t > 1$): geometric spacing at
///   the 25% Gaussian step up to $T_{\max} = t$.
/// - `ntemps = Some(n), t_max = Some(t)` (finite $t > 1$): $n$ geometrically
///   spaced temperatures spanning $T \in [1, t]$.
/// - `ntemps = Some(n), t_max = Some(f64::INFINITY)`: $n - 1$ finite
///   temperatures at the 25% Gaussian spacing followed by an infinite-temperature
///   prior chain ($\beta = 0$).
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] if `ndim == 0`, both `ntemps` and `t_max`
/// are `None`, `ntemps` is zero (or `< 2` when `t_max` is infinite), or `t_max`
/// is `NaN` or $\le 1$.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn make_ladder(ndim: usize, ntemps: Option<usize>, t_max: Option<f64>) -> Result<RVector> {
    if ndim == 0 {
        return Err(Error::InvalidArgument("ndim must be at least 1".to_owned()));
    }
    if ntemps.is_none() && t_max.is_none() {
        return Err(Error::InvalidArgument(
            "must specify at least one of ntemps and t_max".to_owned(),
        ));
    }
    if let Some(t) = t_max
        && (t <= 1.0 || t.is_nan())
    {
        return Err(Error::InvalidArgument(format!(
            "t_max must be greater than 1, got {t}"
        )));
    }
    if let Some(n) = ntemps
        && n == 0
    {
        return Err(Error::InvalidArgument(
            "ntemps must be at least 1".to_owned(),
        ));
    }

    let tstep = if ndim <= TSTEP_TABLE.len() {
        TSTEP_TABLE[ndim - 1]
    } else {
        1.0 + 2.0 * 4.0_f64.ln().sqrt() / (ndim as f64).sqrt()
    };

    let mut append_inf = false;
    let mut ntemps_eff = ntemps;
    let mut t_max_eff = t_max;

    if t_max == Some(f64::INFINITY) {
        let Some(n) = ntemps else {
            return Err(Error::InvalidArgument(
                "ntemps must be specified when t_max is infinite".to_owned(),
            ));
        };
        if n < 2 {
            return Err(Error::InvalidArgument(
                "ntemps must be at least 2 when t_max is infinite".to_owned(),
            ));
        }
        append_inf = true;
        t_max_eff = None;
        ntemps_eff = Some(n - 1);
    }

    let (n_finite, t_max_val) = match (ntemps_eff, t_max_eff) {
        (Some(n), None) => (n, tstep.powf((n - 1) as f64)),
        (Some(n), Some(tm)) => (n, tm),
        (None, Some(tm)) => {
            let n = (tm.ln() / tstep.ln() + 2.0) as usize;
            (n, tm)
        }
        (None, None) => unreachable!("checked above"),
    };

    let mut betas = Vec::with_capacity(n_finite + usize::from(append_inf));
    if n_finite == 1 {
        betas.push(1.0);
    } else {
        let log10_tmax = t_max_val.log10();
        let denom = (n_finite - 1) as f64;
        for i in 0..n_finite {
            let exp = -log10_tmax * (i as f64) / denom;
            betas.push(10.0_f64.powf(exp));
        }
    }
    if append_inf {
        betas.push(0.0);
    }

    Ok(RVector::from_vec(betas))
}

/// Validates and sorts an inverse-temperature ladder $\beta_{k}$ in descending
/// order.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] if `betas` is empty, contains non-finite
/// or negative entries, or contains duplicate inverse temperatures.
#[allow(clippy::needless_pass_by_value)]
pub fn normalize_ladder(betas: RVecView<'_>) -> Result<RVector> {
    if betas.is_empty() {
        return Err(Error::InvalidArgument(
            "temperature ladder must contain at least one inverse temperature".to_owned(),
        ));
    }

    let mut vals: Vec<f64> = Vec::with_capacity(betas.len());
    for &b in betas {
        if !b.is_finite() || b < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "inverse temperatures must be finite and non-negative, got {b}"
            )));
        }
        vals.push(b);
    }

    vals.sort_by(|a, b| b.total_cmp(a));

    for pair in vals.windows(2) {
        if pair[0].to_bits() == pair[1].to_bits() {
            return Err(Error::InvalidArgument(
                "temperature ladder must not contain duplicate inverse temperatures".to_owned(),
            ));
        }
    }

    Ok(RVector::from_vec(vals))
}

#[cfg(test)]
mod tests {
    use planetes_ext::types::RVector;

    use super::{make_ladder, normalize_ladder};
    use crate::error::Error;

    #[test]
    fn make_ladder_with_ntemps_uses_table_and_asymptote() {
        let b5 = make_ladder(5, Some(4), None).expect("5d ladder");
        assert_eq!(b5.len(), 4);
        assert!((b5[0] - 1.0).abs() < 1e-15);
        let ratio = b5[0] / b5[1];
        assert!((ratio - 3.0232).abs() < 1e-12);
        assert!((b5[1] / b5[2] - 3.0232).abs() < 1e-12);
        assert!((b5[2] / b5[3] - 3.0232).abs() < 1e-12);

        let b150 = make_ladder(150, Some(3), None).expect("150d ladder");
        let expected_step = 1.0 + 2.0 * 4.0_f64.ln().sqrt() / 150.0_f64.sqrt();
        assert!((b150[0] / b150[1] - expected_step).abs() < 1e-12);
    }

    #[test]
    fn make_ladder_with_tmax_and_infinite_tmax() {
        let b_fixed = make_ladder(5, Some(5), Some(100.0)).expect("fixed tmax");
        assert_eq!(b_fixed.len(), 5);
        assert!((b_fixed[0] - 1.0).abs() < 1e-15);
        assert!((b_fixed[4] - 0.01).abs() < 1e-15);

        let b_auto = make_ladder(5, None, Some(100.0)).expect("auto ntemps");
        assert_eq!(b_auto.len(), 6);
        assert!((b_auto[0] - 1.0).abs() < 1e-15);
        assert!((b_auto[5] - 0.01).abs() < 1e-15);

        let b_inf = make_ladder(5, Some(4), Some(f64::INFINITY)).expect("inf tmax");
        assert_eq!(b_inf.len(), 4);
        assert!((b_inf[0] - 1.0).abs() < 1e-15);
        assert!((b_inf[0] / b_inf[1] - 3.0232).abs() < 1e-12);
        assert!((b_inf[1] / b_inf[2] - 3.0232).abs() < 1e-12);
        assert_eq!(b_inf[3].to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn make_ladder_rejects_invalid_arguments() {
        assert!(matches!(
            make_ladder(0, Some(3), None),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            make_ladder(3, None, None),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            make_ladder(3, Some(0), None),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            make_ladder(3, Some(3), Some(1.0)),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            make_ladder(3, Some(3), Some(f64::NAN)),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            make_ladder(3, None, Some(f64::INFINITY)),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            make_ladder(3, Some(1), Some(f64::INFINITY)),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn normalize_ladder_sorts_descending_and_validates() {
        let unsorted = RVector::from_vec(vec![0.0, 0.25, 1.0, 0.5]);
        let sorted = normalize_ladder(unsorted.view()).expect("sorted");
        assert_eq!(sorted, RVector::from_vec(vec![1.0, 0.5, 0.25, 0.0]));

        assert!(matches!(
            normalize_ladder(RVector::from_vec(vec![]).view()),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            normalize_ladder(RVector::from_vec(vec![1.0, -0.1]).view()),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            normalize_ladder(RVector::from_vec(vec![1.0, f64::NAN]).view()),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            normalize_ladder(RVector::from_vec(vec![1.0, 0.5, 0.5]).view()),
            Err(Error::InvalidArgument(_))
        ));
    }
}
