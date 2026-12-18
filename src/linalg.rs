#![cfg_attr(not(test), allow(dead_code))]
#![allow(clippy::needless_pass_by_value)]

use planetes_ext::types::{RMatView, RMatrix, RVecView, RVector};

use crate::error::Error;
use crate::error::Result;

const MAX_JACOBI_SWEEPS: usize = 100;

/// Computes the lower-triangular Cholesky factor $L$ such that $A = L L^\top$.
///
/// Only the lower triangle of `a` is read. Returns [`Error::ShapeMismatch`] if
/// `a` is not square, or [`Error::NotPositiveDefinite`] if any pivot is
/// non-positive or non-finite.
pub(crate) fn cholesky(a: RMatView<'_>) -> Result<RMatrix> {
    let (nrows, ncols) = a.dim();
    if nrows != ncols {
        return Err(Error::ShapeMismatch {
            expected: format!("({nrows}, {nrows})"),
            actual: format!("({nrows}, {ncols})"),
        });
    }

    let dim = nrows;
    let mut factor = RMatrix::zeros((dim, dim));

    for i in 0..dim {
        for j in 0..i {
            let mut sum = a[(i, j)];
            for k in 0..j {
                sum -= factor[(i, k)] * factor[(j, k)];
            }
            factor[(i, j)] = sum / factor[(j, j)];
        }

        let mut diag = a[(i, i)];
        for k in 0..i {
            let entry = factor[(i, k)];
            diag -= entry * entry;
        }
        if !(diag > 0.0 && diag.is_finite()) {
            return Err(Error::NotPositiveDefinite);
        }
        factor[(i, i)] = diag.sqrt();
    }

    Ok(factor)
}

/// Solves the lower-triangular linear system $L y = b$ by forward substitution.
pub(crate) fn solve_lower_triangular(lower: RMatView<'_>, rhs: RVecView<'_>) -> RVector {
    let dim = rhs.len();
    debug_assert_eq!(lower.dim(), (dim, dim));

    let mut sol = RVector::zeros(dim);
    for i in 0..dim {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= lower[(i, j)] * sol[j];
        }
        sol[i] = sum / lower[(i, i)];
    }
    sol
}

/// Computes the eigendecomposition $A = V \mathrm{diag}(\lambda) V^\top$ of a
/// real symmetric matrix using cyclic Jacobi rotations.
///
/// Eigenvalues are returned in descending order with corresponding orthonormal
/// eigenvectors stored as columns of $V$.
pub(crate) fn symmetric_eigen(a: RMatView<'_>) -> (RVector, RMatrix) {
    let (dim, ncols) = a.dim();
    debug_assert_eq!(dim, ncols);

    if dim == 0 {
        return (RVector::zeros(0), RMatrix::zeros((0, 0)));
    }

    let mut mat = RMatrix::zeros((dim, dim));
    let mut scale = 0.0f64;
    for i in 0..dim {
        let diag = a[(i, i)];
        mat[(i, i)] = diag;
        scale = scale.max(diag.abs());
        for j in (i + 1)..dim {
            let sym = f64::midpoint(a[(i, j)], a[(j, i)]);
            mat[(i, j)] = sym;
            mat[(j, i)] = sym;
            scale = scale.max(sym.abs());
        }
    }

    let mut basis = RMatrix::eye(dim);
    if dim == 1 || scale == 0.0 {
        let evals = RVector::from_iter((0..dim).map(|i| mat[(i, i)]));
        return (evals, basis);
    }

    let tol = 1e-15 * scale;

    for _ in 0..MAX_JACOBI_SWEEPS {
        let mut max_off = 0.0f64;
        for p in 0..dim {
            for q in (p + 1)..dim {
                max_off = max_off.max(mat[(p, q)].abs());
            }
        }
        if max_off <= tol {
            break;
        }

        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = mat[(p, q)];
                if apq.abs() <= tol {
                    continue;
                }

                let app = mat[(p, p)];
                let aqq = mat[(q, q)];
                let tau = (aqq - app) / (2.0 * apq);
                let tan = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let cos = 1.0 / tan.hypot(1.0);
                let sin = tan * cos;
                let rho = sin / (1.0 + cos);

                mat[(p, p)] = app - tan * apq;
                mat[(q, q)] = aqq + tan * apq;
                mat[(p, q)] = 0.0;
                mat[(q, p)] = 0.0;

                for row in 0..dim {
                    if row == p || row == q {
                        continue;
                    }
                    let mp = mat[(row, p)];
                    let mq = mat[(row, q)];
                    let new_p = mp - sin * (mq + rho * mp);
                    let new_q = mq + sin * (mp - rho * mq);
                    mat[(row, p)] = new_p;
                    mat[(p, row)] = new_p;
                    mat[(row, q)] = new_q;
                    mat[(q, row)] = new_q;
                }

                for row in 0..dim {
                    let vp = basis[(row, p)];
                    let vq = basis[(row, q)];
                    basis[(row, p)] = vp - sin * (vq + rho * vp);
                    basis[(row, q)] = vq + sin * (vp - rho * vq);
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&i, &j| mat[(j, j)].total_cmp(&mat[(i, i)]));

    let mut evals = RVector::zeros(dim);
    let mut evecs = RMatrix::zeros((dim, dim));
    for (dst, &src) in order.iter().enumerate() {
        evals[dst] = mat[(src, src)];
        for row in 0..dim {
            evecs[(row, dst)] = basis[(row, src)];
        }
    }

    (evals, evecs)
}

/// Computes the 2-norm condition number $\kappa_{2}(A) = \sigma_{\max} / \sigma_{\min}$
/// using one-sided Jacobi SVD without forming $A^\top A$.
///
/// Returns `f64::INFINITY` for empty, zero, non-finite, or rank-deficient
/// matrices.
pub(crate) fn condition_number_2(a: RMatView<'_>) -> f64 {
    let (nrows, ncols) = a.dim();
    if nrows == 0 || ncols == 0 {
        return f64::INFINITY;
    }

    let mut max_abs = 0.0f64;
    for &val in a {
        if !val.is_finite() {
            return f64::INFINITY;
        }
        max_abs = max_abs.max(val.abs());
    }
    if max_abs == 0.0 {
        return f64::INFINITY;
    }

    // Store the nvecs = min(nrows, ncols) active vectors as contiguous rows of
    // length vec_len = max(nrows, ncols), rescaled by 1 / max_abs to prevent
    // overflow or underflow in inner products.
    let inv_scale = 1.0 / max_abs;
    let (nvecs, vec_len, mut rows) = if nrows >= ncols {
        let mut buf = vec![0.0f64; ncols * nrows];
        for col in 0..ncols {
            let row_start = col * nrows;
            for row in 0..nrows {
                buf[row_start + row] = a[(row, col)] * inv_scale;
            }
        }
        (ncols, nrows, buf)
    } else {
        let mut buf = vec![0.0f64; nrows * ncols];
        for row in 0..nrows {
            let row_start = row * ncols;
            for col in 0..ncols {
                buf[row_start + col] = a[(row, col)] * inv_scale;
            }
        }
        (nrows, ncols, buf)
    };

    let ortho_tol = 1e-14;

    for _ in 0..MAX_JACOBI_SWEEPS {
        let mut rotated = false;

        for p in 0..nvecs {
            for q in (p + 1)..nvecs {
                let (left, right) = rows.split_at_mut(q * vec_len);
                let wp = &mut left[p * vec_len..(p + 1) * vec_len];
                let wq = &mut right[..vec_len];

                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = 0.0f64;
                for (&xp, &yq) in wp.iter().zip(wq.iter()) {
                    alpha += xp * xp;
                    beta += yq * yq;
                    gamma += xp * yq;
                }

                if alpha == 0.0 || beta == 0.0 {
                    continue;
                }
                if gamma.abs() <= ortho_tol * (alpha * beta).sqrt() {
                    continue;
                }

                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let tan = if zeta >= 0.0 {
                    1.0 / (zeta + zeta.hypot(1.0))
                } else {
                    -1.0 / (-zeta + zeta.hypot(1.0))
                };
                let cos = 1.0 / tan.hypot(1.0);
                let sin = cos * tan;

                for (x_slot, y_slot) in wp.iter_mut().zip(wq.iter_mut()) {
                    let xp = *x_slot;
                    let yq = *y_slot;
                    *x_slot = cos * xp - sin * yq;
                    *y_slot = sin * xp + cos * yq;
                }
            }
        }

        if !rotated {
            break;
        }
    }

    let mut sigma_max = 0.0f64;
    let mut sigma_min = f64::INFINITY;
    for j in 0..nvecs {
        let vec = &rows[j * vec_len..(j + 1) * vec_len];
        let norm = vec.iter().map(|&val| val * val).sum::<f64>().sqrt();
        sigma_max = sigma_max.max(norm);
        sigma_min = sigma_min.min(norm);
    }

    if sigma_min == 0.0 || sigma_max == 0.0 {
        f64::INFINITY
    } else {
        sigma_max / sigma_min
    }
}

/// Computes the unbiased ($N - 1$ denominator) sample covariance matrix for
/// observations arranged as `(n_samples, ndim)`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn sample_cov(x: RMatView<'_>) -> RMatrix {
    let (nsamples, ndim) = x.dim();
    if nsamples <= 1 {
        return RMatrix::from_elem((ndim, ndim), f64::NAN);
    }

    let inv_n = 1.0 / (nsamples as f64);
    let mut mean = RVector::zeros(ndim);
    for i in 0..nsamples {
        for j in 0..ndim {
            mean[j] += x[(i, j)];
        }
    }
    mean *= inv_n;

    let inv_dof = 1.0 / ((nsamples - 1) as f64);
    let mut cov = RMatrix::zeros((ndim, ndim));
    for i in 0..nsamples {
        for j in 0..ndim {
            let dj = x[(i, j)] - mean[j];
            for k in j..ndim {
                cov[(j, k)] += dj * (x[(i, k)] - mean[k]);
            }
        }
    }

    for j in 0..ndim {
        cov[(j, j)] *= inv_dof;
        for k in (j + 1)..ndim {
            let val = cov[(j, k)] * inv_dof;
            cov[(j, k)] = val;
            cov[(k, j)] = val;
        }
    }

    cov
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use planetes_ext::types::{RMatrix, RVector};

    use crate::error::Error;

    use super::cholesky;
    use super::condition_number_2;
    use super::sample_cov;
    use super::solve_lower_triangular;
    use super::symmetric_eigen;

    #[test]
    fn cholesky_reconstructs_spd_matrix() {
        let a = array![
            [4.0, 12.0, -16.0],
            [12.0, 37.0, -43.0],
            [-16.0, -43.0, 98.0]
        ];
        let l = cholesky(a.view()).expect("SPD matrix should factorize");
        let expected = array![[2.0, 0.0, 0.0], [6.0, 1.0, 0.0], [-8.0, 5.0, 3.0]];

        for ((i, j), &val) in l.indexed_iter() {
            assert!((val - expected[(i, j)]).abs() < 1e-13);
        }

        let recon = l.dot(&l.t());
        for ((i, j), &val) in recon.indexed_iter() {
            assert!((val - a[(i, j)]).abs() < 1e-12);
        }
    }

    #[test]
    fn cholesky_rejects_non_spd_and_non_square() {
        let non_spd = array![[1.0, 2.0], [2.0, 1.0]];
        assert!(matches!(
            cholesky(non_spd.view()),
            Err(Error::NotPositiveDefinite)
        ));

        let singular = array![[1.0, 1.0], [1.0, 1.0]];
        assert!(matches!(
            cholesky(singular.view()),
            Err(Error::NotPositiveDefinite)
        ));

        let rect = RMatrix::zeros((2, 3));
        assert!(matches!(
            cholesky(rect.view()),
            Err(Error::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn forward_substitution_solves_lower_triangular_system() {
        let l = array![[2.0, 0.0, 0.0], [6.0, 1.0, 0.0], [-8.0, 5.0, 3.0]];
        let x_true = array![1.5, -2.0, 4.25];
        let b = l.dot(&x_true);

        let x = solve_lower_triangular(l.view(), b.view());
        for (&got, &want) in x.iter().zip(x_true.iter()) {
            assert!((got - want).abs() < 1e-13);
        }
    }

    #[test]
    fn symmetric_eigen_reconstructs_full_and_rank_deficient_psd() {
        // Full-rank symmetric matrix.
        let a = array![[5.0, 2.0, -1.0], [2.0, 4.0, 1.5], [-1.0, 1.5, 3.0]];
        let (evals, evecs) = symmetric_eigen(a.view());

        assert!(evals[0] >= evals[1] && evals[1] >= evals[2]);

        let vtv = evecs.t().dot(&evecs);
        for ((i, j), &val) in vtv.indexed_iter() {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((val - target).abs() < 1e-13);
        }

        let mut scaled = evecs.clone();
        for j in 0..3 {
            for i in 0..3 {
                scaled[(i, j)] *= evals[j];
            }
        }
        let recon = scaled.dot(&evecs.t());
        for ((i, j), &val) in recon.indexed_iter() {
            assert!((val - a[(i, j)]).abs() < 1e-12);
        }

        // Rank-1 PSD matrix u u^T (rank-deficient).
        let u = array![1.0, -2.0, 2.0];
        let mut psd = RMatrix::zeros((3, 3));
        for i in 0..3 {
            for j in 0..3 {
                psd[(i, j)] = u[i] * u[j];
            }
        }
        let (psd_evals, psd_evecs) = symmetric_eigen(psd.view());
        assert!((psd_evals[0] - 9.0).abs() < 1e-12);
        assert!(psd_evals[1].abs() < 1e-12);
        assert!(psd_evals[2].abs() < 1e-12);

        let mut psd_scaled = psd_evecs.clone();
        for j in 0..3 {
            for i in 0..3 {
                psd_scaled[(i, j)] *= psd_evals[j].max(0.0);
            }
        }
        let psd_recon = psd_scaled.dot(&psd_evecs.t());
        for ((i, j), &val) in psd_recon.indexed_iter() {
            assert!((val - psd[(i, j)]).abs() < 1e-12);
        }
    }

    #[test]
    fn condition_number_matches_exact_singular_values() {
        // Construct A = U diag(s) V^T with known singular values spanning 10^10
        // (well beyond where forming A^T A would lose precision).
        let theta = 0.7f64;
        let phi = -1.1f64;
        let u = array![
            [theta.cos(), -theta.sin(), 0.0],
            [theta.sin(), theta.cos(), 0.0],
            [0.0, 0.0, 1.0]
        ];
        let v = array![
            [1.0, 0.0, 0.0],
            [0.0, phi.cos(), -phi.sin()],
            [0.0, phi.sin(), phi.cos()]
        ];

        for &target_cond in &[1.0f64, 1e4, 1e8, 1e10] {
            let mid = target_cond.sqrt();
            let s = array![[target_cond, 0.0, 0.0], [0.0, mid, 0.0], [0.0, 0.0, 1.0]];
            let a = u.dot(&s).dot(&v.t());
            let cond = condition_number_2(a.view());
            let rel_err = (cond - target_cond).abs() / target_cond;
            assert!(
                rel_err < 1e-4,
                "target_cond={target_cond}, got={cond}, rel_err={rel_err}"
            );
        }
    }

    #[test]
    fn condition_number_handles_rectangular_extreme_scale_and_rank_deficient() {
        let tall = array![[10.0, 0.0], [0.0, 2.0], [0.0, 0.0], [0.0, 0.0]];
        assert!((condition_number_2(tall.view()) - 5.0).abs() < 1e-12);
        assert!((condition_number_2(tall.t()) - 5.0).abs() < 1e-12);

        let huge = &tall * 1e200;
        assert!((condition_number_2(huge.view()) - 5.0).abs() < 1e-12);
        let tiny = &tall * 1e-200;
        assert!((condition_number_2(tiny.view()) - 5.0).abs() < 1e-12);

        let mut centered = array![[1.0, 2.0, 3.0], [4.0, 5.0, 9.0], [7.0, 8.0, 15.0]];
        for j in 0..3 {
            let mean: f64 = centered.column(j).mean().unwrap();
            for i in 0..3 {
                centered[(i, j)] -= mean;
            }
        }
        assert!(condition_number_2(centered.view()) > 1e14);

        let zero = RMatrix::zeros((3, 3));
        assert!(condition_number_2(zero.view()).is_infinite());
    }

    #[test]
    fn sample_cov_matches_unbiased_formula() {
        let x = array![[1.0, 2.0], [3.0, 5.0], [5.0, 11.0], [7.0, 10.0]];
        let cov = sample_cov(x.view());
        assert!((cov[(0, 0)] - 20.0 / 3.0).abs() < 1e-13);
        assert!((cov[(1, 1)] - 54.0 / 3.0).abs() < 1e-13);
        assert!((cov[(0, 1)] - 30.0 / 3.0).abs() < 1e-13);
        assert!((cov[(1, 0)] - 30.0 / 3.0).abs() < 1e-13);

        let single = RVector::from_vec(vec![1.0, 2.0])
            .into_shape_with_order((1, 2))
            .unwrap();
        assert!(sample_cov(single.view())[(0, 0)].is_nan());
    }
}
