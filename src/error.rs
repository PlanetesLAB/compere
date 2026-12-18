use planetes_ext::types::RVector;
use thiserror::Error;

/// Error returned when a chain is too short for a reliable integrated
/// autocorrelation time estimate.
///
/// The estimated autocorrelation times remain accessible via [`Self::tau`].
#[derive(Debug, Clone, PartialEq, Error)]
#[error(
    "chain length ({nsteps}) is shorter than {tol} times the integrated autocorrelation time; estimated tau = {tau:?}"
)]
pub struct AutocorrError {
    /// Estimated integrated autocorrelation time per dimension (in steps).
    pub tau: RVector,
    /// Minimum required ratio $N / \tau$.
    pub tol: f64,
    /// Number of stored steps $N$ in the chain.
    pub nsteps: usize,
}

/// Errors produced by `compere`.
#[derive(Debug, Error)]
pub enum Error {
    /// Chain length is insufficient for a reliable autocorrelation estimate.
    #[error(transparent)]
    Autocorr(#[from] AutocorrError),

    /// Caller supplied an invalid configuration or argument.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Array or backend dimensions do not match the expected shape.
    #[error("shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch {
        /// Expected shape description.
        expected: String,
        /// Actual shape description.
        actual: String,
    },

    /// Initial or proposed state contains non-finite values.
    #[error("non-finite state: {0}")]
    NonFiniteState(&'static str),

    /// Initial walker coordinates are linearly dependent or ill-conditioned.
    #[error("initial walker positions are not linearly independent")]
    DependentWalkers,

    /// Ensemble has too few walkers for the requested proposal move.
    #[error("too few walkers: got {nwalkers}, need at least {min_required}")]
    TooFewWalkers {
        /// Number of walkers supplied.
        nwalkers: usize,
        /// Minimum number of walkers required.
        min_required: usize,
    },

    /// Attempted to read chain data from an uninitialized or empty backend.
    #[error("backend has not been initialized or contains no samples")]
    EmptyBackend,

    /// Blob presence changed between existing backend samples and new steps.
    #[error("inconsistent blob presence across sampler runs")]
    InconsistentBlobs,

    /// Attempted to mutate a backend opened in read-only mode.
    #[error("backend is opened in read-only mode")]
    ReadOnlyBackend,

    /// Cholesky factorization failed because the matrix is not positive definite.
    #[error("matrix is not positive definite")]
    NotPositiveDefinite,

    /// Attempted to resume sampling without an initial or cached state.
    #[error("no initial state provided and no previous state is available")]
    NoInitialState,

    /// Error returned by the HDF5 backend.
    #[cfg(feature = "hdf5")]
    #[error("HDF5 error: {0}")]
    Hdf5(#[from] hdf5_metno::Error),
}

/// Convenience result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;
