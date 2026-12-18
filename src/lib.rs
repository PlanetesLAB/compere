//! Affine-invariant ensemble MCMC sampling in Rust.

pub mod autocorr;
pub mod error;
pub(crate) mod linalg;
pub mod rng;

pub use crate::autocorr::AutocorrOptions;
pub use crate::error::AutocorrError;
pub use crate::error::Error;
pub use crate::error::Result;
pub use crate::rng::RngState;
pub use crate::rng::SamplerRng;
