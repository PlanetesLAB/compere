//! Affine-invariant ensemble MCMC sampling in Rust.

pub mod autocorr;
pub mod backends;
pub mod error;
pub(crate) mod linalg;
pub mod model;
pub mod rng;
pub mod state;

pub use crate::autocorr::AutocorrOptions;
pub use crate::backends::Backend;
pub use crate::backends::{ChainQuery, MemoryBackend};
pub use crate::error::AutocorrError;
pub use crate::error::Error;
pub use crate::error::Result;
#[cfg(feature = "rayon")]
pub use crate::model::RayonPool;
pub use crate::model::{Executor, LogProb, LogProbOutput, VectorizedOutput};
pub use crate::model::{Serial, Vectorized};
pub use crate::rng::RngState;
pub use crate::rng::SamplerRng;
pub use crate::state::State;
