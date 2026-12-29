//! Affine-invariant ensemble MCMC sampling in Rust.

pub mod autocorr;
pub mod backends;
pub mod ensemble;
pub mod error;
pub(crate) mod linalg;
pub mod model;
pub mod moves;
pub mod rng;
pub mod state;
pub mod tempering;

pub use crate::autocorr::AutocorrOptions;
pub use crate::backends::Backend;
#[cfg(feature = "hdf5")]
pub use crate::backends::hdf::HdfBlob;
#[cfg(feature = "hdf5")]
pub use crate::backends::hdf::{H5Blob, HDFBackend, TempHDFBackend};
pub use crate::backends::{ChainQuery, MemoryBackend};
pub use crate::ensemble::ProgressCallback;
pub use crate::ensemble::walkers_independent;
pub use crate::ensemble::{EnsembleSampler, SampleIter, SampleOptions};
pub use crate::error::AutocorrError;
pub use crate::error::Error;
pub use crate::error::Result;
#[cfg(feature = "rayon")]
pub use crate::model::RayonPool;
pub use crate::model::{Executor, LogProb, LogProbOutput, VectorizedOutput};
pub use crate::model::{Serial, Vectorized};
pub use crate::moves::{BandwidthMethod, GaussianCov, GaussianMode};
pub use crate::moves::{
    DEMove, DESnookerMove, GaussianKde, GaussianMove, KDEMove, MHMove, MoveSchedule,
    MoveScheduleBuilder, RedBlueConfig, StretchMove, WalkMove,
};
pub use crate::moves::{Move, MoveContext, RedBlueMove};
pub use crate::rng::RngState;
pub use crate::rng::SamplerRng;
pub use crate::state::State;
pub use crate::tempering::{LikePrior, TemperedSampleIter, TemperedSampler, TemperedState};
pub use crate::tempering::{make_ladder, thermodynamic_integration_log_evidence};
