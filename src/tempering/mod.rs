//! Tempered ensemble MCMC sampling and thermodynamic integration.

mod evidence;
mod ladder;
mod sampler;

pub use self::evidence::thermodynamic_integration_log_evidence;
pub use self::ladder::{make_ladder, normalize_ladder};
pub use self::sampler::{LikePrior, TemperedSampleIter, TemperedSampler, TemperedState};
