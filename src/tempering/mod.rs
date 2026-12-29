//! Tempered ensemble MCMC sampling and thermodynamic integration.

mod evidence;
mod ladder;

pub use self::evidence::thermodynamic_integration_log_evidence;
pub use self::ladder::{make_ladder, normalize_ladder};
