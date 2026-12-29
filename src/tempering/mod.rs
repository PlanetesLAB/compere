//! Tempered ensemble MCMC sampling and thermodynamic integration.

mod ladder;

pub use self::ladder::{make_ladder, normalize_ladder};
