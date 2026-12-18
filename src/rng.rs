use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
#[cfg(feature = "serde")]
use serde::Deserialize;
#[cfg(feature = "serde")]
use serde::Serialize;

/// Deterministic `xoshiro256++` pseudo-random number generator used by samplers.
pub type SamplerRng = Xoshiro256PlusPlus;

/// Serializable 256-bit internal state of [`SamplerRng`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RngState(pub [u64; 4]);

impl RngState {
    /// Captures the current 256-bit state of `rng` as four little-endian words.
    #[must_use]
    pub fn from_rng(rng: &SamplerRng) -> Self {
        let bytes = rng.state();
        let (chunks, _) = bytes.as_chunks::<8>();
        let mut words = [0u64; 4];
        for (slot, chunk) in words.iter_mut().zip(chunks) {
            *slot = u64::from_le_bytes(*chunk);
        }
        Self(words)
    }

    /// Reconstructs a [`SamplerRng`] with this exact state.
    #[must_use]
    pub fn to_rng(self) -> SamplerRng {
        let mut bytes = [0u8; 32];
        for (chunk, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(self.0) {
            *chunk = word.to_le_bytes();
        }
        SamplerRng::from_seed(bytes)
    }

    /// Returns the raw four-word state `[s0, s1, s2, s3]`.
    #[must_use]
    pub const fn as_words(&self) -> [u64; 4] {
        self.0
    }
}

impl From<&SamplerRng> for RngState {
    fn from(rng: &SamplerRng) -> Self {
        Self::from_rng(rng)
    }
}

impl From<RngState> for SamplerRng {
    fn from(state: RngState) -> Self {
        state.to_rng()
    }
}

#[cfg(test)]
mod tests {
    use rand::Rng;
    use rand::RngExt;
    use rand::SeedableRng;

    use super::RngState;
    use super::SamplerRng;

    #[test]
    fn seed_from_u64_is_deterministic() {
        let mut a = SamplerRng::seed_from_u64(42);
        let mut b = SamplerRng::seed_from_u64(42);
        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn state_round_trip_reproduces_stream() {
        let mut rng = SamplerRng::seed_from_u64(12345);
        for _ in 0..17 {
            let _ = rng.next_u64();
        }
        let saved = RngState::from_rng(&rng);
        let expected: Vec<f64> = (0..16).map(|_| rng.random::<f64>()).collect();

        let mut restored = saved.to_rng();
        let actual: Vec<f64> = (0..16).map(|_| restored.random::<f64>()).collect();
        assert_eq!(expected, actual);

        let via_from: SamplerRng = saved.into();
        assert_eq!(RngState::from(&via_from), saved);
    }

    #[test]
    fn words_match_little_endian_state_bytes() {
        let rng = SamplerRng::seed_from_u64(99);
        let state = RngState::from_rng(&rng);
        let restored = state.to_rng();
        assert_eq!(rng, restored);
        assert_eq!(state.as_words(), state.0);
    }
}
