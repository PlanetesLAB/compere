# Changelog

All notable changes to `compere` are documented in this file.

## [1.0.0] - 2026-12-29

### Added

- **Ensemble sampler (`ensemble`):** `EnsembleSampler`, `SampleOptions`, `SampleIter` (with `.sampler()` access for live convergence checks), `run_mcmc`, `resume_mcmc`, and `walkers_independent`.
- **Proposal moves (`moves`):** `Move`, `MoveContext`, `RedBlueMove`, `MHMove`, `MoveSchedule`, and six concrete moves (`StretchMove`, `DEMove`, `DESnookerMove`, `WalkMove`, `KDEMove` with `GaussianKde` / `BandwidthMethod`, and `GaussianMove` with isotropic, diagonal, and full covariance modes).
- **Target evaluation and execution (`model`):** `LogProb` / `LogProbOutput` (scalar and blob-returning closures), `Vectorized` batch wrapper, `Serial`, and optional `RayonPool` (`rayon` feature, enabled by default) with deterministic walker-order collection matching serial runs bit-for-bit.
- **Storage backends (`backends`):** `Backend` trait, `ChainQuery`, `MemoryBackend`, and optional `HDFBackend` / `TempHDFBackend` / `HdfBlob` / `H5Blob` (`hdf5` feature) with bidirectional HDF5 schema compatibility and optional gzip compression.
- **Autocorrelation diagnostics (`autocorr`):** FFT-based `function_1d`, Sokal `auto_window`, and `integrated_time` (`1D`, `2D`, and `3D` helpers) with `AutocorrOptions`.
- **Tempered ensemble sampling (`tempering`):** `TemperedSampler`, `TemperedState`, `TemperedSampleIter`, `LikePrior`, `make_ladder`, `normalize_ladder`, dynamic temperature adaptation, and `thermodynamic_integration_log_evidence`.
- **RNG and serialization (`rng`, `state`):** `SamplerRng` (`Xoshiro256PlusPlus`), `RngState`, `State`, and optional `serde` support (`serde` feature).
- **Examples (`examples/`):** `quickstart`, `line`, `parallel`, `moves`, `autocorr`, `monitor` (`hdf5`), and `tempering`.
