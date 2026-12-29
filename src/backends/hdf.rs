//! Persistent HDF5-backed chain storage.

use std::env;
use std::fs;
use std::marker::PhantomData;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process;
use std::str::FromStr;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use hdf5_metno::H5Type;
use hdf5_metno::types::VarLenUnicode;
use hdf5_metno::{File, Group};
use ndarray::s;
use ndarray::{ArrayView1, Ix1, Ix2, Ix3};
use planetes_ext::types::{Matrix, RMatrix, RTensor, RVector, Vector};

use crate::backends::Backend;
use crate::backends::ChainQuery;
use crate::error::Error;
use crate::error::Result;
use crate::rng::RngState;
use crate::state::State;

const RNG_KIND: &str = "xoshiro256++";

/// Blob serialization interface for [`HDFBackend`].
///
/// Implemented for `()` (no blobs), standard primitive types (`f64`, `f32`,
/// `i64`, `i32`, `i16`, `i8`, `u64`, `u32`, `u16`, `u8`, `bool`), fixed-size
/// arrays `[T; N]` where `T: H5Type`, and the [`H5Blob`] wrapper for custom
/// `#[derive(hdf5_metno::H5Type)]` structs.
pub trait HdfBlob: Clone {
    /// Creates a resizable `(ntot, nwalkers)` dataset named `"blobs"` in
    /// `group` with optional gzip compression level.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InconsistentBlobs`] for `()`, or [`Error::Hdf5`] on
    /// HDF5 I/O failures.
    fn create_dataset(group: &Group, ntot: usize, nwalkers: usize, gzip: Option<u8>) -> Result<()>;

    /// Resizes the `"blobs"` dataset along axis 0 to `ntot`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InconsistentBlobs`] for `()`, or [`Error::Hdf5`] on
    /// HDF5 I/O failures.
    fn resize_dataset(group: &Group, ntot: usize, nwalkers: usize) -> Result<()>;

    /// Writes `nwalkers` blobs for a single step at row `iteration`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InconsistentBlobs`] for `()`, or [`Error::Hdf5`] on
    /// HDF5 I/O failures.
    fn write_step(group: &Group, iteration: usize, blobs: &[Self]) -> Result<()>;

    /// Reads `count` steps starting at `start` with stride `thin`, returning
    /// `count * nwalkers` values in row-major `(step, walker)` order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InconsistentBlobs`] for `()`, or [`Error::Hdf5`] on
    /// HDF5 I/O failures.
    fn read_steps(
        group: &Group,
        nwalkers: usize,
        start: usize,
        thin: usize,
        count: usize,
    ) -> Result<Vec<Self>>;
}

impl HdfBlob for () {
    fn create_dataset(
        _group: &Group,
        _ntot: usize,
        _nwalkers: usize,
        _gzip: Option<u8>,
    ) -> Result<()> {
        Err(Error::InconsistentBlobs)
    }

    fn resize_dataset(_group: &Group, _ntot: usize, _nwalkers: usize) -> Result<()> {
        Err(Error::InconsistentBlobs)
    }

    fn write_step(_group: &Group, _iteration: usize, _blobs: &[Self]) -> Result<()> {
        Err(Error::InconsistentBlobs)
    }

    fn read_steps(
        _group: &Group,
        _nwalkers: usize,
        _start: usize,
        _thin: usize,
        _count: usize,
    ) -> Result<Vec<Self>> {
        Err(Error::InconsistentBlobs)
    }
}

/// Wrapper allowing any custom `#[derive(hdf5_metno::H5Type)]` struct to be
/// stored as a structured blob in [`HDFBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H5Blob<T>(pub T);

fn h5type_create_dataset<T: H5Type>(
    group: &Group,
    ntot: usize,
    nwalkers: usize,
    gzip: Option<u8>,
) -> Result<()> {
    let mut builder = group
        .new_dataset::<T>()
        .chunk((1, nwalkers))
        .shape((ntot.., nwalkers));
    if let Some(level) = gzip {
        builder = builder.deflate(level);
    }
    builder.create("blobs")?;
    Ok(())
}

fn h5type_resize_dataset(group: &Group, ntot: usize, nwalkers: usize) -> Result<()> {
    group.dataset("blobs")?.resize((ntot, nwalkers))?;
    Ok(())
}

fn h5type_write_step<T: H5Type>(group: &Group, iteration: usize, blobs: &[T]) -> Result<()> {
    let ds = group.dataset("blobs")?;
    let view = ArrayView1::from(blobs);
    ds.write_slice(view, s![iteration, ..])?;
    Ok(())
}

fn h5type_read_steps<T: H5Type + Clone>(
    group: &Group,
    nwalkers: usize,
    start: usize,
    thin: usize,
    count: usize,
) -> Result<Vec<T>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let ds = group.dataset("blobs")?;
    let end = start + (count - 1) * thin + 1;
    let arr = ds.read_slice::<T, _, Ix2>(s![start..end;thin, ..])?;
    debug_assert_eq!(arr.dim(), (count, nwalkers));
    Ok(arr.into_raw_vec_and_offset().0)
}

macro_rules! impl_hdf_blob_primitive {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl HdfBlob for $ty {
                fn create_dataset(
                    group: &Group,
                    ntot: usize,
                    nwalkers: usize,
                    gzip: Option<u8>,
                ) -> Result<()> {
                    h5type_create_dataset::<Self>(group, ntot, nwalkers, gzip)
                }

                fn resize_dataset(group: &Group, ntot: usize, nwalkers: usize) -> Result<()> {
                    h5type_resize_dataset(group, ntot, nwalkers)
                }

                fn write_step(group: &Group, iteration: usize, blobs: &[Self]) -> Result<()> {
                    h5type_write_step(group, iteration, blobs)
                }

                fn read_steps(
                    group: &Group,
                    nwalkers: usize,
                    start: usize,
                    thin: usize,
                    count: usize,
                ) -> Result<Vec<Self>> {
                    h5type_read_steps(group, nwalkers, start, thin, count)
                }
            }
        )+
    };
}

impl_hdf_blob_primitive!(f64, f32, i64, i32, i16, i8, u64, u32, u16, u8, bool);

impl<T: H5Type + Clone, const N: usize> HdfBlob for [T; N] {
    fn create_dataset(group: &Group, ntot: usize, nwalkers: usize, gzip: Option<u8>) -> Result<()> {
        h5type_create_dataset::<Self>(group, ntot, nwalkers, gzip)
    }

    fn resize_dataset(group: &Group, ntot: usize, nwalkers: usize) -> Result<()> {
        h5type_resize_dataset(group, ntot, nwalkers)
    }

    fn write_step(group: &Group, iteration: usize, blobs: &[Self]) -> Result<()> {
        h5type_write_step(group, iteration, blobs)
    }

    fn read_steps(
        group: &Group,
        nwalkers: usize,
        start: usize,
        thin: usize,
        count: usize,
    ) -> Result<Vec<Self>> {
        h5type_read_steps(group, nwalkers, start, thin, count)
    }
}

impl<T: H5Type + Clone> HdfBlob for H5Blob<T> {
    fn create_dataset(group: &Group, ntot: usize, nwalkers: usize, gzip: Option<u8>) -> Result<()> {
        h5type_create_dataset::<T>(group, ntot, nwalkers, gzip)
    }

    fn resize_dataset(group: &Group, ntot: usize, nwalkers: usize) -> Result<()> {
        h5type_resize_dataset(group, ntot, nwalkers)
    }

    fn write_step(group: &Group, iteration: usize, blobs: &[Self]) -> Result<()> {
        let raw: Vec<T> = blobs.iter().map(|b| b.0.clone()).collect();
        h5type_write_step(group, iteration, &raw)
    }

    fn read_steps(
        group: &Group,
        nwalkers: usize,
        start: usize,
        thin: usize,
        count: usize,
    ) -> Result<Vec<Self>> {
        let raw = h5type_read_steps::<T>(group, nwalkers, start, thin, count)?;
        Ok(raw.into_iter().map(H5Blob).collect())
    }
}

/// Persistent HDF5 storage backend.
///
/// Each chain lives in a named HDF5 group (default `"mcmc"`) containing:
/// - Attributes: `version`, `nwalkers`, `ndim`, `has_blobs`, `iteration`,
///   `random_state_0`, and `random_state_1`.
/// - Datasets: resizable `chain` `(nsteps, nwalkers, ndim)`, resizable
///   `log_prob` `(nsteps, nwalkers)`, `accepted` `(nwalkers,)`, and optional
///   resizable `blobs` `(nsteps, nwalkers)`.
#[derive(Debug, Clone)]
pub struct HDFBackend<B = ()> {
    filename: PathBuf,
    name: String,
    read_only: bool,
    gzip: Option<u8>,
    _blob: PhantomData<B>,
}

impl<B> HDFBackend<B> {
    /// Creates an HDF5 backend pointing at `filename` using group `"mcmc"`.
    #[must_use]
    pub fn new(filename: impl AsRef<Path>) -> Self {
        Self {
            filename: filename.as_ref().to_path_buf(),
            name: "mcmc".to_owned(),
            read_only: false,
            gzip: None,
            _blob: PhantomData,
        }
    }

    /// Selects the HDF5 group name inside the file (default `"mcmc"`).
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Opens the backend in read-only mode so mutating calls return
    /// [`Error::ReadOnlyBackend`].
    #[must_use]
    pub const fn with_read_only(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
    }

    /// Enables gzip (`deflate`) compression at `level` (`0..=9`) for newly
    /// created datasets.
    #[must_use]
    pub const fn with_gzip(mut self, level: u8) -> Self {
        self.gzip = Some(level);
        self
    }

    /// Path to the backing HDF5 file.
    #[must_use]
    pub fn filename(&self) -> &Path {
        &self.filename
    }

    /// Name of the HDF5 group storing this chain.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns `true` if the backend forbids mutations.
    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        self.read_only
    }

    fn open_read(&self) -> Result<File> {
        Ok(File::open(&self.filename)?)
    }

    fn open_write(&self) -> Result<File> {
        if self.read_only {
            return Err(Error::ReadOnlyBackend);
        }
        Ok(File::append(&self.filename)?)
    }

    fn open_group_read(&self) -> Result<(File, Group)> {
        if !self.filename.exists() {
            return Err(Error::EmptyBackend);
        }
        let file = self.open_read()?;
        if !file.link_exists(&self.name) {
            return Err(Error::EmptyBackend);
        }
        let group = file.group(&self.name)?;
        Ok((file, group))
    }

    fn open_group_write(&self) -> Result<(File, Group)> {
        if self.read_only {
            return Err(Error::ReadOnlyBackend);
        }
        if !self.filename.exists() {
            return Err(Error::EmptyBackend);
        }
        let file = File::append(&self.filename)?;
        if !file.link_exists(&self.name) {
            return Err(Error::EmptyBackend);
        }
        let group = file.group(&self.name)?;
        Ok((file, group))
    }
}

fn read_usize_attr(group: &Group, attr_name: &str) -> Result<usize> {
    let val: u64 = group.attr(attr_name)?.read_scalar()?;
    usize::try_from(val)
        .map_err(|_| Error::InvalidArgument(format!("HDF5 attribute '{attr_name}' exceeds usize")))
}

fn write_bool_attr(group: &Group, attr_name: &str, value: bool) -> Result<()> {
    if let Ok(attr) = group.attr(attr_name) {
        attr.write_scalar(&value)?;
    } else {
        group
            .new_attr::<bool>()
            .create(attr_name)?
            .write_scalar(&value)?;
    }
    Ok(())
}

fn write_u64_attr(group: &Group, attr_name: &str, value: u64) -> Result<()> {
    if let Ok(attr) = group.attr(attr_name) {
        attr.write_scalar(&value)?;
    } else {
        group
            .new_attr::<u64>()
            .create(attr_name)?
            .write_scalar(&value)?;
    }
    Ok(())
}

fn write_str_attr(group: &Group, attr_name: &str, value: &str) -> Result<()> {
    let unicode = VarLenUnicode::from_str(value).map_err(|_| {
        Error::InvalidArgument(format!("attribute '{attr_name}' contains interior NUL"))
    })?;
    if let Ok(attr) = group.attr(attr_name) {
        attr.write_scalar(&unicode)?;
    } else {
        group
            .new_attr::<VarLenUnicode>()
            .create(attr_name)?
            .write_scalar(&unicode)?;
    }
    Ok(())
}

fn write_rng_state_attrs(group: &Group, state: RngState) -> Result<()> {
    write_str_attr(group, "random_state_0", RNG_KIND)?;
    let words = state.as_words();
    if let Ok(attr) = group.attr("random_state_1") {
        attr.write_raw(&words)?;
    } else {
        group
            .new_attr::<u64>()
            .shape(4)
            .create("random_state_1")?
            .write_raw(&words)?;
    }
    Ok(())
}

fn check_blob_consistency(
    stored_blobs: bool,
    iteration: usize,
    incoming_blobs: bool,
) -> Result<()> {
    if stored_blobs && !incoming_blobs {
        return Err(Error::InconsistentBlobs);
    }
    if iteration > 0 && incoming_blobs && !stored_blobs {
        return Err(Error::InconsistentBlobs);
    }
    Ok(())
}

impl<B: HdfBlob> Backend<B> for HDFBackend<B> {
    fn initialized(&self) -> bool {
        if !self.filename.exists() {
            return false;
        }
        self.open_read()
            .is_ok_and(|file| file.link_exists(&self.name))
    }

    fn shape(&self) -> Option<(usize, usize)> {
        let (_file, group) = self.open_group_read().ok()?;
        let nwalkers = read_usize_attr(&group, "nwalkers").ok()?;
        let ndim = read_usize_attr(&group, "ndim").ok()?;
        Some((nwalkers, ndim))
    }

    fn iteration(&self) -> usize {
        self.open_group_read()
            .ok()
            .and_then(|(_file, group)| read_usize_attr(&group, "iteration").ok())
            .unwrap_or(0)
    }

    fn has_blobs(&self) -> bool {
        self.open_group_read()
            .ok()
            .and_then(|(_file, group)| group.attr("has_blobs").ok()?.read_scalar::<bool>().ok())
            .unwrap_or(false)
    }

    fn accepted(&self) -> Result<Vector<u64>> {
        let (_file, group) = self.open_group_read()?;
        let raw = group.dataset("accepted")?.read_1d::<f64>()?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok(raw.mapv(|v| v.round().max(0.0) as u64))
    }

    fn random_state(&self) -> Option<RngState> {
        let (_file, group) = self.open_group_read().ok()?;
        let kind: VarLenUnicode = group.attr("random_state_0").ok()?.read_scalar().ok()?;
        if kind.as_str() != RNG_KIND {
            return None;
        }
        let words = group.attr("random_state_1").ok()?.read_1d::<u64>().ok()?;
        if words.len() != 4 {
            return None;
        }
        Some(RngState([words[0], words[1], words[2], words[3]]))
    }

    fn reset(&mut self, nwalkers: usize, ndim: usize) -> Result<()> {
        if nwalkers == 0 || ndim == 0 {
            return Err(Error::InvalidArgument(
                "nwalkers and ndim must both be positive".to_owned(),
            ));
        }

        let file = self.open_write()?;
        if file.link_exists(&self.name) {
            file.unlink(&self.name)?;
        }

        let group = file.create_group(&self.name)?;
        write_str_attr(&group, "version", env!("CARGO_PKG_VERSION"))?;
        write_u64_attr(&group, "nwalkers", nwalkers as u64)?;
        write_u64_attr(&group, "ndim", ndim as u64)?;
        write_bool_attr(&group, "has_blobs", false)?;
        write_u64_attr(&group, "iteration", 0)?;

        let zeros = RVector::zeros(nwalkers);
        let mut acc_builder = group.new_dataset_builder().with_data(zeros.view());
        if let Some(level) = self.gzip {
            acc_builder = acc_builder.chunk(nwalkers).deflate(level);
        }
        acc_builder.create("accepted")?;

        let mut chain_builder = group
            .new_dataset::<f64>()
            .chunk((1, nwalkers, ndim))
            .shape((0.., nwalkers, ndim));
        if let Some(level) = self.gzip {
            chain_builder = chain_builder.deflate(level);
        }
        chain_builder.create("chain")?;

        let mut lp_builder = group
            .new_dataset::<f64>()
            .chunk((1, nwalkers))
            .shape((0.., nwalkers));
        if let Some(level) = self.gzip {
            lp_builder = lp_builder.deflate(level);
        }
        lp_builder.create("log_prob")?;

        Ok(())
    }

    fn grow(&mut self, ngrow: usize, has_blobs: bool) -> Result<()> {
        let (_file, group) = self.open_group_write()?;
        let nwalkers = read_usize_attr(&group, "nwalkers")?;
        let ndim = read_usize_attr(&group, "ndim")?;
        let iteration = read_usize_attr(&group, "iteration")?;
        let stored_blobs: bool = group.attr("has_blobs")?.read_scalar()?;

        check_blob_consistency(stored_blobs, iteration, has_blobs)?;

        let ntot = iteration + ngrow;
        group.dataset("chain")?.resize((ntot, nwalkers, ndim))?;
        group.dataset("log_prob")?.resize((ntot, nwalkers))?;

        if has_blobs {
            if stored_blobs {
                B::resize_dataset(&group, ntot, nwalkers)?;
            } else {
                B::create_dataset(&group, ntot, nwalkers, self.gzip)?;
                write_bool_attr(&group, "has_blobs", true)?;
            }
        }

        Ok(())
    }

    fn save_step(&mut self, state: &State<B>, accepted: &[bool]) -> Result<()> {
        let (_file, group) = self.open_group_write()?;
        let nwalkers = read_usize_attr(&group, "nwalkers")?;
        let ndim = read_usize_attr(&group, "ndim")?;
        let iteration = read_usize_attr(&group, "iteration")?;
        let stored_blobs: bool = group.attr("has_blobs")?.read_scalar()?;
        let incoming_blobs = state.blobs.is_some();

        check_blob_consistency(stored_blobs, iteration, incoming_blobs)?;

        if state.coords.dim() != (nwalkers, ndim) {
            return Err(Error::ShapeMismatch {
                expected: format!("({nwalkers}, {ndim})"),
                actual: format!("{:?}", state.coords.dim()),
            });
        }
        let Some(log_prob) = state.log_prob.as_ref() else {
            return Err(Error::InvalidArgument(
                "cannot save step without evaluated log_prob".to_owned(),
            ));
        };
        if log_prob.len() != nwalkers {
            return Err(Error::ShapeMismatch {
                expected: format!("({nwalkers},)"),
                actual: format!("({},)", log_prob.len()),
            });
        }
        if accepted.len() != nwalkers {
            return Err(Error::ShapeMismatch {
                expected: format!("({nwalkers},)"),
                actual: format!("({},)", accepted.len()),
            });
        }
        if let Some(blobs) = state.blobs.as_ref()
            && blobs.len() != nwalkers
        {
            return Err(Error::ShapeMismatch {
                expected: format!("({nwalkers},)"),
                actual: format!("({},)", blobs.len()),
            });
        }

        let chain_ds = group.dataset("chain")?;
        let lp_ds = group.dataset("log_prob")?;
        let current_cap = chain_ds.shape()[0];
        if current_cap <= iteration {
            let needed = iteration + 1;
            chain_ds.resize((needed, nwalkers, ndim))?;
            lp_ds.resize((needed, nwalkers))?;
            if incoming_blobs {
                if stored_blobs {
                    B::resize_dataset(&group, needed, nwalkers)?;
                } else {
                    B::create_dataset(&group, needed, nwalkers, self.gzip)?;
                    write_bool_attr(&group, "has_blobs", true)?;
                }
            }
        } else if incoming_blobs && !stored_blobs {
            B::create_dataset(&group, current_cap, nwalkers, self.gzip)?;
            write_bool_attr(&group, "has_blobs", true)?;
        }

        chain_ds.write_slice(state.coords.view(), s![iteration, .., ..])?;
        lp_ds.write_slice(log_prob.view(), s![iteration, ..])?;
        if let Some(blobs) = state.blobs.as_ref() {
            B::write_step(&group, iteration, blobs)?;
        }

        let acc_ds = group.dataset("accepted")?;
        let mut acc_vals = acc_ds.read_1d::<f64>()?;
        for (slot, &flag) in acc_vals.iter_mut().zip(accepted.iter()) {
            *slot += f64::from(u8::from(flag));
        }
        acc_ds.write(acc_vals.view())?;

        if let Some(rstate) = state.random_state {
            write_rng_state_attrs(&group, rstate)?;
        }

        write_u64_attr(&group, "iteration", (iteration + 1) as u64)?;
        Ok(())
    }

    fn get_chain(&self, query: ChainQuery) -> Result<RTensor> {
        let (_file, group) = self.open_group_read()?;
        let iteration = read_usize_attr(&group, "iteration")?;
        if iteration == 0 {
            return Err(Error::EmptyBackend);
        }
        let nwalkers = read_usize_attr(&group, "nwalkers")?;
        let ndim = read_usize_attr(&group, "ndim")?;
        let (start, thin, count) = query.slice_bounds(iteration)?;
        if count == 0 {
            return Ok(RTensor::zeros((0, nwalkers, ndim)));
        }
        let end = start + (count - 1) * thin + 1;
        let arr = group
            .dataset("chain")?
            .read_slice::<f64, _, Ix3>(s![start..end;thin, .., ..])?;
        Ok(arr)
    }

    fn get_chain_flat(&self, query: ChainQuery) -> Result<RMatrix> {
        let chain = self.get_chain(query)?;
        let (nsteps, nwalkers, ndim) = chain.dim();
        Ok(chain
            .into_shape_with_order((nsteps * nwalkers, ndim))
            .expect("contiguous HDF5 chain reshapes cleanly"))
    }

    fn get_log_prob(&self, query: ChainQuery) -> Result<RMatrix> {
        let (_file, group) = self.open_group_read()?;
        let iteration = read_usize_attr(&group, "iteration")?;
        if iteration == 0 {
            return Err(Error::EmptyBackend);
        }
        let nwalkers = read_usize_attr(&group, "nwalkers")?;
        let (start, thin, count) = query.slice_bounds(iteration)?;
        if count == 0 {
            return Ok(RMatrix::zeros((0, nwalkers)));
        }
        let end = start + (count - 1) * thin + 1;
        let arr = group
            .dataset("log_prob")?
            .read_slice::<f64, _, Ix2>(s![start..end;thin, ..])?;
        Ok(arr)
    }

    fn get_log_prob_flat(&self, query: ChainQuery) -> Result<RVector> {
        let lp = self.get_log_prob(query)?;
        let len = lp.len();
        Ok(lp
            .into_shape_with_order(len)
            .expect("contiguous HDF5 log_prob reshapes cleanly"))
    }

    fn get_blobs(&self, query: ChainQuery) -> Result<Option<Matrix<B>>> {
        let (_file, group) = self.open_group_read()?;
        let iteration = read_usize_attr(&group, "iteration")?;
        if iteration == 0 {
            return Err(Error::EmptyBackend);
        }
        let has_blobs: bool = group.attr("has_blobs")?.read_scalar()?;
        if !has_blobs {
            return Ok(None);
        }
        let nwalkers = read_usize_attr(&group, "nwalkers")?;
        let (start, thin, count) = query.slice_bounds(iteration)?;
        let raw = B::read_steps(&group, nwalkers, start, thin, count)?;
        Ok(Some(
            Matrix::from_shape_vec((count, nwalkers), raw)
                .expect("HDF5 blobs shape matches read buffer"),
        ))
    }

    fn get_blobs_flat(&self, query: ChainQuery) -> Result<Option<Vec<B>>> {
        let (_file, group) = self.open_group_read()?;
        let iteration = read_usize_attr(&group, "iteration")?;
        if iteration == 0 {
            return Err(Error::EmptyBackend);
        }
        let has_blobs: bool = group.attr("has_blobs")?.read_scalar()?;
        if !has_blobs {
            return Ok(None);
        }
        let nwalkers = read_usize_attr(&group, "nwalkers")?;
        let (start, thin, count) = query.slice_bounds(iteration)?;
        Ok(Some(B::read_steps(&group, nwalkers, start, thin, count)?))
    }

    fn get_last_sample(&self) -> Result<State<B>> {
        let (_file, group) = self.open_group_read()?;
        let iteration = read_usize_attr(&group, "iteration")?;
        if iteration == 0 {
            return Err(Error::EmptyBackend);
        }
        let nwalkers = read_usize_attr(&group, "nwalkers")?;
        let last = iteration - 1;

        let coords = group
            .dataset("chain")?
            .read_slice::<f64, _, Ix2>(s![last, .., ..])?;
        let log_prob = group
            .dataset("log_prob")?
            .read_slice::<f64, _, Ix1>(s![last, ..])?;

        let has_blobs: bool = group.attr("has_blobs")?.read_scalar()?;
        let blobs = if has_blobs {
            Some(B::read_steps(&group, nwalkers, last, 1, 1)?)
        } else {
            None
        };

        let random_state = self.random_state();

        Ok(State {
            coords,
            log_prob: Some(log_prob),
            blobs,
            random_state,
        })
    }
}

static TEMP_HDF_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Temporary [`HDFBackend`] backed by a unique file in the OS temporary
/// directory that is deleted automatically when dropped.
#[derive(Debug)]
pub struct TempHDFBackend<B = ()> {
    inner: HDFBackend<B>,
}

impl<B> Default for TempHDFBackend<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B> TempHDFBackend<B> {
    /// Creates a temporary HDF5 backend pointing at a unique path inside
    /// [`std::env::temp_dir`].
    #[must_use]
    pub fn new() -> Self {
        let seq = TEMP_HDF_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = env::temp_dir().join(format!("compere-temp-{pid}-{nanos}-{seq}.h5"));
        Self {
            inner: HDFBackend::new(path),
        }
    }

    /// Selects the HDF5 group name inside the temporary file (default
    /// `"mcmc"`).
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.inner.name = name.into();
        self
    }

    /// Enables gzip (`deflate`) compression at `level` (`0..=9`) for newly
    /// created datasets.
    #[must_use]
    pub const fn with_gzip(mut self, level: u8) -> Self {
        self.inner.gzip = Some(level);
        self
    }

    /// Returns a reference to the underlying [`HDFBackend`].
    #[must_use]
    pub const fn inner(&self) -> &HDFBackend<B> {
        &self.inner
    }
}

impl<B> Deref for TempHDFBackend<B> {
    type Target = HDFBackend<B>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<B> Drop for TempHDFBackend<B> {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.inner.filename());
    }
}

impl<B: HdfBlob> Backend<B> for TempHDFBackend<B> {
    fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    fn shape(&self) -> Option<(usize, usize)> {
        self.inner.shape()
    }

    fn iteration(&self) -> usize {
        self.inner.iteration()
    }

    fn has_blobs(&self) -> bool {
        self.inner.has_blobs()
    }

    fn accepted(&self) -> Result<Vector<u64>> {
        self.inner.accepted()
    }

    fn random_state(&self) -> Option<RngState> {
        self.inner.random_state()
    }

    fn reset(&mut self, nwalkers: usize, ndim: usize) -> Result<()> {
        self.inner.reset(nwalkers, ndim)
    }

    fn grow(&mut self, ngrow: usize, has_blobs: bool) -> Result<()> {
        self.inner.grow(ngrow, has_blobs)
    }

    fn save_step(&mut self, state: &State<B>, accepted: &[bool]) -> Result<()> {
        self.inner.save_step(state, accepted)
    }

    fn get_chain(&self, query: ChainQuery) -> Result<RTensor> {
        self.inner.get_chain(query)
    }

    fn get_chain_flat(&self, query: ChainQuery) -> Result<RMatrix> {
        self.inner.get_chain_flat(query)
    }

    fn get_log_prob(&self, query: ChainQuery) -> Result<RMatrix> {
        self.inner.get_log_prob(query)
    }

    fn get_log_prob_flat(&self, query: ChainQuery) -> Result<RVector> {
        self.inner.get_log_prob_flat(query)
    }

    fn get_blobs(&self, query: ChainQuery) -> Result<Option<Matrix<B>>> {
        self.inner.get_blobs(query)
    }

    fn get_blobs_flat(&self, query: ChainQuery) -> Result<Option<Vec<B>>> {
        self.inner.get_blobs_flat(query)
    }

    fn get_last_sample(&self) -> Result<State<B>> {
        self.inner.get_last_sample()
    }
}
