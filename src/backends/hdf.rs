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
    let words = state.as_words();

    let compatible_existing = group
        .attr("random_state_0")
        .ok()
        .and_then(|a| a.read_scalar::<VarLenUnicode>().ok())
        .is_some_and(|kind| kind.as_str() == RNG_KIND)
        && group.attr("random_state_1").is_ok_and(|a| a.shape() == [4]);

    if compatible_existing {
        group.attr("random_state_1")?.write_raw(&words)?;
        return Ok(());
    }

    for name in group.attr_names()? {
        if name.starts_with("random_state_") {
            group.delete_attr(&name)?;
        }
    }

    write_str_attr(group, "random_state_0", RNG_KIND)?;
    group
        .new_attr::<u64>()
        .shape(4)
        .create("random_state_1")?
        .write_raw(&words)?;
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

#[cfg(test)]
mod tests {
    use planetes_ext::types::{RMatrix, RVector};
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_distr::StandardNormal;

    use super::H5Type;
    use super::HdfBlob;
    use super::{File, H5Blob, HDFBackend, TempHDFBackend};
    use crate::backends::Backend;
    use crate::backends::ChainQuery;
    use crate::ensemble::{EnsembleSampler, SampleOptions};
    use crate::error::Error;
    use crate::rng::{RngState, SamplerRng};
    use crate::state::State;

    #[derive(H5Type, Debug, Clone, Copy, PartialEq)]
    #[repr(C)]
    struct SampleBlob {
        log_prior: f64,
        count: i64,
    }

    fn make_coords(nwalkers: usize, ndim: usize, seed: u64) -> RMatrix {
        let mut rng = SamplerRng::seed_from_u64(seed);
        RMatrix::from_shape_fn((nwalkers, ndim), |_| rng.sample::<f64, _>(StandardNormal))
    }

    fn normal_log_prob(x: &[f64]) -> f64 {
        -0.5 * x.iter().map(|v| v * v).sum::<f64>()
    }

    fn normal_log_prob_f64_blob(x: &[f64]) -> (f64, f64) {
        let lp = normal_log_prob(x);
        (lp, x[0])
    }

    fn normal_log_prob_array_blob(x: &[f64]) -> (f64, [f64; 2]) {
        let lp = normal_log_prob(x);
        (lp, [x[0], x[1]])
    }

    fn normal_log_prob_struct_blob(x: &[f64]) -> (f64, H5Blob<SampleBlob>) {
        let lp = normal_log_prob(x);
        (
            lp,
            H5Blob(SampleBlob {
                log_prior: 0.1 * x[0],
                count: 5,
            }),
        )
    }

    #[test]
    fn temp_backend_creates_and_removes_file_on_drop() {
        let path;
        {
            let mut backend = TempHDFBackend::<()>::new();
            path = backend.filename().to_path_buf();
            assert!(!backend.initialized());
            assert!(!path.exists());

            backend.reset(8, 2).expect("reset temp backend");
            assert!(backend.initialized());
            assert!(path.exists());
        }
        assert!(!path.exists());
    }

    #[test]
    fn uninitialized_and_empty_hdf_backend_errors() {
        let mut backend = TempHDFBackend::<f64>::new();
        assert!(!backend.initialized());
        assert_eq!(backend.shape(), None);
        assert_eq!(backend.iteration(), 0);
        assert!(!backend.has_blobs());
        assert_eq!(backend.random_state(), None);

        assert!(matches!(backend.accepted(), Err(Error::EmptyBackend)));
        assert!(matches!(
            backend.get_chain(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            backend.get_chain_flat(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            backend.get_log_prob(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            backend.get_log_prob_flat(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            backend.get_blobs(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            backend.get_blobs_flat(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            backend.get_last_sample(),
            Err(Error::EmptyBackend)
        ));

        backend.reset(8, 2).expect("reset");
        assert!(backend.initialized());
        assert_eq!(backend.shape(), Some((8, 2)));
        assert_eq!(backend.iteration(), 0);
        assert_eq!(backend.accepted().expect("accepted").sum(), 0);
        assert!(matches!(
            backend.get_chain(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert!(matches!(
            backend.get_last_sample(),
            Err(Error::EmptyBackend)
        ));
    }

    #[test]
    fn inconsistent_blob_usage_is_rejected() {
        let coords = make_coords(12, 3, 101);

        // Start with blobs, then attempt to grow without blobs.
        let mut s_a = EnsembleSampler::new(12, 3, normal_log_prob_f64_blob)
            .expect("sampler")
            .with_backend(TempHDFBackend::new())
            .expect("hdf backend")
            .with_seed(1);
        s_a.run_mcmc(coords.clone(), 5, SampleOptions::default())
            .expect("run with blobs");
        let path_a = s_a.backend().filename().to_path_buf();
        let mut reopened_a = HDFBackend::<f64>::new(&path_a);
        assert!(matches!(
            reopened_a.grow(5, false),
            Err(Error::InconsistentBlobs)
        ));
        drop(s_a);

        // Start without blobs, then attempt to grow with blobs.
        let mut backend_b = TempHDFBackend::<f64>::new();
        backend_b.reset(12, 3).expect("reset");
        backend_b.grow(1, false).expect("grow without blobs");
        let state = State::new(coords)
            .with_log_prob(RVector::zeros(12))
            .with_random_state(RngState::from_rng(&SamplerRng::seed_from_u64(2)));
        backend_b
            .save_step(&state, &[true; 12])
            .expect("save step without blobs");
        assert!(matches!(
            backend_b.grow(2, true),
            Err(Error::InconsistentBlobs)
        ));

        // Unit blob type `()` rejects `has_blobs = true`.
        let mut unit_backend = TempHDFBackend::<()>::new();
        unit_backend.reset(12, 3).expect("reset");
        assert!(matches!(
            unit_backend.grow(2, true),
            Err(Error::InconsistentBlobs)
        ));
    }

    #[test]
    fn hdf_matches_memory_backend_without_blobs() {
        let coords = make_coords(16, 3, 42);

        let mut mem_sampler = EnsembleSampler::new(16, 3, normal_log_prob)
            .expect("mem sampler")
            .with_seed(1234);
        mem_sampler
            .run_mcmc(coords.clone(), 20, SampleOptions::default())
            .expect("mem run");

        let mut hdf_sampler = EnsembleSampler::new(16, 3, normal_log_prob)
            .expect("hdf sampler")
            .with_backend(TempHDFBackend::new())
            .expect("hdf backend")
            .with_seed(1234);
        hdf_sampler
            .run_mcmc(coords, 20, SampleOptions::default())
            .expect("hdf run");

        for query in [
            ChainQuery::default(),
            ChainQuery::default().with_discard(5).with_thin(3),
            ChainQuery::default().with_discard(25),
        ] {
            assert_eq!(
                mem_sampler.get_chain(query).expect("mem chain"),
                hdf_sampler.get_chain(query).expect("hdf chain")
            );
            assert_eq!(
                mem_sampler.get_chain_flat(query).expect("mem chain flat"),
                hdf_sampler.get_chain_flat(query).expect("hdf chain flat")
            );
            assert_eq!(
                mem_sampler.get_log_prob(query).expect("mem lp"),
                hdf_sampler.get_log_prob(query).expect("hdf lp")
            );
            assert_eq!(
                mem_sampler.get_log_prob_flat(query).expect("mem lp flat"),
                hdf_sampler.get_log_prob_flat(query).expect("hdf lp flat")
            );
            assert!(mem_sampler.get_blobs(query).expect("mem blobs").is_none());
            assert!(hdf_sampler.get_blobs(query).expect("hdf blobs").is_none());
            assert!(
                mem_sampler
                    .get_blobs_flat(query)
                    .expect("mem blobs flat")
                    .is_none()
            );
            assert!(
                hdf_sampler
                    .get_blobs_flat(query)
                    .expect("hdf blobs flat")
                    .is_none()
            );
        }

        assert_eq!(
            mem_sampler.get_last_sample().expect("mem last"),
            hdf_sampler.get_last_sample().expect("hdf last")
        );
        assert_eq!(
            mem_sampler.acceptance_fraction().expect("mem acc"),
            hdf_sampler.acceptance_fraction().expect("hdf acc")
        );
        assert_eq!(mem_sampler.random_state(), hdf_sampler.random_state());
    }

    fn assert_blob_parity<F, B>(log_prob: F)
    where
        F: Fn(&[f64]) -> (f64, B) + Copy,
        B: HdfBlob + PartialEq + std::fmt::Debug,
    {
        let coords = make_coords(16, 3, 77);

        let mut mem_sampler = EnsembleSampler::new(16, 3, log_prob)
            .expect("mem sampler")
            .with_seed(999);
        mem_sampler
            .run_mcmc(coords.clone(), 15, SampleOptions::default())
            .expect("mem run");

        let mut hdf_sampler = EnsembleSampler::new(16, 3, log_prob)
            .expect("hdf sampler")
            .with_backend(TempHDFBackend::new())
            .expect("hdf backend")
            .with_seed(999);
        hdf_sampler
            .run_mcmc(coords, 15, SampleOptions::default())
            .expect("hdf run");

        for query in [
            ChainQuery::default(),
            ChainQuery::default().with_discard(4).with_thin(2),
            ChainQuery::default().with_discard(20),
        ] {
            assert_eq!(
                mem_sampler.get_chain(query).expect("mem chain"),
                hdf_sampler.get_chain(query).expect("hdf chain")
            );
            assert_eq!(
                mem_sampler.get_log_prob(query).expect("mem lp"),
                hdf_sampler.get_log_prob(query).expect("hdf lp")
            );
            assert_eq!(
                mem_sampler.get_blobs(query).expect("mem blobs"),
                hdf_sampler.get_blobs(query).expect("hdf blobs")
            );
            assert_eq!(
                mem_sampler.get_blobs_flat(query).expect("mem blobs flat"),
                hdf_sampler.get_blobs_flat(query).expect("hdf blobs flat")
            );
        }

        assert_eq!(
            mem_sampler.get_last_sample().expect("mem last"),
            hdf_sampler.get_last_sample().expect("hdf last")
        );
        assert_eq!(
            mem_sampler.acceptance_fraction().expect("mem acc"),
            hdf_sampler.acceptance_fraction().expect("hdf acc")
        );
    }

    #[test]
    fn hdf_matches_memory_backend_with_primitive_array_and_compound_blobs() {
        assert_blob_parity(normal_log_prob_f64_blob);
        assert_blob_parity(normal_log_prob_array_blob);
        assert_blob_parity(normal_log_prob_struct_blob);
    }

    #[test]
    fn reload_read_only_preserves_state_and_forbids_mutations() {
        let coords = make_coords(16, 3, 55);
        let mut writer = EnsembleSampler::new(16, 3, normal_log_prob_struct_blob)
            .expect("writer")
            .with_backend(TempHDFBackend::new())
            .expect("hdf backend")
            .with_seed(321);
        writer
            .run_mcmc(coords, 12, SampleOptions::default())
            .expect("write run");

        let mut reader = HDFBackend::<H5Blob<SampleBlob>>::new(writer.backend().filename())
            .with_name(writer.backend().name())
            .with_read_only(true);
        assert!(reader.is_read_only());
        assert!(reader.initialized());

        let last = writer.get_last_sample().expect("writer last");
        assert!(matches!(reader.reset(16, 3), Err(Error::ReadOnlyBackend)));
        assert!(matches!(reader.grow(4, true), Err(Error::ReadOnlyBackend)));
        assert!(matches!(
            reader.save_step(&last, &[true; 16]),
            Err(Error::ReadOnlyBackend)
        ));

        let q = ChainQuery::default();
        assert_eq!(writer.backend().random_state(), reader.random_state());
        assert_eq!(
            writer.backend().accepted().expect("w acc"),
            reader.accepted().expect("r acc")
        );
        assert_eq!(
            writer.get_chain(q).expect("w chain"),
            reader.get_chain(q).expect("r chain")
        );
        assert_eq!(
            writer.get_log_prob(q).expect("w lp"),
            reader.get_log_prob(q).expect("r lp")
        );
        assert_eq!(
            writer.get_blobs(q).expect("w blobs"),
            reader.get_blobs(q).expect("r blobs")
        );
        assert_eq!(last, reader.get_last_sample().expect("r last"));
    }

    #[test]
    fn restart_from_reopened_hdf_matches_memory_backend() {
        let coords = make_coords(16, 3, 88);

        let mut mem_sampler = EnsembleSampler::new(16, 3, normal_log_prob_struct_blob)
            .expect("mem sampler")
            .with_seed(777);
        mem_sampler
            .run_mcmc(coords.clone(), 12, SampleOptions::default())
            .expect("mem phase 1");
        let mem_backend = mem_sampler.backend().clone();
        let mut mem_resumed = EnsembleSampler::new(16, 3, normal_log_prob_struct_blob)
            .expect("mem resumed")
            .with_backend(mem_backend)
            .expect("mem backend");
        mem_resumed
            .resume_mcmc(12, SampleOptions::default())
            .expect("mem phase 2");

        let mut hdf_sampler = EnsembleSampler::new(16, 3, normal_log_prob_struct_blob)
            .expect("hdf sampler")
            .with_backend(TempHDFBackend::new())
            .expect("hdf backend")
            .with_seed(777);
        hdf_sampler
            .run_mcmc(coords, 12, SampleOptions::default())
            .expect("hdf phase 1");

        let path = hdf_sampler.backend().filename().to_path_buf();
        let reopened = HDFBackend::<H5Blob<SampleBlob>>::new(&path);
        let mut hdf_resumed = EnsembleSampler::new(16, 3, normal_log_prob_struct_blob)
            .expect("hdf resumed")
            .with_backend(reopened)
            .expect("reopened backend");
        hdf_resumed
            .resume_mcmc(12, SampleOptions::default())
            .expect("hdf phase 2");

        let q = ChainQuery::default();
        assert_eq!(mem_resumed.iteration(), 24);
        assert_eq!(hdf_resumed.iteration(), 24);
        assert_eq!(
            mem_resumed.get_chain(q).expect("mem chain"),
            hdf_resumed.get_chain(q).expect("hdf chain")
        );
        assert_eq!(
            mem_resumed.get_log_prob(q).expect("mem lp"),
            hdf_resumed.get_log_prob(q).expect("hdf lp")
        );
        assert_eq!(
            mem_resumed.get_blobs(q).expect("mem blobs"),
            hdf_resumed.get_blobs(q).expect("hdf blobs")
        );
        assert_eq!(
            mem_resumed.get_last_sample().expect("mem last"),
            hdf_resumed.get_last_sample().expect("hdf last")
        );
        assert_eq!(
            mem_resumed.acceptance_fraction().expect("mem acc"),
            hdf_resumed.acceptance_fraction().expect("hdf acc")
        );
        assert_eq!(mem_resumed.random_state(), hdf_resumed.random_state());
    }

    #[test]
    fn multi_group_hdf_isolates_reset_and_data() {
        let coords = make_coords(12, 3, 19);

        let mut s1 = EnsembleSampler::new(12, 3, normal_log_prob)
            .expect("s1")
            .with_backend(TempHDFBackend::new())
            .expect("b1")
            .with_seed(10);
        s1.run_mcmc(coords.clone(), 8, SampleOptions::default())
            .expect("run 1");

        let path = s1.backend().filename().to_path_buf();
        let backend2 = HDFBackend::new(&path).with_name("mcmc2");
        let mut s2 = EnsembleSampler::new(12, 3, normal_log_prob)
            .expect("s2")
            .with_backend(backend2)
            .expect("b2")
            .with_seed(20);
        s2.run_mcmc(coords, 8, SampleOptions::default())
            .expect("run 2");

        let chain2 = s2.get_chain(ChainQuery::default()).expect("chain2");
        let mut groups = File::open(&path)
            .expect("open hdf5")
            .member_names()
            .expect("member names");
        groups.sort();
        assert_eq!(groups, vec!["mcmc".to_owned(), "mcmc2".to_owned()]);

        s1.reset().expect("reset s1");
        assert!(matches!(
            s1.get_chain(ChainQuery::default()),
            Err(Error::EmptyBackend)
        ));
        assert_eq!(
            s2.get_chain(ChainQuery::default()).expect("chain2 intact"),
            chain2
        );
    }

    #[test]
    fn gzip_compression_round_trips_chain_log_prob_and_blobs() {
        let coords = make_coords(16, 3, 64);

        let mut mem_sampler = EnsembleSampler::new(16, 3, normal_log_prob_f64_blob)
            .expect("mem sampler")
            .with_seed(404);
        mem_sampler
            .run_mcmc(coords.clone(), 15, SampleOptions::default())
            .expect("mem run");

        let mut hdf_sampler = EnsembleSampler::new(16, 3, normal_log_prob_f64_blob)
            .expect("hdf sampler")
            .with_backend(TempHDFBackend::new().with_gzip(4))
            .expect("hdf gzip")
            .with_seed(404);
        hdf_sampler
            .run_mcmc(coords, 15, SampleOptions::default())
            .expect("hdf run");

        let reader = HDFBackend::<f64>::new(hdf_sampler.backend().filename()).with_read_only(true);
        let q = ChainQuery::default();
        assert_eq!(
            mem_sampler.get_chain(q).expect("mem chain"),
            reader.get_chain(q).expect("hdf chain")
        );
        assert_eq!(
            mem_sampler.get_log_prob(q).expect("mem lp"),
            reader.get_log_prob(q).expect("hdf lp")
        );
        assert_eq!(
            mem_sampler.get_blobs(q).expect("mem blobs"),
            reader.get_blobs(q).expect("hdf blobs")
        );
        assert_eq!(
            mem_sampler.backend().accepted().expect("mem acc"),
            reader.accepted().expect("hdf acc")
        );
    }

    #[test]
    fn resume_overwrites_foreign_random_state_attributes() {
        let coords = make_coords(12, 3, 91);
        let mut s1 = EnsembleSampler::new(12, 3, normal_log_prob)
            .expect("s1")
            .with_backend(TempHDFBackend::new())
            .expect("temp hdf")
            .with_seed(1);
        s1.run_mcmc(coords, 5, SampleOptions::default())
            .expect("initial run");
        let path = s1.backend().filename().to_path_buf();

        // Simulate a foreign RNG layout (e.g. a 624-element MT19937 state plus
        // trailing random_state_2 attribute) in the HDF5 group.
        {
            let file = File::append(&path).expect("open rw");
            let group = file.group("mcmc").expect("group");
            for name in group.attr_names().expect("attr names") {
                if name.starts_with("random_state_") {
                    group.delete_attr(&name).expect("delete attr");
                }
            }
            super::write_str_attr(&group, "random_state_0", "MT19937").expect("write kind");
            let foreign = vec![7_u32; 624];
            group
                .new_attr::<u32>()
                .shape(624)
                .create("random_state_1")
                .expect("create foreign state")
                .write_raw(&foreign)
                .expect("write foreign state");
            group
                .new_attr::<i64>()
                .create("random_state_2")
                .expect("create trailing attr")
                .write_scalar(&624_i64)
                .expect("write trailing attr");
        }

        let reopened = HDFBackend::<()>::new(&path);
        assert_eq!(reopened.random_state(), None);

        let mut resumed = EnsembleSampler::new(12, 3, normal_log_prob)
            .expect("resumed")
            .with_backend(reopened)
            .expect("attach reopened")
            .with_seed(2);
        resumed
            .resume_mcmc(4, SampleOptions::default())
            .expect("resume over foreign rng state");
        assert_eq!(resumed.iteration(), 9);
        assert!(resumed.backend().random_state().is_some());

        let file = File::open(&path).expect("open ro");
        let group = file.group("mcmc").expect("group");
        let mut rng_attrs: Vec<String> = group
            .attr_names()
            .expect("attr names")
            .into_iter()
            .filter(|n| n.starts_with("random_state_"))
            .collect();
        rng_attrs.sort();
        assert_eq!(
            rng_attrs,
            vec!["random_state_0".to_owned(), "random_state_1".to_owned()]
        );
    }
}
