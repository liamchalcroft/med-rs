//! Loading functions.

use crate::image::{header_dict, parse_interpolation, PyNiftiImage};
use crate::OrRaise;
use medrs::transforms::Interpolation;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// Load an image (`.nii`, `.nii.gz`, `.hdr`/`.img`, or `.jvol`).
///
/// Uncompressed data is memory-mapped and read lazily. Gzip is detected from
/// the file contents, and block-compressed gzip (Mgzip, BGZF) is decompressed
/// in parallel. With `cache=True`, decompressed data is kept in a
/// process-wide cache (see `set_cache_limits`) so loading the same file again
/// skips decompression.
#[pyfunction]
#[pyo3(signature = (path, *, cache = false))]
fn load(py: Python<'_>, path: PathBuf, cache: bool) -> PyResult<PyNiftiImage> {
    let image = py.detach(|| {
        if cache {
            medrs::nifti::load_cached(&path)
        } else {
            medrs::nifti::load(&path)
        }
    });
    Ok(image.or_raise()?.into())
}

/// Load only `shape` voxels starting at `offset` (first three axes; any
/// further axes are kept whole).
///
/// Uncompressed files read only the region from disk, and `.jvol` files
/// decode only the chunks it touches. Gzipped files are decompressed once and
/// cached, so further crops of the same file are fast.
#[pyfunction]
fn load_cropped(
    py: Python<'_>,
    path: PathBuf,
    offset: [usize; 3],
    shape: [usize; 3],
) -> PyResult<PyNiftiImage> {
    Ok(py
        .detach(|| medrs::nifti::load_cropped(&path, offset, shape))
        .or_raise()?
        .into())
}

/// Read only the header of an image file, as a dictionary.
///
/// No voxel data is read: `.nii` files read the header and extensions,
/// gzipped files decompress only those bytes, and `.jvol` files read only the
/// header and chunk index.
#[pyfunction]
fn load_header(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyDict>> {
    let header = py.detach(|| medrs::nifti::load_header(&path)).or_raise()?;
    header_dict(py, &header)
}

/// Load several images and resample each onto the voxel grid of
/// `paths[reference]`.
///
/// `interpolation` is one name for all images or one per image (use
/// `"nearest"` for label maps). Images already on the reference grid are
/// returned unchanged.
#[pyfunction]
#[pyo3(signature = (paths, *, reference = 0, interpolation = None))]
fn load_multi(
    py: Python<'_>,
    paths: Vec<PathBuf>,
    reference: usize,
    interpolation: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<PyNiftiImage>> {
    let interps: Vec<Interpolation> = match interpolation {
        None => vec![Interpolation::Trilinear; paths.len()],
        Some(obj) => {
            if let Ok(name) = obj.extract::<String>() {
                vec![parse_interpolation(&name)?; paths.len()]
            } else {
                let names: Vec<String> = obj.extract()?;
                if names.len() != paths.len() {
                    return Err(PyValueError::new_err(format!(
                        "{} interpolation names for {} paths",
                        names.len(),
                        paths.len()
                    )));
                }
                names
                    .iter()
                    .map(|n| parse_interpolation(n))
                    .collect::<PyResult<_>>()?
            }
        }
    };
    let files: Vec<(PathBuf, Interpolation)> = paths.into_iter().zip(interps).collect();
    let images = py
        .detach(|| medrs::nifti::load_multi(&files, reference))
        .or_raise()?;
    Ok(images.into_iter().map(PyNiftiImage::from).collect())
}

/// Remove every entry from the decompression cache.
#[pyfunction]
fn clear_cache() {
    medrs::nifti::clear_decompression_cache();
}

/// Limit the decompression cache used by `load(cache=True)` and
/// `load_cropped` (defaults: 16 files, 1 GiB).
#[pyfunction]
#[pyo3(signature = (*, max_entries = None, max_bytes = None))]
fn set_cache_limits(max_entries: Option<usize>, max_bytes: Option<usize>) {
    if let Some(n) = max_entries {
        medrs::nifti::set_cache_size(n);
    }
    if let Some(b) = max_bytes {
        medrs::nifti::set_cache_max_bytes(b);
    }
}

/// Describe a `.jvol` file without decoding it.
///
/// Returns a dict with `version` (format version), `lossy`, `chunk_shape`,
/// and for lossy files `step` (quantization step in intensity units),
/// `quality` and `intensity_range` (when written by quality), `mask`
/// (`"plateau"`, `"minimum"`, or `"none"`), and `start_levels` (per axis, the
/// first wavelet level that transforms it). `encoder` is the medrs version
/// that wrote the file. Fields a version-1 file does not record are `None`.
#[pyfunction]
fn jvol_info<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let reader = py.detach(|| medrs::jvol::Reader::open(&path)).or_raise()?;
    let d = PyDict::new(py);
    d.set_item("version", reader.format_version())?;
    d.set_item("lossy", reader.is_lossy())?;
    let chunk = reader.chunk_shape();
    d.set_item("chunk_shape", (chunk[0], chunk[1], chunk[2]))?;
    d.set_item("step", reader.step())?;
    d.set_item("quality", reader.quality())?;
    d.set_item("intensity_range", reader.intensity_range())?;
    d.set_item(
        "mask",
        reader.mask_policy().map(|m| match m {
            medrs::jvol::MaskPolicy::None => "none",
            medrs::jvol::MaskPolicy::Minimum => "minimum",
            medrs::jvol::MaskPolicy::Plateau => "plateau",
        }),
    )?;
    d.set_item(
        "start_levels",
        reader
            .start_levels()
            .map(|s| (u32::from(s[0]), u32::from(s[1]), u32::from(s[2]))),
    )?;
    d.set_item(
        "encoder",
        reader
            .encoder_version()
            .map(|[a, b, c]| format!("{a}.{b}.{c}")),
    )?;
    Ok(d)
}

/// Check a `.jvol` file against its checksums; raises `FormatError` naming
/// the file and chunk if it is corrupt.
///
/// Version-2 files carry a checksum per chunk, so this only reads the file.
/// Version-1 files are checked by decoding every chunk.
#[pyfunction]
fn jvol_verify(py: Python<'_>, path: PathBuf) -> PyResult<()> {
    py.detach(|| medrs::jvol::Reader::open(&path)?.verify())
        .or_raise()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(load, m)?)?;
    m.add_function(wrap_pyfunction!(load_cropped, m)?)?;
    m.add_function(wrap_pyfunction!(load_header, m)?)?;
    m.add_function(wrap_pyfunction!(load_multi, m)?)?;
    m.add_function(wrap_pyfunction!(jvol_info, m)?)?;
    m.add_function(wrap_pyfunction!(jvol_verify, m)?)?;
    m.add_function(wrap_pyfunction!(clear_cache, m)?)?;
    m.add_function(wrap_pyfunction!(set_cache_limits, m)?)?;
    Ok(())
}
