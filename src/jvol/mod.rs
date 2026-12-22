//! `.jvol`: a chunked, compressed volume format.
//!
//! A `.jvol` file stores a complete `NIfTI` header (every field and
//! extension) followed by the voxel data split into independently compressed
//! chunks. Because chunks are independent, files are encoded and decoded in
//! parallel, and [`load_cropped`](crate::nifti::load_cropped) or the
//! [`FastLoader`](crate::FastLoader) decode only the chunks a region touches.
//!
//! Two codecs are available:
//!
//! * **Lossless** ([`JvolOptions::lossless`], the default): exact for every
//!   datatype. Each chunk keeps whichever filter (none, byte shuffle, or delta
//!   and byte shuffle) compresses best with zstd.
//! * **Lossy** ([`JvolOptions::lossy`]): a 3D CDF 9/7 wavelet transform with
//!   uniform quantization and context-adaptive entropy coding, for intensity
//!   images. Decoded images are `f32` in scaled units. Values are clamped to
//!   each chunk's original range, and solid regions at a chunk's minimum
//!   (background) are restored exactly (see [`MaskPolicy`]). Axes whose
//!   voxels are much thicker than the others are held out of the fine levels
//!   of the transform (see [`Anisotropy`]). Label maps should use the
//!   lossless codec.
//!
//! The name and the wavelet approach come from Fernando Pérez-García's
//! [jvol](https://github.com/fepegar/jvol) project; the file format below is
//! specific to medrs.
//!
//! # File format (version 2)
//!
//! All integers are little-endian. Version-1 files (medrs 0.3.0) differ as
//! noted and are still read.
//!
//! | offset | size | field                                                     |
//! |--------|------|-----------------------------------------------------------|
//! | 0      | 8    | magic `\x89JVL\r\n\x1a\n`                                 |
//! | 8      | 2    | format version (2)                                        |
//! | 10     | 1    | codec: 0 lossless, 1 lossy                                |
//! | 11     | 1    | wavelet levels (lossy) or 0                               |
//! | 12     | 12   | chunk shape, three `u32`                                  |
//! | 24     | 4    | `h`: length of the header block                           |
//! | 28     | 4    | quantization step as `f32` (lossy) or 0                   |
//! | 32     | 1    | flags: bit 0 set if the image was NIfTI-1 (restored on load) |
//! | 33     | 3    | per axis, the first wavelet level that transforms it (0 in version 1) |
//! | 36     | 4    | CRC-32 of bytes 0..36, bytes 40..64, the header block, and the table |
//! | 40     | 1    | quality the step was derived from (1 to 100), or 0        |
//! | 41     | 1    | exact-voxel mask policy: 0 none, 1 chunk minimum, 2 plateau |
//! | 42     | 2    | reserved (0)                                              |
//! | 44     | 8    | intensity range the quality refers to, two `f32` (0 if none) |
//! | 52     | 3    | version of the medrs that wrote the file: major, minor, patch |
//! | 55     | 9    | reserved (0)                                              |
//! | 64     | `h`  | `NIfTI` header block: a NIfTI-2 two-file (`ni2`) header with its extensions, so every field keeps full precision |
//! | …      | 16·n | chunk table: per chunk, file offset `u64`, length `u32`, CRC-32 of the payload |
//! | …      |      | chunk payloads (see below), back to back, ending the file |
//!
//! Version 1 has no bytes 40..64 (its header block starts at offset 40) and
//! its chunk table has four reserved bytes in place of the payload CRC.
//!
//! Chunks tile the first three axes; images with more axes have one set of
//! chunks per volume. Chunks are ordered with x fastest, then y, z, and volume.
//! Edge chunks are smaller. Voxels within a chunk are in Fortran order.
//! Each payload starts with a kind byte:
//!
//! | kind | payload                                                               |
//! |------|-----------------------------------------------------------------------|
//! | 0    | constant: one stored element (lossless) or one `f32` (lossy)          |
//! | 1    | zstd frame of the element bytes                                       |
//! | 2    | zstd frame of the byte-shuffled element bytes                         |
//! | 3    | zstd frame of the byte-shuffled element deltas along x                |
//! | 4    | version 1 only: `min f32`, `max f32`, `width u8`, `n u32`, `n`-byte zstd frame of the quantized wavelet coefficients (zigzag, `width` bytes each, byte-shuffled), zstd frame of the minimum-value bitmask |
//! | 5    | `min f32`, `max f32`, `flags u8` (bit 0: a mask of exactly restored voxels is present), then one adaptive range-coded stream holding the mask (if present) and the quantized wavelet coefficients |
//!
//! Every chunk payload is covered by the CRC in the chunk table (version 2)
//! or by zstd content checksums (version 1), so corruption is detected, and a
//! region read verifies exactly the chunks it decodes.

// The per-voxel functions of these modules must end up inside the two copies
// of each block routine that `codec::dispatch` makes (portable and AVX2);
// a function left out of line would be compiled for the portable one only.
#[allow(clippy::inline_always)]
mod codec;
#[allow(clippy::inline_always)]
mod coefcoder;
#[allow(clippy::inline_always)]
mod rangecoder;
#[allow(clippy::inline_always)]
mod wavelet;

use codec::Decoded;

use crate::error::{Error, Result};
use crate::nifti::element::{fortran_from_vec, ArrayData};
use crate::nifti::header::{translation, FileLayout, NiftiHeader};
use crate::nifti::image::Buffer;
use crate::nifti::io::{spatial_region, write_atomic};
use crate::nifti::{DataType, NiftiImage, NiftiVersion};
use crate::transforms::geometry::split_shape;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

const MAGIC: &[u8; 8] = b"\x89JVL\r\n\x1a\n";
/// Files written by medrs 0.2 were a single zstd frame.
const MAGIC_0_2: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
const VERSION: u16 = 2;
const PREAMBLE_V1: usize = 40;
const PREAMBLE: usize = 64;
const TABLE_ENTRY: usize = 16;
/// Largest chunk (in voxels) accepted when reading.
const MAX_CHUNK_VOXELS: usize = 1 << 24;
/// Largest image (in voxels) accepted when reading.
const MAX_IMAGE_VOXELS: usize = 1 << 34;

/// Which voxels the lossy codec restores exactly.
///
/// Background in MRI is often an exact constant (zero-filled or defaced
/// regions), and downstream code relies on it staying constant. The codec can
/// record which voxels sit at their chunk's minimum and put that value back
/// after decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MaskPolicy {
    /// Restore nothing exactly. Smallest files; background decodes to values
    /// near, not at, the minimum.
    None,
    /// Restore every voxel equal to its chunk's minimum (what version 1 did).
    /// On raw integer data, where isolated background voxels hit the minimum
    /// at random, recording them all can take a fifth of the file.
    Minimum,
    /// Restore solid regions at the chunk minimum (those that survive a
    /// morphological opening), but not isolated minimum-valued voxels. The
    /// default.
    #[default]
    Plateau,
}

/// How the lossy codec treats axes with different voxel sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Anisotropy {
    /// Choose from the image's voxel spacing: an axis whose voxels are `r`
    /// times thicker than the thinnest joins the transform `round(log2(r))`
    /// levels late, once the other axes have been coarsened to a comparable
    /// sample distance. The default.
    #[default]
    Auto,
    /// Transform every axis at every level, whatever the spacing.
    Isotropic,
    /// Per axis, the first wavelet level that transforms it (0 = from the
    /// start; 255 = never).
    StartLevels([u8; 3]),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Lossy {
    Quality(u8),
    Step(f32),
}

/// How to encode a `.jvol` file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JvolOptions {
    lossy: Option<Lossy>,
    chunk_shape: [usize; 3],
    level: i32,
    mask: MaskPolicy,
    anisotropy: Anisotropy,
}

impl Default for JvolOptions {
    fn default() -> Self {
        Self::lossless()
    }
}

impl JvolOptions {
    /// Exact compression of the stored values (the default).
    pub fn lossless() -> Self {
        Self {
            lossy: None,
            chunk_shape: [64, 64, 64],
            level: 5,
            mask: MaskPolicy::default(),
            anisotropy: Anisotropy::default(),
        }
    }

    /// Wavelet compression with `quality` from 1 (smallest) to 100 (most
    /// accurate). The quantization step is `0.8 * 0.0025^((quality - 1) / 99)`
    /// of the image's robust intensity range (see
    /// [`Reader::intensity_range`]): quality 100 quantizes at 0.2% of the
    /// range, quality 60 at about 2%.
    pub fn lossy(quality: u8) -> Result<Self> {
        if !(1..=100).contains(&quality) {
            return Err(Error::InvalidArgument(format!(
                "jvol quality must be between 1 and 100, got {quality}"
            )));
        }
        Ok(Self {
            lossy: Some(Lossy::Quality(quality)),
            ..Self::lossless()
        })
    }

    /// Wavelet compression with an explicit quantization step in the image's
    /// scaled intensity units, for callers that choose the step themselves
    /// (for example from a noise estimate). Wavelet coefficients are
    /// quantized to multiples of `step`.
    pub fn lossy_with_step(step: f32) -> Result<Self> {
        if !(step.is_finite() && step > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "jvol quantization step must be positive and finite, got {step}"
            )));
        }
        Ok(Self {
            lossy: Some(Lossy::Step(step)),
            ..Self::lossless()
        })
    }

    /// Chunk shape along the first three axes (default 64³). Smaller chunks
    /// make small crops cheaper; larger chunks compress slightly better.
    pub fn with_chunk_shape(mut self, chunk_shape: [usize; 3]) -> Result<Self> {
        let voxels = chunk_shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d));
        if chunk_shape.contains(&0) || voxels.is_none_or(|v| v > MAX_CHUNK_VOXELS) {
            return Err(Error::InvalidArgument(format!(
                "chunk shape must be positive with at most {MAX_CHUNK_VOXELS} voxels, got {chunk_shape:?}"
            )));
        }
        self.chunk_shape = chunk_shape;
        Ok(self)
    }

    /// zstd compression level for the lossless codec (1 to 19; default 5).
    /// Decoding speed does not depend on the level. The lossy codec does not
    /// use zstd.
    pub fn with_level(mut self, level: i32) -> Result<Self> {
        if !(1..=19).contains(&level) {
            return Err(Error::InvalidArgument(format!(
                "zstd level must be between 1 and 19, got {level}"
            )));
        }
        self.level = level;
        Ok(self)
    }

    /// Which voxels the lossy codec restores exactly (default
    /// [`MaskPolicy::Plateau`]).
    #[must_use]
    pub fn with_mask(mut self, mask: MaskPolicy) -> Self {
        self.mask = mask;
        self
    }

    /// How the lossy codec treats axes with different voxel sizes (default
    /// [`Anisotropy::Auto`]).
    #[must_use]
    pub fn with_anisotropy(mut self, anisotropy: Anisotropy) -> Self {
        self.anisotropy = anisotropy;
        self
    }

    /// Whether this is the lossy codec.
    pub fn is_lossy(&self) -> bool {
        self.lossy.is_some()
    }
}

/// Wavelet levels used by the lossy codec.
const LOSSY_LEVELS: usize = 4;

/// Chunk layout of an image.
#[derive(Debug, Clone, Copy)]
struct Grid {
    spatial: [usize; 3],
    volumes: usize,
    chunk: [usize; 3],
    counts: [usize; 3],
}

impl Grid {
    fn new(shape: &[usize], chunk: [usize; 3]) -> Result<Self> {
        let (spatial, volumes) = split_shape(shape);
        let counts: [usize; 3] = std::array::from_fn(|i| spatial[i].div_ceil(chunk[i]));
        if counts
            .iter()
            .try_fold(volumes, |a, &c| a.checked_mul(c))
            .is_none_or(|n| n > MAX_IMAGE_VOXELS)
        {
            return Err(Error::InvalidDimensions("too many chunks".into()));
        }
        Ok(Self {
            spatial,
            volumes,
            chunk,
            counts,
        })
    }

    fn len(&self) -> usize {
        self.counts.iter().product::<usize>() * self.volumes
    }

    /// Volume index, start, and shape of chunk `i`.
    fn chunk(&self, i: usize) -> (usize, [usize; 3], [usize; 3]) {
        let per_volume: usize = self.counts.iter().product();
        let (volume, mut rest) = (i / per_volume, i % per_volume);
        let mut start = [0; 3];
        let mut shape = [0; 3];
        for axis in 0..3 {
            let c = rest % self.counts[axis];
            rest /= self.counts[axis];
            start[axis] = c * self.chunk[axis];
            shape[axis] = self.chunk[axis].min(self.spatial[axis] - start[axis]);
        }
        (volume, start, shape)
    }

    /// Index of the chunk at `coords` (chunk units) in `volume`.
    fn index(&self, volume: usize, coords: [usize; 3]) -> usize {
        let per_volume: usize = self.counts.iter().product();
        volume * per_volume + coords[0] + self.counts[0] * (coords[1] + self.counts[1] * coords[2])
    }
}

/// Copy the block at `start`/`shape` of volume `volume` out of `src`, which
/// holds `volumes` Fortran-ordered volumes of `spatial` shape.
fn gather<T: Copy>(
    src: &[T],
    spatial: [usize; 3],
    volume: usize,
    start: [usize; 3],
    shape: [usize; 3],
) -> Vec<T> {
    let (nx, ny) = (spatial[0], spatial[1]);
    let base = volume * nx * ny * spatial[2];
    let mut out = Vec::with_capacity(shape.iter().product());
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            let row = base + start[0] + nx * (start[1] + y + ny * (start[2] + z));
            out.extend_from_slice(&src[row..row + shape[0]]);
        }
    }
    out
}

/// `Some(n)` if `values` holds between 2 and 8 distinct values: a mask or a
/// label map, which the lossy codec would turn into a blur of in-between
/// values. (A constant image is stored exactly by either codec.)
fn few_distinct_values(values: &[f32]) -> Option<usize> {
    let mut seen: Vec<u32> = Vec::with_capacity(9);
    for v in values {
        let bits = v.to_bits();
        if !seen.contains(&bits) {
            if seen.len() == 8 {
                return None;
            }
            seen.push(bits);
        }
    }
    (seen.len() >= 2).then_some(seen.len())
}

/// Per axis, the first wavelet level that transforms it, from the voxel
/// spacing: an axis `r` times coarser than the finest starts `round(log2(r))`
/// levels late.
fn start_levels(spacing: &[f64]) -> [u8; 3] {
    let size: [f64; 3] = std::array::from_fn(|a| {
        let s = spacing.get(a).copied().unwrap_or(1.0).abs();
        if s.is_finite() && s > 0.0 {
            s
        } else {
            1.0
        }
    });
    let finest = size.iter().copied().fold(f64::INFINITY, f64::min);
    size.map(|s| (s / finest).log2().round().clamp(0.0, 255.0) as u8)
}

/// Robust intensity range: the 0.1st and 99.9th percentiles, or the full
/// range if they coincide.
///
/// The percentiles are exact order statistics (of an evenly strided sample
/// for very large images), so a few extreme voxels cannot stretch the range:
/// an estimate from a histogram over the full range would lump every ordinary
/// voxel into one bin and fall back to the full range, making the step
/// thousands of times too coarse.
fn robust_range(values: &[f32]) -> (f32, f32) {
    const MAX_SAMPLE: usize = 1 << 22;
    let stride = values.len().div_ceil(MAX_SAMPLE).max(1);
    let mut sample: Vec<f32> = values.iter().step_by(stride).copied().collect();
    let n = sample.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let cut = n / 1000;
    let (_, lo, rest) = sample.select_nth_unstable_by(cut, f32::total_cmp);
    let lo = *lo;
    let hi = if rest.is_empty() {
        lo
    } else {
        let k = rest.len() - 1 - cut.min(rest.len() - 1);
        *rest.select_nth_unstable_by(k, f32::total_cmp).1
    };
    if hi > lo {
        (lo, hi)
    } else {
        values
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            })
    }
}

/// Save an image as `.jvol` (written to a temporary file and renamed into
/// place).
#[allow(clippy::too_many_lines)]
pub fn save<P: AsRef<Path>>(image: &NiftiImage, path: P, options: &JvolOptions) -> Result<()> {
    let path = path.as_ref();
    let grid = Grid::new(image.shape(), options.chunk_shape)?;
    let mut header = image.header().prepared_for_write(FileLayout::Pair);
    let was_nifti1 = header.version == NiftiVersion::Nifti1;
    header.version = NiftiVersion::Nifti2;
    header.validate()?;
    let header_block = header.encode(FileLayout::Pair)?;

    let mut plan = wavelet::Plan::v2(0, [0; 3]);
    let mut quality = 0u8;
    let mut range = (0f32, 0f32);
    let (payloads, step) = match options.lossy {
        None => {
            let width = image.dtype().byte_size();
            let bytes = image.data_bytes_le()?;
            let payloads = crate::parallel::install(|| {
                (0..grid.len())
                    .into_par_iter()
                    .map(|i| {
                        let (volume, start, shape) = grid.chunk(i);
                        let block = gather_bytes(&bytes, width, &grid, volume, start, shape);
                        codec::encode_lossless(&block, width, shape[0], options.level)
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            (payloads, 0.0)
        }
        Some(lossy) => {
            let values = image.f32_values()?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidData(
                    "lossy .jvol requires finite values; use the lossless codec for images with NaN or infinity"
                        .into(),
                ));
            }
            if let Some(n) = few_distinct_values(&values) {
                return Err(Error::InvalidData(format!(
                    "this image has only {n} distinct values, which looks like a mask or label map; \
                     lossy .jvol would blur it, so save it with the lossless codec"
                )));
            }
            let step = match lossy {
                Lossy::Step(step) => step,
                Lossy::Quality(q) => {
                    quality = q;
                    range = robust_range(&values);
                    let fraction = 0.8 * 0.0025f64.powf(f64::from(q - 1) / 99.0);
                    let width = f64::from(range.1) - f64::from(range.0);
                    let step = (width * fraction) as f32;
                    if step.is_finite() && step > 0.0 {
                        step
                    } else {
                        1.0
                    }
                }
            };
            let start = match options.anisotropy {
                Anisotropy::Auto => start_levels(&image.spacing()),
                Anisotropy::Isotropic => [0; 3],
                Anisotropy::StartLevels(start) => start,
            };
            plan = wavelet::Plan::v2(LOSSY_LEVELS, start);
            let mask = match options.mask {
                MaskPolicy::None => codec::Mask::None,
                MaskPolicy::Minimum => codec::Mask::Minimum,
                MaskPolicy::Plateau => codec::Mask::Plateau,
            };
            let payloads = crate::parallel::install(|| {
                (0..grid.len())
                    .into_par_iter()
                    .map_init(codec::Scratch::default, |scratch, i| {
                        let (volume, start, shape) = grid.chunk(i);
                        let block = gather(&values, grid.spatial, volume, start, shape);
                        codec::encode_lossy(&block, shape, &plan, step, mask, scratch)
                    })
                    .collect::<Vec<_>>()
            });
            (payloads, step)
        }
    };

    let lossy = options.lossy.is_some();
    let mut preamble = [0u8; PREAMBLE];
    preamble[..8].copy_from_slice(MAGIC);
    preamble[8..10].copy_from_slice(&VERSION.to_le_bytes());
    preamble[10] = u8::from(lossy);
    preamble[11] = plan.levels as u8;
    for (i, &c) in options.chunk_shape.iter().enumerate() {
        preamble[12 + 4 * i..16 + 4 * i].copy_from_slice(&(c as u32).to_le_bytes());
    }
    let header_len = u32::try_from(header_block.len())
        .map_err(|_| Error::InvalidArgument("header extensions are too large".into()))?;
    preamble[24..28].copy_from_slice(&header_len.to_le_bytes());
    preamble[28..32].copy_from_slice(&step.to_le_bytes());
    preamble[32] = u8::from(was_nifti1);
    preamble[33..36].copy_from_slice(&plan.start);
    preamble[40] = quality;
    preamble[41] = if lossy { options.mask as u8 } else { 0 };
    preamble[44..48].copy_from_slice(&range.0.to_le_bytes());
    preamble[48..52].copy_from_slice(&range.1.to_le_bytes());
    preamble[52..55].copy_from_slice(&encoder_version());

    let mut table = Vec::with_capacity(payloads.len() * TABLE_ENTRY);
    let mut offset = (PREAMBLE + header_block.len() + payloads.len() * TABLE_ENTRY) as u64;
    for p in &payloads {
        let len =
            u32::try_from(p.len()).map_err(|_| Error::InvalidArgument("chunk too large".into()))?;
        table.extend_from_slice(&offset.to_le_bytes());
        table.extend_from_slice(&len.to_le_bytes());
        table.extend_from_slice(&crc(&[p]).to_le_bytes());
        offset += u64::from(len);
    }
    let crc = crc(&[&preamble[..36], &preamble[40..], &header_block, &table]);
    preamble[36..40].copy_from_slice(&crc.to_le_bytes());

    write_atomic(path, |file| {
        let mut w = BufWriter::with_capacity(1 << 20, file);
        w.write_all(&preamble)?;
        w.write_all(&header_block)?;
        w.write_all(&table)?;
        for p in &payloads {
            w.write_all(p)?;
        }
        let file = w.into_inner().map_err(|e| Error::Io(e.into_error()))?;
        // The rename that publishes the file must not outlive its contents.
        file.sync_all()?;
        Ok(())
    })
}

/// Version of this crate as major, minor, patch.
fn encoder_version() -> [u8; 3] {
    let mut parts = env!("CARGO_PKG_VERSION")
        .split(['.', '-', '+'])
        .map(|p| p.parse::<u8>().unwrap_or(0));
    std::array::from_fn(|_| parts.next().unwrap_or(0))
}

fn gather_bytes(
    bytes: &[u8],
    width: usize,
    grid: &Grid,
    volume: usize,
    start: [usize; 3],
    shape: [usize; 3],
) -> Vec<u8> {
    let (nx, ny) = (grid.spatial[0], grid.spatial[1]);
    let base = volume * nx * ny * grid.spatial[2];
    let mut out = Vec::with_capacity(shape.iter().product::<usize>() * width);
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            let row = (base + start[0] + nx * (start[1] + y + ny * (start[2] + z))) * width;
            out.extend_from_slice(&bytes[row..row + shape[0] * width]);
        }
    }
    out
}

fn crc(parts: &[&[u8]]) -> u32 {
    let mut c = libdeflater::Crc::new();
    for part in parts {
        c.update(part);
    }
    c.sum()
}

/// A `.jvol` file opened for reading. Regions decode only the chunks they
/// overlap.
pub struct Reader {
    path: PathBuf,
    /// The start of the file: at least everything before the payloads.
    head: Vec<u8>,
    /// Read for payloads beyond `head`. The handle keeps referring to the
    /// file that was opened, even if another is renamed over it.
    file: Mutex<File>,
    header: NiftiHeader,
    grid: Grid,
    version: u16,
    lossy: bool,
    plan: wavelet::Plan,
    step: f32,
    quality: Option<u8>,
    range: Option<(f32, f32)>,
    mask: Option<MaskPolicy>,
    encoder: Option<[u8; 3]>,
    /// Per chunk: offset, length, and (version 2) the CRC-32 of the payload.
    table: Vec<(usize, usize, Option<u32>)>,
}

impl std::fmt::Debug for Reader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reader")
            .field("shape", &self.header.shape())
            .field("chunk_shape", &self.grid.chunk)
            .field("lossy", &self.lossy)
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

/// How much of a file [`Reader::open`] reads at first. This holds the header
/// and chunk table of almost any file, and the whole of a small one.
const HEAD: usize = 64 << 10;
/// Payloads closer together than this are read in one go: skipping over less
/// costs a disk more than reading it.
const READ_GAP: usize = 512 << 10;

/// Read on from the end of `buf`, which holds the start of `file`, until it
/// has `len` bytes.
fn read_up_to(file: &mut File, buf: &mut Vec<u8>, len: usize) -> std::io::Result<()> {
    let have = buf.len();
    if len > have {
        buf.resize(len, 0);
        file.read_exact(&mut buf[have..])?;
    }
    Ok(())
}

/// Payload bytes of some chunks, read from a file in as few pieces as is
/// sensible.
struct Payloads {
    /// File offset and contents, in file order.
    parts: Vec<(usize, Vec<u8>)>,
}

impl Payloads {
    fn get(&self, offset: usize, len: usize) -> &[u8] {
        let i = self.parts.partition_point(|(start, _)| *start <= offset);
        let (start, bytes) = &self.parts[i.saturating_sub(1)];
        &bytes[offset - start..][..len]
    }
}

/// The output of a decode, written by several threads at once.
struct Output<T> {
    start: *mut T,
    len: usize,
}

// SAFETY: `Output` only allows writing (`T: Copy`, so nothing is dropped), and
// callers of `slice` promise that no two results overlap.
#[allow(unsafe_code)]
unsafe impl<T: Copy + Send> Sync for Output<T> {}

impl<T: Copy> Output<T> {
    fn new(data: &mut [T]) -> Self {
        Self {
            start: data.as_mut_ptr(),
            len: data.len(),
        }
    }

    /// The elements `at..at + len`.
    ///
    /// # Safety
    ///
    /// The slice given to `new` must still be borrowed for this output alone,
    /// and no two live results may overlap.
    #[allow(unsafe_code, clippy::mut_from_ref)]
    unsafe fn slice(&self, at: usize, len: usize) -> &mut [T] {
        assert!(at <= self.len && len <= self.len - at);
        // SAFETY: in bounds as just checked; exclusive by the contract above.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(at), len) }
    }
}

fn invalid(path: &Path, what: &str) -> Error {
    Error::InvalidFileFormat(format!("{}: {what}", path.display()))
}

impl Reader {
    /// Open a `.jvol` file, validating its header and chunk table.
    #[allow(clippy::too_many_lines)]
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let io = |e| crate::nifti::io::io_error(&e, path);
        let mut file = File::open(path).map_err(io)?;
        let file_len = file.metadata().map_err(io)?.len();
        let file_len = usize::try_from(file_len).map_err(|_| invalid(path, "file is too large"))?;
        let mut buf = vec![0; file_len.min(HEAD)];
        file.read_exact(&mut buf).map_err(io)?;
        if buf.starts_with(&MAGIC_0_2) {
            return Err(invalid(
                path,
                "this .jvol file was written by medrs 0.2, whose format medrs 0.3 cannot read; \
                 convert it with medrs 0.2 (see the 0.3.0 notes in CHANGELOG.md)",
            ));
        }
        if buf.len() < PREAMBLE_V1 || &buf[..8] != MAGIC {
            let start = &buf[..buf.len().min(8)];
            return Err(invalid(
                path,
                &format!("not a .jvol file (unrecognised header bytes {start:02x?})"),
            ));
        }
        let mut pre = [0u8; PREAMBLE]; // of a version-1 file, only the first 40 bytes count
        let n = buf.len().min(PREAMBLE);
        pre[..n].copy_from_slice(&buf[..n]);
        let u32_at = |o: usize| u32::from_le_bytes([pre[o], pre[o + 1], pre[o + 2], pre[o + 3]]);
        let f32_at = |o: usize| f32::from_le_bytes([pre[o], pre[o + 1], pre[o + 2], pre[o + 3]]);
        let version = u16::from_le_bytes([buf[8], buf[9]]);
        let preamble = match version {
            1 => PREAMBLE_V1,
            2 if buf.len() >= PREAMBLE => PREAMBLE,
            2 => return Err(invalid(path, "truncated")),
            _ => {
                return Err(invalid(
                    path,
                    &format!(
                        "unsupported .jvol version {version} (this medrs reads versions 1 and {VERSION}; \
                         the file may need a newer medrs)"
                    ),
                ))
            }
        };
        let lossy = match buf[10] {
            0 => false,
            1 => true,
            c => return Err(invalid(path, &format!("unknown codec {c}"))),
        };
        let levels = usize::from(buf[11]);
        let chunk: [usize; 3] = std::array::from_fn(|i| u32_at(12 + 4 * i) as usize);
        if chunk.contains(&0) || chunk.iter().product::<usize>() > MAX_CHUNK_VOXELS {
            return Err(invalid(path, "invalid chunk shape"));
        }
        let header_len = u32_at(24) as usize;
        let step = f32_at(28);
        if lossy && !(step.is_finite() && step > 0.0) {
            return Err(invalid(path, "invalid quantization step"));
        }
        let header_end = preamble
            .checked_add(header_len)
            .filter(|&e| e <= file_len)
            .ok_or_else(|| invalid(path, "truncated header"))?;
        read_up_to(&mut file, &mut buf, header_end).map_err(io)?;
        let (mut header, _) = NiftiHeader::parse(&buf[preamble..header_end])
            .map_err(|e| invalid(path, &format!("embedded header: {e}")))?;
        if buf[32] & 1 == 1 {
            header.version = NiftiVersion::Nifti1;
        }
        if lossy {
            header.datatype = DataType::Float32;
            header.scl_slope = 1.0;
            header.scl_inter = 0.0;
        }
        let grid = Grid::new(&header.shape(), chunk)?;
        if header.num_voxels() > MAX_IMAGE_VOXELS {
            return Err(invalid(path, "image is too large"));
        }
        let table_end = grid
            .len()
            .checked_mul(TABLE_ENTRY)
            .and_then(|t| t.checked_add(header_end))
            .filter(|&e| e <= file_len)
            .ok_or_else(|| invalid(path, "truncated chunk table"))?;
        read_up_to(&mut file, &mut buf, table_end).map_err(io)?;
        let expected = crc(&[
            &buf[..36],
            &buf[40..preamble],
            &buf[preamble..header_end],
            &buf[header_end..table_end],
        ]);
        if expected != u32_at(36) {
            return Err(invalid(path, "header checksum mismatch (file is corrupt)"));
        }
        let v2 = version == 2;
        // Fields this version does not define must be zero, so that a file
        // using them (written by a later medrs) is refused, not misread.
        if v2 && (buf[32] > 1 || buf[42..44] != [0; 2] || buf[55..64] != [0; 9]) {
            return Err(invalid(
                path,
                "uses features this medrs does not know (the file may need a newer medrs)",
            ));
        }
        let (plan, quality, range, mask, encoder) = if v2 {
            let mask = match (lossy, buf[41]) {
                (false, 0) => None,
                (true, 0) => Some(MaskPolicy::None),
                (true, 1) => Some(MaskPolicy::Minimum),
                (true, 2) => Some(MaskPolicy::Plateau),
                (_, m) => return Err(invalid(path, &format!("unknown mask policy {m}"))),
            };
            let quality = Some(buf[40]).filter(|q| (1..=100).contains(q));
            let range = quality.map(|_| (f32_at(44), f32_at(48)));
            let start = [buf[33], buf[34], buf[35]];
            (
                wavelet::Plan::v2(levels, start),
                quality,
                range,
                mask,
                Some([buf[52], buf[53], buf[54]]),
            )
        } else {
            (
                wavelet::Plan::v1(levels),
                None,
                None,
                lossy.then_some(MaskPolicy::Minimum),
                None,
            )
        };
        let mut next = table_end;
        let table = buf[header_end..table_end]
            .chunks_exact(TABLE_ENTRY)
            .map(|e| {
                let offset = u64::from_le_bytes(e[..8].try_into().unwrap_or([0; 8]));
                let len = u32::from_le_bytes(e[8..12].try_into().unwrap_or([0; 4])) as usize;
                let crc = u32::from_le_bytes(e[12..16].try_into().unwrap_or([0; 4]));
                let offset = usize::try_from(offset)
                    .ok()
                    .filter(|&o| {
                        o >= table_end && o.checked_add(len).is_some_and(|end| end <= file_len)
                    })
                    .ok_or_else(|| invalid(path, "chunk outside the file"))?;
                // Version-2 payloads are back to back in chunk order.
                if v2 && offset != next {
                    return Err(invalid(path, "chunk table is inconsistent"));
                }
                next = offset + len;
                Ok((offset, len, v2.then_some(crc)))
            })
            .collect::<Result<Vec<_>>>()?;
        if v2 && next != file_len {
            return Err(invalid(
                path,
                "file length does not match its chunk table (truncated or has trailing data)",
            ));
        }
        Ok(Self {
            path: path.to_path_buf(),
            head: buf,
            file: Mutex::new(file),
            header,
            grid,
            version,
            lossy,
            plan,
            step,
            quality,
            range,
            mask,
            encoder,
            table,
        })
    }

    /// The header of the decoded image (for lossy files: `f32` with identity
    /// scaling).
    pub fn header(&self) -> &NiftiHeader {
        &self.header
    }

    /// Chunk shape along the first three axes.
    pub fn chunk_shape(&self) -> [usize; 3] {
        self.grid.chunk
    }

    /// Whether the file uses the lossy codec.
    pub fn is_lossy(&self) -> bool {
        self.lossy
    }

    /// Format version of the file (1 or 2).
    pub fn format_version(&self) -> u16 {
        self.version
    }

    /// Quantization step of a lossy file, in scaled intensity units.
    pub fn step(&self) -> Option<f32> {
        self.lossy.then_some(self.step)
    }

    /// Quality a lossy file was written with, if it was written by quality
    /// (version-1 files do not record it).
    pub fn quality(&self) -> Option<u8> {
        self.quality
    }

    /// The robust intensity range (0.1st and 99.9th percentiles of the
    /// original voxels) that the quality of a lossy file refers to.
    pub fn intensity_range(&self) -> Option<(f32, f32)> {
        self.range
    }

    /// Which voxels a lossy file restores exactly.
    pub fn mask_policy(&self) -> Option<MaskPolicy> {
        self.mask
    }

    /// Per axis, the first wavelet level that transforms it (lossy files).
    pub fn start_levels(&self) -> Option<[u8; 3]> {
        self.lossy.then_some(self.plan.start)
    }

    /// Version (major, minor, patch) of the medrs that wrote the file
    /// (version-1 files do not record it).
    pub fn encoder_version(&self) -> Option<[u8; 3]> {
        self.encoder
    }

    /// Check every chunk against its checksum without building the image.
    ///
    /// Version-2 files carry a CRC per chunk, so this only reads the file;
    /// version-1 files are checked by decoding every chunk.
    pub fn verify(&self) -> Result<()> {
        let all: Vec<usize> = (0..self.table.len()).collect();
        // A piece at a time, so that memory stays small for any file.
        for chunks in all.chunks(4096) {
            let payloads = self.read(chunks)?;
            crate::parallel::install(|| {
                chunks
                    .par_iter()
                    .try_for_each_init(codec::Scratch::default, |scratch, &i| {
                        let payload = self.payload(&payloads, i)?;
                        match self.table[i].2 {
                            Some(_) => Ok(()),
                            None if self.lossy => {
                                self.decode_lossy(payload, i, scratch).map(|_| ())
                            }
                            None => self.decode_lossless(payload, i).map(|_| ()),
                        }
                    })
            })?;
        }
        Ok(())
    }

    /// Decode the whole image.
    pub fn image(&self) -> Result<NiftiImage> {
        self.region([0; 3], self.grid.spatial)
    }

    /// Decode `shape` voxels at `offset` along the first three axes.
    pub fn region(&self, offset: [usize; 3], shape: [usize; 3]) -> Result<NiftiImage> {
        let full = self.header.shape();
        let (_, size) = spatial_region(&full, offset, shape)?;
        let out_spatial: [usize; 3] = std::array::from_fn(|i| size.get(i).copied().unwrap_or(1));
        let first: [usize; 3] = std::array::from_fn(|i| offset[i] / self.grid.chunk[i]);
        let last: [usize; 3] =
            std::array::from_fn(|i| (offset[i] + out_spatial[i] - 1) / self.grid.chunk[i]);
        let mut wanted = Vec::new();
        for v in 0..self.grid.volumes {
            for z in first[2]..=last[2] {
                for y in first[1]..=last[1] {
                    for x in first[0]..=last[0] {
                        wanted.push(self.grid.index(v, [x, y, z]));
                    }
                }
            }
        }
        let payloads = self.read(&wanted)?;
        let out_voxels: usize = out_spatial.iter().product();
        let mut header = self.header.clone();
        header.ndim = size.len() as u8;
        header.dim = [1; 7];
        for (d, &s) in header.dim.iter_mut().zip(&size) {
            *d = s as i64;
        }
        header.transform_voxels(&translation(offset.map(|o| o as f64)));
        if self.lossy {
            let mut data = vec![0f32; out_voxels * self.grid.volumes];
            let out = Output::new(&mut data);
            crate::parallel::install(|| {
                wanted
                    .par_iter()
                    .try_for_each_init(codec::Scratch::default, |scratch, &i| {
                        let payload = self.payload(&payloads, i)?;
                        let decoded = self.decode_lossy(payload, i, scratch)?;
                        // `data` starts out as (untouched) zeros.
                        if matches!(decoded, Decoded::Constant(c) if c.to_bits() == 0) {
                            return Ok::<_, Error>(());
                        }
                        self.for_each_run(i, 1, offset, out_spatial, |src, dst, len| {
                            // SAFETY: `data` outlives this call and is not
                            // used until it ends. Chunks tile the image, so
                            // runs of different voxels never overlap.
                            #[allow(unsafe_code)]
                            let run = unsafe { out.slice(dst, len) };
                            match decoded {
                                Decoded::Constant(c) => run.fill(c),
                                Decoded::Values(v) => run.copy_from_slice(&v[src..src + len]),
                            }
                        });
                        Ok(())
                    })
            })?;
            Ok(NiftiImage::from_parts(
                header,
                ArrayData::F32(fortran_from_vec(&size, data)),
            ))
        } else {
            let width = self.header.datatype.byte_size();
            let mut data = vec![0u8; out_voxels * self.grid.volumes * width];
            let out = Output::new(&mut data);
            crate::parallel::install(|| {
                wanted.par_iter().try_for_each(|&i| {
                    let block = self.decode_lossless(self.payload(&payloads, i)?, i)?;
                    self.for_each_run(i, width, offset, out_spatial, |src, dst, len| {
                        // SAFETY: as above.
                        #[allow(unsafe_code)]
                        let run = unsafe { out.slice(dst, len) };
                        run.copy_from_slice(&block[src..src + len]);
                    });
                    Ok::<_, Error>(())
                })
            })?;
            header.little_endian = true;
            NiftiImage::from_raw(header, Buffer::Heap(Arc::new(data)), 0)
        }
    }

    /// Call `f(from, to, len)` for every run of voxels along x that chunk `i`
    /// shares with the region at `offset`: `len` elements at `from` in the
    /// chunk belong at `to` in the output (`unit` elements per voxel).
    fn for_each_run(
        &self,
        i: usize,
        unit: usize,
        offset: [usize; 3],
        out_spatial: [usize; 3],
        mut f: impl FnMut(usize, usize, usize),
    ) {
        let out_voxels: usize = out_spatial.iter().product();
        let (volume, start, cshape) = self.grid.chunk(i);
        // Overlap of this chunk with the requested region, per axis.
        let lo: [usize; 3] = std::array::from_fn(|a| start[a].max(offset[a]));
        let hi: [usize; 3] =
            std::array::from_fn(|a| (start[a] + cshape[a]).min(offset[a] + out_spatial[a]));
        let run = (hi[0] - lo[0]) * unit;
        for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                let src = (lo[0] - start[0]
                    + cshape[0] * (y - start[1] + cshape[1] * (z - start[2])))
                    * unit;
                let dst = (volume * out_voxels + lo[0] - offset[0]
                    + out_spatial[0] * (y - offset[1] + out_spatial[1] * (z - offset[2])))
                    * unit;
                f(src, dst, run);
            }
        }
    }

    fn chunk_error(&self, i: usize, what: &str) -> Error {
        invalid(
            &self.path,
            &format!("chunk {i} of {}: {what}", self.table.len()),
        )
    }

    /// Read the payloads of `chunks` (in increasing order) that are not in
    /// `head`. One thread reads them front to back, which is what disks are
    /// good at; decoding is what runs in parallel.
    fn read(&self, chunks: &[usize]) -> Result<Payloads> {
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut wanted: Vec<(usize, usize)> = chunks
            .iter()
            .map(|&i| (self.table[i].0, self.table[i].0 + self.table[i].1))
            .filter(|&(_, end)| end > self.head.len())
            .collect();
        wanted.sort_unstable();
        for (start, end) in wanted {
            match ranges.last_mut() {
                Some((_, last)) if start <= *last + READ_GAP => *last = end.max(*last),
                _ => ranges.push((start, end)),
            }
        }
        if ranges.is_empty() {
            return Ok(Payloads { parts: Vec::new() });
        }
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        let parts = ranges
            .into_iter()
            .map(|(start, end)| {
                let mut bytes = vec![0; end - start];
                file.seek(SeekFrom::Start(start as u64))?;
                file.read_exact(&mut bytes)?;
                Ok((start, bytes))
            })
            .collect::<std::io::Result<_>>()
            .map_err(|e| crate::nifti::io::io_error(&e, &self.path))?;
        Ok(Payloads { parts })
    }

    /// The payload of chunk `i`, checked against its CRC (version 2).
    fn payload<'a>(&'a self, payloads: &'a Payloads, i: usize) -> Result<&'a [u8]> {
        let (offset, len, expected) = self.table[i];
        let payload = match self.head.get(offset..offset + len) {
            Some(payload) => payload,
            None => payloads.get(offset, len),
        };
        match expected {
            Some(expected) if crc(&[payload]) != expected => {
                Err(self.chunk_error(i, "checksum mismatch (file is corrupt)"))
            }
            _ => Ok(payload),
        }
    }

    /// Decode chunk `i` to scaled values.
    fn decode_lossy<'a>(
        &self,
        payload: &[u8],
        i: usize,
        scratch: &'a mut codec::Scratch,
    ) -> Result<Decoded<'a>> {
        let (_, _, shape) = self.grid.chunk(i);
        codec::decode_lossy(payload, shape, &self.plan, self.step, scratch)
            .map_err(|e| self.chunk_error(i, &e.to_string()))
    }

    /// Decode chunk `i` to little-endian element bytes.
    fn decode_lossless(&self, payload: &[u8], i: usize) -> Result<Vec<u8>> {
        let (_, _, shape) = self.grid.chunk(i);
        let width = self.header.datatype.byte_size();
        let len = shape.iter().product::<usize>() * width;
        codec::decode_lossless(payload, len, width, shape[0])
            .map_err(|e| self.chunk_error(i, &e.to_string()))
    }
}

/// Load a `.jvol` file (also available through [`crate::load`]).
pub fn load<P: AsRef<Path>>(path: P) -> Result<NiftiImage> {
    Reader::open(path)?.image()
}

#[cfg(test)]
mod tests;
