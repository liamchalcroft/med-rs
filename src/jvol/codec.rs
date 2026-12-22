//! Chunk encoders and decoders.
//!
//! Every chunk payload starts with a one-byte kind:
//!
//! | kind | payload after the kind byte                                           |
//! |------|-----------------------------------------------------------------------|
//! | 0    | constant: one stored element (lossless) or one `f32` (lossy)          |
//! | 1    | lossless, no filter: zstd frame of the element bytes                  |
//! | 2    | lossless, byte shuffle: zstd frame                                    |
//! | 3    | lossless, delta along x then byte shuffle: zstd frame                 |
//! | 4    | lossy wavelet, version 1 (read only): `min: f32`, `max: f32`,         |
//! |      | `width: u8`, `coef_len: u32`, coefficient zstd frame, then the        |
//! |      | background-mask zstd frame                                            |
//! | 5    | lossy wavelet, version 2: `min: f32`, `max: f32`, `flags: u8` (bit 0: |
//! |      | an exact-voxel mask is present), then one range-coded stream holding  |
//! |      | the mask (if present) and the quantized coefficients                  |
//!
//! Element bytes are little-endian in Fortran order within the chunk. The
//! delta filter subtracts the previous element along x, treating each element
//! as an unsigned integer of its width (wrapping), which is lossless for every
//! datatype. Every zstd frame carries a content checksum.

use super::coefcoder::{self, Models};
use super::rangecoder::{Decoder, Encoder};
use super::wavelet;
use crate::error::{Error, Result};

const KIND_CONSTANT: u8 = 0;
const KIND_PLAIN: u8 = 1;
const KIND_SHUFFLE: u8 = 2;
const KIND_DELTA_SHUFFLE: u8 = 3;
const KIND_WAVELET: u8 = 4;
const KIND_WAVELET_V2: u8 = 5;

fn corrupt(what: &str) -> Error {
    Error::InvalidFileFormat(format!("corrupt .jvol chunk: {what}"))
}

fn zstd_compress(data: &[u8], level: i32) -> Result<Vec<u8>> {
    let mut c = zstd::bulk::Compressor::new(level)?;
    c.include_checksum(true)?;
    c.include_contentsize(true)?;
    Ok(c.compress(data)?)
}

/// Decompress a frame that must hold exactly `len` bytes.
fn zstd_decompress(frame: &[u8], len: usize) -> Result<Vec<u8>> {
    let out = zstd::bulk::decompress(frame, len).map_err(|e| corrupt(&e.to_string()))?;
    if out.len() == len {
        Ok(out)
    } else {
        Err(corrupt("decompressed size mismatch"))
    }
}

/// Transpose `[element][byte]` into `[byte][element]`.
fn shuffle(data: &[u8], width: usize) -> Vec<u8> {
    fn run<const W: usize>(data: &[u8]) -> Vec<u8> {
        let n = data.len() / W;
        let mut out = vec![0u8; data.len()];
        for (i, element) in data.chunks_exact(W).enumerate() {
            for b in 0..W {
                out[b * n + i] = element[b];
            }
        }
        out
    }
    match width {
        2 => run::<2>(data),
        4 => run::<4>(data),
        8 => run::<8>(data),
        _ => data.to_vec(),
    }
}

fn unshuffle(data: &[u8], width: usize) -> Vec<u8> {
    fn run<const W: usize>(data: &[u8]) -> Vec<u8> {
        let n = data.len() / W;
        let mut out = vec![0u8; data.len()];
        for (i, element) in out.chunks_exact_mut(W).enumerate() {
            for b in 0..W {
                element[b] = data[b * n + i];
            }
        }
        out
    }
    match width {
        2 => run::<2>(data),
        4 => run::<4>(data),
        8 => run::<8>(data),
        _ => data.to_vec(),
    }
}

fn read_uint(bytes: &[u8]) -> u64 {
    let mut v = [0u8; 8];
    v[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(v)
}

/// Apply `f(previous, current) -> new` along each row of `row` elements,
/// treating elements as little-endian unsigned integers of their width.
macro_rules! delta_rows {
    ($data:expr, $width:expr, $row:expr, |$prev:ident, $cur:ident| $update:expr, $next_prev:expr) => {
        match $width {
            1 => delta_rows!(@ u8, $data, $row, |$prev, $cur| $update, $next_prev),
            2 => delta_rows!(@ u16, $data, $row, |$prev, $cur| $update, $next_prev),
            4 => delta_rows!(@ u32, $data, $row, |$prev, $cur| $update, $next_prev),
            _ => delta_rows!(@ u64, $data, $row, |$prev, $cur| $update, $next_prev),
        }
    };
    (@ $t:ty, $data:expr, $row:expr, |$prev:ident, $cur:ident| $update:expr, $next_prev:expr) => {{
        const W: usize = std::mem::size_of::<$t>();
        for r in $data.chunks_exact_mut($row * W) {
            let mut $prev: $t = 0;
            for e in r.chunks_exact_mut(W) {
                let $cur = <$t>::from_le_bytes(e.try_into().unwrap_or([0; W]));
                let new: $t = $update;
                e.copy_from_slice(&new.to_le_bytes());
                $prev = $next_prev(new, $cur);
            }
        }
    }};
}

/// Replace each element with its difference from the previous one along x.
fn delta_encode(data: &mut [u8], width: usize, row: usize) {
    delta_rows!(
        data,
        width,
        row,
        |prev, cur| cur.wrapping_sub(prev),
        |_new, cur| cur
    );
}

fn delta_decode(data: &mut [u8], width: usize, row: usize) {
    delta_rows!(
        data,
        width,
        row,
        |prev, cur| prev.wrapping_add(cur),
        |new, _cur| new
    );
}

fn is_constant(data: &[u8], width: usize) -> bool {
    let first = &data[..width];
    data.chunks_exact(width).all(|e| e == first)
}

/// Encode little-endian element bytes of a chunk whose rows along x have
/// `row` elements, keeping the smallest of the candidate filters.
pub(super) fn encode_lossless(
    data: &[u8],
    width: usize,
    row: usize,
    level: i32,
) -> Result<Vec<u8>> {
    if is_constant(data, width) {
        let mut out = vec![KIND_CONSTANT];
        out.extend_from_slice(&data[..width]);
        return Ok(out);
    }
    let mut best = vec![KIND_PLAIN];
    best.extend(zstd_compress(data, level)?);
    if width > 1 {
        let mut candidate = vec![KIND_SHUFFLE];
        candidate.extend(zstd_compress(&shuffle(data, width), level)?);
        if candidate.len() < best.len() {
            best = candidate;
        }
    }
    let mut delta = data.to_vec();
    delta_encode(&mut delta, width, row);
    let mut candidate = vec![KIND_DELTA_SHUFFLE];
    candidate.extend(zstd_compress(&shuffle(&delta, width), level)?);
    if candidate.len() < best.len() {
        best = candidate;
    }
    Ok(best)
}

/// Decode a lossless chunk of `len` bytes.
pub(super) fn decode_lossless(
    payload: &[u8],
    len: usize,
    width: usize,
    row: usize,
) -> Result<Vec<u8>> {
    let (&kind, body) = payload
        .split_first()
        .ok_or_else(|| corrupt("empty payload"))?;
    match kind {
        KIND_CONSTANT => {
            if body.len() != width {
                return Err(corrupt("bad constant"));
            }
            Ok(body.repeat(len / width))
        }
        KIND_PLAIN => zstd_decompress(body, len),
        KIND_SHUFFLE => Ok(unshuffle(&zstd_decompress(body, len)?, width)),
        KIND_DELTA_SHUFFLE => {
            let mut data = unshuffle(&zstd_decompress(body, len)?, width);
            delta_decode(&mut data, width, row);
            Ok(data)
        }
        _ => Err(corrupt(&format!("unknown lossless kind {kind}"))),
    }
}

/// Which voxels a version-2 lossy chunk restores exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mask {
    None,
    Minimum,
    Plateau,
}

/// How many times the plateau mask is eroded, then dilated.
const PLATEAU_RADIUS: usize = 2;

/// Voxels of `at_min` that survive a morphological opening (erosion then
/// dilation, `PLATEAU_RADIUS` steps of the 6-neighbourhood each): the regions
/// of minimum-valued voxels at least `2 * PLATEAU_RADIUS + 1` voxels thick,
/// without the minimum-valued voxels scattered through noise, which can be
/// half of a raw scan's background and cost more to record than they are
/// worth. Voxels outside the chunk count as minimum-valued, so a region that
/// continues into the next chunk is kept up to the chunk face.
fn plateau(at_min: &[bool], shape: [usize; 3]) -> Vec<bool> {
    let strides = [1, shape[0], shape[0] * shape[1]];
    // `out[i] = f(from[i], neighbours of i in from)`, where `f` folds with
    // `and` (erosion) or `or` (dilation).
    let step = |from: &[bool], erode: bool| -> Vec<bool> {
        (0..from.len())
            .map(|i| {
                let mut v = from[i];
                if v != erode {
                    return v;
                }
                let pos = [i % shape[0], (i / shape[0]) % shape[1], i / strides[2]];
                for a in 0..3 {
                    if pos[a] > 0 {
                        v = if erode {
                            v && from[i - strides[a]]
                        } else {
                            v || from[i - strides[a]]
                        };
                    }
                    if pos[a] + 1 < shape[a] {
                        v = if erode {
                            v && from[i + strides[a]]
                        } else {
                            v || from[i + strides[a]]
                        };
                    }
                }
                v
            })
            .collect()
    };
    let mut kept = at_min.to_vec();
    for _ in 0..PLATEAU_RADIUS {
        kept = step(&kept, true);
        if !kept.contains(&true) {
            return kept;
        }
    }
    for _ in 0..PLATEAU_RADIUS {
        kept = step(&kept, false);
        for (k, &m) in kept.iter_mut().zip(at_min) {
            *k &= m;
        }
    }
    kept
}

/// Reusable buffers for lossy chunks.
#[derive(Default)]
pub(super) struct Scratch {
    /// The block: coefficients while decoding, then voxels.
    block: Vec<f32>,
    exact: Vec<bool>,
    coder: coefcoder::Scratch,
    wavelet: wavelet::Scratch,
}

/// Run `$name(args)` compiled for AVX2 and BMI where the CPU has them. The
/// arithmetic is the same (fused multiply-add is never used), so files and
/// decoded values do not depend on the CPU.
macro_rules! dispatch {
    ($name:ident($($arg:ident: $t:ty),* $(,)?) -> $ret:ty) => {{
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
            #[allow(unsafe_code, clippy::too_many_arguments)]
            unsafe fn wide($($arg: $t),*) -> $ret {
                $name($($arg),*)
            }
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("bmi1")
                && is_x86_feature_detected!("bmi2")
                && is_x86_feature_detected!("lzcnt")
            {
                // SAFETY: the CPU has every feature `wide` is compiled for.
                #[allow(unsafe_code)]
                return unsafe { wide($($arg),*) };
            }
        }
        $name($($arg),*)
    }};
}

/// Encode a version-2 lossy chunk of finite values.
pub(super) fn encode_lossy(
    values: &[f32],
    shape: [usize; 3],
    plan: &wavelet::Plan,
    step: f32,
    mask: Mask,
    scratch: &mut Scratch,
) -> Vec<u8> {
    dispatch!(encode_block(
        values: &[f32],
        shape: [usize; 3],
        plan: &wavelet::Plan,
        step: f32,
        mask: Mask,
        scratch: &mut Scratch,
    ) -> Vec<u8>)
}

#[inline(always)]
fn encode_block(
    values: &[f32],
    shape: [usize; 3],
    plan: &wavelet::Plan,
    step: f32,
    mask: Mask,
    scratch: &mut Scratch,
) -> Vec<u8> {
    let (min, max) = values
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    if min == max {
        let mut out = vec![KIND_CONSTANT];
        out.extend_from_slice(&min.to_le_bytes());
        return out;
    }
    let exact: Option<Vec<bool>> = match mask {
        Mask::None => None,
        Mask::Minimum => Some(values.iter().map(|&v| v == min).collect()),
        Mask::Plateau => {
            let at_min: Vec<bool> = values.iter().map(|&v| v == min).collect();
            Some(plateau(&at_min, shape))
        }
    }
    .filter(|m| m.contains(&true));
    let coef = &mut scratch.block;
    coef.clear();
    coef.extend_from_slice(values);
    wavelet::forward(coef, shape, plan, &mut scratch.wavelet);
    let mut enc = Encoder::new();
    let mut models = Models::new();
    if let Some(exact) = &exact {
        coefcoder::encode_mask(&mut enc, &mut models, exact, shape);
    }
    coefcoder::encode(
        &mut enc,
        &mut models,
        coef,
        shape,
        &wavelet::bands(shape, plan),
        step,
        &mut scratch.coder,
    );
    let stream = enc.finish();
    let mut out = Vec::with_capacity(10 + stream.len());
    out.push(KIND_WAVELET_V2);
    out.extend_from_slice(&min.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
    out.push(u8::from(exact.is_some()));
    out.extend(stream);
    out
}

/// Decode the range-coded stream of a version-2 chunk into `scratch.block`.
/// `None` if it is not a valid encoding.
#[inline(always)]
fn decode_block(
    stream: &[u8],
    masked: bool,
    (min, max): (f32, f32),
    shape: [usize; 3],
    plan: &wavelet::Plan,
    step: f32,
    scratch: &mut Scratch,
) -> Option<()> {
    let Scratch {
        block,
        exact,
        coder,
        wavelet,
    } = scratch;
    let mut dec = Decoder::new(stream);
    let mut models = Models::new();
    if masked {
        coefcoder::decode_mask(&mut dec, &mut models, shape, exact);
    }
    block.clear();
    block.resize(shape.iter().product(), 0.0);
    let bands = wavelet::bands(shape, plan);
    coefcoder::decode(&mut dec, &mut models, block, shape, &bands, step, coder)?;
    if dec.overran() {
        return None;
    }
    wavelet::inverse(block, shape, plan, wavelet);
    if masked {
        for (v, &e) in block.iter_mut().zip(&*exact) {
            let clamped = v.clamp(min, max);
            *v = if e { min } else { clamped };
        }
    } else {
        for v in block {
            *v = v.clamp(min, max);
        }
    }
    Some(())
}

fn decode_block_dispatched(
    stream: &[u8],
    masked: bool,
    range: (f32, f32),
    shape: [usize; 3],
    plan: &wavelet::Plan,
    step: f32,
    scratch: &mut Scratch,
) -> Option<()> {
    dispatch!(decode_block(
        stream: &[u8],
        masked: bool,
        range: (f32, f32),
        shape: [usize; 3],
        plan: &wavelet::Plan,
        step: f32,
        scratch: &mut Scratch,
    ) -> Option<()>)
}

/// A decoded lossy chunk.
pub(super) enum Decoded<'a> {
    Constant(f32),
    Values(&'a [f32]),
}

/// Decode a lossy chunk of `shape` voxels (either format version; the plan
/// says how the block was decomposed).
pub(super) fn decode_lossy<'a>(
    payload: &[u8],
    shape: [usize; 3],
    plan: &wavelet::Plan,
    step: f32,
    scratch: &'a mut Scratch,
) -> Result<Decoded<'a>> {
    let n: usize = shape.iter().product();
    let (&kind, body) = payload
        .split_first()
        .ok_or_else(|| corrupt("empty payload"))?;
    let f = |o: usize| f32::from_le_bytes([body[o], body[o + 1], body[o + 2], body[o + 3]]);
    match kind {
        KIND_CONSTANT => {
            let bytes: [u8; 4] = body.try_into().map_err(|_| corrupt("bad constant"))?;
            Ok(Decoded::Constant(f32::from_le_bytes(bytes)))
        }
        KIND_WAVELET => {
            if body.len() < 13 {
                return Err(corrupt("truncated header"));
            }
            let (min, max) = (f(0), f(4));
            let width = usize::from(body[8]);
            let valid = [1, 2, 4].contains(&width) && min <= max;
            if !valid {
                return Err(corrupt("bad parameters"));
            }
            let coef_len = u32::from_le_bytes([body[9], body[10], body[11], body[12]]) as usize;
            let frames = &body[13..];
            if coef_len > frames.len() {
                return Err(corrupt("truncated coefficients"));
            }
            let packed = unshuffle(&zstd_decompress(&frames[..coef_len], n * width)?, width);
            let mask = zstd_decompress(&frames[coef_len..], n.div_ceil(8))?;
            let order = wavelet::subband_order(shape, plan);
            let coef = &mut scratch.block;
            coef.clear();
            coef.resize(n, 0.0);
            for (b, &i) in packed.chunks_exact(width).zip(&order) {
                let z = read_uint(b) as u32;
                let v = ((z >> 1) as i32) ^ -((z & 1) as i32);
                // Reconstruct at the middle of the quantization bin.
                if v != 0 {
                    coef[i as usize] = (v as f32 + 0.5 * v.signum() as f32) * step;
                }
            }
            wavelet::inverse(coef, shape, plan, &mut scratch.wavelet);
            for (i, c) in coef.iter_mut().enumerate() {
                *c = if mask[i / 8] >> (i % 8) & 1 == 1 {
                    min
                } else {
                    c.clamp(min, max)
                };
            }
            Ok(Decoded::Values(coef))
        }
        KIND_WAVELET_V2 => {
            if body.len() < 9 {
                return Err(corrupt("truncated header"));
            }
            let (min, max) = (f(0), f(4));
            let flags = body[8];
            if min.is_nan() || max.is_nan() || min > max || flags > 1 {
                return Err(corrupt("bad parameters"));
            }
            decode_block_dispatched(
                &body[9..],
                flags == 1,
                (min, max),
                shape,
                plan,
                step,
                scratch,
            )
            .ok_or_else(|| corrupt("invalid coefficient stream"))?;
            Ok(Decoded::Values(&scratch.block))
        }
        _ => Err(corrupt(&format!("unknown lossy kind {kind}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decoded(payload: &[u8], shape: [usize; 3], plan: &wavelet::Plan, step: f32) -> Vec<f32> {
        match decode_lossy(payload, shape, plan, step, &mut Scratch::default()).unwrap() {
            Decoded::Constant(v) => vec![v; shape.iter().product()],
            Decoded::Values(v) => v.to_vec(),
        }
    }

    /// Files must not depend on which instructions the CPU has.
    #[test]
    fn portable_and_dispatched_paths_agree_exactly() {
        for (shape, start) in [
            ([32, 32, 32], [0; 3]),
            ([32, 27, 9], [0, 0, 2]),
            ([5, 1, 3], [0; 3]),
        ] {
            let n: usize = shape.iter().product();
            let values: Vec<f32> = (0..n)
                .map(|i| {
                    let h = (i as u32).wrapping_mul(2_654_435_761) >> 20;
                    if i % shape[0] < shape[0] / 3 {
                        0.0
                    } else {
                        h as f32 * 0.37 + (i % 91) as f32
                    }
                })
                .collect();
            let plan = wavelet::Plan::v2(3, start);
            // One scratch for everything: leftovers must not matter either.
            let mut scratch = Scratch::default();
            for step in [0.3, 40.0] {
                let a = encode_lossy(&values, shape, &plan, step, Mask::Plateau, &mut scratch);
                let b = encode_block(&values, shape, &plan, step, Mask::Plateau, &mut scratch);
                assert_eq!(a, b);
                let wide = decoded(&a, shape, &plan, step);
                let f = |o: usize| f32::from_le_bytes([a[o], a[o + 1], a[o + 2], a[o + 3]]);
                let range = (f(1), f(5));
                decode_block(&a[10..], a[9] == 1, range, shape, &plan, step, &mut scratch).unwrap();
                assert!(wide
                    .iter()
                    .zip(&scratch.block)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn lossless_roundtrip_every_width_and_filter() {
        for width in [1, 2, 4, 8] {
            let row = 7;
            let n = row * 5 * 3;
            let data: Vec<u8> = (0..n * width).map(|i| ((i * 131) % 251) as u8).collect();
            let enc = encode_lossless(&data, width, row, 3).unwrap();
            assert_eq!(decode_lossless(&enc, data.len(), width, row).unwrap(), data);
            let smooth: Vec<u8> = (0..n as u64)
                .flat_map(|i| (1000 + 3 * i).to_le_bytes()[..width].to_vec())
                .collect();
            let enc = encode_lossless(&smooth, width, row, 3).unwrap();
            assert_eq!(
                decode_lossless(&enc, smooth.len(), width, row).unwrap(),
                smooth
            );
        }
        let constant = vec![9u8; 64];
        let enc = encode_lossless(&constant, 2, 4, 3).unwrap();
        assert_eq!(enc.len(), 3);
        assert_eq!(decode_lossless(&enc, 64, 2, 4).unwrap(), constant);
    }

    #[test]
    fn corrupt_payloads_are_errors() {
        let data: Vec<u8> = (0..400).map(|i| (i % 7) as u8).collect();
        let enc = encode_lossless(&data, 4, 10, 3).unwrap();
        for i in [1, enc.len() / 2, enc.len() - 1] {
            let mut bad = enc.clone();
            bad[i] ^= 0x55;
            assert!(
                decode_lossless(&bad, data.len(), 4, 10).is_err(),
                "flip at {i}"
            );
        }
        assert!(decode_lossless(&[], 4, 4, 1).is_err());
        assert!(decode_lossless(&[9], 4, 4, 1).is_err());
        let scratch = &mut Scratch::default();
        assert!(decode_lossy(&[4, 0, 0], [2, 2, 2], &wavelet::Plan::v1(1), 1.0, scratch).is_err());
        assert!(decode_lossy(
            &[5, 0, 0],
            [2, 2, 2],
            &wavelet::Plan::v2(1, [0; 3]),
            1.0,
            scratch
        )
        .is_err());
    }

    #[test]
    fn lossy_error_bounded_range_clamped_and_background_exact() {
        let shape = [24, 20, 16];
        let n: usize = shape.iter().product();
        let values: Vec<f32> = (0..n)
            .map(|i| {
                let (x, y, z) = (i % 24, (i / 24) % 20, i / 480);
                if x < 4 {
                    0.0
                } else {
                    100.0 + 20.0 * ((x as f32) * 0.3).sin() + y as f32 + 0.5 * z as f32
                }
            })
            .collect();
        let step = 0.5;
        let plan = wavelet::Plan::v2(3, [0; 3]);
        let enc = encode_lossy(
            &values,
            shape,
            &plan,
            step,
            Mask::Plateau,
            &mut Scratch::default(),
        );
        let dec = decoded(&enc, shape, &plan, step);
        let rmse = (values
            .iter()
            .zip(&dec)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / n as f32)
            .sqrt();
        assert!(rmse < step, "{rmse}");
        let hi = values.iter().copied().fold(0.0, f32::max);
        assert!(dec.iter().all(|v| (0.0..=hi).contains(v)));
        for (a, b) in values.iter().zip(&dec) {
            if *a == 0.0 {
                assert_eq!(*b, 0.0);
            }
        }
        assert!(enc.len() < n);
    }

    #[test]
    fn plateau_keeps_solid_background_and_drops_isolated_minima() {
        let shape = [12, 10, 8];
        let n: usize = shape.iter().product();
        let at_min: Vec<bool> = (0..n)
            .map(|i| i % 12 < 5 || (i % 12 == 9 && (i / 12) % 10 == 4))
            .collect();
        let kept = plateau(&at_min, shape);
        for (i, &k) in kept.iter().enumerate() {
            assert_eq!(k, i % 12 < 5, "voxel {i}");
        }
    }

    #[test]
    fn mask_policies_trade_exact_background_for_size() {
        let shape = [32, 32, 32];
        let n: usize = shape.iter().product();
        // Background of zeros with scattered noise, next to a textured region.
        let values: Vec<f32> = (0..n)
            .map(|i| {
                let h = (i as u32).wrapping_mul(2_654_435_761) >> 16;
                if i % 32 < 12 {
                    if h % 3 == 0 {
                        (h % 5) as f32
                    } else {
                        0.0
                    }
                } else {
                    200.0 + (h % 50) as f32
                }
            })
            .collect();
        let plan = wavelet::Plan::v2(3, [0; 3]);
        let sizes: Vec<usize> = [Mask::None, Mask::Plateau, Mask::Minimum]
            .iter()
            .map(|&m| {
                let enc = encode_lossy(&values, shape, &plan, 2.0, m, &mut Scratch::default());
                let dec = decoded(&enc, shape, &plan, 2.0);
                if m == Mask::Minimum {
                    assert!(values.iter().zip(&dec).all(|(a, b)| *a != 0.0 || *b == 0.0));
                }
                enc.len()
            })
            .collect();
        assert!(sizes[0] <= sizes[1] && sizes[1] < sizes[2], "{sizes:?}");
    }
}
