//! Entropy coding of quantized wavelet coefficients and background masks for
//! version-2 lossy chunks.
//!
//! Coefficients are visited subband by subband (see [`wavelet::bands`]), in
//! Fortran order within a band, and written with the adaptive binary range
//! coder. What makes this smaller than a general-purpose compressor is the
//! modelling: a coefficient is likely to be zero where its already-coded
//! neighbours in the same band are zero, and large where they are large, so
//! each decision is coded with a probability chosen by the magnitudes of the
//! neighbours before it along x, y, and z.
//!
//! * Detail bands use a dead-zone quantizer (`trunc(c / step)`, reconstructed
//!   at the middle of the bin). Each row along x starts with one decision,
//!   "anything nonzero in this row?", which lets the many all-zero rows be
//!   skipped. In the other rows each coefficient is a "nonzero?" decision,
//!   then "magnitude > 1?", "magnitude > 2?", an Exp-Golomb code for the
//!   rest, and a sign bit.
//! * The approximation band uses a rounding quantizer (`round(c / step)`,
//!   reconstructed at the bin centre) and codes each value as its difference
//!   from the mean of the neighbours before it.

use super::rangecoder::{Bit, Decoder, Encoder};
use super::wavelet::Band;

/// Exp-Golomb prefixes longer than this share the last context.
const PREFIX_CONTEXTS: usize = 20;
/// Neighbour magnitudes are clipped to this before they are summed.
const CLIP: u8 = 3;
/// Classes of the summed magnitudes of the three nearest coded neighbours.
const NEAR_CLASS: [u8; 3 * CLIP as usize + 1] = [0, 1, 2, 3, 4, 4, 5, 5, 5, 5];
const NEAR_CLASSES: usize = 6;
/// Classes of the summed magnitudes of the four diagonal coded neighbours.
const FAR_CLASSES: usize = 3;
const NEIGHBOUR_CONTEXTS: usize = NEAR_CLASSES * FAR_CLASSES;

/// Adaptive contexts for one chunk. Every chunk starts from fresh contexts so
/// that chunks decode independently.
pub(super) struct Models {
    significant: [Bit; NEIGHBOUR_CONTEXTS],
    above_one: [Bit; NEAR_CLASSES],
    above_two: [Bit; NEAR_CLASSES],
    tail: [Bit; PREFIX_CONTEXTS],
    residual_nonzero: [Bit; 3],
    residual_tail: [Bit; PREFIX_CONTEXTS],
    row: [Bit; 4],
    mask: [Bit; 8],
}

impl Models {
    pub(super) fn new() -> Self {
        Self {
            significant: [Bit::default(); NEIGHBOUR_CONTEXTS],
            above_one: [Bit::default(); NEAR_CLASSES],
            above_two: [Bit::default(); NEAR_CLASSES],
            tail: [Bit::default(); PREFIX_CONTEXTS],
            residual_nonzero: [Bit::default(); 3],
            residual_tail: [Bit::default(); PREFIX_CONTEXTS],
            row: [Bit::default(); 4],
            mask: [Bit::default(); 8],
        }
    }
}

/// Exp-Golomb code of `value`: the bit length of `value + 1` in unary (each
/// position with its own context), then its bits below the leading one.
#[inline]
fn put_tail(enc: &mut Encoder, ctx: &mut [Bit; PREFIX_CONTEXTS], value: u32) {
    let w = u64::from(value) + 1;
    let bits = w.ilog2();
    for i in 0..bits {
        enc.bit(&mut ctx[(i as usize).min(PREFIX_CONTEXTS - 1)], true);
    }
    enc.bit(&mut ctx[(bits as usize).min(PREFIX_CONTEXTS - 1)], false);
    enc.raw((w - (1 << bits)) as u32, bits);
}

/// Inverse of [`put_tail`]. `None` if the stream is not a valid code.
#[inline]
fn get_tail(dec: &mut Decoder, ctx: &mut [Bit; PREFIX_CONTEXTS]) -> Option<u32> {
    let mut bits = 0u32;
    while dec.bit(&mut ctx[(bits as usize).min(PREFIX_CONTEXTS - 1)]) {
        bits += 1;
        if bits > 32 {
            return None;
        }
    }
    let w = (1u64 << bits) + u64::from(dec.raw(bits));
    u32::try_from(w - 1).ok()
}

/// Strides of a block along y and z.
struct Rows {
    sx: usize,
    sxy: usize,
}

/// Contexts for the coefficient at `i` from the clipped magnitudes already
/// coded in its band: the class of the three nearest (before it along x, y,
/// and z), and that class combined with the class of the four beside those
/// in the rows before this one along y and z. `first`/`last` say whether `i`
/// starts/ends its row; `up`/`back` whether the row before this one along
/// y/z exists and holds anything but zeros.
#[inline]
fn contexts(
    mag: &[u8],
    i: usize,
    left: u8,
    (first, last): (bool, bool),
    (up, back): (bool, bool),
    rows: &Rows,
) -> (usize, usize) {
    let mut near = left;
    let mut far = 0u8;
    if up {
        let j = i - rows.sx;
        near += mag[j];
        if !first {
            far += mag[j - 1];
        }
        if !last {
            far += mag[j + 1];
        }
    }
    if back {
        let j = i - rows.sxy;
        near += mag[j];
        if !first {
            far += mag[j - 1];
        }
        if !last {
            far += mag[j + 1];
        }
    }
    let near = usize::from(NEAR_CLASS[usize::from(near)]);
    let far = match far {
        0 => 0,
        1..=2 => 1,
        _ => 2,
    };
    (near, near * FAR_CLASSES + far)
}

/// Which rows of a band hold a nonzero coefficient, and the context this
/// gives the next row: bit 0 if the row before it along y does, bit 1 if the
/// row before it along z does.
struct RowFlags {
    nonzero: Vec<bool>,
    height: usize,
}

impl RowFlags {
    fn new(band: &Band) -> Self {
        let height = band.hi[1] - band.lo[1];
        Self {
            nonzero: vec![false; height * (band.hi[2] - band.lo[2])],
            height,
        }
    }

    #[inline]
    fn before(&self, row: usize) -> (bool, bool) {
        (
            row % self.height != 0 && self.nonzero[row - 1],
            row >= self.height && self.nonzero[row - self.height],
        )
    }
}

/// Quantize and encode the transformed block `coef` of `shape`.
pub(super) fn encode(
    enc: &mut Encoder,
    models: &mut Models,
    coef: &[f32],
    shape: [usize; 3],
    bands: &[Band],
    step: f32,
) {
    let inv = 1.0 / step;
    let rows = Rows {
        sx: shape[0],
        sxy: shape[0] * shape[1],
    };
    // Clipped magnitudes (detail bands) of everything coded so far.
    let mut mag = vec![0u8; coef.len()];
    // Quantized values of the approximation band.
    let mut approx = vec![0i32; coef.len()];
    let mut quantized = vec![0i32; shape[0]];
    for band in bands {
        let width = band.hi[0] - band.lo[0];
        if width == 0 {
            continue;
        }
        let mut flags = RowFlags::new(band);
        let mut row = 0;
        for z in band.lo[2]..band.hi[2] {
            for y in band.lo[1]..band.hi[1] {
                let start = band.lo[0] + rows.sx * y + rows.sxy * z;
                if band.approximation {
                    let (up, back) = (y > band.lo[1], z > band.lo[2]);
                    let mut previous = 0usize;
                    for i in start..start + width {
                        let v = (coef[i] * inv).round() as i32;
                        approx[i] = v;
                        let r = v.wrapping_sub(predict(&approx, i, i > start, up, back, &rows));
                        enc.bit(&mut models.residual_nonzero[previous], r != 0);
                        if r != 0 {
                            put_tail(enc, &mut models.residual_tail, r.unsigned_abs() - 1);
                            enc.raw(u32::from(r < 0), 1);
                        }
                        previous = (r.unsigned_abs().min(2)) as usize;
                    }
                    continue;
                }
                let q = &mut quantized[..width];
                let mut any = false;
                for (q, &c) in q.iter_mut().zip(&coef[start..start + width]) {
                    *q = (c * inv).trunc() as i32;
                    any |= *q != 0;
                }
                let (up, back) = flags.before(row);
                enc.bit(
                    &mut models.row[usize::from(up) + 2 * usize::from(back)],
                    any,
                );
                flags.nonzero[row] = any;
                row += 1;
                if !any {
                    continue;
                }
                let mut left = 0u8;
                for (k, &v) in q.iter().enumerate() {
                    let i = start + k;
                    let m = v.unsigned_abs();
                    let edges = (k == 0, k + 1 == width);
                    let (near, ctx) = contexts(&mag, i, left, edges, (up, back), &rows);
                    enc.bit(&mut models.significant[ctx], m != 0);
                    if m != 0 {
                        enc.bit(&mut models.above_one[near], m > 1);
                        if m > 1 {
                            enc.bit(&mut models.above_two[near], m > 2);
                            if m > 2 {
                                put_tail(enc, &mut models.tail, m - 3);
                            }
                        }
                        enc.raw(u32::from(v < 0), 1);
                    }
                    left = m.min(u32::from(CLIP)) as u8;
                    mag[i] = left;
                }
            }
        }
    }
}

/// Mean of the approximation values before `i` along each axis.
#[inline]
fn predict(approx: &[i32], i: usize, left: bool, up: bool, back: bool, rows: &Rows) -> i32 {
    let mut sum = 0i64;
    let mut count = 0i64;
    if left {
        sum += i64::from(approx[i - 1]);
        count += 1;
    }
    if up {
        sum += i64::from(approx[i - rows.sx]);
        count += 1;
    }
    if back {
        sum += i64::from(approx[i - rows.sxy]);
        count += 1;
    }
    if count == 0 {
        0
    } else {
        sum.div_euclid(count) as i32
    }
}

/// Decode into `coef` (zero-initialised, `shape` in Fortran order) the
/// dequantized coefficients written by [`encode`]. `None` if the stream is
/// not a valid encoding.
pub(super) fn decode(
    dec: &mut Decoder,
    models: &mut Models,
    coef: &mut [f32],
    shape: [usize; 3],
    bands: &[Band],
    step: f32,
) -> Option<()> {
    let rows = Rows {
        sx: shape[0],
        sxy: shape[0] * shape[1],
    };
    let mut mag = vec![0u8; coef.len()];
    let mut approx = vec![0i32; coef.len()];
    for band in bands {
        let width = band.hi[0] - band.lo[0];
        if width == 0 {
            continue;
        }
        let mut flags = RowFlags::new(band);
        let mut row = 0;
        for z in band.lo[2]..band.hi[2] {
            for y in band.lo[1]..band.hi[1] {
                let start = band.lo[0] + rows.sx * y + rows.sxy * z;
                if band.approximation {
                    let (up, back) = (y > band.lo[1], z > band.lo[2]);
                    let mut previous = 0usize;
                    for i in start..start + width {
                        let mut r = 0i32;
                        if dec.bit(&mut models.residual_nonzero[previous]) {
                            let m = get_tail(dec, &mut models.residual_tail)?;
                            let m = i32::try_from(m).ok()?.checked_add(1)?;
                            r = if dec.raw(1) == 1 { -m } else { m };
                        }
                        let v = r.wrapping_add(predict(&approx, i, i > start, up, back, &rows));
                        approx[i] = v;
                        coef[i] = v as f32 * step;
                        previous = (r.unsigned_abs().min(2)) as usize;
                    }
                    continue;
                }
                let (up, back) = flags.before(row);
                let any = dec.bit(&mut models.row[usize::from(up) + 2 * usize::from(back)]);
                flags.nonzero[row] = any;
                row += 1;
                if !any {
                    continue;
                }
                let mut left = 0u8;
                for i in start..start + width {
                    let edges = (i == start, i + 1 == start + width);
                    let (near, ctx) = contexts(&mag, i, left, edges, (up, back), &rows);
                    let mut m = 0u32;
                    if dec.bit(&mut models.significant[ctx]) {
                        m = 1;
                        if dec.bit(&mut models.above_one[near]) {
                            m = 2;
                            if dec.bit(&mut models.above_two[near]) {
                                m = get_tail(dec, &mut models.tail)?.checked_add(3)?;
                            }
                        }
                        // Reconstruct at the middle of the quantization bin.
                        let value = (m as f32 + 0.5) * step;
                        coef[i] = if dec.raw(1) == 1 { -value } else { value };
                    }
                    left = m.min(u32::from(CLIP)) as u8;
                    mag[i] = left;
                }
            }
        }
    }
    Some(())
}

/// Encode a per-voxel mask (`true` = restore this voxel exactly). Each bit is
/// coded given the bits before it along x, y, and z, so solid regions cost
/// almost nothing.
pub(super) fn encode_mask(
    enc: &mut Encoder,
    models: &mut Models,
    mask: &[bool],
    shape: [usize; 3],
) {
    let (sx, sxy) = (shape[0], shape[0] * shape[1]);
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            let start = sx * y + sxy * z;
            let mut left = false;
            for i in start..start + sx {
                let ctx = usize::from(left)
                    + 2 * usize::from(y > 0 && mask[i - sx])
                    + 4 * usize::from(z > 0 && mask[i - sxy]);
                left = mask[i];
                enc.bit(&mut models.mask[ctx], left);
            }
        }
    }
}

/// Inverse of [`encode_mask`].
pub(super) fn decode_mask(dec: &mut Decoder, models: &mut Models, shape: [usize; 3]) -> Vec<bool> {
    let (sx, sxy) = (shape[0], shape[0] * shape[1]);
    let mut mask = vec![false; shape.iter().product()];
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            let start = sx * y + sxy * z;
            let mut left = false;
            for i in start..start + sx {
                let ctx = usize::from(left)
                    + 2 * usize::from(y > 0 && mask[i - sx])
                    + 4 * usize::from(z > 0 && mask[i - sxy]);
                left = dec.bit(&mut models.mask[ctx]);
                mask[i] = left;
            }
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::super::wavelet::{self, Plan};
    use super::*;

    fn round_trip(coef: &[f32], shape: [usize; 3], plan: &Plan, step: f32) -> (Vec<f32>, usize) {
        let bands = wavelet::bands(shape, plan);
        let mut enc = Encoder::new();
        encode(&mut enc, &mut Models::new(), coef, shape, &bands, step);
        let stream = enc.finish();
        let mut out = vec![0f32; coef.len()];
        let mut dec = Decoder::new(&stream);
        decode(&mut dec, &mut Models::new(), &mut out, shape, &bands, step).unwrap();
        assert!(!dec.overran());
        (out, stream.len())
    }

    #[test]
    fn coefficients_round_trip_to_their_quantization_bins() {
        let step = 0.75f32;
        for (shape, plan) in [
            ([32, 32, 32], Plan::v2(3, [0; 3])),
            ([32, 20, 9], Plan::v2(3, [0, 0, 255])),
            ([5, 4, 3], Plan::v2(3, [0; 3])),
            ([1, 1, 1], Plan::v2(3, [0; 3])),
            ([17, 33, 8], Plan::v2(4, [0, 1, 2])),
        ] {
            let n: usize = shape.iter().product();
            // Mostly small values with occasional large ones of either sign.
            let coef: Vec<f32> = (0..n)
                .map(|i| {
                    let h = (i as u32).wrapping_mul(2_654_435_761) >> 8;
                    let small = (h % 400) as f32 * 0.01 - 2.0;
                    match h % 97 {
                        0 => small * 5000.0,
                        1..=5 => small * 40.0,
                        _ => small * 0.6,
                    }
                })
                .collect();
            let (out, _) = round_trip(&coef, shape, &plan, step);
            let bands = wavelet::bands(shape, &plan);
            let mut seen = 0;
            for band in &bands {
                for z in band.lo[2]..band.hi[2] {
                    for y in band.lo[1]..band.hi[1] {
                        for x in band.lo[0]..band.hi[0] {
                            let i = x + shape[0] * (y + shape[1] * z);
                            let bound = if band.approximation { 0.5 } else { 1.0 };
                            assert!(
                                (coef[i] - out[i]).abs() <= step * bound * 1.0001,
                                "{shape:?} {i}: {} vs {}",
                                coef[i],
                                out[i]
                            );
                            seen += 1;
                        }
                    }
                }
            }
            assert_eq!(seen, n);
        }
    }

    #[test]
    fn sparse_coefficients_code_far_below_one_bit_each() {
        let shape = [32, 32, 32];
        let n = 32 * 32 * 32;
        let coef: Vec<f32> = (0..n)
            .map(|i| if i % 211 == 0 { 3.0 } else { 0.1 })
            .collect();
        let (_, len) = round_trip(&coef, shape, &Plan::v2(3, [0; 3]), 1.0);
        assert!(len * 8 < n / 8, "{len} bytes");
    }

    #[test]
    fn masks_round_trip_and_solid_regions_are_nearly_free() {
        let shape = [20, 17, 9];
        let n: usize = shape.iter().product();
        let solid: Vec<bool> = (0..n).map(|i| i % 20 < 8).collect();
        let noisy: Vec<bool> = (0..n)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761) >> 30 == 0)
            .collect();
        for (mask, limit) in [(solid, n / 64), (noisy, n / 8)] {
            let mut enc = Encoder::new();
            encode_mask(&mut enc, &mut Models::new(), &mask, shape);
            let stream = enc.finish();
            assert!(stream.len() <= limit + 8, "{} bytes", stream.len());
            let mut dec = Decoder::new(&stream);
            assert_eq!(decode_mask(&mut dec, &mut Models::new(), shape), mask);
        }
    }

    #[test]
    fn garbage_streams_do_not_panic() {
        let shape = [16, 16, 16];
        let bands = wavelet::bands(shape, &Plan::v2(3, [0; 3]));
        for seed in 0..50u32 {
            let stream: Vec<u8> = (0..300u32)
                .map(|i| (i.wrapping_mul(seed * 2 + 1).wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect();
            let mut out = vec![0f32; 4096];
            let mut dec = Decoder::new(&stream);
            let _ = decode(&mut dec, &mut Models::new(), &mut out, shape, &bands, 1.0);
        }
    }
}
