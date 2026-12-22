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
/// Classes of both, rounded up to a power of two so that an index masked to
/// this size needs no bounds check.
const NEIGHBOUR_CONTEXTS: usize = 32;
/// The context for a "nonzero?" decision, by the clipped magnitude of the
/// coefficient to the left and the key that [`Neighbours`] gives for the
/// rows before.
const SIGNIFICANT: [[u8; NEIGHBOUR_CONTEXTS]; CLIP as usize + 1] = {
    let mut table = [[0; NEIGHBOUR_CONTEXTS]; CLIP as usize + 1];
    let mut left = 0;
    while left <= CLIP as usize {
        let mut key = 0;
        while key < NEIGHBOUR_CONTEXTS {
            let (near, far) = (key & 7, key >> 3);
            if near <= 2 * CLIP as usize && far < FAR_CLASSES {
                table[left][key] = NEAR_CLASS[left + near] * FAR_CLASSES as u8 + far as u8;
            }
            key += 1;
        }
        left += 1;
    }
    table
};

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
#[inline(always)]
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
#[inline(always)]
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

/// Clipped magnitudes of the coefficients of a band that later ones depend
/// on: for each row, those last coded there (in this z plane for the rows
/// before the current one, in the plane before for the others).
#[derive(Default)]
struct Neighbours {
    /// Rows of `width` with a zero on either side.
    rows: Vec<u8>,
    width: usize,
    /// Whether each row holds anything but zeros.
    nonzero: Vec<bool>,
    /// Per coefficient of the current row, what the rows before it say: the
    /// sum over the two nearest (before it along y and z) in the low three
    /// bits, and above them the class of the sum over the four beside those.
    keys: Vec<u8>,
}

impl Neighbours {
    #[inline(always)]
    fn start(&mut self, width: usize, height: usize) {
        self.width = width;
        self.rows.clear();
        self.rows.resize((width + 2) * height, 0);
        self.nonzero.clear();
        self.nonzero.resize(height, false);
        self.keys.resize(width, 0);
    }

    /// Context of the "anything nonzero in this row?" decision for row `y`:
    /// bit 0 if the row before it along y has something, bit 1 along z.
    #[inline(always)]
    fn row_context(&self, y: usize) -> usize {
        usize::from(y > 0 && self.nonzero[y - 1]) + 2 * usize::from(self.nonzero[y])
    }

    /// Record that row `y` is all zeros.
    #[inline(always)]
    fn skip_row(&mut self, y: usize) {
        if self.nonzero[y] {
            self.nonzero[y] = false;
            let w = self.width + 2;
            self.rows[y * w..(y + 1) * w].fill(0);
        }
    }

    /// Prepare the keys of row `y`; returns them and the magnitudes to fill.
    #[inline(always)]
    fn enter_row(&mut self, y: usize) -> (&[u8], &mut [u8]) {
        self.nonzero[y] = true;
        let w = self.width + 2;
        let (before, from) = self.rows.split_at_mut(y * w);
        let back = &mut from[..w];
        let keys = &mut self.keys[..self.width];
        let class = |far: u8| (u8::from(far > 0) + u8::from(far > 2)) << 3;
        if y > 0 {
            let up = &before[(y - 1) * w..];
            for (x, key) in keys.iter_mut().enumerate() {
                let far = up[x] + up[x + 2] + back[x] + back[x + 2];
                *key = (up[x + 1] + back[x + 1]) | class(far);
            }
        } else {
            for (x, key) in keys.iter_mut().enumerate() {
                *key = back[x + 1] | class(back[x] + back[x + 2]);
            }
        }
        (keys, &mut back[1..=self.width])
    }
}

/// Reusable buffers for [`encode`] and [`decode`].
#[derive(Default)]
pub(super) struct Scratch {
    neighbours: Neighbours,
    /// Quantized values of the approximation band.
    approx: Vec<i32>,
    quantized: Vec<i32>,
}

/// Quantize and encode the transformed block `coef` of `shape`.
#[inline(always)]
pub(super) fn encode(
    enc: &mut Encoder,
    models: &mut Models,
    coef: &[f32],
    shape: [usize; 3],
    bands: &[Band],
    step: f32,
    scratch: &mut Scratch,
) {
    let inv = 1.0 / step;
    let Scratch {
        neighbours,
        approx,
        quantized,
    } = scratch;
    for band in bands {
        let [width, height, depth]: [usize; 3] = std::array::from_fn(|a| band.hi[a] - band.lo[a]);
        if width == 0 {
            continue;
        }
        let first = |y: usize, z: usize| {
            band.lo[0] + shape[0] * (band.lo[1] + y + shape[1] * (band.lo[2] + z))
        };
        if band.approximation {
            approx.clear();
            approx.resize(width * height * depth, 0);
            for z in 0..depth {
                for y in 0..height {
                    let mut previous = 0usize;
                    let row = width * (y + height * z);
                    for x in 0..width {
                        let v = (coef[first(y, z) + x] * inv).round() as i32;
                        approx[row + x] = v;
                        let p = predict(approx, row + x, [x > 0, y > 0, z > 0], width, height);
                        let r = v.wrapping_sub(p);
                        enc.bit(&mut models.residual_nonzero[previous], r != 0);
                        if r != 0 {
                            put_tail(enc, &mut models.residual_tail, r.unsigned_abs() - 1);
                            enc.raw(u32::from(r < 0), 1);
                        }
                        previous = (r.unsigned_abs().min(2)) as usize;
                    }
                }
            }
            continue;
        }
        neighbours.start(width, height);
        quantized.resize(width, 0);
        for z in 0..depth {
            for y in 0..height {
                let q = &mut quantized[..width];
                let mut any = 0;
                for (q, &c) in q.iter_mut().zip(&coef[first(y, z)..][..width]) {
                    *q = (c * inv).trunc() as i32;
                    any |= *q;
                }
                let any = any != 0;
                enc.bit(&mut models.row[neighbours.row_context(y)], any);
                if !any {
                    neighbours.skip_row(y);
                    continue;
                }
                let (keys, mags) = neighbours.enter_row(y);
                let mut left = 0u8;
                for ((&v, &key), mag) in q.iter().zip(keys).zip(mags) {
                    let m = v.unsigned_abs();
                    let ctx = SIGNIFICANT[usize::from(left & CLIP)][usize::from(key & 31)];
                    enc.bit(&mut models.significant[usize::from(ctx & 31)], m != 0);
                    if m != 0 {
                        let near = usize::from(ctx) / FAR_CLASSES;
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
                    *mag = left;
                }
            }
        }
    }
}

/// Mean of the approximation values before `i` along each axis; `before`
/// says along which axes there is one.
#[inline(always)]
fn predict(approx: &[i32], i: usize, before: [bool; 3], width: usize, height: usize) -> i32 {
    let mut sum = 0i64;
    let mut count = 0i64;
    for (exists, stride) in before.into_iter().zip([1, width, width * height]) {
        if exists {
            sum += i64::from(approx[i - stride]);
            count += 1;
        }
    }
    match count {
        0 => 0,
        1 => sum as i32,
        2 => (sum >> 1) as i32,
        _ => sum.div_euclid(3) as i32,
    }
}

/// Decode into `coef` (zero-initialised, `shape` in Fortran order) the
/// dequantized coefficients written by [`encode`]. `None` if the stream is
/// not a valid encoding.
#[inline(always)]
pub(super) fn decode(
    decoder: &mut Decoder,
    models: &mut Models,
    coef: &mut [f32],
    shape: [usize; 3],
    bands: &[Band],
    step: f32,
    scratch: &mut Scratch,
) -> Option<()> {
    let Scratch {
        neighbours, approx, ..
    } = scratch;
    // A local copy lets the compiler keep the coder's state in registers.
    let mut dec = decoder.clone();
    for band in bands {
        let [width, height, depth]: [usize; 3] = std::array::from_fn(|a| band.hi[a] - band.lo[a]);
        if width == 0 {
            continue;
        }
        let first = |y: usize, z: usize| {
            band.lo[0] + shape[0] * (band.lo[1] + y + shape[1] * (band.lo[2] + z))
        };
        if band.approximation {
            approx.clear();
            approx.resize(width * height * depth, 0);
            for z in 0..depth {
                for y in 0..height {
                    let mut previous = 0usize;
                    let row = width * (y + height * z);
                    for x in 0..width {
                        let mut r = 0i32;
                        if dec.bit(&mut models.residual_nonzero[previous]) {
                            let m = get_tail(&mut dec, &mut models.residual_tail)?;
                            let m = i32::try_from(m).ok()?.checked_add(1)?;
                            r = if dec.raw(1) == 1 { -m } else { m };
                        }
                        let p = predict(approx, row + x, [x > 0, y > 0, z > 0], width, height);
                        let v = r.wrapping_add(p);
                        approx[row + x] = v;
                        coef[first(y, z) + x] = v as f32 * step;
                        previous = (r.unsigned_abs().min(2)) as usize;
                    }
                }
            }
            continue;
        }
        neighbours.start(width, height);
        for z in 0..depth {
            for y in 0..height {
                if !dec.bit(&mut models.row[neighbours.row_context(y)]) {
                    neighbours.skip_row(y);
                    continue;
                }
                let (keys, mags) = neighbours.enter_row(y);
                let out = &mut coef[first(y, z)..][..width];
                let mut left = 0u8;
                for ((c, &key), mag) in out.iter_mut().zip(keys).zip(mags) {
                    let ctx = SIGNIFICANT[usize::from(left & CLIP)][usize::from(key & 31)];
                    let mut m = 0u32;
                    if dec.bit(&mut models.significant[usize::from(ctx & 31)]) {
                        let near = usize::from(ctx) / FAR_CLASSES;
                        m = 1;
                        if dec.bit(&mut models.above_one[near]) {
                            m = 2;
                            if dec.bit(&mut models.above_two[near]) {
                                m = get_tail(&mut dec, &mut models.tail)?.checked_add(3)?;
                            }
                        }
                        // Reconstruct at the middle of the quantization bin.
                        let value = (m as f32 + 0.5) * step;
                        *c = f32::from_bits(value.to_bits() | dec.raw(1) << 31);
                    }
                    left = m.min(u32::from(CLIP)) as u8;
                    *mag = left;
                }
            }
        }
    }
    *decoder = dec;
    Some(())
}

/// Encode a per-voxel mask (`true` = restore this voxel exactly). Each bit is
/// coded given the bits before it along x, y, and z, so solid regions cost
/// almost nothing.
#[inline(always)]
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

/// Inverse of [`encode_mask`], into `mask` (resized to the block).
#[inline(always)]
pub(super) fn decode_mask(
    decoder: &mut Decoder,
    models: &mut Models,
    shape: [usize; 3],
    mask: &mut Vec<bool>,
) {
    let (sx, sxy) = (shape[0], shape[0] * shape[1]);
    mask.clear();
    mask.resize(sxy * shape[2], false);
    let mut dec = decoder.clone();
    let mut ctxs = models.mask;
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            let start = sx * y + sxy * z;
            let (before, rest) = mask.split_at_mut(start);
            let row = &mut rest[..sx];
            let mut left = false;
            for x in 0..sx {
                let up = y > 0 && before[start - sx + x];
                let back = z > 0 && before[start - sxy + x];
                let ctx = usize::from(left) + 2 * usize::from(up) + 4 * usize::from(back);
                left = dec.bit(&mut ctxs[ctx]);
                row[x] = left;
            }
        }
    }
    models.mask = ctxs;
    *decoder = dec;
}

#[cfg(test)]
mod tests {
    use super::super::wavelet::{self, Plan};
    use super::*;

    fn round_trip(coef: &[f32], shape: [usize; 3], plan: &Plan, step: f32) -> (Vec<f32>, usize) {
        let bands = wavelet::bands(shape, plan);
        let mut enc = Encoder::new();
        let mut scratch = Scratch::default();
        encode(
            &mut enc,
            &mut Models::new(),
            coef,
            shape,
            &bands,
            step,
            &mut scratch,
        );
        let stream = enc.finish();
        let mut out = vec![0f32; coef.len()];
        let mut dec = Decoder::new(&stream);
        decode(
            &mut dec,
            &mut Models::new(),
            &mut out,
            shape,
            &bands,
            step,
            &mut scratch,
        )
        .unwrap();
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
            let mut out = vec![true; 3]; // stale contents must not matter
            decode_mask(&mut dec, &mut Models::new(), shape, &mut out);
            assert_eq!(out, mask);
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
            let _ = decode(
                &mut dec,
                &mut Models::new(),
                &mut out,
                shape,
                &bands,
                1.0,
                &mut Scratch::default(),
            );
        }
    }
}
