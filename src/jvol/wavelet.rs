//! CDF 9/7 wavelet transform (the irreversible JPEG 2000 wavelet) on
//! Fortran-ordered 3D blocks, computed by lifting with whole-sample symmetric
//! boundary extension.
//!
//! A [`Plan`] says how a block is decomposed: how many levels, from which
//! level each axis takes part, and how the two halves of each 1D transform
//! are scaled. Version-1 files transform every axis at every level; version-2
//! files can hold an axis back (or leave it out) when its voxels are much
//! thicker than the others, because samples that far apart are too weakly
//! correlated for the transform to pay off at fine scales.

const ALPHA: f32 = -1.586_134_3;
const BETA: f32 = -0.052_980_12;
const GAMMA: f32 = 0.882_911_1;
const DELTA: f32 = 0.443_506_87;
/// Version-1 scaling: the low band is multiplied by this, the high band
/// divided by it.
const K_V1: f32 = 1.230_174_1;
/// Version-2 scaling. The `j`-th time an axis is transformed, its low band
/// is multiplied by `LOW_V2[j]` and its high band divided by
/// `HIGH_INV_V2[j]`. The values are ratios of the energies of the cascaded
/// reconstruction filters, chosen so that a unit coefficient in any subband
/// reconstructs to a signal of unit energy. The quantization error of every
/// subband then weighs equally in the image, which is what makes one
/// quantization step for the whole block the right choice. (The 9/7 wavelet
/// is biorthogonal, not orthogonal, so no single constant achieves this.)
const LOW_V2: [f32; DEPTHS] = [
    1.139_764,
    1.177_138_3,
    1.161_528_6,
    1.153_084_9,
    1.150_516_7,
    1.149_835_8,
    1.149_662_5,
    1.149_618_9,
];
const HIGH_INV_V2: [f32; DEPTHS] = [
    1.127_043_7,
    1.158_919_4,
    1.144_603_5,
    1.137_226_3,
    1.135_024_8,
    1.134_444_2,
    1.134_296_7,
    1.134_259_7,
];
/// Scale factors are tabulated for this many transforms of one axis; deeper
/// ones reuse the last entry, which the values have converged to.
const DEPTHS: usize = 8;

/// An axis is decomposed further only while its low band has at least this
/// many samples.
const MIN_EXTENT: usize = 8;

/// How a block is decomposed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Plan {
    /// Number of decomposition levels attempted.
    pub levels: usize,
    /// Axis `a` is transformed at level `l` only if `l >= start[a]`.
    pub start: [u8; 3],
    /// Whether subbands are scaled to unit energy (version 2) or by the
    /// version-1 constant.
    unit_energy: bool,
}

impl Plan {
    /// The version-1 decomposition: every axis at every level.
    pub(super) fn v1(levels: usize) -> Self {
        Self {
            levels,
            start: [0; 3],
            unit_energy: false,
        }
    }

    /// For an axis transformed `depth` times before: what its low band is
    /// multiplied by, and what its high band is divided by, going forward.
    fn scale(&self, depth: usize) -> (f32, f32) {
        if self.unit_energy {
            let d = depth.min(DEPTHS - 1);
            (LOW_V2[d], HIGH_INV_V2[d])
        } else {
            (K_V1, K_V1)
        }
    }

    /// The version-2 decomposition with energy-preserving scaling.
    pub(super) fn v2(levels: usize, start: [u8; 3]) -> Self {
        Self {
            levels,
            start,
            unit_energy: true,
        }
    }
}

/// For each level that transforms anything, which axes are transformed and
/// the block extent before that level. The same rule runs at encode and
/// decode time.
pub(super) fn schedule(shape: [usize; 3], plan: &Plan) -> Vec<([bool; 3], [usize; 3])> {
    let mut extent = shape;
    let mut out = Vec::new();
    for level in 0..plan.levels {
        let axes: [bool; 3] =
            std::array::from_fn(|a| extent[a] >= MIN_EXTENT && level >= usize::from(plan.start[a]));
        if !axes.contains(&true) {
            continue;
        }
        out.push((axes, extent));
        for (e, &t) in extent.iter_mut().zip(&axes) {
            if t {
                *e = e.div_ceil(2);
            }
        }
    }
    out
}

/// One subband: the half-open box `lo..hi` of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Band {
    pub lo: [usize; 3],
    pub hi: [usize; 3],
    /// Whether this is the final approximation band.
    pub approximation: bool,
}

/// The subbands of a block: the final approximation band first, then the
/// detail bands from the coarsest level to the finest.
pub(super) fn bands(shape: [usize; 3], plan: &Plan) -> Vec<Band> {
    let schedule = schedule(shape, plan);
    let mut coarsest = shape;
    for (axes, extent) in &schedule {
        for a in 0..3 {
            if axes[a] {
                coarsest[a] = extent[a].div_ceil(2);
            }
        }
    }
    let mut out = vec![Band {
        lo: [0; 3],
        hi: coarsest,
        approximation: true,
    }];
    for (axes, extent) in schedule.iter().rev() {
        let half: [usize; 3] = std::array::from_fn(|a| {
            if axes[a] {
                extent[a].div_ceil(2)
            } else {
                extent[a]
            }
        });
        // Every combination of low/high halves along the transformed axes,
        // except all-low (the band refined at the next level).
        for band in 1..8u8 {
            if (0..3).any(|a| band >> a & 1 == 1 && !axes[a]) {
                continue;
            }
            let lo: [usize; 3] =
                std::array::from_fn(|a| if band >> a & 1 == 1 { half[a] } else { 0 });
            let hi: [usize; 3] = std::array::from_fn(|a| {
                if band >> a & 1 == 1 {
                    extent[a]
                } else {
                    half[a]
                }
            });
            out.push(Band {
                lo,
                hi,
                approximation: false,
            });
        }
    }
    out
}

/// Coefficient indices grouped by subband (see [`bands`]); within a band,
/// indices are in Fortran order. Version-1 files serialize coefficients in
/// this order.
pub(super) fn subband_order(shape: [usize; 3], plan: &Plan) -> Vec<u32> {
    let mut order = Vec::with_capacity(shape.iter().product());
    for band in bands(shape, plan) {
        for z in band.lo[2]..band.hi[2] {
            for y in band.lo[1]..band.hi[1] {
                for x in band.lo[0]..band.hi[0] {
                    order.push((x + shape[0] * (y + shape[1] * z)) as u32);
                }
            }
        }
    }
    order
}

/// Reusable buffers for [`forward`] and [`inverse`].
#[derive(Default)]
pub(super) struct Scratch {
    low: Vec<f32>,
    high: Vec<f32>,
}

/// Forward transform of `data` (a block of `shape` in Fortran order).
#[inline(always)]
pub(super) fn forward(data: &mut [f32], shape: [usize; 3], plan: &Plan, scratch: &mut Scratch) {
    let mut depth = [0usize; 3];
    for (axes, extent) in schedule(shape, plan) {
        for (axis, _) in axes.iter().enumerate().filter(|(_, &on)| on) {
            let scale = plan.scale(depth[axis]);
            transform_axis(data, shape, extent, axis, scale, scratch, false);
            depth[axis] += 1;
        }
    }
}

/// Inverse of [`forward`].
#[inline(always)]
pub(super) fn inverse(data: &mut [f32], shape: [usize; 3], plan: &Plan, scratch: &mut Scratch) {
    let schedule = schedule(shape, plan);
    let mut depth = [0usize; 3];
    for (axes, _) in &schedule {
        for a in 0..3 {
            depth[a] += usize::from(axes[a]);
        }
    }
    for (axes, extent) in schedule.into_iter().rev() {
        for (axis, _) in axes.iter().enumerate().rev().filter(|(_, &on)| on) {
            depth[axis] -= 1;
            let scale = plan.scale(depth[axis]);
            transform_axis(data, shape, extent, axis, scale, scratch, true);
        }
    }
}

/// One level of the 1D transform along `axis` over the sub-block `extent`:
/// each line becomes `[low | high]` (or the reverse for `inverse`).
///
/// The samples of a line along y or z are a row of x apart, so the transform
/// is applied to whole rows at once: the even and odd rows are copied into
/// two contiguous buffers, each lifting step updates one buffer from the
/// other, and the result is copied back. Every sample sees exactly the
/// arithmetic of the scalar 1D transform.
#[inline(always)]
fn transform_axis(
    data: &mut [f32],
    shape: [usize; 3],
    extent: [usize; 3],
    axis: usize,
    (low, high_inv): (f32, f32),
    scratch: &mut Scratch,
    inverse: bool,
) {
    let n = extent[axis];
    if n < 2 {
        return;
    }
    let (ns, nd) = (n.div_ceil(2), n / 2);
    // `row` contiguous samples form one unit; a line has `n` units `stride`
    // apart; there are `outer` lines, `outer_stride` apart.
    let (row, stride, outer, outer_stride) = match axis {
        0 => (1, 1, extent[1] * extent[2], 0),
        1 => (extent[0], shape[0], extent[2], shape[0] * shape[1]),
        _ => (extent[0], shape[0] * shape[1], extent[1], shape[0]),
    };
    if scratch.low.len() < ns * row {
        scratch.low.resize(ns * row, 0.0);
        scratch.high.resize(ns * row, 0.0);
    }
    let s = &mut scratch.low[..ns * row];
    let d = &mut scratch.high[..nd * row];
    for line in 0..outer {
        let base = if axis == 0 {
            shape[0] * (line % extent[1] + shape[1] * (line / extent[1]))
        } else {
            line * outer_stride
        };
        if axis == 0 {
            let line = &mut data[base..base + n];
            if inverse {
                scale(s, &line[..ns], |v| v / low);
                scale(d, &line[ns..], |v| v * high_inv);
                lift_inverse(s, d, row);
                for (pair, (&a, &b)) in line.chunks_exact_mut(2).zip(s.iter().zip(&*d)) {
                    pair[0] = a;
                    pair[1] = b;
                }
                if ns > nd {
                    line[n - 1] = s[ns - 1];
                }
            } else {
                for (pair, (a, b)) in line.chunks_exact(2).zip(s.iter_mut().zip(d.iter_mut())) {
                    *a = pair[0];
                    *b = pair[1];
                }
                if ns > nd {
                    s[ns - 1] = line[n - 1];
                }
                lift_forward(s, d, row);
                scale(&mut line[..ns], s, |v| v * low);
                scale(&mut line[ns..], d, |v| v / high_inv);
            }
            continue;
        }
        let at = |k: usize| base + k * stride;
        if inverse {
            for (k, s) in s.chunks_exact_mut(row).enumerate() {
                scale(s, &data[at(k)..][..row], |v| v / low);
            }
            for (k, d) in d.chunks_exact_mut(row).enumerate() {
                scale(d, &data[at(ns + k)..][..row], |v| v * high_inv);
            }
            lift_inverse(s, d, row);
            for (k, s) in s.chunks_exact(row).enumerate() {
                data[at(2 * k)..][..row].copy_from_slice(s);
            }
            for (k, d) in d.chunks_exact(row).enumerate() {
                data[at(2 * k + 1)..][..row].copy_from_slice(d);
            }
        } else {
            for (k, s) in s.chunks_exact_mut(row).enumerate() {
                s.copy_from_slice(&data[at(2 * k)..][..row]);
            }
            for (k, d) in d.chunks_exact_mut(row).enumerate() {
                d.copy_from_slice(&data[at(2 * k + 1)..][..row]);
            }
            lift_forward(s, d, row);
            for (k, s) in s.chunks_exact(row).enumerate() {
                scale(&mut data[at(k)..][..row], s, |v| v * low);
            }
            for (k, d) in d.chunks_exact(row).enumerate() {
                scale(&mut data[at(ns + k)..][..row], d, |v| v / high_inv);
            }
        }
    }
}

#[inline(always)]
fn scale(out: &mut [f32], from: &[f32], f: impl Fn(f32) -> f32) {
    for (o, &v) in out.iter_mut().zip(from) {
        *o = f(v);
    }
}

#[inline(always)]
fn lift_forward(s: &mut [f32], d: &mut [f32], row: usize) {
    predict(s, d, row, ALPHA);
    update(s, d, row, BETA);
    predict(s, d, row, GAMMA);
    update(s, d, row, DELTA);
}

#[inline(always)]
fn lift_inverse(s: &mut [f32], d: &mut [f32], row: usize) {
    update(s, d, row, -DELTA);
    predict(s, d, row, -GAMMA);
    update(s, d, row, -BETA);
    predict(s, d, row, -ALPHA);
}

/// `out[i] += c * (a[i] + b[i])`
#[inline(always)]
fn add_scaled_sum(out: &mut [f32], a: &[f32], b: &[f32], c: f32) {
    for ((v, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *v += c * (a + b);
    }
}

// Units of `row` samples follow each other in `s` and `d`, so the sample one
// unit along is `row` further on, and all units with two neighbours can be
// updated in one pass whatever `row` is.

/// `d[i] += c * (s[i] + s[i + 1])` over units of `row` samples, mirroring
/// `s` at the right edge.
#[inline(always)]
fn predict(s: &[f32], d: &mut [f32], row: usize, c: f32) {
    let inner = s.len() - row;
    let (body, edge) = d.split_at_mut(inner.min(d.len()));
    add_scaled_sum(body, s, &s[row..], c);
    // `s` and `d` have as many units: the last of `d` has no right neighbour.
    add_scaled_sum(edge, &s[inner..], &s[inner..], c);
}

/// `s[i] += c * (d[i - 1] + d[i])` over units of `row` samples, mirroring
/// `d` at both edges.
#[inline(always)]
fn update(s: &mut [f32], d: &[f32], row: usize, c: f32) {
    let (first, rest) = s.split_at_mut(row);
    add_scaled_sum(first, d, d, c);
    let (body, edge) = rest.split_at_mut(d.len() - row);
    add_scaled_sum(body, d, &d[row..], c);
    // `s` has one unit more than `d`: its last has no right neighbour.
    let last = &d[d.len() - row..];
    add_scaled_sum(edge, last, last, c);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_reconstruction_for_awkward_shapes() {
        for shape in [
            [1, 1, 1],
            [2, 1, 1],
            [7, 3, 1],
            [9, 16, 5],
            [64, 8, 33],
            [13, 13, 13],
        ] {
            let n: usize = shape.iter().product();
            let orig: Vec<f32> = (0..n)
                .map(|i| ((i * 7919) % 1000) as f32 * 0.37 - 100.0)
                .collect();
            let mut data = orig.clone();
            for plan in [
                Plan::v1(5),
                Plan::v2(5, [0, 0, 0]),
                Plan::v2(5, [0, 1, 9]),
                Plan::v2(3, [2, 0, 1]),
            ] {
                data.copy_from_slice(&orig);
                let mut scratch = Scratch::default();
                forward(&mut data, shape, &plan, &mut scratch);
                inverse(&mut data, shape, &plan, &mut scratch);
                let err = orig
                    .iter()
                    .zip(&data)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(err < 1e-3, "{shape:?} {plan:?}: {err}");
            }
            let err = orig
                .iter()
                .zip(&data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(err < 1e-3, "{shape:?}: {err}");
        }
    }

    #[test]
    fn smooth_data_compacts_into_the_low_band() {
        let shape = [32, 32, 32];
        let mut data: Vec<f32> = (0..32 * 32 * 32)
            .map(|i| {
                let (x, y, z) = (i % 32, (i / 32) % 32, i / 1024);
                (x + 2 * y + 3 * z) as f32
            })
            .collect();
        forward(&mut data, shape, &Plan::v1(3), &mut Scratch::default());
        let energy: f32 = data.iter().map(|v| v * v).sum();
        let low: f32 = (0..4)
            .flat_map(|z| (0..4).flat_map(move |y| (0..4).map(move |x| x + 32 * (y + 32 * z))))
            .map(|i| data[i] * data[i])
            .sum();
        assert!(low / energy > 0.99, "{}", low / energy);
    }

    #[test]
    fn subband_order_is_a_permutation() {
        for shape in [
            [64, 64, 64],
            [37, 9, 1],
            [8, 8, 8],
            [3, 3, 3],
            [100, 13, 20],
        ] {
            let mut order = subband_order(shape, &Plan::v2(4, [0, 1, 2]));
            order.sort_unstable();
            let n: u32 = shape.iter().product::<usize>() as u32;
            assert_eq!(order, (0..n).collect::<Vec<_>>(), "{shape:?}");
        }
    }

    #[test]
    fn schedule_skips_short_axes() {
        let s = schedule([64, 64, 1], &Plan::v1(4));
        assert_eq!(s.len(), 4);
        assert!(s.iter().all(|(axes, _)| axes[0] && axes[1] && !axes[2]));
        assert!(schedule([4, 4, 4], &Plan::v1(4)).is_empty());
        // A held-back axis joins at its start level; one that never starts
        // is left untouched.
        let s = schedule([32, 32, 32], &Plan::v2(3, [0, 0, 2]));
        assert_eq!(
            s.iter().map(|(axes, _)| axes[2]).collect::<Vec<_>>(),
            [false, false, true]
        );
        let s = schedule([32, 32, 20], &Plan::v2(3, [0, 0, 255]));
        assert!(s.iter().all(|(axes, extent)| !axes[2] && extent[2] == 20));
    }

    /// The scalar 1D transform that version 1 shipped with. The row-wise
    /// implementation must reproduce it bit for bit, or existing files would
    /// decode to different voxels.
    fn reference_inverse_line(x: &mut [f32]) {
        let n = x.len();
        if n < 2 {
            return;
        }
        let ns = n.div_ceil(2);
        let mut tmp = x.to_vec();
        let (s, d) = tmp.split_at_mut(ns);
        for v in s.iter_mut() {
            *v /= K_V1;
        }
        for v in d.iter_mut() {
            *v *= K_V1;
        }
        update(s, d, 1, -DELTA);
        predict(s, d, 1, -GAMMA);
        update(s, d, 1, -BETA);
        predict(s, d, 1, -ALPHA);
        for (i, v) in s.iter().enumerate() {
            x[2 * i] = *v;
        }
        for (i, v) in d.iter().enumerate() {
            x[2 * i + 1] = *v;
        }
    }

    #[test]
    fn row_wise_inverse_matches_the_scalar_reference_bit_for_bit() {
        let shape = [13, 10, 9];
        let n: usize = shape.iter().product();
        let coef: Vec<f32> = (0..n)
            .map(|i| ((i * 7919) % 613) as f32 * 0.731 - 200.0)
            .collect();
        for axis in 0..3 {
            let mut start = [255u8; 3];
            start[axis] = 0;
            let mut plan = Plan::v1(1);
            plan.start = start;
            let mut fast = coef.clone();
            inverse(&mut fast, shape, &plan, &mut Scratch::default());
            let mut slow = coef.clone();
            let stride = [1, shape[0], shape[0] * shape[1]][axis];
            let (a, b) = [(1, 2), (0, 2), (0, 1)][axis];
            let strides = [1, shape[0], shape[0] * shape[1]];
            for j in 0..shape[b] {
                for i in 0..shape[a] {
                    let base = i * strides[a] + j * strides[b];
                    let mut line: Vec<f32> =
                        (0..shape[axis]).map(|k| slow[base + k * stride]).collect();
                    reference_inverse_line(&mut line);
                    for (k, v) in line.iter().enumerate() {
                        slow[base + k * stride] = *v;
                    }
                }
            }
            assert!(
                fast.iter()
                    .zip(&slow)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "axis {axis}"
            );
        }
    }

    #[test]
    fn version_2_scaling_preserves_energy() {
        // A unit coefficient in any band reconstructs to a unit-energy signal.
        let shape = [64, 64, 64];
        for plan in [Plan::v2(3, [0; 3]), Plan::v2(3, [0, 1, 255])] {
            for band in bands(shape, &plan) {
                let mid: [usize; 3] =
                    std::array::from_fn(|a| usize::midpoint(band.lo[a], band.hi[a]));
                let mut data = vec![0f32; 64 * 64 * 64];
                data[mid[0] + 64 * (mid[1] + 64 * mid[2])] = 1.0;
                inverse(&mut data, shape, &plan, &mut Scratch::default());
                let energy: f32 = data.iter().map(|v| v * v).sum();
                assert!((energy - 1.0).abs() < 0.02, "{band:?}: {energy}");
            }
        }
    }
}
