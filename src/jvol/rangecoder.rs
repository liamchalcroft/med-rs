//! Adaptive binary range coder.
//!
//! A carry-propagating 32-bit range coder (the construction used by LZMA)
//! driving binary decisions whose probabilities adapt as they are coded. All
//! arithmetic is on integers, so a stream decodes identically on every
//! platform.
//!
//! Each [`Bit`] context mixes a fast and a slow estimate of the probability
//! that the next decision is zero: the fast one tracks local statistics, the
//! slow one settles to a precise long-run value.

/// Probabilities passed to the coder have this many bits.
const PROB_BITS: u32 = 12;
/// The range is renormalised whenever it drops below this.
const TOP: u32 = 1 << 24;
const FAST_SHIFT: u32 = 4;
const SLOW_SHIFT: u32 = 7;

/// An adaptive context for one kind of binary decision.
#[derive(Debug, Clone, Copy)]
pub(super) struct Bit {
    fast: u16,
    slow: u16,
}

impl Default for Bit {
    fn default() -> Self {
        Self {
            fast: 1 << 15,
            slow: 1 << 15,
        }
    }
}

impl Bit {
    /// Probability of a zero, in `1..4096`.
    #[inline]
    fn p0(self) -> u32 {
        ((u32::from(self.fast) + u32::from(self.slow)) >> (17 - PROB_BITS)).clamp(1, 4095)
    }

    #[inline]
    fn update(&mut self, bit: bool) {
        if bit {
            self.fast -= self.fast >> FAST_SHIFT;
            self.slow -= self.slow >> SLOW_SHIFT;
        } else {
            self.fast += ((0xFFFF - u32::from(self.fast)) >> FAST_SHIFT) as u16;
            self.slow += ((0xFFFF - u32::from(self.slow)) >> SLOW_SHIFT) as u16;
        }
    }
}

/// Range encoder writing to a byte vector.
pub(super) struct Encoder {
    low: u64,
    range: u32,
    cache: u8,
    pending: u64,
    out: Vec<u8>,
}

impl Encoder {
    pub(super) fn new() -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            cache: 0,
            pending: 1,
            out: Vec::new(),
        }
    }

    #[inline]
    fn shift_low(&mut self) {
        if self.low < 0xFF00_0000 || self.low > 0xFFFF_FFFF {
            let carry = (self.low >> 32) as u8;
            let mut byte = self.cache;
            loop {
                self.out.push(byte.wrapping_add(carry));
                byte = 0xFF;
                self.pending -= 1;
                if self.pending == 0 {
                    break;
                }
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.pending += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    /// Code `bit` with the adaptive context `ctx`.
    #[inline]
    pub(super) fn bit(&mut self, ctx: &mut Bit, bit: bool) {
        let bound = (self.range >> PROB_BITS) * ctx.p0();
        if bit {
            self.low += u64::from(bound);
            self.range -= bound;
        } else {
            self.range = bound;
        }
        ctx.update(bit);
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    /// Code the low `count` bits of `value` (at most 32) at one bit each.
    #[inline]
    pub(super) fn raw(&mut self, value: u32, count: u32) {
        for i in (0..count).rev() {
            self.range >>= 1;
            if value >> i & 1 == 1 {
                self.low += u64::from(self.range);
            }
            while self.range < TOP {
                self.range <<= 8;
                self.shift_low();
            }
        }
    }

    /// Flush and return the stream.
    pub(super) fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

/// Range decoder over a byte slice. Reading past the end yields zero bytes;
/// callers detect truncation and corruption with the chunk checksum.
pub(super) struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> Decoder<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            pos: 1,
            range: u32::MAX,
            code: 0,
        };
        for _ in 0..4 {
            d.code = d.code << 8 | u32::from(d.next());
        }
        d
    }

    #[inline]
    fn next(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    /// Whether the decoder has consumed more bytes than the stream holds.
    pub(super) fn overran(&self) -> bool {
        self.pos > self.data.len() + 4
    }

    #[inline]
    pub(super) fn bit(&mut self, ctx: &mut Bit) -> bool {
        let bound = (self.range >> PROB_BITS) * ctx.p0();
        let bit = self.code >= bound;
        if bit {
            self.code -= bound;
            self.range -= bound;
        } else {
            self.range = bound;
        }
        ctx.update(bit);
        while self.range < TOP {
            self.range <<= 8;
            self.code = self.code << 8 | u32::from(self.next());
        }
        bit
    }

    #[inline]
    pub(super) fn raw(&mut self, count: u32) -> u32 {
        let mut value = 0;
        for _ in 0..count {
            self.range >>= 1;
            let bit = self.code >= self.range;
            if bit {
                self.code -= self.range;
            }
            value = value << 1 | u32::from(bit);
            while self.range < TOP {
                self.range <<= 8;
                self.code = self.code << 8 | u32::from(self.next());
            }
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 33) as u32
    }

    #[test]
    fn mixed_adaptive_and_raw_symbols_round_trip() {
        for seed in 0..8u64 {
            let mut s = seed;
            // Skewed decisions in several contexts, interleaved with raw bits.
            let symbols: Vec<(usize, bool, u32, u32)> = (0..20_000)
                .map(|i| {
                    let ctx = (lcg(&mut s) % 5) as usize;
                    let bit = lcg(&mut s) % 100 < [1, 20, 50, 90, 99][ctx];
                    let count = if i % 7 == 0 { lcg(&mut s) % 33 } else { 0 };
                    let value = if count == 32 {
                        lcg(&mut s) << 1 | 1
                    } else {
                        lcg(&mut s) & ((1u32 << count) - 1)
                    };
                    (ctx, bit, value, count)
                })
                .collect();
            let mut enc = Encoder::new();
            let mut ctxs = [Bit::default(); 5];
            for &(c, bit, value, count) in &symbols {
                enc.bit(&mut ctxs[c], bit);
                enc.raw(value, count);
            }
            let stream = enc.finish();
            let mut dec = Decoder::new(&stream);
            let mut ctxs = [Bit::default(); 5];
            for &(c, bit, value, count) in &symbols {
                assert_eq!(dec.bit(&mut ctxs[c]), bit);
                assert_eq!(dec.raw(count), value);
            }
            assert!(!dec.overran());
        }
    }

    #[test]
    fn skewed_decisions_cost_close_to_their_entropy() {
        let mut s = 7;
        let bits: Vec<bool> = (0..200_000).map(|_| lcg(&mut s) % 100 < 3).collect();
        let mut enc = Encoder::new();
        let mut ctx = Bit::default();
        for &b in &bits {
            enc.bit(&mut ctx, b);
        }
        let len = enc.finish().len() as f64;
        let p = 0.03f64;
        let entropy = -(p * p.log2() + (1.0 - p) * (1.0 - p).log2()) * bits.len() as f64 / 8.0;
        assert!(len < entropy * 1.06, "{len} vs {entropy}");
    }

    #[test]
    fn truncated_stream_is_reported() {
        let mut enc = Encoder::new();
        let mut ctx = Bit::default();
        for i in 0..5000 {
            enc.bit(&mut ctx, i % 3 == 0);
        }
        let stream = enc.finish();
        let mut dec = Decoder::new(&stream[..stream.len() / 2]);
        let mut ctx = Bit::default();
        for _ in 0..5000 {
            dec.bit(&mut ctx);
        }
        assert!(dec.overran());
    }
}
