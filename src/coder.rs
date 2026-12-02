//! A binary arithmetic coder over 12-bit probabilities.
//!
//! The interval [x1, x2] is split in proportion to the probability of a 1; the bit that
//! occurred keeps its part. Leading bytes on which the two ends agree are written out.
//! A decoder that makes the same predictions from the bytes it has already recovered
//! follows the same intervals, so the length of the stream is a code length nobody can
//! fake: a prediction that used the bit it was predicting could not be repeated.

pub struct Encoder {
    x1: u32,
    x2: u32,
    out: Vec<u8>,
}

impl Encoder {
    pub fn new() -> Self {
        Encoder { x1: 0, x2: u32::MAX, out: Vec::new() }
    }

    /// Code `bit`, given the probability `p1` (in 4096ths, 1..=4095) that it is 1.
    pub fn encode(&mut self, bit: u32, p1: u32) {
        let mid = self.x1 + ((self.x2 - self.x1) >> 12) * p1;
        if bit == 1 {
            self.x2 = mid;
        } else {
            self.x1 = mid + 1;
        }
        while (self.x1 ^ self.x2) >> 24 == 0 {
            self.out.push((self.x2 >> 24) as u8);
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 255;
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.out.extend_from_slice(&self.x1.to_be_bytes());
        self.out
    }
}

pub struct Decoder<'a> {
    x1: u32,
    x2: u32,
    x: u32,
    src: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    pub fn new(src: &'a [u8]) -> Self {
        let mut d = Decoder { x1: 0, x2: u32::MAX, x: 0, src, pos: 0 };
        for _ in 0..4 {
            d.x = (d.x << 8) | d.next() as u32;
        }
        d
    }

    fn next(&mut self) -> u8 {
        let b = self.src.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    pub fn decode(&mut self, p1: u32) -> u32 {
        let mid = self.x1 + ((self.x2 - self.x1) >> 12) * p1;
        let bit = (self.x <= mid) as u32;
        if bit == 1 {
            self.x2 = mid;
        } else {
            self.x1 = mid + 1;
        }
        while (self.x1 ^ self.x2) >> 24 == 0 {
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 255;
            self.x = (self.x << 8) | self.next() as u32;
        }
        bit
    }
}
