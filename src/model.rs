//! The model: a chain of counting stages.
//!
//! A byte is predicted as eight binary decisions. Each stage owns one context program
//! and two tables of counts:
//!
//!   slots  how often each bit followed this context (two small counters per bit context)
//!   calib  how often a bit was 1 given (the probability the stage was handed,
//!          the state of its own counters)
//!          A stage may also own a selector, one more atom. It then keeps `Hp::sel` more
//!          calib tables, and the selector's value at each byte picks the one it reads and
//!          counts into, besides the first. A selected cell answers by its own counts with
//!          `Hp::sprior` pseudo-observations at what the first table's cell says, so it
//!          departs from the stage's general calibration only as far as its counts have
//!          earned. A stage can thus learn that its counters deserve more trust in one
//!          situation than in another.
//!
//!          A stage may also name extra indexes after a `^` (`b1,w0/wl^dp1`), which refine its
//!          calibration for what the counters alone do not say. They split every cell by the
//!          value of the index, and a split cell answers by its own counts with `Hp::xprior`
//!          pseudo-observations at what the cell it splits says, so a split that has little
//!          to say changes nothing:
//!            `d`   how many different nibbles have followed this stage's context, in 4 steps
//!            `p`   the state of a parent context: the stage's atoms less those at the positions
//!                  named after the `p` (`p1`, `p13`), which the stage keeps a second table of
//!                  slots for. Where the stage's own context has not been seen at this node, the
//!                  parent's counters stand in their place and the cells are indexed by their
//!                  whole state, as a stage with the parent's context alone would be; where it
//!                  has, by the class of the parent's state (8 steps).
//!
//! A stage reads the probability from the stage before it, looks up its counters, and
//! answers with the frequency the calibration table has seen for that pair. Nothing is
//! fitted: every number in the model is a count of something that happened in the text.
//!
//! The model is defined in integers only (no floating point reaches a prediction), so
//! a second implementation written from this file's rules computes the same bits.
//!
//! The slot tables. A `Table` is buckets of 64 bytes, and a context is found in the bucket its hash
//! names, by a tag. Each table is its own size (`Size`: set by `--bits` for all, or by `--mem`, see
//! `tables.rs`) and keeps a `Tally` of what it did. Four ways to lay one out, each only if asked: the
//! one every earlier model has (two 32-byte slots, 16-bit tags, two one-byte counters for each bit
//! context); `Hp::narrow` (four 16-byte slots, a byte for the tag and one byte of counter levels for
//! each bit context, `find_narrow`); `Hp::ghost` (the wide layout with a byte of tag and, in the byte
//! that was left, one context seen once, which takes a slot on its second sight, `find`); and `Hp::guard`
//! (slots visited that often are not displaced). A context that goes without a slot is predicted as one
//! never seen and counted nowhere, and every driver treats that alike (`MISS`, `GHOST`).
//!
//! Three drivers share the arithmetic below. `run_stage` runs one stage over a whole text,
//! which is what the search needs. `Chain` runs every stage one bit at a time, which is
//! what a coder needs. Stages feed forward only, so the two give identical predictions.
//! `Chain::pipeline` is `run_stage`'s arrangement again for the case where every bit is known
//! in advance (fitting, and coding a text): each stage, or a few in a row, runs on a thread of
//! its own over blocks of bytes, taking the probabilities of the stage before and handing its
//! own to the stage after. See the head of that section for the rules a new kind of stage state
//! must keep.

use crate::atoms::NATOMS;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, LazyLock};
use std::time::Instant;

/// Probabilities are 12-bit: p in 1..=4095 means p/4096.
pub const P_ONE: u32 = 4096;
const CAL_P: usize = 33; // buckets along the incoming probability, on the logit scale
const CAL_S: usize = 256; // counter states
const CAL_TABLE: usize = CAL_P * CAL_S; // cells in one calibration table
/// A context with no slot in a frozen table.
const MISS: usize = usize::MAX;
/// The extra calibration indexes a stage may read (`Prog::x`): the diversity of its own
/// context, and the state of a parent context, for which the stage keeps a second table of slots.
pub const X_DIV: u8 = 1;
pub const X_PARENT: u8 = 2;
/// Values of the diversity index and of the parent-state index (the eight classes of a seen
/// parent state, and one for a stage whose own context is unseen).
const D_STEPS: usize = 4;
const P_STEPS: usize = 9;

/// The logistic curve at 33 points, d = -2048, -1920, .., 2048 (d is a logit times 256).
const SQUASH_KNOTS: [i32; 33] = [
    1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022,
    4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094,
];

/// 4096 / (1 + e^(-d/256)), by linear interpolation between the knots.
fn squash(d: i32) -> i32 {
    if d > 2047 {
        return 4095;
    }
    if d < -2047 {
        return 0;
    }
    let w = d & 127;
    let i = ((d >> 7) + 16) as usize;
    (SQUASH_KNOTS[i] * (128 - w) + SQUASH_KNOTS[i + 1] * w + 64) >> 7
}

/// The logit of a 12-bit probability, times 256.
pub fn stretch(p: u32) -> i32 {
    LUT.stretch[p as usize]
}

pub struct Lut {
    /// the inverse of `squash`: the least d in -2047..=2047 whose squash reaches p
    stretch: Vec<i32>,
    /// the probability at each calibration bucket's centre
    center: [u32; CAL_P],
    /// counter value -> one of 16 levels
    level: [u8; 256],
    /// counter state -> parent class: 0 never seen; 1 to 3 leaning to a 1 (one or two observations,
    /// up to eight, more); 4 to 6 leaning to a 0; 7 as many of one as of the other
    pc: [u8; 256],
    /// the state a one-byte pair of counter levels (the zeros', then the ones') moves to when a bit
    /// arrives, as `succ[decay][state][bit]`: the level of the bit's counter goes up by one and the
    /// other's is halved (`bump` does so to counts), a level standing for the counts at its bound
    succ: [[[u8; 2]; 256]; 2],
    /// -log2(p/4096) in 16.16 fixed point. For reporting only: it never feeds a prediction.
    pub cost: Vec<u32>,
}

pub static LUT: LazyLock<Lut> = LazyLock::new(|| {
    let mut stretch = vec![0i32; P_ONE as usize];
    let mut next = 0usize;
    for d in -2047..=2047 {
        let v = squash(d) as usize;
        for s in stretch.iter_mut().take(v + 1).skip(next) {
            *s = d;
        }
        next = next.max(v + 1);
    }
    // squash tops out below 4095, so the last entries take the largest logit.
    for s in stretch.iter_mut().skip(next) {
        *s = 2047;
    }
    let mut center = [0u32; CAL_P];
    for (j, c) in center.iter_mut().enumerate() {
        *c = squash(j as i32 * 128 - 2048).clamp(1, 4095) as u32;
    }
    let bounds = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 28, 40, 64];
    let mut level = [0u8; 256];
    for (n, l) in level.iter_mut().enumerate() {
        *l = (bounds.iter().filter(|&&b| b <= n as u32).count() - 1) as u8;
    }
    let mut pc = [0u8; 256];
    for (s, v) in pc.iter_mut().enumerate() {
        let (l0, l1) = (s >> 4, s & 15);
        let seen = match bounds[l0] + bounds[l1] {
            0 => 0,
            1..=2 => 1,
            3..=8 => 2,
            _ => 3,
        };
        *v = if s == 0 {
            0
        } else if l0 == l1 {
            7
        } else {
            (if l1 > l0 { 0 } else { 3 }) + seen
        };
    }
    let mut cost = vec![0u32; P_ONE as usize + 1];
    for (p, c) in cost.iter_mut().enumerate() {
        *c = if p == 0 { 16 << 16 } else { (-(p as f64 / P_ONE as f64).log2() * 65536.0).round() as u32 };
    }
    let mut succ = [[[0u8; 2]; 256]; 2];
    for (d, per_decay) in succ.iter_mut().enumerate() {
        for (s, to) in per_decay.iter_mut().enumerate() {
            let (l0, l1) = (s >> 4, s & 15);
            for (bit, t) in to.iter_mut().enumerate() {
                let (own, other) = if bit == 0 { (l0, l1) } else { (l1, l0) };
                let own = (own + 1).min(15);
                let other = if d == 1 && other > 2 { level[(bounds[other] / 2 + 1) as usize] as usize } else { other };
                *t = if bit == 0 { ((own << 4) | other) as u8 } else { ((other << 4) | own) as u8 };
            }
        }
    }
    Lut { stretch, center, level, pc, succ, cost }
});

/// The numbers that are set by hand rather than counted.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Hp {
    /// a calibration cell halves its counts past this total (it forgets old text)
    pub limit: u32,
    /// pseudo-observations at the cell's own centre: an untouched cell passes its input through
    pub prior: u32,
    /// halve a slot's minority counter when the other bit arrives
    pub decay: bool,
    /// log2 of the number of 64-byte buckets in each stage's slot table
    pub bits: u32,
    /// calibration tables a stage with a selector keeps, besides the one every stage has
    pub sel: u32,
    /// pseudo-observations a selected cell holds at the estimate of the stage's own cell, so
    /// a selected cell with few counts answers as that does; the more, the slower a selected
    /// table departs from it (0: selected tables stand alone, each cell's prior at its centre)
    pub sprior: u32,
    /// pseudo-observations a cell split by an extra index (`^d`, `^p`) holds at the estimate of the cell it splits
    pub xprior: u32,
    /// a table keeps, in the spare byte of each slot, one context seen once, and gives it a slot
    /// only when it comes a second time (a slot's tag is then one byte): see `find`
    pub ghost: bool,
    /// a context may not displace a slot visited this many times or more (0: it always displaces the less visited)
    pub guard: u32,
    /// four 16-byte slots a bucket: a one-byte tag and, for each bit context, one byte holding the levels of
    /// its two counters (twice the slots in the same memory, the counters coarser): see `find_narrow`
    pub narrow: bool,
}

impl Default for Hp {
    fn default() -> Self {
        Hp { limit: 4096, prior: 2, decay: true, bits: 19, sel: 64, sprior: 1024, xprior: 64, ghost: false, guard: 0, narrow: false }
    }
}

/// Two slots of 32 bytes: a 2-byte tag, then two counters for each of the fifteen bit
/// contexts of a nibble.
#[derive(Clone, Copy, PartialEq)]
#[repr(C, align(64))]
struct Bucket([u8; 64]);

/// What a table did: lookups and misses while it counted (index 0) and while it was frozen (1),
/// and the slots claimed, of which those that held a context already (evictions). Every table
/// keeps it, it changes nothing the table does, and it is what `abacus tables` reports.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Tally {
    pub lookups: [u64; 2],
    pub misses: [u64; 2],
    pub claims: u64,
    pub evictions: u64,
    /// lookups answered by a context seen once that had no slot (while counting, frozen)
    pub ghosts: [u64; 2],
    /// contexts seen once that were given a slot on their second sight
    pub promotions: u64,
    /// slots a context was refused for being visited too often (`Hp::guard`)
    pub refused: u64,
}

/// One table of slots: a stage's own, or the one a parent context keeps.
#[derive(PartialEq)]
pub struct Table {
    buckets: Vec<Bucket>,
    ghost: bool,
    guard: u32,
    narrow: bool,
    tally: Tally,
}

impl Table {
    fn new(bits: u32, narrow: bool, hp: &Hp) -> Table {
        Table { buckets: vec![Bucket([0u8; 64]); 1 << bits], ghost: hp.ghost, guard: hp.guard, narrow, tally: Tally::default() }
    }

    fn none() -> Table {
        Table { buckets: Vec::new(), ghost: false, guard: 0, narrow: false, tally: Tally::default() }
    }

    /// Emptied, and `bits` big (or not there at all).
    fn reset(&mut self, bits: Option<u32>, hp: &Hp) {
        let n = bits.map_or(0, |b| 1usize << b);
        if self.buckets.len() == n {
            self.buckets.fill(Bucket([0u8; 64]));
        } else {
            self.buckets.clear();
            self.buckets.resize(n, Bucket([0u8; 64]));
        }
        (self.ghost, self.guard, self.narrow) = (hp.ghost, hp.guard, hp.narrow);
        self.tally = Tally::default();
    }

    /// The slots that hold a context.
    fn in_use(&self) -> u64 {
        let width = if self.narrow { 16 } else { 32 };
        self.buckets.iter().map(|b| b.0.chunks_exact(width).filter(|s| s[2.min(width - 1)..].iter().any(|&c| c != 0)).count() as u64).sum()
    }
}

/// How many buckets, as a power of two, each of a stage's tables has, and whether each is laid out
/// `narrow` (a table's layout is its own: a model that sets `Hp::narrow` gives every table that one).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Size {
    pub bits: u32,
    /// the parent table's (not used by a stage without `X_PARENT`)
    pub pbits: u32,
    pub narrow: bool,
    pub pnarrow: bool,
}

/// The size of stage `i`'s tables: the one `sizes` gives it, or `Hp::bits` where `sizes` is empty.
fn size_of(sizes: &[Size], i: usize, hp: &Hp) -> Size {
    sizes.get(i).copied().unwrap_or(Size { bits: hp.bits, pbits: hp.bits, narrow: hp.narrow, pnarrow: hp.narrow })
}

/// What `Chain::table_info` says of one table.
pub struct TableInfo {
    pub stage: usize,
    pub parent: bool,
    pub bits: u32,
    pub narrow: bool,
    pub in_use: u64,
    pub tally: Tally,
}

/// A stage's definition: the atoms its context is hashed from and, if it has one, the
/// selector atom whose value picks its calibration table.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Prog {
    pub atoms: Vec<usize>,
    pub sel: Option<usize>,
    /// extra calibration indexes: a union of `X_DIV` and `X_PARENT`
    pub x: u8,
    /// with `X_PARENT`: the atoms the parent context leaves out, as a set (bit i for the atom at position i + 1)
    pub drop: u16,
}

impl Prog {
    /// The values of the extra index: the product of the steps of each index the stage reads.
    pub fn xs(&self) -> usize {
        (if self.x & X_DIV != 0 { D_STEPS } else { 1 }) * (if self.x & X_PARENT != 0 { P_STEPS } else { 1 })
    }

    /// The atoms of the parent context: those not left out.
    pub fn parent_atoms(&self) -> Vec<usize> {
        self.atoms.iter().enumerate().filter(|(i, _)| self.drop >> i & 1 == 0).map(|(_, &a)| a).collect()
    }
}

/// The calibration table a selector value picks: the value's 6-bit digits xor-ed together
/// (a value under 64 is its own table), reduced to the number of tables. An atom with a
/// small range gets a table to itself; a hashed one is spread over all of them.
#[inline]
fn table_of(value: u32, tables: u32) -> usize {
    let v = value ^ (value >> 6) ^ (value >> 12) ^ (value >> 18) ^ (value >> 24) ^ (value >> 30);
    v as usize % tables as usize
}

#[derive(PartialEq)]
pub struct Stage {
    prog: Prog,
    slots: Table,
    /// the slots of the parent context (none for a stage without `X_PARENT`)
    pslots: Table,
    /// the stage's own calibration table, then `Hp::sel` selected ones if the program has a selector;
    /// with an extra index, the plain table and then, for each of those tables, one holding a copy
    /// of every bucket and state for each value of the index
    calib: Vec<[u32; 2]>,
}

impl Stage {
    fn cells(prog: &Prog, hp: &Hp) -> usize {
        let tables = if prog.sel.is_some() { 1 + hp.sel as usize } else { 1 };
        if prog.x == 0 {
            tables * CAL_TABLE
        } else {
            CAL_TABLE + tables * CAL_TABLE * prog.xs()
        }
    }

    pub fn new(prog: Prog, hp: &Hp) -> Self {
        Stage::sized(prog, hp, Size { bits: hp.bits, pbits: hp.bits, narrow: hp.narrow, pnarrow: hp.narrow })
    }

    /// A stage whose tables have the sizes `size` gives.
    pub fn sized(prog: Prog, hp: &Hp, size: Size) -> Self {
        let cells = Stage::cells(&prog, hp);
        let pslots = if prog.x & X_PARENT != 0 { Table::new(size.pbits, size.pnarrow, hp) } else { Table::none() };
        Stage { prog, slots: Table::new(size.bits, size.narrow, hp), pslots, calib: vec![[0u32; 2]; cells] }
    }

    pub fn reset(&mut self, prog: &Prog, hp: &Hp) {
        self.prog.clone_from(prog);
        self.slots.reset(Some(hp.bits), hp);
        self.pslots.reset((prog.x & X_PARENT != 0).then_some(hp.bits), hp);
        self.calib.clear();
        self.calib.resize(Stage::cells(prog, hp), [0u32; 2]);
    }
}

/// A program's key at one position: a hash of its atoms' values.
#[inline]
pub(crate) fn key_of(prog: &[usize], value: impl Fn(usize) -> u32) -> u32 {
    let mut h = 0x9E37_79B9u32;
    for &a in prog {
        h = (h ^ value(a)).wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
    }
    h
}

#[inline]
pub(crate) fn mix(key: u32, nctx: u32) -> u64 {
    ((key as u64) | ((nctx as u64) << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// The bucket a mixed key falls in. The top 24 bits of the hash index tables of up to
/// 2^24 buckets, as they always have; a larger table takes its further index bits from
/// the hash's low 15 bits, which neither the tag (bits 16..=31) nor the tie-break
/// (bit 15) reads. Before this, `x >> 40` alone left every bucket past 2^24 unused, so
/// `--bits 25` and `--bits 26` measured exactly what `--bits 24` did.
#[inline]
fn bucket(x: u64, len: usize) -> usize {
    (((x >> 40) | ((x & 0x7FFF) << 24)) as usize) & (len - 1)
}

/// A context seen once, which has no slot but a ghost (see `find`), is at this value in the byte offset `find` returns, with
/// its bucket's number below.
const GHOST: usize = 1 << 62;

/// The state of bit context `j` of a nibble that was seen once, whose path is `val`: 16 and the nibble.
/// What a slot that had counted that nibble once would say.
#[inline]
fn ghost_state(val: u8, j: usize) -> usize {
    let level = (usize::BITS - 1 - j.leading_zeros()) as usize;
    let v = val as usize;
    if v >> (4 - level) == j {
        if (v >> (3 - level)) & 1 == 1 {
            1
        } else {
            16
        }
    } else {
        0
    }
}

/// The slot holding a nibble's bit contexts, as a byte offset into the table, or MISS.
/// `nctx` is 0 for a byte's first nibble and the first nibble's bits (16..=31) for its
/// second. A learning table claims a slot on a miss: the one visited less, and on a tie
/// the one a hash bit picks; with `Hp::guard` it leaves slots visited that often alone and the
/// context goes without one (MISS).
///
/// With `Hp::ghost` a bucket's spare bytes (the high byte of each slot's tag) hold a fingerprint
/// and a path: the one context seen once whose bucket this is, and the four bits that followed
/// it. A context that is not in a slot but is the ghost is claimed a slot on its second sight, with
/// the counts one sight would have left, so its prediction is what a slot taken at the first sight
/// would have given; a context not seen before replaces the ghost and takes no slot. While frozen a
/// ghost is read where it stands (`GHOST` and its bucket). Singletons, most of the contexts of a
/// long text, thus keep two bytes rather than thirty-two, and the slots hold what has come twice.
#[inline]
fn find(t: &mut Table, key: u32, nctx: u32, learn: bool) -> usize {
    let x = mix(key, nctx);
    let b = bucket(x, t.buckets.len());
    let phase = !learn as usize;
    t.tally.lookups[phase] += 1;
    if t.narrow {
        return find_narrow(t, x, b, learn, phase);
    }
    let s = &mut t.buckets[b].0;
    let (tag, fp) = if t.ghost {
        let tag = (x >> 16) as u8;
        if s[0] == tag {
            return b * 64;
        }
        if s[32] == tag {
            return b * 64 + 32;
        }
        (tag, (x >> 24) as u8)
    } else {
        let tag = ((x >> 16) as u16).to_le_bytes();
        if s[0] == tag[0] && s[1] == tag[1] {
            return b * 64;
        }
        if s[32] == tag[0] && s[33] == tag[1] {
            return b * 64 + 32;
        }
        (tag[0], tag[1])
    };
    t.tally.misses[phase] += 1;
    let ghosted = t.ghost && s[1] == fp && s[33] >= 16;
    if !learn {
        if ghosted {
            t.tally.ghosts[1] += 1;
            return GHOST | b;
        }
        return MISS;
    }
    if t.ghost && !ghosted {
        s[1] = fp;
        s[33] = 1;
        return GHOST | b;
    }
    let seen0 = s[2] as u32 + s[3] as u32;
    let seen1 = s[34] as u32 + s[35] as u32;
    if t.guard > 0 && seen0.min(seen1) >= t.guard {
        t.tally.refused += 1;
        if ghosted {
            t.tally.ghosts[0] += 1;
            return GHOST | b;
        }
        return MISS;
    }
    let off = if seen1 < seen0 || (seen1 == seen0 && (x >> 15) & 1 == 1) { 32 } else { 0 };
    t.tally.claims += 1;
    t.tally.evictions += s[off + 2..off + 32].iter().any(|&c| c != 0) as u64;
    if t.ghost {
        s[off + 2..off + 32].fill(0);
        s[off] = tag;
        let (nibble, mut j) = ((s[33] & 15) as usize, 1usize);
        s[1] = 0;
        s[33] = 0;
        for level in 0..4 {
            let bit = (nibble >> (3 - level)) & 1;
            s[off + 2 * j + bit] = 1;
            j = j * 2 + bit;
        }
        t.tally.promotions += 1;
    } else {
        s[off..off + 32].fill(0);
        s[off] = tag;
        s[off + 1] = fp;
    }
    b * 64 + off
}

/// `find` for `Hp::narrow`: four 16-byte slots a bucket, each a one-byte tag and, for each of the
/// fifteen bit contexts, one byte holding the levels of its two counters (the state `slot_state`
/// reads, which `Lut::succ` moves on). A learning table claims the least visited slot (the sum of
/// the levels at the nibble's first bit), taking the first of the four from a point a hash bit
/// picks on a tie. A tag of a byte and four slots let one context in 64 meet another's.
#[inline]
fn find_narrow(t: &mut Table, x: u64, b: usize, learn: bool, phase: usize) -> usize {
    let tag = (x >> 16) as u8;
    let s = &mut t.buckets[b].0;
    for k in 0..4 {
        if s[16 * k] == tag {
            return b * 64 + 16 * k;
        }
    }
    t.tally.misses[phase] += 1;
    if !learn {
        return MISS;
    }
    let seen = |k: usize| (s[16 * k + 1] >> 4) as u32 + (s[16 * k + 1] & 15) as u32;
    let start = ((x >> 14) & 3) as usize;
    let mut best = start;
    for i in 1..4 {
        let k = (start + i) & 3;
        if seen(k) < seen(best) {
            best = k;
        }
    }
    if t.guard > 0 && seen(best) >= t.guard {
        t.tally.refused += 1;
        return MISS;
    }
    t.tally.claims += 1;
    let slot = &mut s[16 * best..16 * best + 16];
    t.tally.evictions += slot[1..].iter().any(|&c| c != 0) as u64;
    slot.fill(0);
    slot[0] = tag;
    b * 64 + 16 * best
}

/// The state of bit context `j` (1..=15) in the slot at `at`.
#[inline]
fn slot_state(lut: &Lut, t: &Table, at: usize, j: usize) -> usize {
    if at == MISS {
        return 0;
    }
    if t.narrow {
        return t.buckets[at >> 6].0[(at & 63) + j] as usize;
    }
    if at & GHOST != 0 {
        return ghost_state(t.buckets[at & !GHOST].0[33], j);
    }
    let s = &t.buckets[at >> 6].0;
    let o = (at & 63) + 2 * j;
    ((lut.level[s[o] as usize] as usize) << 4) | lut.level[s[o + 1] as usize] as usize
}

/// How many different nibbles have followed the context in the slot at `at`, in four steps:
/// none or one, two, three or four, five or more. The sixteen leaves of the slot's bit tree
/// are its last sixteen counters, and a counter that has counted is never zero again.
#[inline]
fn diversity(t: &Table, at: usize) -> usize {
    if at == MISS || at & GHOST != 0 {
        return 0;
    }
    if t.narrow {
        let o = at & 63;
        let leaves = t.buckets[at >> 6].0[o + 8..o + 16].iter().map(|&v| (v >> 4 != 0) as usize + (v & 15 != 0) as usize).sum::<usize>();
        return match leaves {
            0 | 1 => 0,
            2 => 1,
            3 | 4 => 2,
            _ => 3,
        };
    }
    let o = at & 63;
    match t.buckets[at >> 6].0[o + 16..o + 32].iter().filter(|&&c| c != 0).count() {
        0 | 1 => 0,
        2 => 1,
        3 | 4 => 2,
        _ => 3,
    }
}

/// The value of a stage's extra index at a bit, from the diversity step `dv` of the stage's
/// own context and the class `pc` of its parent's state.
#[inline]
fn xindex(x: u8, dv: usize, pc: usize) -> usize {
    let mut v = 0;
    if x & X_DIV != 0 {
        v = dv;
    }
    if x & X_PARENT != 0 {
        v = v * P_STEPS + pc;
    }
    v
}

/// What a stage's extra cells are read by at a bit: the value of its extra index, and the
/// counter state that goes with it. The state is the stage's own, except where the stage has
/// a parent and its own context has not been seen at this node: the parent's state `pstate`
/// then stands in its place, and the index takes the value `P_STEPS - 1`, so the extra cells
/// answer as a stage with the parent's context alone would.
#[inline]
fn extra(lut: &Lut, x: u8, dv: usize, state: usize, pstate: usize) -> (usize, usize) {
    if x & X_PARENT != 0 && state == 0 {
        (xindex(x, dv, P_STEPS - 1), pstate)
    } else {
        (xindex(x, dv, lut.pc[pstate] as usize), state)
    }
}

#[inline]
fn bump(t: &mut Table, at: usize, j: usize, bit: usize, decay: bool) {
    if at == MISS {
        return;
    }
    if t.narrow {
        let (s, o) = (&mut t.buckets[at >> 6].0, (at & 63) + j);
        s[o] = LUT.succ[decay as usize][s[o] as usize][bit];
        return;
    }
    if at & GHOST != 0 {
        t.buckets[at & !GHOST].0[33] = (j * 2 + bit) as u8;
        return;
    }
    let s = &mut t.buckets[at >> 6].0;
    let o = (at & 63) + 2 * j;
    s[o + bit] = s[o + bit].saturating_add(1);
    let other = o + 1 - bit;
    if decay && s[other] > 2 {
        s[other] = s[other] / 2 + 1;
    }
}

#[inline]
fn cell_p(c: &[u32; 2], center: u32, prior: u32) -> u32 {
    ((c[1] as u64 * P_ONE as u64 + (prior * center) as u64) / (c[0] + c[1] + prior) as u64) as u32
}

/// The calibrated probability for (incoming probability, counter state), interpolated
/// between the two nearest buckets, and the index of the nearer cell, the one that counts.
/// `base` is 0 for the stage's own table, or where the selected table starts: its cells
/// then answer by their own counts, with the pseudo-observations `Hp::sprior` at what the
/// stage's own cell says (or, when that is 0, with `Hp::prior` at the bucket's centre).
#[inline]
fn calibrate(lut: &Lut, calib: &[[u32; 2]], base: usize, state: usize, p_in: u32, hp: &Hp) -> (u32, usize) {
    let pos = ((lut.stretch[p_in as usize] + 2048) * 32) as u32;
    let lo = (pos >> 12) as usize;
    let w = pos & 4095;
    let (i_lo, i_hi) = (lo * CAL_S + state, (lo + 1) * CAL_S + state);
    let (p_lo, p_hi) = if base == 0 {
        (cell_p(&calib[i_lo], lut.center[lo], hp.prior), cell_p(&calib[i_hi], lut.center[lo + 1], hp.prior))
    } else if hp.sprior == 0 {
        (cell_p(&calib[base + i_lo], lut.center[lo], hp.prior), cell_p(&calib[base + i_hi], lut.center[lo + 1], hp.prior))
    } else {
        let s_lo = cell_p(&calib[i_lo], lut.center[lo], hp.prior);
        let s_hi = cell_p(&calib[i_hi], lut.center[lo + 1], hp.prior);
        (cell_p(&calib[base + i_lo], s_lo, hp.sprior), cell_p(&calib[base + i_hi], s_hi, hp.sprior))
    };
    (((p_lo * (P_ONE - w) + p_hi * w) >> 12).clamp(1, 4095), (lo + (w >> 11) as usize) * CAL_S + state)
}

/// `calibrate` for a stage with an extra index of `xs` values, which has the value `xi` here;
/// `t` is 0 for the stage's own table, or the number of the selected table. Cells answer in
/// turn, each by its own counts with pseudo-observations at the estimate of the one before:
/// the plain cell for (bucket, state), `Hp::prior` at the bucket's centre; the cell for
/// (bucket, xi, sx), `Hp::xprior` at the plain cell's estimate (`sx` is the counter state it
/// is read at, normally `state`: see `extra`); and, with a selector, the selected table's cell
/// for (bucket, xi, sx), `Hp::sprior` at the xi cell's estimate. A cell that has counted
/// little thus answers as the cell it refines does. Returns the probability and the index of
/// the nearer plain cell, from which `learn_cells_x` finds the rest.
#[inline]
#[allow(clippy::too_many_arguments)]
fn calibrate_x(lut: &Lut, calib: &[[u32; 2]], t: usize, state: usize, sx: usize, xi: usize, xs: usize, p_in: u32, hp: &Hp) -> (u32, usize) {
    let pos = ((lut.stretch[p_in as usize] + 2048) * 32) as u32;
    let lo = (pos >> 12) as usize;
    let w = pos & 4095;
    let layers = |b: usize| -> u32 {
        let plain = cell_p(&calib[b * CAL_S + state], lut.center[b], hp.prior);
        let at = CAL_TABLE + (b * xs + xi) * CAL_S + sx;
        let refined = cell_p(&calib[at], plain, hp.xprior);
        if t == 0 {
            refined
        } else {
            cell_p(&calib[at + t * CAL_TABLE * xs], refined, hp.sprior)
        }
    };
    let (p_lo, p_hi) = (layers(lo), layers(lo + 1));
    (((p_lo * (P_ONE - w) + p_hi * w) >> 12).clamp(1, 4095), (lo + (w >> 11) as usize) * CAL_S + state)
}

/// Count `bit` into the cells `calibrate` read: the stage's own and, when it has a
/// selector, the selected one (alone, if the selected tables stand alone).
#[inline]
fn learn_cells(calib: &mut [[u32; 2]], base: usize, near: usize, bit: usize, hp: &Hp) {
    if base == 0 || hp.sprior > 0 {
        count(&mut calib[near], bit, hp.limit);
    }
    if base > 0 {
        count(&mut calib[base + near], bit, hp.limit);
    }
}

/// Count `bit` into the cells `calibrate_x` read, at the nearer bucket: the plain cell, the
/// xi cell and, with a selector, the selected table's xi cell.
#[inline]
#[allow(clippy::too_many_arguments)]
fn learn_cells_x(calib: &mut [[u32; 2]], t: usize, near: usize, xi: usize, xs: usize, sx: usize, bit: usize, hp: &Hp) {
    count(&mut calib[near], bit, hp.limit);
    let at = CAL_TABLE + ((near / CAL_S) * xs + xi) * CAL_S + sx;
    count(&mut calib[at], bit, hp.limit);
    if t > 0 {
        count(&mut calib[at + t * CAL_TABLE * xs], bit, hp.limit);
    }
}

#[inline]
fn count(cell: &mut [u32; 2], bit: usize, limit: u32) {
    cell[bit] += 1;
    if cell[0] + cell[1] > limit {
        cell[0] >>= 1;
        cell[1] >>= 1;
    }
}

/// Run one stage over `data`.
///
/// `p_in` holds the probability of a 1 for every bit, as the earlier stages left it.
/// Bytes below `learn_until` are predicted and then counted; bytes from there on are
/// predicted with the tables frozen. The code length of every bit at or past
/// `score_from` is summed and returned (16.16 fixed-point bits). `p_out`, when given,
/// receives this stage's probability for every bit.
#[allow(clippy::too_many_arguments)]
pub fn run_stage(
    stage: &mut Stage,
    hp: &Hp,
    cols: &[Vec<u32>],
    data: &[u8],
    p_in: &[u16],
    learn_until: usize,
    score_from: usize,
    mut p_out: Option<&mut [u16]>,
) -> u64 {
    let lut = &*LUT;
    let Stage { prog, slots, pslots, calib } = stage;
    let xs = prog.xs();
    let parent = prog.x & X_PARENT != 0;
    let patoms = if parent { prog.parent_atoms() } else { Vec::new() };
    let mut cost = 0u64;
    for i in 0..data.len() {
        let learn = i < learn_until;
        let score = i >= score_from;
        let key = key_of(&prog.atoms, |a| cols[a][i]);
        let pkey = if parent { key_of(&patoms, |a| cols[a][i]) } else { 0 };
        let t = prog.sel.map_or(0, |a| 1 + table_of(cols[a][i], hp.sel));
        let byte = data[i] as u32;
        let mut c0 = 1u32;
        for nib in 0..2usize {
            let nctx = if nib == 0 { 0 } else { c0 };
            let at = find(slots, key, nctx, learn);
            let pat = if parent { find(pslots, pkey, nctx, learn) } else { MISS };
            let dv = if prog.x & X_DIV != 0 { diversity(slots, at) } else { 0 };
            let mut j = 1usize;
            for k in 0..4usize {
                let i_bit = i * 8 + nib * 4 + k;
                let bit = ((byte >> (7 - (nib * 4 + k))) & 1) as usize;
                let p_prev = p_in[i_bit] as u32;
                let state = slot_state(lut, slots, at, j);
                let pstate = if parent { slot_state(lut, pslots, pat, j) } else { 0 };
                let (xi, sx) = extra(lut, prog.x, dv, state, pstate);
                let (p, near) = if prog.x == 0 { calibrate(lut, calib, t * CAL_TABLE, state, p_prev, hp) } else { calibrate_x(lut, calib, t, state, sx, xi, xs, p_prev, hp) };
                if score {
                    cost += lut.cost[if bit == 1 { p } else { P_ONE - p } as usize] as u64;
                }
                if learn {
                    if prog.x == 0 {
                        learn_cells(calib, t * CAL_TABLE, near, bit, hp);
                    } else {
                        learn_cells_x(calib, t, near, xi, xs, sx, bit, hp);
                    }
                    bump(slots, at, j, bit, hp.decay);
                    if parent {
                        bump(pslots, pat, j, bit, hp.decay);
                    }
                }
                if let Some(out) = p_out.as_deref_mut() {
                    out[i_bit] = p as u16;
                }
                j = j * 2 + bit;
                c0 = c0 * 2 + bit as u32;
            }
        }
    }
    cost
}

#[inline]
fn prefetch(t: &Table, key: u32, nctx: u32) {
    #[cfg(target_arch = "x86_64")]
    {
        let b = bucket(mix(key, nctx), t.buckets.len());
        // SAFETY: a prefetch reads nothing and faults on nothing; the pointer is in bounds.
        unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(t.buckets.as_ptr().add(b).cast()) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (t, key, nctx);
}

/// Every stage, advanced one bit at a time.
///
/// Per byte: `begin` with the atoms' row, then eight times `predict` and `update` with
/// the bit that occurred. With `learn` false the tables are read and never written.
pub struct Chain {
    hp: Hp,
    stages: Vec<Stage>,
    keys: Vec<u32>,
    /// the keys of each stage's parent context (0 for a stage without one), and its atoms
    pkeys: Vec<u32>,
    patoms: Vec<Vec<usize>>,
    /// the number of each stage's selected calibration table at this byte (0: its own)
    tabs: Vec<usize>,
    at: Vec<usize>,
    /// where each stage's parent context stands in its slots at this nibble
    pat: Vec<usize>,
    /// each stage's diversity step at this nibble
    dv: Vec<usize>,
    near: Vec<usize>,
    /// each stage's extra index value at this bit, and the counter state its extra cells are read at
    xi: Vec<usize>,
    sx: Vec<usize>,
    c0: u32,
    j: usize,
}

impl Chain {
    /// A chain whose stage `i` has the tables `sizes[i]` gives (every stage `Hp::bits` where `sizes` is empty).
    pub fn new(progs: &[Prog], hp: Hp, sizes: &[Size]) -> Self {
        Chain::from_stages(progs, hp, progs.iter().enumerate().map(|(i, p)| Stage::sized(p.clone(), &hp, size_of(sizes, i, &hp))).collect())
    }

    /// `new`, with every stage's tables made on a thread of its own: at the sizes of a long fit
    /// they are a gigabyte or more of zeros to write before the fit begins.
    pub fn new_par(progs: &[Prog], hp: Hp, sizes: &[Size]) -> Self {
        let stages = std::thread::scope(|scope| {
            let hp = &hp;
            let made: Vec<_> = progs.iter().enumerate().map(|(i, p)| scope.spawn(move || Stage::sized(p.clone(), hp, size_of(sizes, i, hp)))).collect();
            made.into_iter().map(|m| m.join().unwrap()).collect()
        });
        Chain::from_stages(progs, hp, stages)
    }

    fn from_stages(progs: &[Prog], hp: Hp, stages: Vec<Stage>) -> Self {
        let n = progs.len();
        Chain {
            hp,
            stages,
            keys: vec![0; n],
            pkeys: vec![0; n],
            patoms: progs.iter().map(|p| if p.x & X_PARENT != 0 { p.parent_atoms() } else { Vec::new() }).collect(),
            tabs: vec![0; n],
            at: vec![MISS; n],
            pat: vec![MISS; n],
            dv: vec![0; n],
            near: vec![0; n],
            xi: vec![0; n],
            sx: vec![0; n],
            c0: 1,
            j: 1,
        }
    }

    fn locate(&mut self, nctx: u32, learn: bool) {
        for ((stage, &key), &pkey) in self.stages.iter().zip(&self.keys).zip(&self.pkeys) {
            prefetch(&stage.slots, key, nctx);
            if stage.prog.x & X_PARENT != 0 {
                prefetch(&stage.pslots, pkey, nctx);
            }
        }
        for i in 0..self.stages.len() {
            let stage = &mut self.stages[i];
            self.at[i] = find(&mut stage.slots, self.keys[i], nctx, learn);
            self.dv[i] = if stage.prog.x & X_DIV != 0 { diversity(&stage.slots, self.at[i]) } else { 0 };
            if stage.prog.x & X_PARENT != 0 {
                self.pat[i] = find(&mut stage.pslots, self.pkeys[i], nctx, learn);
            }
        }
    }

    pub fn begin(&mut self, row: &[u32; NATOMS], learn: bool) {
        self.c0 = 1;
        self.j = 1;
        let tables = self.hp.sel;
        for (i, stage) in self.stages.iter().enumerate() {
            self.keys[i] = key_of(&stage.prog.atoms, |a| row[a]);
            self.pkeys[i] = if stage.prog.x & X_PARENT != 0 { key_of(&self.patoms[i], |a| row[a]) } else { 0 };
            self.tabs[i] = stage.prog.sel.map_or(0, |a| 1 + table_of(row[a], tables));
        }
        self.locate(0, learn);
    }

    /// The probability, in 4096ths, that the next bit is 1.
    pub fn predict(&mut self) -> u32 {
        let lut = &*LUT;
        let mut p = 2048u32;
        for i in 0..self.stages.len() {
            let stage = &self.stages[i];
            let state = slot_state(lut, &stage.slots, self.at[i], self.j);
            if stage.prog.x == 0 {
                (p, self.near[i]) = calibrate(lut, &stage.calib, self.tabs[i] * CAL_TABLE, state, p, &self.hp);
            } else {
                let pstate = if stage.prog.x & X_PARENT != 0 { slot_state(lut, &stage.pslots, self.pat[i], self.j) } else { 0 };
                (self.xi[i], self.sx[i]) = extra(lut, stage.prog.x, self.dv[i], state, pstate);
                (p, self.near[i]) = calibrate_x(lut, &stage.calib, self.tabs[i], state, self.sx[i], self.xi[i], stage.prog.xs(), p, &self.hp);
            }
        }
        p
    }

    pub fn update(&mut self, bit: u32, learn: bool) {
        if learn {
            for (i, stage) in self.stages.iter_mut().enumerate() {
                if stage.prog.x == 0 {
                    learn_cells(&mut stage.calib, self.tabs[i] * CAL_TABLE, self.near[i], bit as usize, &self.hp);
                } else {
                    learn_cells_x(&mut stage.calib, self.tabs[i], self.near[i], self.xi[i], stage.prog.xs(), self.sx[i], bit as usize, &self.hp);
                }
                bump(&mut stage.slots, self.at[i], self.j, bit as usize, self.hp.decay);
                if stage.prog.x & X_PARENT != 0 {
                    bump(&mut stage.pslots, self.pat[i], self.j, bit as usize, self.hp.decay);
                }
            }
        }
        self.c0 = self.c0 * 2 + bit;
        self.j = self.j * 2 + bit as usize;
        if (16..32).contains(&self.c0) {
            self.j = 1;
            self.locate(self.c0, learn);
        }
    }
}

// ------------------------------------------------------------------------------------------
// The pipelined run
//
// While a text is counted or coded, every bit is known in advance, so a stage's work on byte i
// depends on three things and no more: its own tables, the atoms of byte i, and the eight
// probabilities the stage before it gave to the bits of byte i. Nothing flows backwards. A
// pipeline of threads follows from that: some threads read the atoms, and each stage, or a few
// consecutive stages, runs on a thread of its own.
//
// A block of up to `BLOCK` bytes travels the chain of threads as one message. The atoms come
// first. `Atoms` is a state machine over the text, but reading a row off its state (`get`, three
// quarters of what the atoms cost) changes nothing, so there may be several copies of the
// atoms in a row of threads, each taking in every byte of the block (`push`) and reading the rows
// of every k-th byte only (`run_copy`); a block leaves the last copy with every row filled in.
// The first copy starts a block off from the free ones and sets every probability in it to 2048
// (what the first stage is handed). Each worker then runs its stages over the block, in order,
// each reading the probability a bit holds and overwriting it with its own (`run_block` reads a
// bit's probability before it writes it, so one array serves the whole chain); the last worker
// hands the block to the sink, which reads the probabilities of the whole chain and returns the
// block to the first copy. The blocks are made once and their number is fixed, so the first copy
// can run ahead of the slowest worker by that many blocks and no more: memory is bounded, and that
// is the whole of the back-pressure. Every link is in order and has one sender and one receiver,
// so a stage meets the bytes of the text one after another exactly as it does in `run_stage` and
// in `Chain`, its tables are touched by its own worker alone, and each copy of the atoms meets
// the bytes in order as well.
//
// What must be kept when a stage gains a kind of state or a step:
//  - The arithmetic of a stage at a byte exists three times: `run_stage`, `Chain` (`begin`,
//    `locate`, `predict`, `update`) and `Stage::run_block`. They must stay the same arithmetic in
//    the same order. `gate --check` compares the first two over a whole text, and the last two by
//    fitting the text twice, as `Chain` does and as the pipeline does, and requiring that every
//    stage then holds the same (`Stage` derives `PartialEq`, so a field added to it is compared
//    without anyone remembering to add it to the check).
//  - A stage's state must be a field of `Stage`: the workers borrow the stages and nothing else
//    of the chain, and give them back as they were left. Only what a stage computes from its own
//    tables, the atoms and the probability it is handed may be added. State shared between
//    stages, or anything a stage takes from a stage after it, cannot go down a pipeline as it
//    stands.
//  - A stage reads the atoms through the row (`Block::rows`) and nothing else of the text so far:
//    what depends on the text so far belongs in the atoms. Every entry of the row must be written
//    by `Atoms::get` every time (the row a copy is handed is the block's, not the one it wrote
//    for the byte before), and `get` must change nothing (a copy skips most of the `get`s). Both
//    hold now; `gate --check` shows a break on any text that exercises it.
//  - The bytes of a block are the text's own, read by every thread from the same slice.
// ------------------------------------------------------------------------------------------

/// Bytes in a block of the pipelined run: a few hundred microseconds of one stage's work, so
/// handing a block on costs nothing against it, and the rows of one block stay in a core's cache.
const BLOCK: usize = 1024;
/// How many bytes ahead of the one a stage is counting it asks for the slots of. The bytes are
/// known, so the slots of later ones can be asked for early; this changes nothing it computes.
const AHEAD: usize = 4;

/// Print what each thread of a pipelined run did with its time, when the run ends.
pub static STATS: AtomicBool = AtomicBool::new(false);

/// A run of bytes on its way down the pipeline: the atoms' row of each byte, and the probability
/// of a 1 for each of its bits as the stages it has passed left it.
struct Block {
    start: usize,
    len: usize,
    rows: Vec<[u32; NATOMS]>,
    p: Vec<u16>,
}

impl Block {
    fn new() -> Block {
        Block { start: 0, len: 0, rows: vec![[0; NATOMS]; BLOCK], p: vec![0; BLOCK * 8] }
    }
}

/// What a stage's thread works out for the bytes of the block in hand before it counts them.
#[derive(Default)]
struct Scratch {
    keys: Vec<u32>,
    pkeys: Vec<u32>,
    tabs: Vec<u32>,
}

#[inline]
fn prefetch_byte(slots: &Table, pslots: &Table, parent: bool, key: u32, pkey: u32, byte: u8) {
    let second = 16 | (byte >> 4) as u32;
    prefetch(slots, key, 0);
    prefetch(slots, key, second);
    if parent {
        prefetch(pslots, pkey, 0);
        prefetch(pslots, pkey, second);
    }
}

impl Stage {
    /// `run_stage` over one block of a pipelined run, without scoring. `p` holds the probability
    /// of a 1 for each bit of `data`, as the stages before this one left it, and is overwritten
    /// with this stage's; `rows` are the atoms of those bytes. The counting is `run_stage`'s, in
    /// its order; the only addition is asking early for the slots of the bytes a few ahead.
    fn run_block(&mut self, hp: &Hp, rows: &[[u32; NATOMS]], data: &[u8], p: &mut [u16], learn: bool, sc: &mut Scratch) {
        let lut = &*LUT;
        let Stage { prog, slots, pslots, calib } = self;
        let xs = prog.xs();
        let parent = prog.x & X_PARENT != 0;
        let patoms = if parent { prog.parent_atoms() } else { Vec::new() };
        let n = data.len();
        sc.keys.clear();
        sc.pkeys.clear();
        sc.tabs.clear();
        for row in rows {
            sc.keys.push(key_of(&prog.atoms, |a| row[a]));
            sc.pkeys.push(if parent { key_of(&patoms, |a| row[a]) } else { 0 });
            sc.tabs.push(prog.sel.map_or(0, |a| 1 + table_of(row[a], hp.sel)) as u32);
        }
        let (keys, pkeys, tabs) = (&sc.keys[..], &sc.pkeys[..], &sc.tabs[..]);
        for j in 0..AHEAD.min(n) {
            prefetch_byte(slots, pslots, parent, keys[j], pkeys[j], data[j]);
        }
        for i in 0..n {
            if i + AHEAD < n {
                prefetch_byte(slots, pslots, parent, keys[i + AHEAD], pkeys[i + AHEAD], data[i + AHEAD]);
            }
            let (key, pkey, t) = (keys[i], pkeys[i], tabs[i] as usize);
            let byte = data[i] as u32;
            let mut c0 = 1u32;
            for nib in 0..2usize {
                let nctx = if nib == 0 { 0 } else { c0 };
                let at = find(slots, key, nctx, learn);
                let pat = if parent { find(pslots, pkey, nctx, learn) } else { MISS };
                let dv = if prog.x & X_DIV != 0 { diversity(slots, at) } else { 0 };
                let mut j = 1usize;
                for k in 0..4usize {
                    let i_bit = i * 8 + nib * 4 + k;
                    let bit = ((byte >> (7 - (nib * 4 + k))) & 1) as usize;
                    let p_prev = p[i_bit] as u32;
                    let state = slot_state(lut, slots, at, j);
                    let pstate = if parent { slot_state(lut, pslots, pat, j) } else { 0 };
                    let (xi, sx) = extra(lut, prog.x, dv, state, pstate);
                    let (pr, near) = if prog.x == 0 { calibrate(lut, calib, t * CAL_TABLE, state, p_prev, hp) } else { calibrate_x(lut, calib, t, state, sx, xi, xs, p_prev, hp) };
                    if learn {
                        if prog.x == 0 {
                            learn_cells(calib, t * CAL_TABLE, near, bit, hp);
                        } else {
                            learn_cells_x(calib, t, near, xi, xs, sx, bit, hp);
                        }
                        bump(slots, at, j, bit, hp.decay);
                        if parent {
                            bump(pslots, pat, j, bit, hp.decay);
                        }
                    }
                    p[i_bit] = pr as u16;
                    j = j * 2 + bit;
                    c0 = c0 * 2 + bit as u32;
                }
            }
        }
    }
}

/// What a stage costs a byte, against a plain one (100): the extra index and the parent's
/// second table each add work.
fn stage_weight(prog: &Prog) -> u64 {
    100 + if prog.x != 0 { 30 } else { 0 } + if prog.x & X_PARENT != 0 { 50 } else { 0 }
}

/// The ends of at most `parts` runs of consecutive weights, cut so that the heaviest run is as
/// light as consecutive runs can make it.
fn partition(weights: &[u64], parts: usize) -> Vec<usize> {
    let runs = |cap: u64| -> usize {
        let (mut runs, mut load) = (1, 0u64);
        for &w in weights {
            if load + w > cap {
                runs += 1;
                load = 0;
            }
            load += w;
        }
        runs
    };
    let (mut lo, mut hi) = (weights.iter().copied().max().unwrap_or(0), weights.iter().sum::<u64>());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if runs(mid) <= parts {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let (mut ends, mut load) = (Vec::new(), 0u64);
    for (i, &w) in weights.iter().enumerate() {
        if load + w > lo {
            ends.push(i);
            load = 0;
        }
        load += w;
    }
    ends.push(weights.len());
    ends
}

/// What a thread of the pipeline did with its time, in seconds.
struct Spent {
    busy: f64,
    idle: f64,
    stages: Vec<f64>,
}

/// A worker: take a block from the thread before, run its stages over it, pass it on.
fn run_worker(stages: &mut [Stage], hp: &Hp, text: &[u8], learn: bool, rx: mpsc::Receiver<Block>, tx: mpsc::Sender<Block>) -> Spent {
    let mut sc = Scratch::default();
    let mut spent = Spent { busy: 0.0, idle: 0.0, stages: vec![0.0; stages.len()] };
    loop {
        let waited = Instant::now();
        let Ok(mut blk) = rx.recv() else { break };
        spent.idle += waited.elapsed().as_secs_f64();
        let Block { start, len, rows, p } = &mut blk;
        let (data, rows, p) = (&text[*start..*start + *len], &rows[..*len], &mut p[..*len * 8]);
        for (stage, took) in stages.iter_mut().zip(spent.stages.iter_mut()) {
            let began = Instant::now();
            stage.run_block(hp, rows, data, p, learn, &mut sc);
            *took += began.elapsed().as_secs_f64();
        }
        if tx.send(blk).is_err() {
            break;
        }
    }
    spent.busy = spent.stages.iter().sum();
    spent
}

/// What reads the atoms' rows for a pipeline. It is called for every byte of the text, in order,
/// and must take the byte in whatever else it does, as `train` does of the atoms after each byte.
/// Handed `Some(row)`, it must first write into `row` all the atoms for predicting that byte, as
/// `Atoms::get` does (every entry: the row it is handed is not the one it wrote last time). `get`
/// changes nothing, so a source that is handed `None` for some bytes is left in the state it
/// would have been in had it read their rows.
pub type RowSource<'a> = Box<dyn FnMut(usize, Option<&mut [u32; NATOMS]>) + Send + 'a>;

/// A copy of the atoms: take each block from the thread before, take in all its bytes, fill in the
/// rows of every `copies`-th one, pass it on. The first copy also starts the blocks off, from the
/// free ones, and ends the run when the text does.
fn run_copy(index: usize, copies: usize, len: usize, mut source: RowSource<'_>, rx: mpsc::Receiver<Block>, tx: mpsc::Sender<Block>) -> Spent {
    let first = index == 0;
    let (mut busy, mut idle) = (0.0, 0.0);
    let mut next = 0;
    loop {
        let waited = Instant::now();
        let Ok(mut blk) = rx.recv() else { break };
        let began = Instant::now();
        idle += (began - waited).as_secs_f64();
        if first {
            let n = BLOCK.min(len - next);
            (blk.start, blk.len) = (next, n);
            blk.p[..n * 8].fill(2048);
            next += n;
        }
        for k in 0..blk.len {
            let i = blk.start + k;
            source(i, if i % copies == index { Some(&mut blk.rows[k]) } else { None });
        }
        busy += began.elapsed().as_secs_f64();
        if tx.send(blk).is_err() || (first && next == len) {
            break;
        }
    }
    Spent { busy, idle, stages: Vec::new() }
}

/// What reading the atoms costs a byte, in the units of `stage_weight` (a plain stage is 100,
/// about a quarter of a microsecond where this was measured): taking a byte in, and reading the
/// row off the state, which is the larger part (477 and 1329 ns a byte on encyclopedia text).
const ATOMS_PUSH: u64 = 190;
const ATOMS_GET: u64 = 530;
/// The most copies of the atoms a pipeline keeps, each a copy of all of their state.
const MAX_COPIES: usize = 6;
/// A copy of the atoms is made only for this many bytes of text to read rows for.
const COPY_BYTES: usize = 500_000;

/// How `threads` threads are shared out: `copies` of the atoms, each taking in every byte and
/// reading the row of every `copies`-th, and the workers over runs of consecutive stages (`ends`).
/// Reading a row is most of what the atoms cost, so copies shorten it, but they leave fewer
/// threads for the stages. The split chosen is the one whose slowest part is quickest by the costs
/// above (a tie goes to fewer copies). This decides speed only, never what is computed.
fn plan(weights: &[u64], threads: usize, len: usize) -> (usize, Vec<usize>) {
    let threads = threads.max(2);
    let most = MAX_COPIES.min(threads - 1).min((len / COPY_BYTES).max(1));
    let mut best: Option<(u64, usize, Vec<usize>)> = None;
    for copies in 1..=most {
        let ends = partition(weights, (threads - copies).min(weights.len()));
        let mut from = 0;
        let heaviest = ends
            .iter()
            .map(|&end| {
                let load: u64 = weights[from..end].iter().sum();
                from = end;
                load
            })
            .max()
            .unwrap_or(0);
        let slowest = heaviest.max(ATOMS_PUSH + ATOMS_GET / copies as u64);
        if best.as_ref().is_none_or(|b| slowest < b.0) {
            best = Some((slowest, copies, ends));
        }
    }
    let (_, copies, ends) = best.unwrap();
    (copies, ends)
}

impl Chain {
    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    /// The first stage that differs from `other`'s in anything it holds (its tables, and any
    /// state a stage may gain: the comparison is the derived one), if any: the exact comparison
    /// of two fits of the same text.
    pub fn first_difference(&self, other: &Chain) -> Option<usize> {
        assert_eq!(self.stages.len(), other.stages.len());
        self.stages.iter().zip(&other.stages).position(|(a, b)| a != b)
    }

    /// What each table of the chain holds and did: every stage's own, then its parent's.
    pub fn table_info(&self) -> Vec<TableInfo> {
        let mut out = Vec::new();
        for (stage, s) in self.stages.iter().enumerate() {
            out.push(TableInfo { stage, parent: false, bits: s.slots.buckets.len().trailing_zeros(), narrow: s.slots.narrow, in_use: s.slots.in_use(), tally: s.slots.tally });
            if s.prog.x & X_PARENT != 0 {
                out.push(TableInfo { stage, parent: true, bits: s.pslots.buckets.len().trailing_zeros(), narrow: s.pslots.narrow, in_use: s.pslots.in_use(), tally: s.pslots.tally });
            }
        }
        out
    }

    /// Run `text` through every stage on `threads` threads: copies of the atoms (see `plan`), a
    /// worker for each run of consecutive stages, and this thread as the sink. With `learn` the
    /// stages count what they see; without, they only read.
    ///
    /// `sources(copies)` is asked for that many `RowSource`s, the first of which must be the
    /// atoms the text is being read into and the others copies of them as they stand; each is
    /// called for every byte in order. `sink(start, p)` is handed, in order, the probability of a
    /// 1 that the whole chain gave each bit of the bytes from `start` on (eight to a byte).
    /// Afterwards the chain is as it would be had `train` (or `encode`) run the text with the same
    /// `learn`, and the first source has been through every byte, as `train` leaves the atoms.
    pub fn pipeline<'a, M, S>(&mut self, text: &[u8], threads: usize, learn: bool, sources: M, mut sink: S)
    where
        M: FnOnce(usize) -> Vec<RowSource<'a>>,
        S: FnMut(usize, &[u16]),
    {
        assert!(!self.stages.is_empty(), "a pipeline needs a stage");
        let hp = self.hp;
        let weights: Vec<u64> = self.stages.iter().map(|s| stage_weight(&s.prog)).collect();
        let (copies, ends) = plan(&weights, threads, text.len());
        let sources = sources(copies);
        assert_eq!(sources.len(), copies, "a source for each copy of the atoms");
        let _ = &*LUT; // built here, not by whichever thread asks first
        let began = Instant::now();
        let (free_tx, free_rx) = mpsc::channel::<Block>();
        for _ in 0..2 * (copies + ends.len()) + 4 {
            free_tx.send(Block::new()).unwrap();
        }
        let mut link_rx = free_rx;
        let mut sink_busy = 0.0;
        let (readers, workers) = std::thread::scope(|scope| {
            let hp = &hp;
            let mut readers = Vec::new();
            for (index, source) in sources.into_iter().enumerate() {
                let (tx, next_rx) = mpsc::channel::<Block>();
                let rx = std::mem::replace(&mut link_rx, next_rx);
                readers.push(scope.spawn(move || run_copy(index, copies, text.len(), source, rx, tx)));
            }
            let mut rest = &mut self.stages[..];
            let mut handles = Vec::new();
            let mut from = 0;
            for &end in &ends {
                let (mine, tail) = rest.split_at_mut(end - from);
                rest = tail;
                let (tx, next_rx) = mpsc::channel::<Block>();
                let rx = std::mem::replace(&mut link_rx, next_rx);
                handles.push(scope.spawn(move || run_worker(mine, hp, text, learn, rx, tx)));
                from = end;
            }
            while let Ok(blk) = link_rx.recv() {
                let began = Instant::now();
                sink(blk.start, &blk.p[..blk.len * 8]);
                sink_busy += began.elapsed().as_secs_f64();
                let _ = free_tx.send(blk);
            }
            (readers.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(), handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>())
        });
        if STATS.load(Ordering::Relaxed) {
            eprintln!("pipeline: {} bytes in {:.2} s on {} threads ({copies} copies of the atoms, {} workers, sink); blocks of {BLOCK} bytes", text.len(), began.elapsed().as_secs_f64(), copies + ends.len() + 1, ends.len());
            for (j, spent) in readers.iter().enumerate() {
                eprintln!("  atoms copy {j}       busy {:>7.2} s   waiting for a block   {:>7.2} s", spent.busy, spent.idle);
            }
            let mut from = 0;
            for (spent, &end) in workers.iter().zip(&ends) {
                let per: Vec<String> = spent.stages.iter().map(|s| format!("{s:.2}")).collect();
                eprintln!("  stages {:>2}..{:<2}      busy {:>7.2} s   waiting for a block   {:>7.2} s   [{}]", from, end, spent.busy, spent.idle, per.join(" "));
                from = end;
            }
            eprintln!("  sink               busy {sink_busy:>7.2} s");
        }
    }
}

/// Fixed-point code length to bits per byte.
pub fn bits_per_byte(cost: u64, bytes: usize) -> f64 {
    cost as f64 / 65536.0 / bytes as f64
}

/// A table run on its own over a sample of the contexts that would meet it: a table `2^r` times
/// smaller that is shown one context in `2^r` (chosen by a hash of the context, so a chosen
/// context is shown every time it comes) behaves, in how often it misses, as the full table
/// would on all of them. `abacus` uses it to see what a table size would do before paying for it.
pub struct Sim {
    table: Table,
    decay: bool,
}

impl Sim {
    pub fn new(bits: u32, hp: &Hp) -> Sim {
        Sim { table: Table::new(bits, hp.narrow, hp), decay: hp.decay }
    }

    /// A nibble's lookup, and the counting of the four bits it holds, as a learning table does.
    pub fn access(&mut self, key: u32, nctx: u32, nibble: u32) {
        let at = find(&mut self.table, key, nctx, true);
        let mut j = 1usize;
        for k in (0..4).rev() {
            let bit = ((nibble >> k) & 1) as usize;
            bump(&mut self.table, at, j, bit, self.decay);
            j = j * 2 + bit;
        }
    }

    pub fn tally(&self) -> &Tally {
        &self.table.tally
    }
}
