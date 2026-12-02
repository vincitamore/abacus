//! Atoms: the primitive readings of the history that context programs are built from.
//!
//! An atom is a u32 that depends only on the bytes already seen. A context program is a
//! set of atoms; its key at a position is a hash of their values. Everything the model
//! can condition on is named here, so this file is the model's whole view of the past.
//!
//! Some atoms read indexes of the text seen so far (the repeat atoms `mb`, `ml`, `m4`, and the
//! recall atoms from `m3` on: the byte that followed the last occurrence of a context, how long
//! ago and how steadily, a second match model, the speaker's label a line is likely to repeat).
//! An index records only while `learn` holds. The model's counts are frozen past the fitting
//! text, but in the recall mode the indexes go on, so the model can use what it has just read.

use crate::classes::{is_word_byte, word_hash_step, ClassMap};
use crate::states::{StateMaps, LEVELS, NO_STATE};
use std::sync::Arc;

pub const NATOMS: usize = 86;

pub const ATOM_NAMES: [&str; NATOMS] = [
    "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", // the previous eight bytes
    "w0",   // hash of the word being written (letters since the last non-letter)
    "w1", "w2", "w3", // hashes of the three words before it
    "wl",   // length of the word being written, capped
    "c1", "c2", "c3", // character class of the previous three bytes
    "col",  // column in the line, capped
    "ab",   // the byte above, in the previous line
    "l1",   // first byte of this line
    "lw",   // hash of this line's first word, once complete
    "sp",   // hash of the last line that ended in a colon (the speaker)
    "lsb",  // lines since a blank line, capped
    "mb",   // byte predicted by the longest earlier match of the recent text
    "ml",   // length of that match, bucketed
    "m4",   // byte that followed the last occurrence of the previous four bytes
    "pp",   // last punctuation byte
    "pd",   // distance to it, capped
    "cw",   // case pattern of the word being written
    "cw1",  // case pattern of the previous word
    "wpos", // words so far in this line, capped
    "k1", "k2", "k3", // learned class of each of the three previous words (first class map)
    "j1", "j2", // the same for the two previous words under a second, coarser class map
    "s2", "s4", "s8", "s16", // learned state of the last 2, 4, 8, 16 bytes (see states.rs)
    "rb",   // byte predicted from recent speakers, phrases, proper names, or words
    "rq",   // source and specificity of `rb`
    "vp",   // verse or prose state of the current speech and scene
    "syl",  // vowel groups so far in this line, capped
    // What the text read so far recalls. These indexes record only while `learn` holds, so in the
    // frozen mode they stop at the fitting text and in the recall mode they go on.
    "m3", "a3", // byte that followed the last occurrence of the previous three bytes; its standing (see `Seen`)
    "m6", "a6", // the same for the previous six bytes
    "mc", "mcl", // byte predicted by a second match model that starts from a 12-byte match, and its length, bucketed
    "wp", "wpa", // byte that followed the last occurrence of the word being written, so far; its standing
    "wq", "wqa", // the same given the previous word too (before a word: given the previous word and what came between)
    "wr",   // the same given the two previous words
    "wd",   // how long ago the previous word was last seen, bucketed
    "pb", "pv", // byte the most specific of those predictors expects, and which it was and how many of the others agree
    "i3", "iq", // the last two different followers of the previous three bytes; of the previous word and the prefix
    "m2", "a2", // byte that followed the last occurrence of the previous two bytes; its standing
    "a4",   // the standing of the last follower of the previous four bytes (`m4` names the byte)
    "wra",  // the standing of the byte `wr` names
    "pc",   // the runner-up: the most specific prediction that differs from `pb`
    "pa",   // how many predictors agree with `pb` and how many differ, alone
    "md", "mcd", // how long ago the match `mb` follows, and the long match `mc`, was seen, bucketed
    "tb", "tr", "tc", // in the first line after a blank line: the byte a recent speaker's label (a line ending in a colon) predicts, which of them it was, and the next best
    // Readings of encyclopedia text (XML and wiki markup); see `WikiState`.
    "xb",   // byte predicted from XML/HTML tags, wiki links, URLs, titles, or clean local words
    "xq",   // source and specificity tier of `xb`
    "xs",   // XML element or wiki markup scope (0..16)
    "xd",   // open paired delimiters, quote/HTML state, and parameter-value flag (0..64)
    "num",  // digit run, year, date, decimal, or thousands-group shape (0..24)
    "xc",   // fine punctuation and UTF-8 multi-byte position class of `b1` (0..16)
    "tk",   // learned class of the last clean prose word or numeric token
    // Readings of tokenized encyclopedia prose and bounded-window article context; see `WtState`.
    "wmb",  // byte predicted by bounded 64 KiB article-prioritized voted match model
    "wmq",  // quality, article-scope, and unanimity tier of `wmb` (0..16)
    "wmc",  // runner-up byte prediction to `wmb`
    "alb",  // byte predicted by current-article lexicon (with word-end space) or heading/<unk>/@-@ closure
    "alq",  // specificity and uniqueness tier of `alb` (0..16)
    "wk1",  // learned word or structural token class of the previous whitespace-delimited token
    "wsd",  // sentence token progression, post-comma offset, and open quote/paren/heading scope (0..16)
    // Second-pass readings of current-article token-followers and context-weighted lexicon; see `Wt2State`.
    "wfb",  // byte predicted by current-article token-followers and context-weighted extended lexicon
    "wfq",  // specificity, unanimity, position, and wmb/alb agreement tier of `wfb` (0..16)
];

pub fn atom_index(name: &str) -> Option<usize> {
    ATOM_NAMES.iter().position(|n| *n == name)
}

/// Atoms that read a learned class map; they are constant when the model has none.
pub const CLASS_ATOMS: [std::ops::Range<usize>; 2] = [30..33, 33..35];

/// The atoms that read a learned state map, one per level; constant where the model has no such level.
pub const STATE_ATOMS: std::ops::Range<usize> = 35..39;

/// What the model learns from the fitting text before the pass: word classes and byte states.
pub struct Learned {
    pub classes: Vec<Arc<ClassMap>>,
    pub states: Arc<StateMaps>,
}

const MATCH_MIN: usize = 5;
const MATCH_MAX: u32 = 32;
const MATCH_BITS: u32 = 22;
fn is_vowel(b: u8) -> bool {
    matches!(b.to_ascii_lowercase(), b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

fn push_mru<const W: usize, const N: usize>(buf: &mut [[u8; W]; N], lens: &mut [u8; N], count: &mut usize, item: &[u8]) {
    let l = item.len();
    if l == 0 || l > W {
        return;
    }
    let mut pos = *count;
    for i in 0..*count {
        if lens[i] as usize == l && &buf[i][..l] == item {
            pos = i;
            break;
        }
    }
    if pos == *count {
        if *count < N {
            *count += 1;
        } else {
            pos = N - 1;
        }
    }
    for i in (1..=pos).rev() {
        buf[i] = buf[i - 1];
        lens[i] = lens[i - 1];
    }
    buf[0][..l].copy_from_slice(item);
    lens[0] = l as u8;
}

/// The second match model starts only from a match this long, and is followed up to `LONG_MAX`.
const LONG_MIN: usize = 12;
const LONG_MAX: u32 = 48;
/// log2 of the entries in each follower index, in the order listed under `NFOLLOW`: the word
/// contexts and the 2-byte context have fewer distinct values than the long byte contexts.
const FOLLOW_BITS: [u32; NFOLLOW] = [22, 22, 21, 21, 21, 22, 18];
/// log2 of the entries in the table that remembers when each word was last completed.
const WLAST_BITS: u32 = 20;
/// Follower indexes: previous 3 bytes, previous 6, the word prefix, previous word and prefix, two
/// previous words and prefix, previous 4 bytes, previous 2.
const NFOLLOW: usize = 7;
/// The follower indexes over byte contexts: the index, and how many bytes of context.
const BYTE_FOLLOW: [(usize, usize); 4] = [(0, 3), (1, 6), (5, 4), (6, 2)];
/// How many speakers' labels are kept.
const LABELS: usize = 8;

fn class(b: u8) -> u32 {
    match b {
        b'a'..=b'z' => 1,
        b'A'..=b'Z' => 2,
        b'0'..=b'9' => 3,
        b' ' => 4,
        b'\n' => 5,
        _ => 6,
    }
}

fn hash_tail(hist: &[u8], len: usize, bits: u32) -> usize {
    let mut h = 0x2545_F491u32;
    for &b in &hist[hist.len() - len..] {
        h = (h ^ b as u32).wrapping_mul(0x9E37_79B1);
    }
    (h >> (32 - bits)) as usize
}

#[inline]
fn hmix(h: u64, v: u64) -> u64 {
    let x = (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^ (x >> 29)
}

/// How long ago, in bytes: within 16, 128, 1024, 8192, or longer.
fn distance_bucket(d: usize) -> u32 {
    match d {
        0..=16 => 0,
        17..=128 => 1,
        129..=1024 => 2,
        1025..=8192 => 3,
        _ => 4,
    }
}

/// What a follower index holds for the current context: where the byte that followed its last
/// occurrence is (0: it has not occurred), how many times in a row that same byte followed, and
/// the most recent different follower before them (a byte plus one; 0: none).
#[derive(Clone, Copy)]
struct Seen {
    slot: usize,
    chk: u64,
    pos: usize,
    run: u32,
    prev: u32,
}

impl Seen {
    /// No context at this position: nothing is looked up or recorded.
    const NONE: Seen = Seen { slot: usize::MAX, chk: 0, pos: 0, run: 0, prev: 0 };
}

/// A table from a hashed context to what followed it the last time it was seen. An entry packs the
/// position of that follower (32 bits), the run of equal followers (8), the byte before the run if
/// it differed (9) and a check of the hash (15), so a context that lost its slot to another is not
/// mistaken for it.
#[derive(Clone)]
struct Follow {
    shift: u32,
    table: Vec<u64>,
}

impl Follow {
    fn new(bits: u32) -> Self {
        Follow { shift: 64 - bits, table: vec![0; 1 << bits] }
    }

    fn look(&self, h: u64) -> Seen {
        let slot = (h >> self.shift) as usize;
        let chk = (h >> 16) & 0x7FFF;
        let e = self.table[slot];
        if e != 0 && e >> 49 == chk {
            Seen { slot, chk, pos: (e & 0xFFFF_FFFF) as usize, run: ((e >> 32) & 0xFF) as u32, prev: ((e >> 40) & 0x1FF) as u32 }
        } else {
            Seen { slot, chk, pos: 0, run: 0, prev: 0 }
        }
    }

    /// `b` has just been appended to `hist`; it is the follower of the context `s` was looked up for.
    fn record(&mut self, s: &Seen, hist: &[u8], b: u8) {
        if s.slot == usize::MAX {
            return;
        }
        let (run, prev) = if s.pos > 0 {
            let old = hist[s.pos];
            if old == b {
                ((s.run + 1).min(255), s.prev)
            } else {
                (1, old as u32 + 1)
            }
        } else {
            (1, 0)
        };
        self.table[s.slot] = ((hist.len() - 1) as u64) | ((run as u64) << 32) | ((prev as u64) << 40) | (s.chk << 49);
    }
}

/// A match model that follows the last occurrence of the previous `LONG_MIN` bytes for as long as
/// the text keeps repeating it.
#[derive(Clone)]
struct Matcher {
    table: Vec<u32>,
    ptr: usize,
    len: u32,
}

impl Matcher {
    fn new() -> Self {
        Matcher { table: vec![0; 1 << MATCH_BITS], ptr: 0, len: 0 }
    }

    /// `b` has just been appended to `hist`.
    fn step(&mut self, hist: &[u8], b: u8, learn: bool) {
        let n = hist.len();
        if self.ptr > 0 && hist[self.ptr] == b {
            self.len = (self.len + 1).min(LONG_MAX);
            self.ptr += 1;
        } else {
            self.len = 0;
            self.ptr = 0;
        }
        if n >= LONG_MIN {
            let key = hash_tail(hist, LONG_MIN, MATCH_BITS);
            if self.ptr == 0 {
                let cand = self.table[key] as usize;
                if cand > 0 {
                    let mut l = 0usize;
                    while l < LONG_MAX as usize && cand > l && hist[cand - 1 - l] == hist[n - 1 - l] {
                        l += 1;
                    }
                    if l >= LONG_MIN {
                        self.ptr = cand;
                        self.len = l as u32;
                    }
                }
            }
            if learn {
                self.table[key] = n as u32;
            }
        }
    }
}

/// The running state behind the atoms. `push` consumes one byte; `get` reads the atoms
/// for predicting the next one.
#[derive(Clone)]
pub struct Atoms {
    classes: Vec<Arc<ClassMap>>,
    states: Arc<StateMaps>,
    k: [u32; 3],
    j: [u32; 2],
    hist: Vec<u8>,
    w0: u32,
    wl: u32,
    ups: u32,
    first_up: bool,
    w: [u32; 3],
    cw1: u32,
    wpos: u32,
    line_start: usize,
    prev_line_start: usize,
    line_hash: u32,
    lw: u32,
    lw_done: bool,
    sp: u32,
    lsb: u32,
    pp: u32,
    pd: u32,
    match_table: Vec<u32>,
    mptr: usize,
    mlen: u32,
    m4_table: Vec<u16>,
    m4_key: usize,
    /// last followers of: the previous 3 bytes, the previous 6, the word prefix, the previous word and prefix, the two previous words and prefix
    follow: [Follow; NFOLLOW],
    /// what each of them holds for the position about to be predicted
    seen: [Seen; NFOLLOW],
    /// hash of the bytes that are not letters since the last word
    gap: u32,
    long: Matcher,
    /// where each word was last completed (a hash of the word picks the entry), and how long ago the previous word last was
    wlast: Vec<u32>,
    wd: u32,
    /// start and length of the lines that ended in a colon, most recent first
    labels: [(usize, usize); LABELS],
    nlabels: usize,
    /// `st[l][t % 16]`: the level-l state of the span of bytes ending at byte t, for the last
    /// sixteen bytes (a level reads the one below at most eight bytes back)
    st: [[u16; 16]; LEVELS],
    speakers: [[u8; 32]; 16],
    speaker_lens: [u8; 16],
    num_speakers: usize,
    last_sp1: [u8; 32],
    last_sp1_len: u8,
    last_sp2: [u8; 32],
    last_sp2_len: u8,
    proper_words: [[u8; 20]; 32],
    proper_lens: [u8; 32],
    num_proper: usize,
    recent_words: [[u8; 20]; 128],
    recent_lens: [u8; 128],
    num_recent: usize,
    cur_word: [u8; 20],
    word_start: usize,
    clause_start: bool,
    syl: u32,
    prev_vowel: bool,
    speech_lower: bool,
    speech_long: bool,
    prev_speech_prose: bool,
    prev_speech_line_len: usize,
    last_speech_end_len: usize,
    rec_wpos: [(u32, u32, u32); 256],
    rec_wpos_head: usize,
    rec_wpos_len: usize,
    last_w1_end: usize,
    f_cands: [(u32, u8); 2],
    wiki: Box<WikiState>,
    wt: Box<WtState>,
    wt2: Box<Wt2State>,
}

impl Atoms {
    pub fn new(learned: &Learned) -> Self {
        Atoms {
            classes: learned.classes.clone(),
            states: learned.states.clone(),
            st: [[NO_STATE; 16]; LEVELS],
            k: [0; 3],
            j: [0; 2],
            hist: Vec::new(),
            w0: 0,
            wl: 0,
            ups: 0,
            first_up: false,
            w: [0; 3],
            cw1: 0,
            wpos: 0,
            line_start: 0,
            prev_line_start: 0,
            line_hash: 0,
            lw: 0,
            lw_done: false,
            sp: 0,
            lsb: 0,
            pp: 0,
            pd: 0,
            match_table: vec![0; 1 << MATCH_BITS],
            mptr: 0,
            mlen: 0,
            m4_table: vec![0; 1 << MATCH_BITS],
            m4_key: 0,
            speakers: [[0; 32]; 16],
            speaker_lens: [0; 16],
            num_speakers: 0,
            last_sp1: [0; 32],
            last_sp1_len: 0,
            last_sp2: [0; 32],
            last_sp2_len: 0,
            proper_words: [[0; 20]; 32],
            proper_lens: [0; 32],
            num_proper: 0,
            recent_words: [[0; 20]; 128],
            recent_lens: [0; 128],
            num_recent: 0,
            cur_word: [0; 20],
            word_start: 0,
            clause_start: true,
            syl: 0,
            prev_vowel: false,
            speech_lower: false,
            speech_long: false,
            prev_speech_prose: false,
            prev_speech_line_len: 0,
            last_speech_end_len: 0,
            rec_wpos: [(0, 0, 0); 256],
            rec_wpos_head: 0,
            rec_wpos_len: 0,
            last_w1_end: usize::MAX,
            f_cands: [(0, 0); 2],
            follow: std::array::from_fn(|i| Follow::new(FOLLOW_BITS[i])),
            seen: [Seen::NONE; NFOLLOW],
            gap: 0,
            long: Matcher::new(),
            wlast: vec![0; 1 << WLAST_BITS],
            wd: 0,
            labels: [(0, 0); LABELS],
            nlabels: 0,
            wiki: Box::new(WikiState::new()),
            wt: Box::new(WtState::new()),
            wt2: Box::new(Wt2State::new()),
        }
    }

    /// While the first line after a blank line is being written: the speaker's label it most
    /// likely repeats. The recent labels are tried two back, three back, the last, then the older
    /// ones, and the first whose text begins as this line does gives its next byte. Answers that
    /// byte (plus one), the label's place in that order (plus one) and the next byte of the first
    /// later label that differs from it.
    fn turn(&self) -> (u32, u32, u32) {
        if self.lsb != 0 || self.nlabels == 0 {
            return (0, 0, 0);
        }
        let typed = &self.hist[self.line_start..];
        let col = typed.len();
        let mut first = (0, 0);
        for (rank, i) in [1usize, 2, 0, 3, 4, 5, 6, 7].into_iter().enumerate() {
            if i >= self.nlabels {
                continue;
            }
            let (start, len) = self.labels[i];
            if col > len || self.hist[start..start + col] != *typed {
                continue;
            }
            let next = self.hist[start + col] as u32 + 1;
            if first.0 == 0 {
                first = (next, rank as u32 + 1);
            } else if next != first.0 {
                return (first.0, first.1, next);
            }
        }
        (first.0, first.1, 0)
    }

    fn case_pattern(&self) -> u32 {
        if self.wl == 0 {
            0
        } else if self.ups == self.wl && self.wl > 1 {
            3
        } else if self.first_up {
            2
        } else {
            1
        }
    }

    /// Look up what each follower index holds for the context the next byte is predicted in.
    fn look(&mut self) {
        let n = self.hist.len();
        for (i, k) in BYTE_FOLLOW {
            self.seen[i] = if n >= k {
                let h = self.hist[n - k..].iter().fold(0x100 + k as u64, |h, &c| hmix(h, c as u64 + 1));
                self.follow[i].look(h)
            } else {
                Seen::NONE
            };
        }
        let (w0, wl, p1, p2, gap) = (self.w0 as u64, self.wl as u64, self.w[0] as u64, self.w[1] as u64, self.gap as u64);
        let (hp, hq, hr) = if self.wl > 0 {
            let h = hmix(hmix(0x100 + self.case_pattern() as u64, w0), wl);
            (Some(hmix(0x57, h)), Some(hmix(hmix(0x58, p1), h)), Some(hmix(hmix(hmix(0x59, p2), p1), h)))
        } else {
            (None, Some(hmix(hmix(0x5A, p1), gap)), Some(hmix(hmix(hmix(0x5B, p2), p1), gap)))
        };
        self.seen[2] = hp.map_or(Seen::NONE, |h| self.follow[2].look(h));
        self.seen[3] = hq.map_or(Seen::NONE, |h| self.follow[3].look(h));
        self.seen[4] = hr.map_or(Seen::NONE, |h| self.follow[4].look(h));
    }

    /// The follower a `Seen` recalls (a byte plus one; 0: none) and its standing: how many times in
    /// a row it followed, whether a different one came before, and how long ago it last did.
    fn follow_atoms(&self, s: &Seen) -> (u32, u32) {
        if s.pos == 0 {
            return (0, 0);
        }
        let standing = (s.run.min(3) - 1) * 2 + (s.prev != 0) as u32;
        (self.hist[s.pos] as u32 + 1, 1 + standing * 5 + distance_bucket(self.hist.len() - s.pos))
    }

    /// Consume one byte. With `learn` false the byte still joins the history (it is
    /// context), but the indexes (the match models, the followers, the word table) stop
    /// recording, so a frozen model retrieves only from text it was trained on.
    pub fn push(&mut self, b: u8, learn: bool) {
        // The match model checks its standing prediction against the byte that arrived.
        if self.mptr > 0 && self.hist[self.mptr] == b {
            self.mlen = (self.mlen + 1).min(MATCH_MAX);
            self.mptr += 1;
        } else {
            self.mlen = 0;
            self.mptr = 0;
        }
        if learn && self.hist.len() >= 4 {
            self.m4_table[self.m4_key] = b as u16 + 1;
        }
        self.hist.push(b);
        let n = self.hist.len();
        if learn {
            for (f, s) in self.follow.iter_mut().zip(&self.seen) {
                f.record(s, &self.hist, b);
            }
        }
        self.long.step(&self.hist, b, learn);
        for l in 0..self.states.levels() {
            let span = 2usize << l;
            let t = n - 1;
            let s = if n < span {
                NO_STATE
            } else if l == 0 {
                self.states.pair(self.hist[t - 1], b)
            } else {
                self.states.up(l, self.st[l - 1][(t - span / 2) & 15], self.st[l - 1][t & 15])
            };
            self.st[l][t & 15] = s;
        }

        if n - 1 == self.line_start && self.lsb >= 2 && b.is_ascii_lowercase() {
            self.speech_lower = true;
        }

        if is_word_byte(b) {
            if self.wl == 0 {
                self.first_up = b.is_ascii_uppercase();
                self.word_start = n - 1;
            }
            if b.is_ascii_uppercase() {
                self.ups += 1;
            }
            if (self.wl as usize) < 20 {
                self.cur_word[self.wl as usize] = b.to_ascii_lowercase();
            }
            let v = is_vowel(b);
            if v && !self.prev_vowel {
                self.syl = (self.syl + 1).min(15);
            }
            self.prev_vowel = v;
            self.w0 = word_hash_step(self.w0, b);
            self.wl += 1;
            self.gap = 0;
        } else {
            self.prev_vowel = false;
            if self.wl > 0 {
                let slot = (self.w0 >> (32 - WLAST_BITS)) as usize;
                let last = self.wlast[slot] as usize;
                self.wd = if last == 0 {
                    0
                } else {
                    match n - last {
                        0..=24 => 1,
                        25..=96 => 2,
                        97..=384 => 3,
                        385..=1536 => 4,
                        1537..=6144 => 5,
                        _ => 6,
                    }
                };
                if learn {
                    self.wlast[slot] = n as u32;
                }
                let end_pos = n - 1;
                let prev_w = self.w[0];
                let curr_w = self.w0;
                if (3..=20).contains(&(self.wl as usize)) {
                    let wlen = self.wl as usize;
                    let word_slice = self.cur_word;
                    let is_sp_w = self.lsb == 0;
                    let is_mid_cap = self.lsb >= 1 && self.first_up && self.word_start > self.line_start && !self.clause_start;
                    if is_sp_w || is_mid_cap {
                        push_mru(&mut self.proper_words, &mut self.proper_lens, &mut self.num_proper, &word_slice[..wlen]);
                    }
                    push_mru(&mut self.recent_words, &mut self.recent_lens, &mut self.num_recent, &word_slice[..wlen]);
                }

                self.f_cands = [(0, 0); 2];
                let mut found_pair = false;
                let mut found_single = false;
                for step in 0..self.rec_wpos_len {
                    let idx = (self.rec_wpos_head + 256 - 1 - step) & 255;
                    let (rw2, rw1, rpos) = self.rec_wpos[idx];
                    if rw1 == curr_w {
                        if !found_pair && prev_w != 0 && rw2 == prev_w {
                            self.f_cands[0] = (rpos, 2);
                            found_pair = true;
                        }
                        if !found_single && (self.wl >= 4 || self.first_up) {
                            self.f_cands[1] = (rpos, 1);
                            found_single = true;
                        }
                        if found_pair && found_single {
                            break;
                        }
                    }
                }
                self.rec_wpos[self.rec_wpos_head] = (prev_w, curr_w, end_pos as u32);
                self.rec_wpos_head = (self.rec_wpos_head + 1) & 255;
                if self.rec_wpos_len < 256 {
                    self.rec_wpos_len += 1;
                }
                self.last_w1_end = end_pos;
                self.cw1 = self.case_pattern();
                self.w = [self.w0, self.w[0], self.w[1]];
                if let Some(map) = self.classes.first() {
                    self.k = [map.class_of(self.w0) + 1, self.k[0], self.k[1]];
                }
                if let Some(map) = self.classes.get(1) {
                    self.j = [map.class_of(self.w0) + 1, self.j[0]];
                }
                if !self.lw_done {
                    self.lw = self.w0;
                    self.lw_done = true;
                }
                self.wpos = (self.wpos + 1).min(15);
                self.w0 = 0;
                self.wl = 0;
                self.ups = 0;
                self.first_up = false;
                self.clause_start = false;
            }
            if matches!(b, b'.' | b'?' | b'!' | b':' | b';') {
                self.clause_start = true;
            }
        }
        if !is_word_byte(b) {
            self.gap = (self.gap ^ (b as u32 + 1)).wrapping_mul(0x9E37_79B1);
        }

        if class(b) == 6 {
            self.pp = b as u32;
            self.pd = 0;
        } else {
            self.pd = (self.pd + 1).min(12);
        }

        if b == b'\n' {
            let line_len = n - 1 - self.line_start;
            let was_lsb = self.lsb;
            if line_len == 0 {
                if was_lsb >= 3 {
                    self.prev_speech_prose = self.speech_lower || self.speech_long;
                }
                self.last_speech_end_len = self.prev_speech_line_len;
                self.lsb = 0;
                self.speech_lower = false;
                self.speech_long = false;
                self.prev_speech_line_len = 0;
                self.clause_start = true;
            } else {
                self.lsb = (self.lsb + 1).min(15);
                if self.hist[n - 2] == b':' {
                    self.sp = self.line_hash;
                    if learn {
                        self.labels.rotate_right(1);
                        self.labels[0] = (self.line_start, line_len);
                        self.nlabels = (self.nlabels + 1).min(LABELS);
                    }
                    if was_lsb == 0 && line_len + 1 <= 32 {
                        // Promote previous speaker's words to front of proper_words as likely addressee.
                        if self.last_sp1_len >= 3 {
                            let sp1_body = &self.last_sp1[..(self.last_sp1_len as usize - 2)];
                            let mut ws = [0u8; 20];
                            let mut wl = 0usize;
                            for &sb in sp1_body.iter().chain(std::iter::once(&b' ')) {
                                if is_word_byte(sb) {
                                    if wl < 20 {
                                        ws[wl] = sb.to_ascii_lowercase();
                                    }
                                    wl += 1;
                                } else {
                                    if (3..=20).contains(&wl) {
                                        push_mru(&mut self.proper_words, &mut self.proper_lens, &mut self.num_proper, &ws[..wl]);
                                    }
                                    wl = 0;
                                }
                            }
                        }
                        let full_len = line_len + 1;
                        self.last_sp2 = self.last_sp1;
                        self.last_sp2_len = self.last_sp1_len;
                        self.last_sp1[..full_len].copy_from_slice(&self.hist[self.line_start..n]);
                        self.last_sp1_len = full_len as u8;
                        let sp_copy = self.last_sp1;
                        push_mru(&mut self.speakers, &mut self.speaker_lens, &mut self.num_speakers, &sp_copy[..full_len]);
                        self.clause_start = true;
                    }
                }
                if was_lsb >= 1 {
                    if line_len >= 50 {
                        self.speech_long = true;
                    }
                    self.prev_speech_line_len = line_len;
                }
            }
            self.prev_line_start = self.line_start;
            self.line_start = n;
            self.line_hash = 0;
            self.lw = 0;
            self.lw_done = false;
            self.wpos = 0;
            self.syl = 0;
            self.prev_vowel = false;
        } else {
            self.line_hash = (self.line_hash ^ (b as u32 + 1)).wrapping_mul(0x9E37_79B1);
        }
        if n >= MATCH_MIN {
            let key = hash_tail(&self.hist, MATCH_MIN, MATCH_BITS);
            if self.mptr == 0 {
                let cand = self.match_table[key] as usize;
                if cand > 0 {
                    let mut l = 0usize;
                    while l < MATCH_MAX as usize && cand > l && self.hist[cand - 1 - l] == self.hist[n - 1 - l] {
                        l += 1;
                    }
                    if l >= MATCH_MIN {
                        self.mptr = cand;
                        self.mlen = l as u32;
                    }
                }
            }
            if learn {
                self.match_table[key] = n as u32;
            }
        }
        if n >= 4 {
            self.m4_key = hash_tail(&self.hist, 4, MATCH_BITS);
        }
        self.look();
        self.wiki.push(b, &self.hist, self.classes.first().map(|m| m.as_ref()));
        self.wt.push(b, &self.hist, self.classes.first().map(|m| m.as_ref()));
        self.wt2.push(b, &self.hist);
    }

    /// The atoms for predicting the next byte.
    pub fn get(&self, out: &mut [u32; NATOMS]) {
        let n = self.hist.len();
        for k in 0..8 {
            out[k] = if n > k { self.hist[n - 1 - k] as u32 + 1 } else { 0 };
        }
        out[8] = self.w0;
        out[9] = self.w[0];
        out[10] = self.w[1];
        out[11] = self.w[2];
        out[12] = self.wl.min(15);
        for k in 0..3 {
            out[13 + k] = if n > k { class(self.hist[n - 1 - k]) } else { 0 };
        }
        let col = n - self.line_start;
        out[16] = col.min(63) as u32;
        let above = self.prev_line_start + col;
        out[17] = if self.line_start > 0 && above < self.line_start { self.hist[above] as u32 + 1 } else { 0 };
        out[18] = if col > 0 { self.hist[self.line_start] as u32 + 1 } else { 0 };
        out[19] = self.lw;
        out[20] = self.sp;
        out[21] = self.lsb;
        out[22] = if self.mptr > 0 { self.hist[self.mptr] as u32 + 1 } else { 0 };
        out[23] = match self.mlen {
            0 => 0,
            1..=6 => 1,
            7..=9 => 2,
            10..=15 => 3,
            16..=23 => 4,
            24..=31 => 5,
            _ => 6,
        };
        out[24] = if n >= 4 { self.m4_table[self.m4_key] as u32 } else { 0 };
        out[25] = self.pp;
        out[26] = self.pd;
        out[27] = self.case_pattern();
        out[28] = self.cw1;
        out[29] = self.wpos;
        out[30..33].copy_from_slice(&self.k);
        out[33..35].copy_from_slice(&self.j);
        for l in 0..LEVELS {
            out[STATE_ATOMS.start + l] = if l < self.states.levels() && n >= 2usize << l { self.st[l][(n - 1) & 15] as u32 + 1 } else { 0 };
        }
        let (m3, a3) = self.follow_atoms(&self.seen[0]);
        let (m6, a6) = self.follow_atoms(&self.seen[1]);
        let (wp, wpa) = self.follow_atoms(&self.seen[2]);
        let (wq, wqa) = self.follow_atoms(&self.seen[3]);
        let (wr, wra) = self.follow_atoms(&self.seen[4]);
        let mc = if self.long.ptr > 0 { self.hist[self.long.ptr] as u32 + 1 } else { 0 };
        out[43] = m3;
        out[44] = a3;
        out[45] = m6;
        out[46] = a6;
        out[47] = mc;
        out[48] = match self.long.len {
            0 => 0,
            1..=15 => 1,
            16..=19 => 2,
            20..=27 => 3,
            28..=39 => 4,
            _ => 5,
        };
        out[49] = wp;
        out[50] = wpa;
        out[51] = wq;
        out[52] = wqa;
        out[53] = wr;
        out[54] = self.wd;
        // The prediction of the most specific predictor that has one, and how the others take it.
        // The match model counts as long from eight bytes up.
        let (mb, m4) = (out[22], out[24]);
        let long = self.mlen >= 8;
        let preds = [mc, if long { mb } else { 0 }, m6, if long { 0 } else { mb }, m4, wr, wq, m3, wp];
        let first = preds.iter().position(|&p| p != 0);
        let (agree, differ) = first.map_or((0, 0), |i| {
            (preds.iter().filter(|&&p| p == preds[i]).count() as u32 - 1, preds.iter().filter(|&&p| p != 0 && p != preds[i]).count() as u32)
        });
        out[55] = first.map_or(0, |i| preds[i]);
        out[56] = first.map_or(0, |i| (i as u32 + 1) * 16 + agree.min(3) * 4 + differ.min(3));
        out[57] = if m3 > 0 { m3 + 257 * self.seen[0].prev } else { 0 };
        out[58] = if wq > 0 { wq + 257 * self.seen[3].prev } else { 0 };
        let (m2, a2) = self.follow_atoms(&self.seen[6]);
        let (_, a4) = self.follow_atoms(&self.seen[5]);
        out[59] = m2;
        out[60] = a2;
        out[61] = a4;
        out[62] = wra;
        out[63] = first.map_or(0, |i| preds.iter().copied().find(|&p| p != 0 && p != preds[i]).unwrap_or(0));
        out[64] = first.map_or(0, |_| 1 + agree.min(3) * 4 + differ.min(3));
        out[65] = if self.mptr > 0 { 1 + distance_bucket(n - self.mptr) } else { 0 };
        out[66] = if self.long.ptr > 0 { 1 + distance_bucket(n - self.long.ptr) } else { 0 };
        let (tb, tr, tc) = self.turn();
        out[67] = tb;
        out[68] = tr;
        out[69] = tc;

        let (rb, rq) = self.recent_pred(n, col);
        out[39] = rb;
        out[40] = rq;
        out[41] = self.verse_prose_state();
        out[42] = self.syl;
        self.wiki.get(&self.hist, out);
        self.wt.get(&self.hist, out);
        self.wt2.get(&self.hist, out);
    }

    fn recent_pred(&self, n: usize, col: usize) -> (u32, u32) {
        if self.lsb == 0 {
            if col == 0 {
                if self.last_sp2_len > 0 {
                    return (self.last_sp2[0] as u32 + 1, 1);
                }
                return (0, 0);
            }
            if col < 32 {
                let pref = &self.hist[self.line_start..n];
                let mut cnt = 0u32;
                let mut first_other: Option<u8> = None;
                let sp1 = &self.last_sp1[..self.last_sp1_len as usize];
                for i in 0..self.num_speakers {
                    let sl = self.speaker_lens[i] as usize;
                    let s = &self.speakers[i][..sl];
                    if sl > col && s.starts_with(pref) {
                        cnt += 1;
                        if first_other.is_none() && s != sp1 {
                            first_other = Some(s[col]);
                        }
                    }
                }
                let sp2 = &self.last_sp2[..self.last_sp2_len as usize];
                let best = if sp2.len() > col && sp2.starts_with(pref) {
                    Some(sp2[col])
                } else if first_other.is_some() {
                    first_other
                } else if sp1.len() > col && sp1.starts_with(pref) {
                    Some(sp1[col])
                } else {
                    None
                };
                if let Some(ch) = best {
                    return (ch as u32 + 1, if cnt <= 1 { 3 } else { 2 });
                }
            }
            return (0, 0);
        }

        if self.last_w1_end < n {
            let off = n - self.last_w1_end;
            if (1..=14).contains(&off) {
                let sub = &self.hist[self.last_w1_end..n];
                for &(cpos, kind) in &self.f_cands {
                    if kind == 0 || (kind == 1 && off < 2) {
                        continue;
                    }
                    let c = cpos as usize;
                    if c + off < n && self.hist[c..c + off].eq_ignore_ascii_case(sub) {
                        let mut ch = self.hist[c + off];
                        if self.wl >= 1 && !(self.wl >= 2 && self.ups == self.wl) {
                            ch = ch.to_ascii_lowercase();
                        }
                        return (ch as u32 + 1, if off == 1 { 4 } else { 5 });
                    }
                }
            }
        }

        let wl = self.wl as usize;
        if !(1..=20).contains(&wl) {
            return (0, 0);
        }
        let pref = &self.cur_word[..wl];
        let all_up = wl >= 2 && self.ups == self.wl;
        let strict_mid = !self.clause_start && self.word_start > self.line_start;
        let mid_proper = self.first_up && (wl >= 3 || (strict_mid && (wl >= 2 || (pref[0] != b'i' && pref[0] != b'o'))));
        if mid_proper {
            for i in 0..self.num_proper {
                let l = self.proper_lens[i] as usize;
                if l > wl && self.proper_words[i][..l].starts_with(pref) {
                    let mut ch = self.proper_words[i][wl];
                    if all_up {
                        ch = ch.to_ascii_uppercase();
                    }
                    let rq = match wl {
                        1 => 6,
                        2 => 7,
                        _ => 8,
                    };
                    return (ch as u32 + 1, rq);
                }
            }
        }
        if wl >= 3 {
            let mut cnt = 0u32;
            let mut top_idx = usize::MAX;
            for i in 0..self.num_recent {
                let l = self.recent_lens[i] as usize;
                if l > wl && self.recent_words[i][..l].starts_with(pref) {
                    if top_idx == usize::MAX {
                        top_idx = i;
                    }
                    cnt += 1;
                }
            }
            if top_idx != usize::MAX && (wl >= 4 || cnt == 1) {
                let mut ch = self.recent_words[top_idx][wl];
                if all_up {
                    ch = ch.to_ascii_uppercase();
                }
                return (ch as u32 + 1, if wl == 3 { 9 } else { 10 });
            }
        }
        (0, 0)
    }

    fn verse_prose_state(&self) -> u32 {
        if self.lsb == 0 {
            return 0;
        }
        if self.lsb == 1 {
            if self.prev_speech_prose {
                return 3;
            }
            if (1..=28).contains(&self.last_speech_end_len) {
                return 1;
            }
            return 2;
        }
        if self.speech_lower || self.speech_long {
            if self.prev_speech_line_len >= 46 { 7 } else { 6 }
        } else if self.prev_speech_line_len >= 32 {
            5
        } else {
            4
        }
    }
}
const NO_SLOT: u16 = u16::MAX;

#[derive(Clone)]
struct WikiState {
    xml_mode: bool,
    in_xml_tag: bool,
    xml_closing: bool,
    xml_has_ws: bool,
    xml_last_non_ws: u8,
    xml_tag_buf: [u8; 24],
    xml_tag_len: u8,
    xml_stack: [[u8; 16]; 8],
    xml_stack_lens: [u8; 8],
    xml_depth: usize,
    elem_off: usize,

    next_page_id: [u8; 16],
    next_page_id_len: u8,
    cur_id_buf: [u8; 16],
    cur_id_len: u8,

    page_title: [u8; 96],
    page_title_len: u8,
    title_words: [[u8; 24]; 12],
    title_word_lens: [u8; 12],
    num_title_words: usize,

    in_ent: bool,
    ent_len: u8,
    in_lt_tag: bool,
    in_lt_comment: bool,
    lt_buf: [u8; 64],
    lt_len: u8,
    html_stack: [[u8; 12]; 8],
    html_stack_lens: [u8; 8],
    html_depth: usize,

    in_link: u8,
    link_pipe: bool,
    link_colon: bool,
    link_target: [u8; 96],
    link_target_len: u8,
    link_shown: [u8; 96],
    link_shown_len: u8,
    prev_line_cat: bool,

    in_ext: bool,
    ext_space: bool,
    ext_url: [u8; 128],
    ext_url_len: u8,
    ext_words: [[u8; 24]; 12],
    ext_word_lens: [u8; 12],
    num_ext_words: usize,

    in_tmpl: u8,
    tmpl_pipe: bool,
    after_eq: bool,
    in_table: bool,
    in_heading: bool,

    open_paren: u8,
    open_ital: bool,
    open_bold: bool,
    open_quot: bool,
    quote_run: u8,

    num_len: u8,
    num_val: u32,
    num_kind: u8,
    comma_digs: u8,
    last_num_type: u8,
    since_num: u8,

    utf8_rem: u8,
    utf8_just_done: bool,

    cur_w: [u8; 24],
    cur_w_len: u8,
    cur_w_up: u8,
    cur_w_first_up: bool,
    cur_w_start: usize,
    line_start: usize,
    clause_start: bool,
    tk: u32,

    last4_words: [[u8; 24]; 4],
    last4_lens: [u8; 4],
    last4_head: usize,

    proper_words: [[u8; 24]; 64],
    proper_lens: [u8; 64],
    num_proper: usize,

    recent_buckets: [[[u8; 24]; 16]; 26],
    recent_lens: [[u8; 16]; 26],
    recent_counts: [usize; 26],

    rec_ring: [(u32, u32, u32); 1024],
    rec_prev: [u16; 1024],
    rec_chain_head: [u16; 256],
    rec_head: usize,
    prev_w_hash: u32,
    last_w_end: usize,
    f_cands: [(u32, u8); 3],
}

impl WikiState {
    fn new() -> Self {
        WikiState {
            xml_mode: false,
            in_xml_tag: false,
            xml_closing: false,
            xml_has_ws: false,
            xml_last_non_ws: 0,
            xml_tag_buf: [0; 24],
            xml_tag_len: 0,
            xml_stack: [[0; 16]; 8],
            xml_stack_lens: [0; 8],
            xml_depth: 0,
            elem_off: 0,

            next_page_id: [0; 16],
            next_page_id_len: 0,
            cur_id_buf: [0; 16],
            cur_id_len: 0,

            page_title: [0; 96],
            page_title_len: 0,
            title_words: [[0; 24]; 12],
            title_word_lens: [0; 12],
            num_title_words: 0,

            in_ent: false,
            ent_len: 0,
            in_lt_tag: false,
            in_lt_comment: false,
            lt_buf: [0; 64],
            lt_len: 0,
            html_stack: [[0; 12]; 8],
            html_stack_lens: [0; 8],
            html_depth: 0,

            in_link: 0,
            link_pipe: false,
            link_colon: false,
            link_target: [0; 96],
            link_target_len: 0,
            link_shown: [0; 96],
            link_shown_len: 0,
            prev_line_cat: false,

            in_ext: false,
            ext_space: false,
            ext_url: [0; 128],
            ext_url_len: 0,
            ext_words: [[0; 24]; 12],
            ext_word_lens: [0; 12],
            num_ext_words: 0,

            in_tmpl: 0,
            tmpl_pipe: false,
            after_eq: false,
            in_table: false,
            in_heading: false,

            open_paren: 0,
            open_ital: false,
            open_bold: false,
            open_quot: false,
            quote_run: 0,

            num_len: 0,
            num_val: 0,
            num_kind: 0,
            comma_digs: 0,
            last_num_type: 0,
            since_num: 99,

            utf8_rem: 0,
            utf8_just_done: false,

            cur_w: [0; 24],
            cur_w_len: 0,
            cur_w_up: 0,
            cur_w_first_up: false,
            cur_w_start: 0,
            line_start: 0,
            clause_start: true,
            tk: 0,

            last4_words: [[0; 24]; 4],
            last4_lens: [0; 4],
            last4_head: 0,

            proper_words: [[0; 24]; 64],
            proper_lens: [0; 64],
            num_proper: 0,

            recent_buckets: [[[0; 24]; 16]; 26],
            recent_lens: [[0; 16]; 26],
            recent_counts: [0; 26],

            rec_ring: [(0, 0, 0); 1024],
            rec_prev: [NO_SLOT; 1024],
            rec_chain_head: [NO_SLOT; 256],
            rec_head: 0,
            prev_w_hash: 0,
            last_w_end: usize::MAX,
            f_cands: [(0, 0); 3],
        }
    }

    #[inline]
    fn cur_elem(&self) -> &[u8] {
        if self.xml_depth == 0 {
            b""
        } else {
            let d = self.xml_depth - 1;
            &self.xml_stack[d][..self.xml_stack_lens[d] as usize]
        }
    }

    #[inline]
    fn parent_elem(&self) -> &[u8] {
        if self.xml_depth < 2 {
            b""
        } else {
            let d = self.xml_depth - 2;
            &self.xml_stack[d][..self.xml_stack_lens[d] as usize]
        }
    }

    #[inline]
    fn in_text_body(&self) -> bool {
        !self.xml_mode || (!self.in_xml_tag && self.cur_elem() == b"text")
    }

    fn push_word_recent(&mut self, w: &[u8]) {
        if (3..=24).contains(&w.len()) && w[0].is_ascii_lowercase() {
            let bi = (w[0] - b'a') as usize;
            push_mru(&mut self.recent_buckets[bi], &mut self.recent_lens[bi], &mut self.recent_counts[bi], w);
        }
    }

    fn extract_alpha_words_into_proper(&mut self, src: &[u8], also_recent: bool) {
        let mut buf = [0u8; 24];
        let mut l = 0usize;
        for &b in src.iter().chain(std::iter::once(&b' ')) {
            if b.is_ascii_alphabetic() {
                if l < 24 {
                    buf[l] = b.to_ascii_lowercase();
                }
                l += 1;
            } else {
                if (3..=24).contains(&l) {
                    push_mru(&mut self.proper_words, &mut self.proper_lens, &mut self.num_proper, &buf[..l]);
                    if also_recent {
                        self.push_word_recent(&buf[..l]);
                    }
                }
                l = 0;
            }
        }
    }

    fn finish_title(&mut self) {
        self.num_title_words = 0;
        let mut buf = [0u8; 24];
        let mut l = 0usize;
        let tlen = self.page_title_len as usize;
        let title = self.page_title;
        for &b in title[..tlen].iter().chain(std::iter::once(&b' ')) {
            if b.is_ascii_alphabetic() {
                if l < 24 {
                    buf[l] = b.to_ascii_lowercase();
                }
                l += 1;
            } else {
                if (3..=24).contains(&l) && self.num_title_words < 12 {
                    let idx = self.num_title_words;
                    self.title_words[idx][..l].copy_from_slice(&buf[..l]);
                    self.title_word_lens[idx] = l as u8;
                    self.num_title_words += 1;
                }
                l = 0;
            }
        }
        for idx in (0..self.num_title_words).rev() {
            let l = self.title_word_lens[idx] as usize;
            let w = self.title_words[idx];
            push_mru(&mut self.proper_words, &mut self.proper_lens, &mut self.num_proper, &w[..l]);
            self.push_word_recent(&w[..l]);
        }
    }

    fn finish_ext_url(&mut self) {
        self.num_ext_words = 0;
        let mut buf = [0u8; 24];
        let mut l = 0usize;
        let ulen = self.ext_url_len as usize;
        let url = self.ext_url;
        for &b in url[..ulen].iter().chain(std::iter::once(&b' ')) {
            if b.is_ascii_alphabetic() {
                if l < 24 {
                    buf[l] = b.to_ascii_lowercase();
                }
                l += 1;
            } else {
                if (3..=24).contains(&l) && self.num_ext_words < 12 {
                    let w = &buf[..l];
                    if w != b"http" && w != b"https" && w != b"www" && w != b"html" && w != b"htm" {
                        let idx = self.num_ext_words;
                        self.ext_words[idx][..l].copy_from_slice(w);
                        self.ext_word_lens[idx] = l as u8;
                        self.num_ext_words += 1;
                    }
                }
                l = 0;
            }
        }
    }

    fn set_next_page_id(&mut self) {
        let l = self.cur_id_len as usize;
        if l == 0 || l > 12 {
            self.next_page_id_len = 0;
            return;
        }
        let mut val = 0u64;
        for &d in &self.cur_id_buf[..l] {
            if !d.is_ascii_digit() {
                self.next_page_id_len = 0;
                return;
            }
            val = val * 10 + (d - b'0') as u64;
        }
        val += 1;
        let mut tmp = [0u8; 16];
        let mut k = 0usize;
        while val > 0 {
            tmp[k] = b'0' + (val % 10) as u8;
            val /= 10;
            k += 1;
        }
        for i in 0..k {
            self.next_page_id[i] = tmp[k - 1 - i];
        }
        self.next_page_id_len = k as u8;
    }

    fn push(&mut self, b: u8, hist: &[u8], cmap: Option<&ClassMap>) {
        let n = hist.len();
        let idx = n - 1;

        // UTF-8 multi-byte tracking
        if b < 0x80 {
            self.utf8_rem = 0;
            self.utf8_just_done = false;
        } else if (b & 0xC0) == 0x80 {
            if self.utf8_rem > 1 {
                self.utf8_rem -= 1;
                self.utf8_just_done = false;
            } else if self.utf8_rem == 1 {
                self.utf8_rem = 0;
                self.utf8_just_done = true;
            } else {
                self.utf8_rem = 0;
                self.utf8_just_done = false;
            }
        } else if (0xC2..=0xDF).contains(&b) {
            self.utf8_rem = 1;
            self.utf8_just_done = false;
        } else if (0xE0..=0xEF).contains(&b) {
            self.utf8_rem = 2;
            self.utf8_just_done = false;
        } else if (0xF0..=0xF4).contains(&b) {
            self.utf8_rem = 3;
            self.utf8_just_done = false;
        } else {
            self.utf8_rem = 0;
            self.utf8_just_done = false;
        }

        // Wiki quote run tracking ('' and ''')
        if b == b'\'' {
            self.quote_run = self.quote_run.saturating_add(1);
        } else {
            match self.quote_run {
                2 => self.open_ital = !self.open_ital,
                3 => self.open_bold = !self.open_bold,
                5 => {
                    self.open_ital = !self.open_ital;
                    self.open_bold = !self.open_bold;
                }
                _ => {}
            }
            self.quote_run = 0;
        }

        let was_in_xml_tag = self.in_xml_tag;
        let was_in_lt_tag = self.in_lt_tag;

        // XML tag & element state
        if b == b'<' {
            self.in_xml_tag = true;
            self.xml_closing = false;
            self.xml_has_ws = false;
            self.xml_last_non_ws = 0;
            self.xml_tag_len = 0;
            self.in_ent = false;
        } else if self.in_xml_tag {
            if b == b'>' {
                self.in_xml_tag = false;
                let tlen = self.xml_tag_len as usize;
                let tbuf = self.xml_tag_buf;
                let tname = &tbuf[..tlen];
                if tname == b"mediawiki" || tname == b"page" || tname == b"siteinfo" {
                    self.xml_mode = true;
                }
                if self.xml_closing {
                    if tname == b"id" && self.parent_elem() == b"page" {
                        self.set_next_page_id();
                    }
                    if self.xml_depth > 0 && self.cur_elem() == tname {
                        self.xml_depth -= 1;
                    }
                } else if self.xml_last_non_ws != b'/' && tlen > 0 && tname[0] != b'!' && tname[0] != b'?' {
                    if self.xml_depth < 8 && tlen <= 16 {
                        let d = self.xml_depth;
                        self.xml_stack[d][..tlen].copy_from_slice(tname);
                        self.xml_stack_lens[d] = tlen as u8;
                        self.xml_depth += 1;
                    }
                    if tname == b"id" {
                        self.cur_id_len = 0;
                    } else if tname == b"title" {
                        self.page_title_len = 0;
                    } else if tname == b"text" {
                        self.html_depth = 0;
                        self.in_lt_tag = false;
                        self.in_lt_comment = false;
                        self.in_ent = false;
                        self.in_link = 0;
                        self.link_pipe = false;
                        self.link_colon = false;
                        self.prev_line_cat = false;
                        self.in_ext = false;
                        self.in_tmpl = 0;
                        self.tmpl_pipe = false;
                        self.after_eq = false;
                        self.in_table = false;
                        self.in_heading = false;
                        self.open_paren = 0;
                        self.open_ital = false;
                        self.open_bold = false;
                        self.open_quot = false;
                        self.finish_title();
                    }
                }
                self.elem_off = 0;
            } else {
                if self.xml_tag_len == 0 && !self.xml_closing && b == b'/' {
                    self.xml_closing = true;
                } else if b.is_ascii_whitespace() {
                    if self.xml_tag_len > 0 {
                        self.xml_has_ws = true;
                    }
                } else {
                    self.xml_last_non_ws = b;
                    if !self.xml_has_ws && (self.xml_tag_len as usize) < 24 {
                        self.xml_tag_buf[self.xml_tag_len as usize] = b;
                        self.xml_tag_len += 1;
                    }
                }
            }
        } else {
            let elem = self.cur_elem();
            if elem == b"id" {
                if (self.cur_id_len as usize) < 16 {
                    self.cur_id_buf[self.cur_id_len as usize] = b;
                    self.cur_id_len += 1;
                }
            } else if elem == b"title" {
                if (self.page_title_len as usize) < 96 {
                    self.page_title[self.page_title_len as usize] = b;
                    self.page_title_len += 1;
                }
            } else if !self.xml_mode || elem == b"text" {
                if b == b'&' {
                    self.in_ent = true;
                    self.ent_len = 0;
                } else if self.in_ent {
                    self.ent_len += 1;
                    if b == b';' {
                        self.in_ent = false;
                        if n >= 6 && &hist[n - 6..n] == b"&quot;" {
                            self.open_quot = !self.open_quot;
                        } else if n >= 4 && &hist[n - 4..n] == b"&lt;" {
                            self.in_lt_tag = true;
                            self.lt_len = 0;
                        } else if n >= 4 && &hist[n - 4..n] == b"&gt;" {
                            if self.in_lt_comment {
                                if n >= 6 && &hist[n - 6..n] == b"--&gt;" {
                                    self.in_lt_comment = false;
                                }
                            } else if self.in_lt_tag {
                                self.in_lt_tag = false;
                                self.after_eq = false;
                                let raw_len = (self.lt_len as usize).saturating_sub(3);
                                let raw = &self.lt_buf[..raw_len];
                                let mut s = 0usize;
                                while s < raw.len() && raw[s].is_ascii_whitespace() {
                                    s += 1;
                                }
                                let trimmed = &raw[s..];
                                if trimmed.starts_with(b"/") {
                                    let rest = &trimmed[1..];
                                    let mut tl = 0usize;
                                    let mut tnb = [0u8; 12];
                                    while tl < rest.len() && tl < 12 && rest[tl].is_ascii_alphanumeric() {
                                        tnb[tl] = rest[tl].to_ascii_lowercase();
                                        tl += 1;
                                    }
                                    let tn = &tnb[..tl];
                                    if tl > 0 {
                                        for d in (0..self.html_depth).rev() {
                                            if &self.html_stack[d][..self.html_stack_lens[d] as usize] == tn {
                                                self.html_depth = d;
                                                break;
                                            }
                                        }
                                    }
                                } else if !trimmed.is_empty() && !trimmed.ends_with(b"/") && trimmed[0] != b'!' {
                                    let mut tl = 0usize;
                                    let mut tnb = [0u8; 12];
                                    while tl < trimmed.len() && tl < 12 && trimmed[tl].is_ascii_alphanumeric() {
                                        tnb[tl] = trimmed[tl].to_ascii_lowercase();
                                        tl += 1;
                                    }
                                    let tn = &tnb[..tl];
                                    if tl > 0 && !matches!(tn, b"br" | b"hr" | b"img" | b"p" | b"li" | b"tr" | b"td") {
                                        if self.html_depth == 8 {
                                            for j in 1..8 {
                                                self.html_stack[j - 1] = self.html_stack[j];
                                                self.html_stack_lens[j - 1] = self.html_stack_lens[j];
                                            }
                                            self.html_depth = 7;
                                        }
                                        let d = self.html_depth;
                                        self.html_stack[d][..tl].copy_from_slice(tn);
                                        self.html_stack_lens[d] = tl as u8;
                                        self.html_depth += 1;
                                    }
                                }
                            }
                        }
                    } else if self.ent_len > 10 || !(b.is_ascii_alphanumeric() || b == b'#') {
                        self.in_ent = false;
                    }
                }

                if self.in_lt_tag && !(n >= 4 && &hist[n - 4..n] == b"&lt;") {
                    if (self.lt_len as usize) < 64 {
                        self.lt_buf[self.lt_len as usize] = b;
                        self.lt_len += 1;
                    }
                    if self.lt_len == 3 && &self.lt_buf[..3] == b"!--" {
                        self.in_lt_tag = false;
                        self.in_lt_comment = true;
                    } else if b == b'=' {
                        self.after_eq = true;
                    } else if b == b' ' {
                        self.after_eq = false;
                    } else if self.lt_len >= 64 || b == b'\n' {
                        self.in_lt_tag = false;
                    }
                }

                if n >= 2 && hist[n - 2] == b'[' && b == b'[' {
                    self.in_link = self.in_link.saturating_add(1);
                    if self.in_link == 1 {
                        self.link_pipe = false;
                        self.link_colon = false;
                        self.link_target_len = 0;
                        self.link_shown_len = 0;
                    }
                } else if n >= 2 && hist[n - 2] == b']' && b == b']' && self.in_link > 0 {
                    if self.in_link == 1 && !self.link_colon {
                        let lt = self.link_target;
                        let ltl = self.link_target_len as usize;
                        self.extract_alpha_words_into_proper(&lt[..ltl], false);
                    }
                    self.in_link -= 1;
                    if self.in_link == 0 {
                        self.link_pipe = false;
                        self.link_colon = false;
                    }
                } else if self.in_link == 1 {
                    if b == b'\n' {
                        self.in_link = 0;
                        self.link_pipe = false;
                        self.link_colon = false;
                    } else if b == b'|' && !self.link_pipe {
                        self.link_pipe = true;
                    } else if b == b':' && !self.link_pipe && !self.link_colon {
                        self.link_colon = true;
                        if (self.link_target_len as usize) < 96 {
                            self.link_target[self.link_target_len as usize] = b;
                            self.link_target_len += 1;
                        }
                    } else if self.link_pipe {
                        if b != b']' && (self.link_shown_len as usize) < 96 {
                            self.link_shown[self.link_shown_len as usize] = b;
                            self.link_shown_len += 1;
                        }
                    } else if b != b']' && (self.link_target_len as usize) < 96 {
                        self.link_target[self.link_target_len as usize] = b;
                        self.link_target_len += 1;
                    }
                }

                if !self.in_ext && self.in_link == 0 && n >= 5 && &hist[n - 5..n] == b"[http" {
                    self.in_ext = true;
                    self.ext_space = false;
                    self.ext_url[..4].copy_from_slice(b"http");
                    self.ext_url_len = 4;
                    self.num_ext_words = 0;
                } else if self.in_ext {
                    if b == b']' || b == b'\n' {
                        self.in_ext = false;
                        self.ext_space = false;
                    } else if b == b' ' && !self.ext_space {
                        self.ext_space = true;
                        self.finish_ext_url();
                    } else if !self.ext_space && (self.ext_url_len as usize) < 128 {
                        self.ext_url[self.ext_url_len as usize] = b;
                        self.ext_url_len += 1;
                    }
                }

                if n >= 2 && hist[n - 2] == b'{' && b == b'{' {
                    self.in_tmpl = self.in_tmpl.saturating_add(1);
                    if self.in_tmpl == 1 {
                        self.tmpl_pipe = false;
                        self.after_eq = false;
                    }
                } else if n >= 2 && hist[n - 2] == b'}' && b == b'}' && self.in_tmpl > 0 {
                    self.in_tmpl -= 1;
                    if self.in_tmpl == 0 {
                        self.tmpl_pipe = false;
                        self.after_eq = false;
                    }
                } else if self.in_tmpl > 0 {
                    if b == b'|' {
                        self.tmpl_pipe = true;
                        self.after_eq = false;
                    } else if b == b'=' && self.tmpl_pipe {
                        self.after_eq = true;
                    }
                }

                if n >= 2 && hist[n - 2] == b'{' && b == b'|' {
                    self.in_table = true;
                } else if n >= 2 && hist[n - 2] == b'|' && b == b'}' {
                    self.in_table = false;
                }

                if b == b'(' {
                    self.open_paren = self.open_paren.saturating_add(1);
                } else if b == b')' && self.open_paren > 0 {
                    self.open_paren -= 1;
                }

                if b == b'\n' {
                    let line = &hist[self.line_start..idx];
                    self.prev_line_cat = line.starts_with(b"[[Category:");
                    self.in_heading = false;
                    self.open_paren = 0;
                    self.open_ital = false;
                    self.open_bold = false;
                    self.open_quot = false;
                    if self.in_tmpl == 0 {
                        self.after_eq = false;
                    }
                } else if idx == self.line_start && b == b'=' {
                    self.in_heading = true;
                }
            }
            self.elem_off += 1;
        }

        // Number / year / date / decimal / thousands shape
        if b.is_ascii_digit() {
            let d = (b - b'0') as u32;
            match self.num_kind {
                1 => {
                    self.num_kind = 2;
                    self.num_len = self.num_len.saturating_add(1);
                }
                3 => {
                    self.num_kind = 4;
                    self.comma_digs = 1;
                    self.num_len = self.num_len.saturating_add(1);
                }
                4 => {
                    self.comma_digs = self.comma_digs.saturating_add(1);
                    self.num_len = self.num_len.saturating_add(1);
                }
                5 => {
                    self.num_len = self.num_len.saturating_add(1);
                }
                _ => {
                    if self.num_len == 0 {
                        self.num_val = d;
                        self.num_kind = 0;
                    } else if self.num_len < 6 {
                        self.num_val = self.num_val * 10 + d;
                    }
                    self.num_len = self.num_len.saturating_add(1);
                }
            }
            self.since_num = 0;
        } else if self.num_len > 0 {
            if b == b'.' && self.num_kind == 0 && self.num_len <= 4 {
                self.num_kind = 1;
                self.num_len = 0;
            } else if b == b',' && ((self.num_kind == 0 && (1..=3).contains(&self.num_len)) || (self.num_kind == 4 && self.comma_digs == 3)) {
                self.num_kind = 3;
                self.num_len = 0;
            } else if b == b'-' && ((self.num_kind == 0 && self.num_len == 4 && (1000..=2099).contains(&self.num_val)) || self.num_kind == 5) {
                self.num_kind = 5;
                self.num_len = 0;
            } else {
                let is_year = self.num_kind == 0 && self.num_len == 4 && (1000..=2099).contains(&self.num_val);
                self.last_num_type = if is_year { 22 } else { 23 };
                if !was_in_xml_tag && !was_in_lt_tag {
                    let base_k = cmap.map_or(1, |m| m.k as u32);
                    self.tk = if is_year { base_k + 1 } else { base_k + 2 };
                }
                self.num_len = 0;
                self.num_kind = 0;
                self.since_num = 1;
            }
        } else {
            self.num_kind = 0;
            self.since_num = self.since_num.saturating_add(1);
        }

        // Clean ASCII alphabetic word tracking
        if b.is_ascii_alphabetic() {
            if self.cur_w_len == 0 {
                self.cur_w_start = idx;
                self.cur_w_first_up = b.is_ascii_uppercase();
                self.cur_w_up = 0;
            }
            if b.is_ascii_uppercase() {
                self.cur_w_up += 1;
            }
            if (self.cur_w_len as usize) < 24 {
                self.cur_w[self.cur_w_len as usize] = b.to_ascii_lowercase();
            }
            self.cur_w_len = self.cur_w_len.saturating_add(1);
        } else {
            if self.cur_w_len > 0 {
                let is_ent_w = self.cur_w_start > 0 && hist[self.cur_w_start - 1] == b'&' && b == b';';
                if !is_ent_w && !was_in_xml_tag && !was_in_lt_tag && !self.in_xml_tag && !self.in_lt_tag {
                    let wlen = (self.cur_w_len as usize).min(24);
                    let w_copy = self.cur_w;
                    let w_lo = &w_copy[..wlen];
                    let h4 = self.last4_head;
                    self.last4_words[h4][..wlen].copy_from_slice(w_lo);
                    self.last4_lens[h4] = wlen as u8;
                    self.last4_head = (h4 + 1) & 3;

                    let mut wh = 0u32;
                    for &wb_c in w_lo {
                        wh = word_hash_step(wh, wb_c);
                    }
                    self.tk = match cmap {
                        Some(m) => m.class_of(wh) + 1,
                        None => 1,
                    };
                    if (3..=24).contains(&wlen) {
                        if self.cur_w_first_up && self.cur_w_start > self.line_start && !self.clause_start {
                            push_mru(&mut self.proper_words, &mut self.proper_lens, &mut self.num_proper, w_lo);
                        }
                        self.push_word_recent(w_lo);
                    }

                    self.f_cands = [(0, 0); 3];
                    let mut n_cands = 0usize;
                    let mut has_uni = false;
                    let hb = (wh & 255) as usize;
                    let mut slot_it = self.rec_chain_head[hb];
                    let mut max_pos = idx as u32 + 1;
                    let mut steps = 0usize;
                    while slot_it != NO_SLOT && steps < 12 {
                        steps += 1;
                        let (rw2, rw1, rpos) = self.rec_ring[slot_it as usize];
                        if rpos == 0 || rpos >= max_pos {
                            break;
                        }
                        max_pos = rpos;
                        if rw1 == wh {
                            if self.prev_w_hash != 0 && rw2 == self.prev_w_hash && n_cands < 2 {
                                self.f_cands[n_cands] = (rpos, 2);
                                n_cands += 1;
                            } else if (wlen >= 4 || self.cur_w_first_up) && !has_uni && n_cands < 3 {
                                self.f_cands[n_cands] = (rpos, 1);
                                has_uni = true;
                                n_cands += 1;
                            }
                            if n_cands >= 3 {
                                break;
                            }
                        }
                        slot_it = self.rec_prev[slot_it as usize];
                    }
                    let slot = self.rec_head;
                    self.rec_ring[slot] = (self.prev_w_hash, wh, idx as u32);
                    self.rec_prev[slot] = self.rec_chain_head[hb];
                    self.rec_chain_head[hb] = slot as u16;
                    self.rec_head = (slot + 1) & 1023;
                    self.prev_w_hash = wh;
                    self.last_w_end = idx;
                    self.clause_start = false;
                }
                self.cur_w_len = 0;
                self.cur_w_up = 0;
                self.cur_w_first_up = false;
            }
            if matches!(b, b'.' | b'?' | b'!' | b'\n') {
                self.clause_start = true;
            }
            if b == b'\n' {
                self.line_start = n;
            }
        }
    }

    fn try_phrase(&self, hist: &[u8], min_off: usize) -> (u32, u32) {
        let n = hist.len();
        if self.last_w_end < n {
            let off = n - self.last_w_end;
            if (min_off..=18).contains(&off) {
                let sub = &hist[self.last_w_end..n];
                for &(cpos, kind) in &self.f_cands {
                    if kind == 0 || (kind == 1 && off < 2) {
                        continue;
                    }
                    let c = cpos as usize;
                    if c + off < n && hist[c..c + off].eq_ignore_ascii_case(sub) {
                        let mut ch = hist[c + off];
                        if self.cur_w_len >= 1 && !(self.cur_w_len >= 2 && self.cur_w_up == self.cur_w_len) {
                            ch = ch.to_ascii_lowercase();
                        }
                        return (ch as u32 + 1, if off == 1 { 5 } else { 6 });
                    }
                }
            }
        }
        (0, 0)
    }

    fn predict_wb_wq(&self, hist: &[u8]) -> (u32, u32) {
        // Tier 1: Deterministic XML / HTML closing tags, incremented page ID, timestamp punctuation
        if self.in_xml_tag && self.xml_closing && !self.xml_has_ws && self.xml_depth > 0 {
            let top = self.cur_elem();
            let typed = &self.xml_tag_buf[..self.xml_tag_len as usize];
            if typed.len() <= top.len() && top.starts_with(typed) {
                let ch = if typed.len() < top.len() { top[typed.len()] } else { b'>' };
                return (ch as u32 + 1, 1);
            }
        } else if !self.in_xml_tag && self.cur_elem() == b"id" && self.parent_elem() == b"page" && self.next_page_id_len > 0 {
            let exp_len = self.next_page_id_len as usize;
            let exp = &self.next_page_id[..exp_len];
            let typed = &self.cur_id_buf[..self.cur_id_len as usize];
            if self.elem_off == typed.len() && typed.len() <= exp_len && exp.starts_with(typed) {
                let ch = if typed.len() < exp_len { exp[typed.len()] } else { b'<' };
                return (ch as u32 + 1, 1);
            }
        } else if !self.in_xml_tag && self.cur_elem() == b"timestamp" {
            let ts_ch = match self.elem_off {
                0 => Some(b'2'),
                1 | 2 => Some(b'0'),
                4 | 7 => Some(b'-'),
                10 => Some(b'T'),
                13 | 16 => Some(b':'),
                19 => Some(b'Z'),
                20 => Some(b'<'),
                _ => None,
            };
            if let Some(ch) = ts_ch {
                return (ch as u32 + 1, 1);
            }
        } else if self.in_text_body() && self.in_lt_tag && self.lt_len >= 1 && self.lt_buf[0] == b'/' && self.html_depth > 0 {
            let d = self.html_depth - 1;
            let tag = &self.html_stack[d][..self.html_stack_lens[d] as usize];
            let mut exp = [0u8; 16];
            let tl = tag.len();
            exp[..tl].copy_from_slice(tag);
            exp[tl..tl + 4].copy_from_slice(b"&gt;");
            let typed = &self.lt_buf[1..self.lt_len as usize];
            if typed.len() < tl + 4 && exp[..tl + 4].starts_with(typed) {
                return (exp[typed.len()] as u32 + 1, 1);
            }
        }

        if !self.in_text_body() {
            return (0, 0);
        }

        let wlen = (self.cur_w_len as usize).min(24);
        let pref = &self.cur_w[..wlen];
        let all_up = wlen >= 2 && self.cur_w_up == self.cur_w_len;

        // Tier 2..4: Wiki links [[target|shown]], [[xx:Title]], [[Category:]], and external URLs [http... label]
        if self.in_link == 1 && self.link_pipe && self.link_target_len > 0 && !self.link_colon {
            let raw_sh = &self.link_shown[..self.link_shown_len as usize];
            let mut lead_q = 0usize;
            while lead_q < raw_sh.len() && raw_sh[lead_q] == b'\'' {
                lead_q += 1;
            }
            let sh = &raw_sh[lead_q..];
            let tgt = &self.link_target[..self.link_target_len as usize];
            let mut clean_len = tgt.len();
            for i in 0..tgt.len().saturating_sub(1) {
                if tgt[i] == b' ' && tgt[i + 1] == b'(' {
                    clean_len = i;
                    break;
                }
            }
            let tgt_clean = &tgt[..clean_len];
            if sh.is_empty() {
                if !tgt_clean.is_empty() {
                    return (tgt_clean[0] as u32 + 1, 4);
                }
            } else if sh.len() < tgt_clean.len() && tgt_clean[..sh.len()].eq_ignore_ascii_case(sh) {
                return (tgt_clean[sh.len()] as u32 + 1, 2);
            } else if sh.len() == tgt_clean.len() && tgt_clean.eq_ignore_ascii_case(sh) {
                let ch = if lead_q >= 2 { b'\'' } else { b']' };
                return (ch as u32 + 1, 2);
            } else if wlen >= 1 {
                let mut ws = 0usize;
                while ws < tgt.len() {
                    if !tgt[ws].is_ascii_alphanumeric() {
                        ws += 1;
                        continue;
                    }
                    let mut we = ws + 1;
                    while we < tgt.len() && tgt[we].is_ascii_alphanumeric() {
                        we += 1;
                    }
                    let tw = &tgt[ws..we];
                    if tw.len() > wlen && tw[..wlen].eq_ignore_ascii_case(pref) {
                        return (tw[wlen] as u32 + 1, 2);
                    }
                    ws = we;
                }
            }
        } else if self.in_link == 1 && !self.link_pipe {
            let lt = &self.link_target[..self.link_target_len as usize];
            if self.prev_line_cat && lt.len() < 9 && b"Category:".starts_with(lt) {
                return (b"Category:"[lt.len()] as u32 + 1, 3);
            } else if self.link_colon && self.page_title_len > 0 {
                if let Some(cidx) = lt.iter().position(|&c| c == b':') {
                    let lang = &lt[..cidx];
                    if (2..=3).contains(&lang.len()) && lang.iter().all(|c| c.is_ascii_lowercase()) {
                        let rest = &lt[cidx + 1..];
                        let pt = &self.page_title[..self.page_title_len as usize];
                        if rest.is_empty() {
                            return (pt[0] as u32 + 1, 4);
                        } else if rest.len() < pt.len() && pt[..rest.len()].eq_ignore_ascii_case(rest) {
                            return (pt[rest.len()] as u32 + 1, 2);
                        } else if rest.len() == pt.len() && pt.eq_ignore_ascii_case(rest) {
                            return (b']' as u32 + 1, 2);
                        } else if rest.len() == pt.len() + 1 && pt.eq_ignore_ascii_case(&rest[..pt.len()]) && rest[pt.len()] == b']' {
                            return (b']' as u32 + 1, 2);
                        }
                    }
                }
            }
        } else if self.in_ext {
            if self.ext_space && wlen >= 1 {
                for i in 0..self.num_ext_words {
                    let uw = &self.ext_words[i][..self.ext_word_lens[i] as usize];
                    if uw.len() > wlen && uw.starts_with(pref) {
                        let mut ch = uw[wlen];
                        if all_up {
                            ch = ch.to_ascii_uppercase();
                        }
                        return (ch as u32 + 1, 3);
                    }
                }
            } else if !self.ext_space && wlen >= 1 {
                let url = &self.ext_url[..self.ext_url_len as usize];
                let after_proto = if url.len() > 7 { &url[7..] } else { b"" };
                if !after_proto.contains(&b'/') && !matches!(pref, b"h" | b"ht" | b"htt" | b"http" | b"w" | b"ww" | b"www") {
                    for step in 0..4 {
                        let idx = (self.last4_head + 4 - 1 - step) & 3;
                        let lw = &self.last4_words[idx][..self.last4_lens[idx] as usize];
                        if lw.len() > wlen && lw.starts_with(pref) {
                            return (lw[wlen] as u32 + 1, 3);
                        }
                    }
                }
            }
        }

        // Tier 5..14: Article title words, proper/link words, first-letter-bucketed recent words, and clean phrases
        if (2..=24).contains(&wlen) {
            for i in 0..self.num_title_words {
                let tw = &self.title_words[i][..self.title_word_lens[i] as usize];
                if tw.len() > wlen && tw.starts_with(pref) {
                    let ch = if all_up { tw[wlen].to_ascii_uppercase() } else { tw[wlen] };
                    return (ch as u32 + 1, 8);
                }
            }
            if self.cur_w_first_up || self.in_link > 0 || (self.in_tmpl > 0 && !self.tmpl_pipe) {
                for i in 0..self.num_proper {
                    let pw = &self.proper_words[i][..self.proper_lens[i] as usize];
                    if pw.len() > wlen && pw.starts_with(pref) {
                        let ch = if all_up { pw[wlen].to_ascii_uppercase() } else { pw[wlen] };
                        return (ch as u32 + 1, 10);
                    }
                }
            }
            if pref[0].is_ascii_lowercase() {
                let bi = (pref[0] - b'a') as usize;
                let cnt_bkt = self.recent_counts[bi];
                let mut mcnt = 0usize;
                let mut first_ch = 0u8;
                for i in 0..cnt_bkt {
                    let rw = &self.recent_buckets[bi][i][..self.recent_lens[bi][i] as usize];
                    if rw.len() > wlen && rw.starts_with(pref) {
                        if mcnt == 0 {
                            first_ch = rw[wlen];
                        }
                        mcnt += 1;
                    }
                }
                if mcnt > 0 && (wlen >= 3 || mcnt == 1 || self.in_link > 0) {
                    let ch = if all_up { first_ch.to_ascii_uppercase() } else { first_ch };
                    let wq = if wlen == 2 {
                        11
                    } else if wlen == 3 && mcnt == 1 {
                        12
                    } else if wlen == 3 {
                        13
                    } else {
                        14
                    };
                    return (ch as u32 + 1, wq);
                }
            }
            let (pb, pq) = self.try_phrase(hist, 2);
            if pq > 0 {
                return (pb, pq);
            }
        } else {
            let (pb, pq) = self.try_phrase(hist, 1);
            if pq > 0 {
                return (pb, pq);
            }
            if wlen == 1 {
                if self.cur_w_first_up || self.in_link > 0 {
                    for i in 0..self.num_title_words {
                        let tw = &self.title_words[i][..self.title_word_lens[i] as usize];
                        if tw.len() > 1 && tw[0] == pref[0] {
                            return (tw[1] as u32 + 1, 7);
                        }
                    }
                }
                if (self.cur_w_first_up && !self.clause_start && pref[0] != b'i' && pref[0] != b'a') || (self.in_link > 0 && self.cur_w_first_up) {
                    for i in 0..self.num_proper {
                        let pw = &self.proper_words[i][..self.proper_lens[i] as usize];
                        if pw.len() > 1 && pw[0] == pref[0] {
                            return (pw[1] as u32 + 1, 9);
                        }
                    }
                }
            }
        }
        (0, 0)
    }

    fn scope_ws(&self, hist: &[u8]) -> u32 {
        let n = hist.len();
        if self.in_xml_tag {
            1
        } else if self.xml_mode && self.cur_elem() != b"text" {
            match self.cur_elem() {
                b"id" | b"timestamp" | b"ip" | b"namespace" | b"restrictions" => 2,
                _ => 3,
            }
        } else if self.in_ent {
            4
        } else if self.in_lt_comment || self.in_lt_tag {
            5
        } else if self.in_link > 0 {
            if self.link_pipe {
                8
            } else if self.link_colon {
                7
            } else {
                6
            }
        } else if self.in_ext {
            if self.ext_space { 10 } else { 9 }
        } else if self.in_tmpl > 0 {
            if self.tmpl_pipe { 12 } else { 11 }
        } else if self.in_heading {
            13
        } else if self.in_table {
            14
        } else if self.line_start < n && matches!(hist[self.line_start], b'*' | b'#' | b':' | b';') {
            15
        } else {
            0
        }
    }

    fn delim_wd(&self) -> u32 {
        ((self.open_paren > 0) as u32)
            | ((self.open_ital as u32) << 1)
            | ((self.open_bold as u32) << 2)
            | ((self.open_quot as u32) << 3)
            | (((self.html_depth > 0) as u32) << 4)
            | ((self.after_eq as u32) << 5)
    }

    fn shape_num(&self) -> u32 {
        if self.num_len > 0 {
            if self.num_kind == 2 {
                17
            } else if self.num_kind == 4 {
                if self.comma_digs < 3 { 19 } else { 20 }
            } else if self.num_kind == 5 {
                21
            } else {
                match self.num_len {
                    1 => match self.num_val {
                        1 => 1,
                        2 => 2,
                        0 => 3,
                        _ => 4,
                    },
                    2 => {
                        if self.num_val == 18 || self.num_val == 19 {
                            5
                        } else if self.num_val == 20 {
                            6
                        } else if self.num_val <= 31 {
                            7
                        } else {
                            8
                        }
                    }
                    3 => {
                        if (180..=199).contains(&self.num_val) {
                            9
                        } else if self.num_val == 200 {
                            10
                        } else {
                            11
                        }
                    }
                    4 => if (1000..=2099).contains(&self.num_val) { 12 } else { 13 },
                    5 => 14,
                    _ => 15,
                }
            }
        } else if self.num_kind == 1 {
            16
        } else if self.num_kind == 3 {
            18
        } else if self.num_kind == 5 {
            21
        } else if self.since_num <= 3 {
            self.last_num_type as u32
        } else {
            0
        }
    }

    fn fine_wc(&self, hist: &[u8]) -> u32 {
        let n = hist.len();
        if n == 0 {
            return 0;
        }
        match self.utf8_rem {
            2 => return 12,
            1 => return 13,
            3 => return 14,
            _ => {}
        }
        if self.utf8_just_done {
            return 15;
        }
        match hist[n - 1] {
            b'a'..=b'z' => 1,
            b'A'..=b'Z' => 2,
            b'0'..=b'9' => 3,
            b' ' => 4,
            b'\n' => 5,
            b'.' | b'?' | b'!' => 6,
            b',' | b';' | b':' => 7,
            b'-' | b'\'' | b'_' | b'/' => 8,
            b'[' | b'{' | b'(' | b'<' => 9,
            b']' | b'}' | b')' | b'>' => 10,
            _ => 11,
        }
    }

    fn get(&self, hist: &[u8], out: &mut [u32; NATOMS]) {
        let (wb, wq) = self.predict_wb_wq(hist);
        out[70] = wb;
        out[71] = wq;
        out[72] = self.scope_ws(hist);
        out[73] = self.delim_wd();
        out[74] = self.shape_num();
        out[75] = self.fine_wc(hist);
        out[76] = self.tk;
    }
}

const WT_WIN: usize = 65535;
const WT_RING_SIZE: usize = 65536;
const WT_RING_MASK: usize = 65535;
const WT_LEX_SLOTS: usize = 32;

#[derive(Clone, Copy)]
struct LexWord {
    bytes: [u8; 24],
    len: u8,
    flags: u8, // 1: in_title, 2: in_sec, 4: mid_cap
    count: u16,
    last_ord: u32,
}

impl LexWord {
    const EMPTY: Self = LexWord { bytes: [0; 24], len: 0, flags: 0, count: 0, last_ord: 0 };
}

struct VoteSet {
    bytes: [u8; 8],
    counts: [u8; 8],
    len: usize,
}

impl VoteSet {
    #[inline]
    fn new() -> Self {
        VoteSet { bytes: [0; 8], counts: [0; 8], len: 0 }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn add(&mut self, b: u8) {
        for i in 0..self.len {
            if self.bytes[i] == b {
                self.counts[i] = self.counts[i].saturating_add(1);
                return;
            }
        }
        if self.len < 8 {
            self.bytes[self.len] = b;
            self.counts[self.len] = 1;
            self.len += 1;
        }
    }

    #[inline]
    fn top_two(&self) -> (u8, u8, u8) {
        let mut best_i = 0usize;
        for i in 1..self.len {
            if self.counts[i] > self.counts[best_i] {
                best_i = i;
            }
        }
        let mut sec_b = 0u8;
        let mut sec_c = 0u8;
        for i in 0..self.len {
            if i != best_i && self.counts[i] > sec_c {
                sec_c = self.counts[i];
                sec_b = self.bytes[i];
            }
        }
        (self.bytes[best_i], self.counts[best_i], if sec_c > 0 { sec_b } else { 0 })
    }
}

#[inline]
fn wt_hash4(s: &[u8]) -> usize {
    let x = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
    (x.wrapping_mul(0x9E37_79B1) >> 16) as usize
}

#[inline]
fn wt_hash8(s: &[u8]) -> usize {
    let x = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
    (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as usize
}

#[derive(Clone)]
struct WtState {
    head4: Vec<u32>,
    prev4: Vec<u32>,
    head8: Vec<u32>,
    prev8: Vec<u32>,
    art_start: usize,
    line_start: usize,
    tok_start: usize,
    cur_line_head_lvl: u8,
    prev_line_was_heading: bool,
    clause_start: bool,
    word_ord: u32,
    lex: [[LexWord; WT_LEX_SLOTS]; 26],
    lex_len: [usize; 26],

    wk1: u32,

    open_dquot: bool,
    quot_toks: u16,
    open_paren: u8,
    paren_toks: u16,
    sent_toks: u16,
    comma_toks: u16,
    in_head_scope: bool,
}

impl WtState {
    fn new() -> Self {
        WtState {
            head4: vec![0; WT_RING_SIZE],
            prev4: vec![0; WT_RING_SIZE],
            head8: vec![0; WT_RING_SIZE],
            prev8: vec![0; WT_RING_SIZE],
            art_start: 0,
            line_start: 0,
            tok_start: 0,
            cur_line_head_lvl: 0,
            prev_line_was_heading: false,
            clause_start: true,
            word_ord: 0,
            lex: [[LexWord::EMPTY; WT_LEX_SLOTS]; 26],
            lex_len: [0; 26],
            wk1: 0,
            open_dquot: false,
            quot_toks: 0,
            open_paren: 0,
            paren_toks: 0,
            sent_toks: 0,
            comma_toks: 99,
            in_head_scope: false,
        }
    }

    fn clear_lex(&mut self) {
        self.lex_len = [0; 26];
    }

    fn clear_sec_flags(&mut self) {
        for b in 0..26 {
            for i in 0..self.lex_len[b] {
                self.lex[b][i].flags &= !2;
            }
        }
    }

    fn record_lex_word(&mut self, tok: &[u8]) {
        let wlen = tok.len();
        if !(2..=24).contains(&wlen) || !tok.iter().all(|c| c.is_ascii_alphabetic()) {
            return;
        }
        self.word_ord = self.word_ord.wrapping_add(1);
        let first_up = tok[0].is_ascii_uppercase();
        let is_head_kw = first_up || wlen >= 4;
        let mut add_flags = 0u8;
        if self.cur_line_head_lvl == 1 && is_head_kw {
            add_flags |= 1;
        }
        if self.cur_line_head_lvl >= 2 && is_head_kw {
            add_flags |= 2;
        }
        if first_up && !self.clause_start && self.cur_line_head_lvl == 0 {
            add_flags |= 4;
        }
        let mut lo = [0u8; 24];
        for i in 0..wlen {
            lo[i] = tok[i].to_ascii_lowercase();
        }
        let bi = (lo[0] - b'a') as usize;
        let cnt = self.lex_len[bi];
        for i in 0..cnt {
            let e = &mut self.lex[bi][i];
            if e.len as usize == wlen && e.bytes[..wlen] == lo[..wlen] {
                e.count = e.count.saturating_add(1);
                e.last_ord = self.word_ord;
                e.flags |= add_flags;
                return;
            }
        }
        let slot = if cnt < WT_LEX_SLOTS {
            self.lex_len[bi] = cnt + 1;
            cnt
        } else {
            let mut worst = 0usize;
            let key = |e: &LexWord| (((e.flags & 3 != 0) as u64) << 48) | ((e.count.min(4) as u64) << 32) | (e.last_ord as u64);
            let mut worst_k = key(&self.lex[bi][0]);
            for i in 1..WT_LEX_SLOTS {
                let k = key(&self.lex[bi][i]);
                if k < worst_k {
                    worst_k = k;
                    worst = i;
                }
            }
            worst
        };
        self.lex[bi][slot] = LexWord { bytes: lo, len: wlen as u8, flags: add_flags, count: 1, last_ord: self.word_ord };
    }

    fn classify_token(&self, tok: &[u8], cmap: Option<&ClassMap>) -> u32 {
        let base = cmap.map_or(1, |m| m.k as u32);
        match tok {
            b"<unk>" => return base + 1,
            b"," => return base + 2,
            b"." | b"!" | b"?" => return base + 3,
            b"\"" => return if !self.open_dquot { base + 4 } else { base + 5 },
            b"(" | b"[" => return base + 6,
            b")" | b"]" => return base + 7,
            b"@-@" => return base + 8,
            b"@,@" | b"@.@" => return base + 9,
            b":" | b";" => return base + 10,
            b"'" | b"-" | b"--" | b"/" => return base + 11,
            b"=" => return base + 12,
            _ => {}
        }
        if tok[0].is_ascii_digit() {
            if tok.iter().all(|c| c.is_ascii_digit()) {
                let mut val = 0u32;
                for &d in tok.iter().take(6) {
                    val = val * 10 + (d - b'0') as u32;
                }
                if tok.len() == 4 && (1000..=2099).contains(&val) {
                    return base + 13;
                }
                if (1..=2).contains(&tok.len()) && (1..=31).contains(&val) {
                    return base + 14;
                }
                return base + 16;
            }
            if tok.len() == 5 && tok[4] == b's' && tok[..4].iter().all(|c| c.is_ascii_digit()) {
                return base + 15;
            }
            if tok.len() >= 3 && matches!(&tok[tok.len() - 2..], b"st" | b"nd" | b"rd" | b"th") && tok[..tok.len() - 2].iter().all(|c| c.is_ascii_digit()) {
                return base + 15;
            }
            return base + 16;
        }
        if tok.iter().all(|&c| is_word_byte(c)) {
            let mut wh = 0u32;
            for &c in tok {
                wh = word_hash_step(wh, c);
            }
            return cmap.map_or(1, |m| m.class_of(wh) + 1);
        }
        base + 11
    }

    fn push(&mut self, b: u8, hist: &[u8], cmap: Option<&ClassMap>) {
        let n = hist.len();
        let idx = n - 1;

        if idx >= 4 {
            let h4 = wt_hash4(&hist[idx - 4..idx]);
            self.prev4[idx & WT_RING_MASK] = self.head4[h4];
            self.head4[h4] = idx as u32;
        }
        if idx >= 8 {
            let h8 = wt_hash8(&hist[idx - 8..idx]);
            self.prev8[idx & WT_RING_MASK] = self.head8[h8];
            self.head8[h8] = idx as u32;
        }
        if idx.saturating_sub(self.art_start) > WT_WIN {
            self.art_start = idx.saturating_sub(WT_WIN / 2);
            self.clear_lex();
        }

        let col_after = n - self.line_start;
        if col_after == 2 && &hist[self.line_start..n] == b" =" {
            self.in_head_scope = true;
        } else if col_after == 4 && &hist[self.line_start..self.line_start + 3] == b" = " {
            if b == b'=' {
                self.cur_line_head_lvl = 2;
                self.clear_sec_flags();
            } else if b != b'\n' {
                self.art_start = self.line_start;
                self.cur_line_head_lvl = 1;
                self.clear_lex();
            }
        }

        if b == b' ' || b == b'\n' {
            if idx > self.tok_start {
                let tok = &hist[self.tok_start..idx];
                self.record_lex_word(tok);
                self.wk1 = self.classify_token(tok, cmap);

                if tok == b"\"" {
                    self.open_dquot = !self.open_dquot;
                    self.quot_toks = 0;
                } else if tok == b"(" || tok == b"[" {
                    if self.open_paren == 0 {
                        self.paren_toks = 0;
                    }
                    self.open_paren = self.open_paren.saturating_add(1);
                } else if tok == b")" || tok == b"]" {
                    if self.open_paren > 0 {
                        self.open_paren -= 1;
                    }
                } else if matches!(tok, b"." | b"!" | b"?") && self.open_paren == 0 && !self.open_dquot {
                    self.sent_toks = 0;
                    self.comma_toks = 99;
                    self.clause_start = true;
                } else if matches!(tok, b"," | b";" | b":") && self.open_paren == 0 {
                    self.comma_toks = 0;
                    self.sent_toks = self.sent_toks.saturating_add(1);
                    if matches!(tok, b";" | b":") {
                        self.clause_start = true;
                    }
                } else {
                    self.sent_toks = self.sent_toks.saturating_add(1);
                    if self.comma_toks < 99 {
                        self.comma_toks = self.comma_toks.saturating_add(1);
                    }
                    if self.open_dquot {
                        self.quot_toks = self.quot_toks.saturating_add(1);
                    }
                    if self.open_paren > 0 {
                        self.paren_toks = self.paren_toks.saturating_add(1);
                    }
                    self.clause_start = tok == b"=";
                }
                if tok == b"\"" && self.open_dquot {
                    self.clause_start = true;
                }
            }
            self.tok_start = n;
            if b == b'\n' {
                let line = &hist[self.line_start..idx];
                self.prev_line_was_heading = line.len() >= 5 && line.starts_with(b" = ") && line.ends_with(b" = ");
                self.line_start = n;
                self.cur_line_head_lvl = 0;
                self.in_head_scope = false;
                self.open_dquot = false;
                self.quot_toks = 0;
                self.open_paren = 0;
                self.paren_toks = 0;
                self.sent_toks = 0;
                self.comma_toks = 99;
                self.clause_start = true;
            }
        }
    }

    fn predict_match(&self, hist: &[u8]) -> (u32, u32, u32) {
        let n = hist.len();
        if n < 4 {
            return (0, 0, 0);
        }
        let win_floor = n.saturating_sub(WT_WIN);
        let wstart = win_floor.max(4);
        let astart = self.art_start.max(wstart);
        let span_avail = n - win_floor;

        let mut best_art_l = 0usize;
        let mut art_votes = VoteSet::new();
        let mut best_win_l = 0usize;
        let mut win_votes = VoteSet::new();

        if span_avail >= 8 {
            let tail8 = &hist[n - 8..n];
            let mut cand = self.head8[wt_hash8(tail8)] as usize;
            let mut steps = 0usize;
            while cand >= wstart && steps < 24 {
                steps += 1;
                if cand >= 8 && &hist[cand - 8..cand] == tail8 {
                    let max_l = 64.min(cand).min(span_avail);
                    let mut l = 8usize;
                    while l < max_l && hist[cand - 1 - l] == hist[n - 1 - l] {
                        l += 1;
                    }
                    let nxt = hist[cand];
                    if cand >= astart {
                        if l > best_art_l {
                            best_art_l = l;
                            art_votes.clear();
                            art_votes.add(nxt);
                        } else if l == best_art_l {
                            art_votes.add(nxt);
                        }
                    }
                    if l > best_win_l {
                        best_win_l = l;
                        win_votes.clear();
                        win_votes.add(nxt);
                    } else if l == best_win_l {
                        win_votes.add(nxt);
                    }
                }
                cand = self.prev8[cand & WT_RING_MASK] as usize;
            }
        }

        if best_art_l < 8 && span_avail >= 4 {
            let tail4 = &hist[n - 4..n];
            let mut cand = self.head4[wt_hash4(tail4)] as usize;
            let mut steps = 0usize;
            while cand >= wstart && steps < 24 {
                steps += 1;
                if cand >= 4 && &hist[cand - 4..cand] == tail4 {
                    let already8 = span_avail >= 8 && cand >= 8 && &hist[cand - 8..cand] == &hist[n - 8..n];
                    if !already8 {
                        let max_l = 64.min(cand).min(span_avail);
                        let mut l = 4usize;
                        while l < max_l && hist[cand - 1 - l] == hist[n - 1 - l] {
                            l += 1;
                        }
                        let nxt = hist[cand];
                        if cand >= astart {
                            if l > best_art_l {
                                best_art_l = l;
                                art_votes.clear();
                                art_votes.add(nxt);
                            } else if l == best_art_l {
                                art_votes.add(nxt);
                            }
                        }
                        if l > best_win_l {
                            best_win_l = l;
                            win_votes.clear();
                            win_votes.add(nxt);
                        } else if l == best_win_l {
                            win_votes.add(nxt);
                        }
                    }
                }
                cand = self.prev4[cand & WT_RING_MASK] as usize;
            }
        }

        let art_top_v = if best_art_l >= 4 { art_votes.top_two().1 } else { 0 };
        let use_art = best_art_l >= 5 || (best_art_l == 4 && art_top_v >= 2) || (best_art_l >= 4 && best_art_l >= best_win_l);
        let (bl, in_art, votes) = if use_art {
            (best_art_l, true, &art_votes)
        } else if best_win_l >= 4 {
            (best_win_l, false, &win_votes)
        } else {
            return (0, 0, 0);
        };

        let (top_b, top_c, sec_b) = votes.top_two();
        let runner = if votes.len > 1 {
            sec_b as u32 + 1
        } else if use_art && best_win_l >= best_art_l {
            let wb = win_votes.top_two().0;
            if wb != top_b { wb as u32 + 1 } else { 0 }
        } else {
            0
        };

        let mid_tok = hist[n - 1] != b' ' && hist[n - 1] != b'\n';
        let wmq = if votes.len > 1 {
            if !in_art || bl <= 5 {
                1
            } else if !mid_tok {
                2
            } else {
                3
            }
        } else if !in_art {
            if top_c >= 2 || bl >= 12 {
                6
            } else if bl >= 6 {
                5
            } else {
                4
            }
        } else if top_c >= 2 {
            if bl >= 12 {
                15
            } else if bl >= 6 {
                14
            } else {
                13
            }
        } else {
            match bl {
                4 => 7,
                5 => 8,
                6..=7 => 9,
                8..=11 => 10,
                12..=19 => 11,
                _ => 12,
            }
        };

        (top_b as u32 + 1, wmq, runner)
    }

    fn predict_lex(&self, hist: &[u8]) -> (u32, u32) {
        let n = hist.len();
        let line = &hist[self.line_start..n];

        // Tier 1a: Blank line immediately following a WT103 heading line.
        if self.prev_line_was_heading {
            if line.is_empty() {
                return (b' ' as u32 + 1, 1);
            }
            if line == b" " {
                return (b'\n' as u32 + 1, 1);
            }
        }

        // Tier 1b: Closing ` = ... = \n` of a WT103 heading line.
        if line.len() <= 240 && line.starts_with(b" = ") {
            let mut p = 1usize;
            let mut lvl = 0usize;
            while p + 1 < line.len() && line[p] == b'=' && line[p + 1] == b' ' {
                lvl += 1;
                p += 2;
            }
            if (1..=6).contains(&lvl) && p < line.len() && line[p] != b'=' {
                if let Some(rel) = line[p..].windows(2).position(|w| w == b" =") {
                    let tail = &line[p + rel..];
                    let exp_len = 2 * lvl + 1;
                    if tail.len() <= exp_len && tail.iter().enumerate().all(|(k, &c)| c == if k % 2 == 0 { b' ' } else { b'=' }) {
                        let ch = if tail.len() < exp_len {
                            if tail.len() % 2 == 0 { b' ' } else { b'=' }
                        } else {
                            b'\n'
                        };
                        return (ch as u32 + 1, 1);
                    }
                }
            }
        }

        // Tier 1c: `<unk> ` and `@-@ ` / `@.@ ` / `@,@ ` token completion.
        let tok = &hist[self.tok_start..n];
        if !tok.is_empty() && (self.tok_start == 0 || hist[self.tok_start - 1] == b' ') {
            let det = match tok {
                b"<" => Some(b'u'),
                b"<u" => Some(b'n'),
                b"<un" => Some(b'k'),
                b"<unk" => Some(b'>'),
                b"<unk>" | b"@-@" | b"@.@" | b"@,@" => Some(b' '),
                b"@-" | b"@." | b"@," => Some(b'@'),
                _ => None,
            };
            if let Some(ch) = det {
                return (ch as u32 + 1, 1);
            }
        }

        // Tiers 2..15: Current-article lexicon completion (including word-ending space).
        let k = tok.len();
        if !(1..=24).contains(&k) || !tok.iter().all(|c| c.is_ascii_alphabetic()) {
            return (0, 0);
        }
        let first_up = tok[0].is_ascii_uppercase();
        let all_up = k >= 2 && tok.iter().all(|c| c.is_ascii_uppercase());
        let mut pref = [0u8; 24];
        for i in 0..k {
            pref[i] = tok[i].to_ascii_lowercase();
        }
        let bi = (pref[0] - b'a') as usize;
        let cnt_bkt = self.lex_len[bi];
        let mut best_sc = 0u64;
        let mut best_nx = 0u8;
        let mut best_tier = 0u8;
        let mut ambig = false;

        for i in 0..cnt_bkt {
            let e = &self.lex[bi][i];
            let elen = e.len as usize;
            if elen < k || e.bytes[..k] != pref[..k] {
                continue;
            }
            let in_head = (e.flags & 3) != 0;
            let mid_cap = (e.flags & 4) != 0;
            let ok = if k == 1 {
                first_up && (in_head || mid_cap)
            } else if k == 2 {
                in_head || (first_up && mid_cap) || (elen >= 5 && e.count >= 2) || elen >= 6
            } else {
                elen >= 4 || in_head || mid_cap
            };
            if !ok {
                continue;
            }
            let tier: u8 = if in_head {
                3
            } else if (first_up && mid_cap) || e.count >= 2 {
                2
            } else {
                1
            };
            let sc = ((tier as u64) << 48) | ((e.count.min(16) as u64) << 32) | (e.last_ord as u64 + 1);
            let nx = if elen == k {
                b' '
            } else if all_up {
                e.bytes[k].to_ascii_uppercase()
            } else {
                e.bytes[k]
            };
            if sc > best_sc {
                if best_sc > 0 && nx != best_nx {
                    ambig = true;
                }
                best_sc = sc;
                best_nx = nx;
                best_tier = tier;
            } else if nx != best_nx {
                ambig = true;
            }
        }

        if best_sc == 0 {
            return (0, 0);
        }
        let alq = if best_nx == b' ' {
            if ambig {
                12
            } else {
                match best_tier {
                    3 => 15,
                    2 => 14,
                    _ => 13,
                }
            }
        } else {
            match k {
                1 => {
                    if !ambig && best_tier == 3 {
                        5
                    } else if best_tier == 3 {
                        3
                    } else {
                        2
                    }
                }
                2 => {
                    if !ambig && best_tier == 3 {
                        9
                    } else if !ambig && best_tier == 2 {
                        6
                    } else if best_tier == 3 {
                        5
                    } else {
                        4
                    }
                }
                3 => {
                    if !ambig {
                        if best_tier >= 2 { 10 } else { 9 }
                    } else {
                        7
                    }
                }
                _ => if !ambig { 11 } else { 8 },
            }
        };
        (best_nx as u32 + 1, alq)
    }

    fn scope_state(&self) -> u32 {
        if self.in_head_scope || self.prev_line_was_heading {
            0
        } else if self.open_paren > 0 {
            match self.paren_toks {
                0 => 12,
                1..=2 => 13,
                3..=6 => 14,
                _ => 15,
            }
        } else if self.open_dquot {
            match self.quot_toks {
                0 => 8,
                1..=2 => 9,
                3..=6 => 10,
                _ => 11,
            }
        } else if self.sent_toks == 0 {
            1
        } else if self.comma_toks == 0 {
            7
        } else if self.comma_toks <= 4 {
            6
        } else {
            match self.sent_toks {
                1..=3 => 2,
                4..=8 => 3,
                9..=18 => 4,
                _ => 5,
            }
        }
    }

    fn get(&self, hist: &[u8], out: &mut [u32; NATOMS]) {
        let (wmb, wmq, wmc) = self.predict_match(hist);
        let (alb, alq) = self.predict_lex(hist);
        out[77] = wmb;
        out[78] = wmq;
        out[79] = wmc;
        out[80] = alb;
        out[81] = alq;
        out[82] = self.wk1;
        out[83] = self.scope_state();
    }
}

const WT2_ART_MAX: usize = 131_072;
const WT2_MAX_TOKS: usize = 2048;
const WT2_TOK_HT: usize = 4096;
const WT2_BI_HT: usize = 4096;
const WT2_PAIR_HT: usize = 8192;
const WT2_TRI_HT: usize = 8192;
const WT2_SKP_HT: usize = 4096;

struct ByteVotes {
    bytes: [u8; 16],
    scores: [u32; 16],
    tiers: [u8; 16],
    len: usize,
}

impl ByteVotes {
    #[inline]
    fn new() -> Self {
        ByteVotes { bytes: [0; 16], scores: [0; 16], tiers: [0; 16], len: 0 }
    }

    #[inline]
    fn add(&mut self, b: u8, score: u32, tier: u8) {
        if score == 0 {
            return;
        }
        for i in 0..self.len {
            if self.bytes[i] == b {
                self.scores[i] = self.scores[i].saturating_add(score);
                if tier > self.tiers[i] {
                    self.tiers[i] = tier;
                }
                return;
            }
        }
        if self.len < 16 {
            let k = self.len;
            self.bytes[k] = b;
            self.scores[k] = score;
            self.tiers[k] = tier;
            self.len += 1;
        } else {
            let mut min_i = 0usize;
            for i in 1..16 {
                if self.scores[i] < self.scores[min_i] {
                    min_i = i;
                }
            }
            if score > self.scores[min_i] {
                self.bytes[min_i] = b;
                self.scores[min_i] = score;
                self.tiers[min_i] = tier;
            }
        }
    }

    #[inline]
    fn best(&self) -> Option<(u8, u32, u8, u32)> {
        if self.len == 0 {
            return None;
        }
        let mut best_i = 0usize;
        let mut tot = self.scores[0];
        for i in 1..self.len {
            tot = tot.saturating_add(self.scores[i]);
            if (self.scores[i], self.tiers[i]) > (self.scores[best_i], self.tiers[best_i]) {
                best_i = i;
            }
        }
        Some((self.bytes[best_i], self.scores[best_i], self.tiers[best_i], tot))
    }

}

#[inline]
fn is_wt2_func(tok_lc: &[u8]) -> bool {
    matches!(
        tok_lc,
        b"the"
            | b"a"
            | b"an"
            | b"of"
            | b"in"
            | b"to"
            | b"and"
            | b"for"
            | b"on"
            | b"at"
            | b"by"
            | b"with"
            | b"from"
            | b"as"
            | b"is"
            | b"was"
            | b"were"
            | b"are"
            | b"be"
            | b"been"
            | b"had"
            | b"has"
            | b"have"
            | b"it"
            | b"he"
            | b"she"
            | b"they"
            | b"his"
            | b"her"
            | b"its"
            | b"their"
            | b"that"
            | b"which"
            | b"who"
            | b"this"
            | b"but"
            | b"or"
            | b"not"
            | b","
            | b"."
            | b"\""
            | b"("
            | b")"
            | b"["
            | b"]"
            | b";"
            | b":"
            | b"!"
            | b"?"
            | b"="
            | b"'"
            | b"'s"
            | b"@-@"
    )
}

#[inline]
fn wt2_tok_hash(lc: &[u8]) -> usize {
    let mut h = 0x811C_9DC5u32;
    for &b in lc {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    (h ^ (h >> 16)) as usize
}

#[derive(Clone, Copy)]
struct FollSlot {
    key: u32,
    items: [(u16, u16); 4],
    tot: u16,
}

impl FollSlot {
    const EMPTY: Self = FollSlot { key: 0, items: [(0, 0); 4], tot: 0 };
}

#[derive(Clone)]
struct Wt2State {
    art_start: usize,
    line_start: usize,
    tok_start: usize,
    cur_head_lvl: u8,
    clause_start: bool,
    open_dquot: bool,
    open_paren: u8,

    num_toks: u16,
    tok_orig: Vec<[u8; 24]>,
    tok_lc: Vec<[u8; 24]>,
    tok_len: Vec<u8>,
    tok_flags: Vec<u8>, // 1: in_title, 2: in_sec, 4: mid_cap, 8: alpha, 16: func
    tok_cnt: Vec<u16>,
    tok_up_cnt: Vec<u16>,
    tok_lo_cnt: Vec<u16>,
    tok_ht: Vec<u16>,
    by_alpha: [[u16; 256]; 26],
    by_alpha_len: [u16; 26],
    by_other: [u16; 256],
    by_other_len: u16,

    uni_top: Vec<[(u16, u16); 6]>,
    uni_tot: Vec<u16>,
    bi_ht: Vec<FollSlot>,
    sk_ht: Vec<FollSlot>,
    pair_ht: Vec<(u32, u16)>,
    tri_ht: Vec<(u64, u16)>,
    skp_ht: Vec<(u64, u16)>,

    t2_id: u16,
    t1_id: u16,
    tc_id: u16,
    prev_sent_end: bool,

}

impl Wt2State {
    fn new() -> Self {
        Wt2State {
            art_start: 0,
            line_start: 0,
            tok_start: 0,
            cur_head_lvl: 0,
            clause_start: true,
            open_dquot: false,
            open_paren: 0,
            num_toks: 0,
            tok_orig: vec![[0; 24]; WT2_MAX_TOKS],
            tok_lc: vec![[0; 24]; WT2_MAX_TOKS],
            tok_len: vec![0; WT2_MAX_TOKS],
            tok_flags: vec![0; WT2_MAX_TOKS],
            tok_cnt: vec![0; WT2_MAX_TOKS],
            tok_up_cnt: vec![0; WT2_MAX_TOKS],
            tok_lo_cnt: vec![0; WT2_MAX_TOKS],
            tok_ht: vec![0; WT2_TOK_HT],
            by_alpha: [[0; 256]; 26],
            by_alpha_len: [0; 26],
            by_other: [0; 256],
            by_other_len: 0,
            uni_top: vec![[(0, 0); 6]; WT2_MAX_TOKS],
            uni_tot: vec![0; WT2_MAX_TOKS],
            bi_ht: vec![FollSlot::EMPTY; WT2_BI_HT],
            sk_ht: vec![FollSlot::EMPTY; WT2_BI_HT],
            pair_ht: vec![(0, 0); WT2_PAIR_HT],
            tri_ht: vec![(0, 0); WT2_TRI_HT],
            skp_ht: vec![(0, 0); WT2_SKP_HT],
            t2_id: 0,
            t1_id: 0,
            tc_id: 0,
            prev_sent_end: true,
        }
    }

    fn clear_article(&mut self) {
        let used = self.num_toks as usize + 1;
        self.num_toks = 0;
        self.tok_ht.fill(0);
        self.by_alpha_len = [0; 26];
        self.by_other_len = 0;
        self.uni_top[..used.min(WT2_MAX_TOKS)].fill([(0, 0); 6]);
        self.uni_tot[..used.min(WT2_MAX_TOKS)].fill(0);
        self.bi_ht.fill(FollSlot::EMPTY);
        self.sk_ht.fill(FollSlot::EMPTY);
        self.pair_ht.fill((0, 0));
        self.tri_ht.fill((0, 0));
        self.skp_ht.fill((0, 0));
        self.t2_id = 0;
        self.t1_id = 0;
        self.tc_id = 0;
        self.prev_sent_end = true;
    }

    fn on_new_section(&mut self) {
        for i in 1..=self.num_toks as usize {
            self.tok_flags[i] &= !2;
        }
    }

    fn intern_tok(&mut self, tok: &[u8]) -> u16 {
        let wlen = tok.len();
        if !(1..=24).contains(&wlen) {
            return 0;
        }
        let mut lc = [0u8; 24];
        let mut is_alpha = true;
        for i in 0..wlen {
            lc[i] = tok[i].to_ascii_lowercase();
            if !tok[i].is_ascii_alphabetic() {
                is_alpha = false;
            }
        }
        let h0 = wt2_tok_hash(&lc[..wlen]);
        let mask = WT2_TOK_HT - 1;
        let mut id = 0u16;
        let mut free_slot = usize::MAX;
        for p in 0..8 {
            let s = (h0 + p) & mask;
            let cur = self.tok_ht[s];
            if cur == 0 {
                if free_slot == usize::MAX {
                    free_slot = s;
                }
                break;
            }
            let cid = cur as usize;
            if self.tok_len[cid] as usize == wlen && self.tok_lc[cid][..wlen] == lc[..wlen] {
                id = cur;
                break;
            }
        }
        if id == 0 {
            if free_slot == usize::MAX || (self.num_toks as usize + 1) >= WT2_MAX_TOKS {
                return 0;
            }
            self.num_toks += 1;
            id = self.num_toks;
            let cid = id as usize;
            self.tok_ht[free_slot] = id;
            self.tok_orig[cid] = [0; 24];
            self.tok_orig[cid][..wlen].copy_from_slice(tok);
            self.tok_lc[cid] = lc;
            self.tok_len[cid] = wlen as u8;
            let func_fl = if is_wt2_func(&lc[..wlen]) { 16 } else { 0 };
            let alpha_fl = if is_alpha { 8 } else { 0 };
            self.tok_flags[cid] = func_fl | alpha_fl;
            self.tok_cnt[cid] = 0;
            self.tok_up_cnt[cid] = 0;
            self.tok_lo_cnt[cid] = 0;
            if wlen >= 2 {
                if is_alpha {
                    let bi = (lc[0] - b'a') as usize;
                    let al = self.by_alpha_len[bi] as usize;
                    if al < 256 {
                        self.by_alpha[bi][al] = id;
                        self.by_alpha_len[bi] = (al + 1) as u16;
                    }
                } else if !matches!(tok, b"<unk>" | b"@-@" | b"@.@" | b"@,@") {
                    let ol = self.by_other_len as usize;
                    if ol < 256 {
                        self.by_other[ol] = id;
                        self.by_other_len = (ol + 1) as u16;
                    }
                }
            }
        }

        let cid = id as usize;
        self.tok_cnt[cid] = self.tok_cnt[cid].saturating_add(1);
        let first_up = tok[0].is_ascii_uppercase();
        let first_lo = tok[0].is_ascii_lowercase();
        if self.cur_head_lvl == 1 && (first_up || wlen >= 4) {
            self.tok_flags[cid] |= 1;
        }
        if self.cur_head_lvl >= 2 && (first_up || wlen >= 4) {
            self.tok_flags[cid] |= 2;
        }
        if first_up && (self.cur_head_lvl == 1 || (!self.clause_start && self.cur_head_lvl == 0)) {
            self.tok_flags[cid] |= 4;
            self.tok_up_cnt[cid] = self.tok_up_cnt[cid].saturating_add(1);
            if self.tok_orig[cid][0].is_ascii_lowercase() {
                self.tok_orig[cid][..wlen].copy_from_slice(tok);
            }
        } else if first_lo {
            self.tok_lo_cnt[cid] = self.tok_lo_cnt[cid].saturating_add(1);
        }
        id
    }

    #[inline]
    fn bump_uni(&mut self, p1: u16, wid: u16) {
        let p = p1 as usize;
        self.uni_tot[p] = self.uni_tot[p].saturating_add(1);
        let arr = &mut self.uni_top[p];
        for item in arr.iter_mut() {
            if item.0 == wid {
                item.1 = item.1.saturating_add(1);
                return;
            }
            if item.0 == 0 {
                *item = (wid, 1);
                return;
            }
        }
        let mut min_i = 0usize;
        for i in 1..6 {
            if arr[i].1 <= arr[min_i].1 {
                min_i = i;
            }
        }
        if arr[min_i].1 <= 1 {
            arr[min_i] = (wid, 1);
        }
    }

    #[inline]
    fn bump_foll_ht(ht: &mut [FollSlot], key: u32, wid: u16) {
        let mask = ht.len() - 1;
        let h0 = (key.wrapping_mul(0x9E37_79B1) >> 16) as usize;
        let mut free_s = usize::MAX;
        for p in 0..4 {
            let s = (h0 + p) & mask;
            if ht[s].key == key {
                ht[s].tot = ht[s].tot.saturating_add(1);
                for it in &mut ht[s].items {
                    if it.0 == wid {
                        it.1 = it.1.saturating_add(1);
                        return;
                    }
                    if it.0 == 0 {
                        *it = (wid, 1);
                        return;
                    }
                }
                let mut min_i = 0usize;
                for i in 1..4 {
                    if ht[s].items[i].1 <= ht[s].items[min_i].1 {
                        min_i = i;
                    }
                }
                if ht[s].items[min_i].1 <= 1 {
                    ht[s].items[min_i] = (wid, 1);
                }
                return;
            }
            if ht[s].key == 0 && free_s == usize::MAX {
                free_s = s;
            }
        }
        let slot = if free_s != usize::MAX { free_s } else { h0 & mask };
        let mut items = [(0u16, 0u16); 4];
        items[0] = (wid, 1);
        ht[slot] = FollSlot { key, items, tot: 1 };
    }

    #[inline]
    fn get_foll_ht(ht: &[FollSlot], key: u32) -> Option<&FollSlot> {
        let mask = ht.len() - 1;
        let h0 = (key.wrapping_mul(0x9E37_79B1) >> 16) as usize;
        for p in 0..4 {
            let s = (h0 + p) & mask;
            if ht[s].key == key {
                return Some(&ht[s]);
            }
            if ht[s].key == 0 {
                return None;
            }
        }
        None
    }

    #[inline]
    fn bump_u32_ht(ht: &mut [(u32, u16)], key: u32) {
        let mask = ht.len() - 1;
        let h0 = (key.wrapping_mul(0x85EB_CA6B) >> 16) as usize;
        let mut free_s = usize::MAX;
        for p in 0..4 {
            let s = (h0 + p) & mask;
            if ht[s].0 == key {
                ht[s].1 = ht[s].1.saturating_add(1);
                return;
            }
            if ht[s].0 == 0 && free_s == usize::MAX {
                free_s = s;
            }
        }
        let slot = if free_s != usize::MAX { free_s } else { h0 & mask };
        ht[slot] = (key, 1);
    }

    #[inline]
    fn look_u32_ht(ht: &[(u32, u16)], key: u32) -> u16 {
        let mask = ht.len() - 1;
        let h0 = (key.wrapping_mul(0x85EB_CA6B) >> 16) as usize;
        for p in 0..4 {
            let s = (h0 + p) & mask;
            if ht[s].0 == key {
                return ht[s].1;
            }
            if ht[s].0 == 0 {
                return 0;
            }
        }
        0
    }

    #[inline]
    fn bump_u64_ht(ht: &mut [(u64, u16)], key: u64) {
        let mask = ht.len() - 1;
        let h0 = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as usize;
        let mut free_s = usize::MAX;
        for p in 0..4 {
            let s = (h0 + p) & mask;
            if ht[s].0 == key {
                ht[s].1 = ht[s].1.saturating_add(1);
                return;
            }
            if ht[s].0 == 0 && free_s == usize::MAX {
                free_s = s;
            }
        }
        let slot = if free_s != usize::MAX { free_s } else { h0 & mask };
        ht[slot] = (key, 1);
    }

    #[inline]
    fn look_u64_ht(ht: &[(u64, u16)], key: u64) -> u16 {
        let mask = ht.len() - 1;
        let h0 = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as usize;
        for p in 0..4 {
            let s = (h0 + p) & mask;
            if ht[s].0 == key {
                return ht[s].1;
            }
            if ht[s].0 == 0 {
                return 0;
            }
        }
        0
    }

    #[inline]
    fn first_byte_of(&self, wid: usize, sent_start: bool) -> u8 {
        let b0 = self.tok_orig[wid][0];
        if !b0.is_ascii_alphabetic() {
            b0
        } else if sent_start || self.tok_up_cnt[wid] > self.tok_lo_cnt[wid] {
            b0.to_ascii_uppercase()
        } else {
            b0.to_ascii_lowercase()
        }
    }


    fn push(&mut self, b: u8, hist: &[u8]) {
        let n = hist.len();
        let idx = n - 1;

        if idx.saturating_sub(self.art_start) > WT2_ART_MAX {
            self.art_start = idx.saturating_sub(WT2_ART_MAX / 2);
            self.clear_article();
        }

        let col_after = n - self.line_start;
        if col_after == 4 && &hist[self.line_start..self.line_start + 3] == b" = " {
            if b == b'=' {
                self.cur_head_lvl = 2;
                self.on_new_section();
            } else if b != b'\n' {
                self.art_start = self.line_start;
                self.cur_head_lvl = 1;
                self.clear_article();
            }
        }

        if b == b' ' || b == b'\n' {
            if idx > self.tok_start {
                let tok = &hist[self.tok_start..idx];
                let wid = self.intern_tok(tok);
                if wid > 0 {
                    let p1 = self.t1_id;
                    let p2 = self.t2_id;
                    let pc = self.tc_id;
                    self.bump_uni(p1, wid);
                    let bi_key = ((p2 as u32) << 16) | (p1 as u32) | 0x8000_0000;
                    Self::bump_foll_ht(&mut self.bi_ht, bi_key, wid);
                    if pc > 0 && pc != p2 {
                        let sk_key = ((pc as u32) << 16) | (p1 as u32) | 0x8000_0000;
                        Self::bump_foll_ht(&mut self.sk_ht, sk_key, wid);
                        let skp_key = ((pc as u64) << 32) | ((p1 as u64) << 16) | (wid as u64) | (1u64 << 63);
                        Self::bump_u64_ht(&mut self.skp_ht, skp_key);
                    }
                    let pair_key = ((p1 as u32) << 16) | (wid as u32) | 0x8000_0000;
                    Self::bump_u32_ht(&mut self.pair_ht, pair_key);
                    let tri_key = ((p2 as u64) << 32) | ((p1 as u64) << 16) | (wid as u64) | (1u64 << 63);
                    Self::bump_u64_ht(&mut self.tri_ht, tri_key);

                    self.t2_id = p1;
                    self.t1_id = wid;
                    if (self.tok_flags[wid as usize] & 16) == 0 {
                        self.tc_id = wid;
                    }
                }


                if tok == b"\"" {
                    self.open_dquot = !self.open_dquot;
                } else if tok == b"(" || tok == b"[" {
                    self.open_paren = self.open_paren.saturating_add(1);
                } else if (tok == b")" || tok == b"]") && self.open_paren > 0 {
                    self.open_paren -= 1;
                }
                let sent_end = matches!(tok, b"." | b"!" | b"?") && self.open_paren == 0 && !self.open_dquot;
                self.prev_sent_end = sent_end;
                self.clause_start = sent_end || (matches!(tok, b";" | b":") && self.open_paren == 0) || tok == b"=" || (tok == b"\"" && self.open_dquot);
            }
            self.tok_start = n;
            if b == b'\n' {
                self.line_start = n;
                self.cur_head_lvl = 0;
                self.open_dquot = false;
                self.open_paren = 0;
                self.clause_start = true;
                self.prev_sent_end = true;
                self.t2_id = 0;
                self.t1_id = 0;
            }
        }
    }

    fn get(&self, hist: &[u8], out: &mut [u32; NATOMS]) {
        let n = hist.len();
        let wmb = out[77];
        let alb = out[80];
        let tok = &hist[self.tok_start..n];
        let k = tok.len();
        let sent_start = self.prev_sent_end || (tok.is_empty() && self.clause_start);
        let p1 = self.t1_id;
        let p2 = self.t2_id;
        let pc = self.tc_id;

        let mut votes = ByteVotes::new();

        if k == 0 {
            // Do not predict at line column 0 (leading space on every WT103 line is already deterministic).
            if n > self.line_start {
                let bi_key = ((p2 as u32) << 16) | (p1 as u32) | 0x8000_0000;
                if let Some(slot) = Self::get_foll_ht(&self.bi_ht, bi_key) {
                    let tot = slot.tot as u32;
                    for &(wid, c) in &slot.items {
                        if wid == 0 {
                            break;
                        }
                        let c32 = c as u32;
                        let nx = self.first_byte_of(wid as usize, sent_start);
                        let tr = if c32 == tot && c32 >= 2 {
                            15
                        } else if c32 == tot {
                            13
                        } else {
                            11
                        };
                        votes.add(nx, c32 * 32, tr);
                    }
                }
                if pc > 0 && pc != p2 {
                    let sk_key = ((pc as u32) << 16) | (p1 as u32) | 0x8000_0000;
                    if let Some(slot) = Self::get_foll_ht(&self.sk_ht, sk_key) {
                        let tot = slot.tot as u32;
                        for &(wid, c) in &slot.items {
                            if wid == 0 {
                                break;
                            }
                            let c32 = c as u32;
                            let nx = self.first_byte_of(wid as usize, sent_start);
                            votes.add(nx, c32 * 12, if c32 == tot { 10 } else { 8 });
                        }
                    }
                }
                let utot = self.uni_tot[p1 as usize] as u32;
                if utot > 0 {
                    let is_func = p1 == 0 || (self.tok_flags[p1 as usize] & 16) != 0;
                    for &(wid, c) in &self.uni_top[p1 as usize] {
                        if wid == 0 {
                            break;
                        }
                        let c32 = c as u32;
                        let nx = self.first_byte_of(wid as usize, sent_start);
                        let tr = if !is_func {
                            if c32 == utot { 9 } else { 7 }
                        } else if c32 * 2 >= utot {
                            6
                        } else {
                            4
                        };
                        votes.add(nx, c32 * if is_func { 2 } else { 8 }, tr);
                    }
                }
            }
        } else if k <= 24 {
            let is_alpha = tok.iter().all(|c| c.is_ascii_alphabetic());
            let all_up = is_alpha && k >= 2 && tok.iter().all(|c| c.is_ascii_uppercase());
            let first_up = tok[0].is_ascii_uppercase();
            let mut pref = [0u8; 24];
            for i in 0..k {
                pref[i] = tok[i].to_ascii_lowercase();
            }

            // Cover 1-byte follower tokens (like "a", "I", "1") that are omitted from `by_alpha`/`by_other`.
            if k == 1 {
                let bi_key = ((p2 as u32) << 16) | (p1 as u32) | 0x8000_0000;
                if let Some(slot) = Self::get_foll_ht(&self.bi_ht, bi_key) {
                    for &(wid, c) in &slot.items {
                        if wid == 0 {
                            break;
                        }
                        let id = wid as usize;
                        if self.tok_len[id] == 1 && self.tok_lc[id][0] == pref[0] {
                            votes.add(b' ', (c as u32) * 48, 14);
                        }
                    }
                }
                for &(wid, c) in &self.uni_top[p1 as usize] {
                    if wid == 0 {
                        break;
                    }
                    let id = wid as usize;
                    if self.tok_len[id] == 1 && self.tok_lc[id][0] == pref[0] {
                        votes.add(b' ', (c as u32) * 16, 10);
                    }
                }
            }

            if is_alpha {
                let bi = (pref[0] - b'a') as usize;
                let al = self.by_alpha_len[bi] as usize;
                for idx_a in 0..al {
                    let wid = self.by_alpha[bi][idx_a];
                    let id = wid as usize;
                    let elen = self.tok_len[id] as usize;
                    if elen < k || self.tok_lc[id][..k] != pref[..k] {
                        continue;
                    }
                    let nx = if elen == k {
                        b' '
                    } else if all_up {
                        self.tok_lc[id][k].to_ascii_uppercase()
                    } else {
                        self.tok_lc[id][k]
                    };
                    let tri_key = ((p2 as u64) << 32) | ((p1 as u64) << 16) | (wid as u64) | (1u64 << 63);
                    let tri_c = Self::look_u64_ht(&self.tri_ht, tri_key) as u32;
                    let skp_c = if pc > 0 && pc != p2 {
                        let skp_key = ((pc as u64) << 32) | ((p1 as u64) << 16) | (wid as u64) | (1u64 << 63);
                        Self::look_u64_ht(&self.skp_ht, skp_key) as u32
                    } else {
                        0
                    };
                    let pair_key = ((p1 as u32) << 16) | (wid as u32) | 0x8000_0000;
                    let pair_c = Self::look_u32_ht(&self.pair_ht, pair_key) as u32;

                    let fl = self.tok_flags[id];
                    let cnt = self.tok_cnt[id] as u32;
                    let in_h = (fl & 3) != 0;
                    let m_cap = (fl & 4) != 0;
                    let lex_sc = cnt * 3 + if (fl & 1) != 0 { 8 } else if (fl & 2) != 0 { 4 } else { 0 } + if first_up && m_cap { 4 } else { 0 };
                    let ctx_sc = tri_c * 48 + skp_c * 24 + pair_c * 16;
                    let tr = if tri_c > 0 {
                        if k >= 2 { 15 } else { 14 }
                    } else if skp_c > 0 {
                        if k >= 2 { 13 } else { 12 }
                    } else if pair_c > 0 {
                        if k >= 2 { 12 } else { 10 }
                    } else if k >= 3 && in_h {
                        11
                    } else if k >= 2 {
                        9
                    } else if in_h || cnt >= 2 || first_up {
                        7
                    } else {
                        5
                    };
                    votes.add(nx, lex_sc + ctx_sc, tr);
                }
            } else {
                let ol = self.by_other_len as usize;
                for idx_o in 0..ol {
                    let wid = self.by_other[idx_o];
                    let id = wid as usize;
                    let elen = self.tok_len[id] as usize;
                    if elen >= k && self.tok_orig[id][..k] == tok[..k] {
                        let nx = if elen == k { b' ' } else { self.tok_orig[id][k] };
                        let cnt = self.tok_cnt[id] as u32;
                        let pair_key = ((p1 as u32) << 16) | (wid as u32) | 0x8000_0000;
                        let pair_c = Self::look_u32_ht(&self.pair_ht, pair_key) as u32;
                        votes.add(nx, cnt * 8 + pair_c * 24 + 2, if k >= 2 { 11 } else { 8 });
                    }
                }
            }
        }

        let (wfb, wfq) = if let Some((b0, sc0, tr0, tot_sc)) = votes.best() {
            let unam = votes.len == 1 || sc0 * 3 >= tot_sc * 2;
            let eff_tr = if unam { tr0 } else { tr0.saturating_sub(3).max(1) };
            let pb1 = b0 as u32 + 1;
            let ag_wmb = pb1 == wmb;
            let ag_alb = pb1 == alb;
            let q = if k == 0 {
                if ag_wmb {
                    if eff_tr >= 11 { 15 } else if eff_tr >= 7 { 14 } else { 13 }
                } else if eff_tr >= 13 {
                    12
                } else if eff_tr >= 10 {
                    11
                } else if eff_tr >= 8 {
                    10
                } else if eff_tr >= 6 {
                    9
                } else {
                    8
                }
            } else {
                let ag_cnt = (ag_wmb as u8) + (ag_alb as u8);
                if ag_cnt == 2 {
                    7
                } else if ag_cnt == 1 {
                    if eff_tr >= 11 { 6 } else { 5 }
                } else if eff_tr >= 13 {
                    4
                } else if eff_tr >= 10 {
                    3
                } else if eff_tr >= 7 {
                    2
                } else {
                    1
                }
            };
            (pb1, q as u32)
        } else {
            (0, 0)
        };

        out[84] = wfb;
        out[85] = wfq;
    }
}

/// One column per atom over `data`: `cols[a][i]` is atom `a` when predicting byte `i`.
/// The indexes record positions below `learn_until` only.
pub fn build_cols(data: &[u8], learn_until: usize, classes: &Learned) -> Vec<Vec<u32>> {
    let mut cols: Vec<Vec<u32>> = (0..NATOMS).map(|_| Vec::with_capacity(data.len())).collect();
    let mut atoms = Atoms::new(classes);
    let mut row = [0u32; NATOMS];
    for (i, &b) in data.iter().enumerate() {
        atoms.get(&mut row);
        for a in 0..NATOMS {
            cols[a].push(row[a]);
        }
        atoms.push(b, i < learn_until);
    }
    cols
}
