//! Byte states: a learned summary of the last 2, 4, 8 or 16 bytes, found by exchange.
//!
//! The model's exact view of the recent bytes stops being useful a few bytes back, where a
//! context has rarely been seen before. A state map groups contexts that are followed by
//! alike bytes, so that contexts the text has not repeated still share what it has taught.
//! The measure is the likelihood of the next byte given the state, which is a sum over counts:
//!
//!   L = sum f(N[s][y]) - sum f(N[s]),   f(x) = x ln x
//!
//! where N[s][y] counts a position whose context was in state s and whose next byte was y and
//! N[s] is the total of state s. (L less a constant is n times the mutual information between
//! the state and the next byte.) Items start in states dealt by frequency rank; then each item
//! in turn is moved to the state that raises L most, until a pass moves nothing, as in
//! `classes.rs`. No state is named or seeded by hand.
//!
//! The levels form a hierarchy. Level 0 (`s2`) sends each pair of bytes (b2, b1) to a state.
//! Level l > 0 sends a pair (state of the older half, state of the newer half) of level l-1 to a
//! state, so `s4` reads the last four bytes through two `s2` states, `s8` the last eight
//! through two `s4` states, and `s16` the last sixteen. Each level is clustered against the
//! byte that follows the span, from the fitting text only. A context never seen there has the
//! state `sizes[l]` (one past the last), which says nothing; so has a context seen fewer than
//! `min` times, which keeps the rare contexts, whose few next bytes are mostly chance, out of
//! the exchange (and out of the tables a `compress` must write). A level above sees that state
//! as one more value of its half, so a rare older half shares what the newer half teaches.

use std::collections::HashMap;

pub const LEVELS: usize = 4;
/// The value in a sequence of states before the span it reads has begun.
pub const NO_STATE: u16 = u16::MAX;
pub const MAX_STATES: usize = 4094;
const MAX_PASSES: usize = 24;

pub struct StateMaps {
    /// states at each level, 0 where the level is not built; a level needs all those below it
    pub sizes: [usize; LEVELS],
    /// level 0: the state of the byte pair (b2, b1) at index b2 * 256 + b1
    pair: Vec<u16>,
    /// levels 1..: the state of (older half, newer half) at index older * (below + 1) + newer
    up: [Vec<u16>; LEVELS - 1],
}

fn xlnx(n: usize) -> Vec<f64> {
    (0..=n).map(|x| if x == 0 { 0.0 } else { x as f64 * (x as f64).ln() }).collect()
}

impl StateMaps {
    pub fn none() -> StateMaps {
        StateMaps { sizes: [0; LEVELS], pair: Vec::new(), up: Default::default() }
    }

    pub fn levels(&self) -> usize {
        self.sizes.iter().take_while(|&&s| s > 0).count()
    }

    #[inline]
    pub fn pair(&self, b2: u8, b1: u8) -> u16 {
        self.pair[(b2 as usize) << 8 | b1 as usize]
    }

    #[inline]
    pub fn up(&self, level: usize, older: u16, newer: u16) -> u16 {
        self.up[level - 1][older as usize * (self.sizes[level - 1] + 1) + newer as usize]
    }

    /// The state of the span ending at each position of `text`, for each level; `NO_STATE`
    /// where fewer bytes than the span have been seen.
    pub fn sequences(&self, text: &[u8]) -> Vec<Vec<u16>> {
        let n = text.len();
        let mut out: Vec<Vec<u16>> = Vec::new();
        for l in 0..self.levels() {
            let span = 2usize << l;
            let mut s = vec![NO_STATE; n];
            for t in span - 1..n {
                s[t] = if l == 0 { self.pair(text[t - 1], text[t]) } else { self.up(l, out[l - 1][t - span / 2], out[l - 1][t]) };
            }
            out.push(s);
        }
        out
    }

    /// Learn the maps for `sizes` (states at each level) over `text`. A context seen fewer than
    /// `min` times at its level is left out of the exchange and has the state "never seen".
    pub fn learn(text: &[u8], sizes: [usize; LEVELS], min: u32) -> StateMaps {
        let mut maps = StateMaps::none();
        let levels = sizes.iter().take_while(|&&s| s > 0).count();
        maps.sizes[..levels].copy_from_slice(&sizes[..levels]);
        let n = text.len();
        // The level below, by position: the bytes themselves for level 0.
        let mut below: Vec<u16> = text.iter().map(|&b| b as u16).collect();
        for l in 0..levels {
            let k = maps.sizes[l];
            let span = 2usize << l;
            let base = if l == 0 { 256 } else { maps.sizes[l - 1] + 1 };
            // One count for each (context, next byte). The contexts of a level are few enough
            // to count in a table, which is how a text of any length is read; a level whose
            // contexts are too many for one falls back to a record for every position.
            let positions = n.saturating_sub(1).saturating_sub(span - 1);
            let items = if base * base <= 1 << 20 {
                let mut counts = vec![0u32; base * base * 256];
                for t in (span - 1)..n.saturating_sub(1) {
                    let key = below[t - span / 2] as usize * base + below[t] as usize;
                    counts[key * 256 + text[t + 1] as usize] += 1;
                }
                Items::from_counts(&counts, positions)
            } else {
                let mut recs: Vec<u64> = Vec::with_capacity(positions);
                for t in (span - 1)..n.saturating_sub(1) {
                    let key = below[t - span / 2] as usize * base + below[t] as usize;
                    recs.push((key as u64) << 8 | text[t + 1] as u64);
                }
                Items::from_records(recs)
            }
            .only_from(min);
            let assign = cluster(&items, k);
            let mut table = vec![k as u16; base * base];
            for (i, &s) in assign.iter().enumerate() {
                table[items.key[i] as usize] = s;
            }
            let mut here = vec![NO_STATE; n];
            for t in (span - 1)..n {
                here[t] = table[below[t - span / 2] as usize * base + below[t] as usize];
            }
            if l == 0 {
                maps.pair = table;
            } else {
                maps.up[l - 1] = table;
            }
            below = here;
        }
        maps
    }

    /// The maps as bytes: the four sizes, then for each level the entries that are not
    /// "never seen", as (gap from the last key, state) pairs of variable-length integers.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for s in self.sizes {
            out.extend_from_slice(&(s as u16).to_le_bytes());
        }
        for l in 0..self.levels() {
            let table = if l == 0 { &self.pair } else { &self.up[l - 1] };
            let unseen = self.sizes[l] as u16;
            let seen = table.iter().filter(|&&s| s != unseen).count();
            out.extend_from_slice(&(seen as u32).to_le_bytes());
            let mut prev = 0usize;
            for (i, &s) in table.iter().enumerate() {
                if s != unseen {
                    put_varint(&mut out, (i - prev) as u32);
                    put_varint(&mut out, s as u32);
                    prev = i;
                }
            }
        }
        out
    }

    /// Read maps written by `to_bytes`; answers the maps and the bytes they took.
    pub fn from_bytes(src: &[u8]) -> Option<(StateMaps, usize)> {
        let mut maps = StateMaps::none();
        for l in 0..LEVELS {
            maps.sizes[l] = u16::from_le_bytes(src.get(2 * l..2 * l + 2)?.try_into().ok()?) as usize;
        }
        let levels = maps.levels();
        if maps.sizes[levels..].iter().any(|&s| s != 0) || maps.sizes.iter().any(|&s| s > MAX_STATES) {
            return None;
        }
        let mut at = 2 * LEVELS;
        for l in 0..levels {
            let base = if l == 0 { 256 } else { maps.sizes[l - 1] + 1 };
            let mut table = vec![maps.sizes[l] as u16; base * base];
            let seen = u32::from_le_bytes(src.get(at..at + 4)?.try_into().ok()?) as usize;
            at += 4;
            let mut prev = 0usize;
            for _ in 0..seen {
                let gap = get_varint(src, &mut at)? as usize;
                let s = get_varint(src, &mut at)?;
                prev += gap;
                if s as usize >= maps.sizes[l] {
                    return None;
                }
                *table.get_mut(prev)? = s as u16;
            }
            if l == 0 {
                maps.pair = table;
            } else {
                maps.up[l - 1] = table;
            }
        }
        Some((maps, at))
    }
}

fn put_varint(out: &mut Vec<u8>, mut v: u32) {
    while v >= 128 {
        out.push((v & 127) as u8 | 128);
        v >>= 7;
    }
    out.push(v as u8);
}

fn get_varint(src: &[u8], at: &mut usize) -> Option<u32> {
    let (mut v, mut shift) = (0u32, 0u32);
    loop {
        let b = *src.get(*at)?;
        *at += 1;
        v |= ((b & 127) as u32).checked_shl(shift)?;
        if b < 128 {
            return Some(v);
        }
        shift += 7;
        if shift > 28 {
            return None;
        }
    }
}

/// The contexts of one level with the next-byte counts of each: item `i` has key `key[i]`
/// and was followed by byte `ys[e]` `cs[e]` times for `e` in `start[i]..start[i + 1]`.
struct Items {
    key: Vec<u32>,
    start: Vec<u32>,
    ys: Vec<u8>,
    cs: Vec<u32>,
    total: Vec<u32>,
    positions: usize,
}

impl Items {
    /// `recs` holds `key << 8 | next byte` for every position.
    fn from_records(mut recs: Vec<u64>) -> Items {
        recs.sort_unstable();
        let mut it = Items { key: Vec::new(), start: Vec::new(), ys: Vec::new(), cs: Vec::new(), total: Vec::new(), positions: recs.len() };
        let mut last = u64::MAX;
        for &r in &recs {
            let key = (r >> 8) as u32;
            if it.key.last() != Some(&key) {
                it.start.push(it.ys.len() as u32);
                it.key.push(key);
                it.total.push(0);
            }
            if r == last {
                *it.cs.last_mut().unwrap() += 1;
            } else {
                it.ys.push((r & 255) as u8);
                it.cs.push(1);
            }
            *it.total.last_mut().unwrap() += 1;
            last = r;
        }
        it.start.push(it.ys.len() as u32);
        it
    }

    /// `counts[key * 256 + y]` is how often context `key` was followed by byte `y`. The items
    /// come out as `from_records` gives them: by key, each with its next bytes in order.
    fn from_counts(counts: &[u32], positions: usize) -> Items {
        let mut it = Items { key: Vec::new(), start: Vec::new(), ys: Vec::new(), cs: Vec::new(), total: Vec::new(), positions };
        for (key, row) in counts.chunks_exact(256).enumerate() {
            let total: u32 = row.iter().sum();
            if total == 0 {
                continue;
            }
            it.start.push(it.ys.len() as u32);
            it.key.push(key as u32);
            it.total.push(total);
            for (y, &c) in row.iter().enumerate().filter(|(_, &c)| c > 0) {
                it.ys.push(y as u8);
                it.cs.push(c);
            }
        }
        it.start.push(it.ys.len() as u32);
        it
    }

    fn len(&self) -> usize {
        self.key.len()
    }

    /// The items seen at least `min` times.
    fn only_from(self, min: u32) -> Items {
        if min <= 1 {
            return self;
        }
        let mut out = Items { key: Vec::new(), start: Vec::new(), ys: Vec::new(), cs: Vec::new(), total: Vec::new(), positions: self.positions };
        for i in (0..self.len()).filter(|&i| self.total[i] >= min) {
            out.start.push(out.ys.len() as u32);
            out.key.push(self.key[i]);
            out.total.push(self.total[i]);
            for e in self.start[i] as usize..self.start[i + 1] as usize {
                out.ys.push(self.ys[e]);
                out.cs.push(self.cs[e]);
            }
        }
        out.start.push(out.ys.len() as u32);
        out
    }

    fn counts(&self, i: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        (self.start[i] as usize..self.start[i + 1] as usize).map(|e| (self.ys[e] as usize, self.cs[e] as usize))
    }

    /// n times the information between the item and the next byte, less the part that does not
    /// depend on the grouping: sum f(c) - sum f(n).
    fn spread(&self, ftab: &[f64]) -> f64 {
        let mut s = 0.0;
        for i in 0..self.len() {
            s -= ftab[self.total[i] as usize];
            for (_, c) in self.counts(i) {
                s += ftab[c];
            }
        }
        s
    }
}

/// Group the items into `k` states by exchange; answers each item's state. Items start in
/// states dealt by frequency rank, and are visited in that order.
fn cluster(it: &Items, k: usize) -> Vec<u16> {
    let n = it.len();
    // x ln x, from a table for the counts that come up most and computed for the rest: a table
    // up to the length of the text would be eight bytes for every byte of it.
    let tab = xlnx(it.positions.min(1 << 22));
    let f = |x: usize| if x < tab.len() { tab[x] } else { x as f64 * (x as f64).ln() };
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_unstable_by(|&a, &b| it.total[b as usize].cmp(&it.total[a as usize]).then(it.key[a as usize].cmp(&it.key[b as usize])));
    let mut assign = vec![0u16; n];
    for (r, &i) in order.iter().enumerate() {
        assign[i as usize] = (r % k) as u16;
    }
    // Counts by next byte then state, so that one next byte's row over all states is contiguous.
    let mut nyk = vec![0u32; 256 * k];
    let mut ns = vec![0u32; k];
    for (i, &b) in assign.iter().enumerate() {
        let b = b as usize;
        for (y, c) in it.counts(i) {
            nyk[y * k + b] += c as u32;
        }
        ns[b] += it.total[i];
    }
    let mut acc = vec![0f64; k];
    for _pass in 0..MAX_PASSES {
        let mut moved = 0usize;
        for &i in &order {
            let i = i as usize;
            let a = assign[i] as usize;
            let tot = it.total[i] as usize;
            // Take the item out of its state.
            for (y, c) in it.counts(i) {
                nyk[y * k + a] -= c as u32;
            }
            ns[a] -= tot as u32;
            // What L gains by putting it into each state b.
            acc.fill(0.0);
            for (y, c) in it.counts(i) {
                let row = &nyk[y * k..y * k + k];
                for (g, &v) in acc.iter_mut().zip(row) {
                    *g += f(v as usize + c) - f(v as usize);
                }
            }
            let gain = |b: usize| acc[b] - (f(ns[b] as usize + tot) - f(ns[b] as usize));
            // The state it came from wins a tie, so a settled item stays put.
            let mut best = (gain(a), a);
            for b in 0..k {
                if b != a {
                    let g = gain(b);
                    if g > best.0 + 1e-9 {
                        best = (g, b);
                    }
                }
            }
            let b = best.1;
            for (y, c) in it.counts(i) {
                nyk[y * k + b] += c as u32;
            }
            ns[b] += tot as u32;
            if b != a {
                assign[i] = b as u16;
                moved += 1;
            }
        }
        if moved == 0 || moved * 2000 < n {
            break;
        }
    }
    assign
}

/// Render context bytes for printing: a space is `_`, a newline is `\n`.
fn show_bytes(b: &[u8]) -> String {
    b.iter()
        .map(|&c| match c {
            b' ' => "_".to_string(),
            b'\n' => "\\n".to_string(),
            0x21..=0x7e => (c as char).to_string(),
            _ => format!("\\x{c:02x}"),
        })
        .collect()
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &c| (h ^ c as u64).wrapping_mul(0x0000_0100_0000_01B3))
}

/// Learn the maps over the first eight ninths of `text`, say how much of the next byte each
/// level's states explain, in the fitting text and in the ninth held back, beside what the exact
/// contexts of the same span explain, and print a few states with the contexts they hold.
pub fn report(text: &[u8], sizes: [usize; LEVELS], min: u32, show: usize) {
    let fit = text.len() * 8 / 9;
    let t0 = std::time::Instant::now();
    let maps = StateMaps::learn(&text[..fit], sizes, min);
    println!(
        "learned {} levels from {fit} bytes in {:.1} s; {} bytes held back; the tables take {} bytes in an archive",
        maps.levels(),
        t0.elapsed().as_secs_f64(),
        text.len() - fit,
        maps.to_bytes().len()
    );
    let seqs = maps.sequences(text);
    let ftab = xlnx(text.len());
    let mut ny = [0u32; 256];
    for &b in &text[1..fit] {
        ny[b as usize] += 1;
    }
    let total0 = ny.iter().sum::<u32>() as f64;
    let p0 = |y: usize| (ny[y] as f64 + 0.5) / (total0 + 128.0);
    let alpha = 1.0;
    println!("(nats per byte; held-out is -ln p of each held-back byte with p = (N[ctx][y] + {alpha} p0[y]) / (N[ctx] + {alpha}), p0 the byte frequencies)");
    for l in 0..maps.levels() {
        let k = maps.sizes[l];
        let span = 2usize << l;
        let seq = &seqs[l];
        let first = span - 1;
        // Counts by (state, next byte) over the fitting text.
        let mut nsy = vec![0u32; (k + 1) * 256];
        let mut ns = vec![0u32; k + 1];
        for t in first..fit - 1 {
            nsy[seq[t] as usize * 256 + text[t + 1] as usize] += 1;
            ns[seq[t] as usize] += 1;
        }
        let npos: usize = ns.iter().map(|&x| x as usize).sum();
        let mut nyl = [0u32; 256];
        for (i, &c) in nsy.iter().enumerate() {
            nyl[i % 256] += c;
        }
        let l_state: f64 = nsy.iter().map(|&c| ftab[c as usize]).sum::<f64>() - ns.iter().map(|&c| ftab[c as usize]).sum::<f64>();
        // The exact contexts of the same span, and the unclustered items one level down.
        let mut exact: HashMap<u64, Vec<(u8, u32)>> = HashMap::new();
        let mut recs: Vec<u64> = Vec::new();
        let seq_below: Option<&Vec<u16>> = if l == 0 { None } else { Some(&seqs[l - 1]) };
        let base = if l == 0 { 256 } else { maps.sizes[l - 1] + 1 };
        for t in first..fit - 1 {
            let v = exact.entry(fnv(&text[t + 1 - span..=t])).or_default();
            match v.iter_mut().find(|e| e.0 == text[t + 1]) {
                Some(e) => e.1 += 1,
                None => v.push((text[t + 1], 1)),
            }
            let key = match seq_below {
                None => text[t - 1] as usize * base + text[t] as usize,
                Some(s) => s[t - span / 2] as usize * base + s[t] as usize,
            };
            recs.push((key as u64) << 8 | text[t + 1] as u64);
        }
        let items = Items::from_records(recs);
        let l_item = items.spread(&ftab);
        let used = (0..k).filter(|&s| ns[s] > 0).count();
        // Held-out cross-entropy given the state, and given the exact context.
        let (mut h_state, mut h_exact, mut unseen_state, mut unseen_exact, mut m) = (0.0, 0.0, 0usize, 0usize, 0usize);
        for t in fit - 1..text.len() - 1 {
            let y = text[t + 1] as usize;
            let s = seq[t] as usize;
            let p = if ns[s] == 0 {
                unseen_state += 1;
                p0(y)
            } else {
                (nsy[s * 256 + y] as f64 + alpha * p0(y)) / (ns[s] as f64 + alpha)
            };
            h_state -= p.ln();
            let p = match exact.get(&fnv(&text[t + 1 - span..=t])) {
                None => {
                    unseen_exact += 1;
                    p0(y)
                }
                Some(v) => {
                    let nctx: u32 = v.iter().map(|e| e.1).sum();
                    let c = v.iter().find(|e| e.0 as usize == y).map_or(0, |e| e.1);
                    (c as f64 + alpha * p0(y)) / (nctx as f64 + alpha)
                }
            };
            h_exact -= p.ln();
            m += 1;
        }
        let nf = npos as f64;
        let info = |l: f64| (l - nyl.iter().map(|&c| ftab[c as usize]).sum::<f64>() + ftab[npos]) / nf;
        println!(
            "s{span:<2} {k:>5} states ({used} used), {:>6} contexts of {} keys: in the fitting text the state explains {:.4} nats of the next byte, its unclustered contexts {:.4}; held-out {:.4} given the state ({:.1}% in a state the fitting text never saw), {:.4} given the exact {span} bytes ({:.1}% never seen)",
            items.len(),
            base * base,
            info(l_state),
            info(l_item),
            h_state / m as f64,
            100.0 * unseen_state as f64 / m as f64,
            h_exact / m as f64,
            100.0 * unseen_exact as f64 / m as f64
        );
        // A few states with what they hold: spread through the states by how often they occur.
        let mut by_use: Vec<usize> = (0..k).filter(|&s| ns[s] > 0).collect();
        by_use.sort_unstable_by(|&a, &b| ns[b].cmp(&ns[a]).then(a.cmp(&b)));
        let picks: Vec<usize> = (0..show.min(by_use.len())).map(|j| by_use[j * by_use.len() / show.min(by_use.len())]).collect();
        for &s in &picks {
            let mut held: HashMap<&[u8], u32> = HashMap::new();
            for t in first..fit - 1 {
                if seq[t] as usize == s {
                    *held.entry(&text[t + 1 - span..=t]).or_insert(0) += 1;
                }
            }
            let mut ctx: Vec<(u32, &[u8])> = held.iter().map(|(&c, &n)| (n, c)).collect();
            ctx.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
            let mut next: Vec<(u32, usize)> = (0..256).map(|y| (nsy[s * 256 + y], y)).filter(|e| e.0 > 0).collect();
            next.sort_unstable_by(|a, b| b.cmp(a));
            let next_s: Vec<String> = next.iter().take(5).map(|&(c, y)| format!("{} {:.0}%", show_bytes(&[y as u8]), 100.0 * c as f64 / ns[s] as f64)).collect();
            let ctx_s: Vec<String> = ctx.iter().take(10).map(|&(_, c)| show_bytes(c)).collect();
            println!("  state {s:>4}: {:>6} uses, {:>5} contexts; next: {}", ns[s], ctx.len(), next_s.join(", "));
            println!("      holds: {}", ctx_s.join("  "));
        }
    }
}
