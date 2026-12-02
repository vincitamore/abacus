//! How big each stage's tables should be.
//!
//! `demand` counts, for every table of a chain, the distinct slots the fitting text asks for (a
//! context and a nibble: what an unbounded table would hold), with a HyperLogLog sketch of 4,096
//! one-byte registers a table. It reads the atoms of every byte, as the fit does, but touches no
//! table, so it costs about what the atoms cost. `allocate` turns those counts and a budget into
//! a power-of-two size for each table. Both are computed outside the model: what the model does
//! on a text depends on the sizes alone, and the sizes are written into the archive (`@tables`),
//! so a decoder never counts anything.

use crate::atoms::{Atoms, Learned, NATOMS};
use crate::model::{key_of, mix, Hp, Prog, Sim, Size, X_PARENT};

const HLL_P: u32 = 12;
const HLL_M: usize = 1 << HLL_P;

/// A hash of 64 bits whose every bit depends on all of the input (the finalizer of splitmix64).
#[inline]
fn scramble(x: u64) -> u64 {
    let mut z = x;
    z ^= z >> 30;
    z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A HyperLogLog sketch: the number of distinct 64-bit values added, to about 1.6%.
#[derive(Clone)]
pub struct Hll(Vec<u8>);

impl Hll {
    pub fn new() -> Hll {
        Hll(vec![0; HLL_M])
    }

    #[inline]
    pub fn add(&mut self, x: u64) {
        let z = scramble(x);
        let at = (z >> (64 - HLL_P)) as usize;
        let rank = ((z << HLL_P) | (1 << (HLL_P - 1))).leading_zeros() as u8 + 1;
        if rank > self.0[at] {
            self.0[at] = rank;
        }
    }

    pub fn merge(&mut self, other: &Hll) {
        for (a, &b) in self.0.iter_mut().zip(&other.0) {
            *a = (*a).max(b);
        }
    }

    pub fn estimate(&self) -> f64 {
        let m = HLL_M as f64;
        let sum: f64 = self.0.iter().map(|&r| 0.5f64.powi(r as i32)).sum();
        let raw = 0.7213 / (1.0 + 1.079 / m) * m * m / sum;
        let zeros = self.0.iter().filter(|&&r| r == 0).count();
        if raw <= 2.5 * m && zeros > 0 {
            m * (m / zeros as f64).ln()
        } else {
            raw
        }
    }
}

/// The tables of a chain in the order `Chain::table_info` lists them: each stage's own, then, for
/// a stage with a parent context, its parent's.
pub fn table_order(progs: &[Prog]) -> Vec<(usize, bool)> {
    let mut out = Vec::new();
    for (s, p) in progs.iter().enumerate() {
        out.push((s, false));
        if p.x & X_PARENT != 0 {
            out.push((s, true));
        }
    }
    out
}

/// The sizes of a chain's stages from the bits and layouts of its tables, in `table_order`.
pub fn sizes_from(progs: &[Prog], bits: &[u32], narrow: &[bool]) -> Vec<Size> {
    let mut at = 0;
    progs
        .iter()
        .map(|p| {
            let own = at;
            at += 1;
            let parent = if p.x & X_PARENT != 0 {
                at += 1;
                at - 1
            } else {
                own
            };
            Size { bits: bits[own], pbits: bits[parent], narrow: narrow[own], pnarrow: narrow[parent] }
        })
        .collect()
}

/// The bits and layout of every table, in `table_order`, from the sizes of the stages (every table
/// `hp`'s where there are none).
pub fn layout_of(progs: &[Prog], sizes: &[Size], hp: &Hp) -> Vec<(u32, bool)> {
    let mut out = Vec::new();
    for (s, p) in progs.iter().enumerate() {
        let size = sizes.get(s).copied().unwrap_or(Size { bits: hp.bits, pbits: hp.bits, narrow: hp.narrow, pnarrow: hp.narrow });
        out.push((size.bits, size.narrow));
        if p.x & X_PARENT != 0 {
            out.push((size.pbits, size.pnarrow));
        }
    }
    out
}

/// Which tables are to be laid out narrow: those whose demand is more than `over` times the slots a
/// wide table of their size holds (the others, which hold their contexts, keep exact counts).
pub fn narrow_over(demand: &[f64], bits: &[u32], over: f64) -> Vec<bool> {
    demand.iter().zip(bits).map(|(&d, &b)| d > over * 2.0 * (1u64 << b) as f64).collect()
}

/// How many distinct slots each table is asked for by the first bytes of a text: the prefixes
/// are an eighth, a quarter, a half and all of it.
pub struct Demand {
    pub marks: Vec<usize>,
    /// for each table in `table_order`, its count at each mark
    pub counts: Vec<Vec<f64>>,
}

impl Demand {
    /// The demand of the whole text.
    pub fn whole(&self) -> Vec<f64> {
        self.counts.iter().map(|c| *c.last().unwrap_or(&0.0)).collect()
    }

    /// The demand of the stages `keep` (indexes into `progs`, in the order they are kept), from that of all of them.
    pub fn select(&self, progs: &[Prog], keep: &[usize]) -> Demand {
        let order = table_order(progs);
        let mut counts = Vec::new();
        for &s in keep {
            for (t, &(stage, _)) in order.iter().enumerate() {
                if stage == s {
                    counts.push(self.counts[t].clone());
                }
            }
        }
        Demand { marks: self.marks.clone(), counts }
    }

    pub fn to_text(&self, progs: &[Prog]) -> String {
        let marks: Vec<String> = self.marks.iter().map(|m| m.to_string()).collect();
        let mut s = format!("abacus-demand 1\nstages {}\nmarks {}\n", progs.len(), marks.join(" "));
        for ((stage, parent), c) in table_order(progs).iter().zip(&self.counts) {
            let c: Vec<String> = c.iter().map(|v| format!("{v:.0}")).collect();
            s += &format!("{stage} {} {}\n", *parent as u8, c.join(" "));
        }
        s
    }

    /// Read what `to_text` wrote, or say why it is not for this chain and text.
    pub fn from_text(text: &str, progs: &[Prog], len: usize) -> Result<Demand, String> {
        let mut lines = text.lines();
        if lines.next() != Some("abacus-demand 1") {
            return Err("not a demand file".into());
        }
        let stages: usize = lines.next().and_then(|l| l.strip_prefix("stages ")).and_then(|v| v.parse().ok()).ok_or("no stage count")?;
        if stages != progs.len() {
            return Err(format!("made for {stages} stages, the model has {}", progs.len()));
        }
        let marks: Vec<usize> = lines.next().and_then(|l| l.strip_prefix("marks ")).map(|v| v.split(' ').filter_map(|m| m.parse().ok()).collect()).ok_or("no marks")?;
        if marks.last() != Some(&len) {
            return Err(format!("made for a text of {} bytes, this one is {len}", marks.last().copied().unwrap_or(0)));
        }
        let order = table_order(progs);
        let mut counts = Vec::new();
        for &(stage, parent) in &order {
            let mut it = lines.next().ok_or("too few tables")?.split(' ');
            let (s, p): (usize, u8) = (it.next().and_then(|v| v.parse().ok()).ok_or("bad table")?, it.next().and_then(|v| v.parse().ok()).ok_or("bad table")?);
            if s != stage || (p == 1) != parent {
                return Err("the tables are not those of this model".into());
            }
            let c: Vec<f64> = it.filter_map(|v| v.parse().ok()).collect();
            if c.len() != marks.len() {
                return Err("bad counts".into());
            }
            counts.push(c);
        }
        Ok(Demand { marks, counts })
    }
}

/// Count, for each table of `progs`, the distinct slots `text` asks for, as the fit of `text`
/// would: the stage's key at each byte, hashed with the nibble context (0 for the first nibble,
/// 16 and the first nibble for the second). `threads` copies of the atoms each take in every byte
/// and read the rows of every `threads`-th one; their sketches are merged at the end.
pub fn demand(progs: &[Prog], learned: &Learned, text: &[u8], threads: usize) -> Demand {
    let len = text.len();
    let mut marks: Vec<usize> = [len / 8, len / 4, len / 2, len].into_iter().filter(|&m| m > 0).collect();
    marks.dedup();
    let order = table_order(progs);
    let ntab = order.len();
    // where each stage's tables stand in the order
    let mut at = Vec::with_capacity(progs.len());
    for (t, &(_, parent)) in order.iter().enumerate() {
        if !parent {
            at.push(t);
        }
    }
    let patoms: Vec<Vec<usize>> = progs.iter().map(|p| if p.x & X_PARENT != 0 { p.parent_atoms() } else { Vec::new() }).collect();
    // each copy of the atoms takes in every byte and reads the rows of every `threads`-th
    let threads = threads.clamp(1, 6);
    let mut copies = vec![Atoms::new(learned)];
    for _ in 1..threads {
        copies.push(copies[0].clone());
    }
    let sketches: Vec<Vec<Hll>> = std::thread::scope(|scope| {
        let (marks, at, patoms) = (&marks, &at, &patoms);
        let handles: Vec<_> = copies
            .into_iter()
            .enumerate()
            .map(|(k, mut atoms)| {
                scope.spawn(move || {
                    let mut sk: Vec<Hll> = (0..marks.len() * ntab).map(|_| Hll::new()).collect();
                    let mut row = [0u32; NATOMS];
                    let mut m = 0usize;
                    for (i, &b) in text.iter().enumerate() {
                        while i >= marks[m] {
                            m += 1;
                        }
                        if i % threads == k {
                            atoms.get(&mut row);
                            let second = 16 | (b >> 4) as u32;
                            for (s, prog) in progs.iter().enumerate() {
                                let key = key_of(&prog.atoms, |a| row[a]);
                                let h = &mut sk[m * ntab + at[s]];
                                h.add(mix(key, 0));
                                h.add(mix(key, second));
                                if prog.x & X_PARENT != 0 {
                                    let pkey = key_of(&patoms[s], |a| row[a]);
                                    let h = &mut sk[m * ntab + at[s] + 1];
                                    h.add(mix(pkey, 0));
                                    h.add(mix(pkey, second));
                                }
                            }
                        }
                        atoms.push(b, true);
                    }
                    sk
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut counts = vec![vec![0.0; marks.len()]; ntab];
    for (t, row) in counts.iter_mut().enumerate() {
        let mut running = Hll::new();
        for (m, c) in row.iter_mut().enumerate() {
            for sk in &sketches {
                running.merge(&sk[m * ntab + t]);
            }
            *c = running.estimate();
        }
    }
    Demand { marks, counts }
}

/// How the budget is shared among the tables.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Rule {
    /// every table the same size
    Flat,
    /// a table's size grows as its demand to the power `.0`, up to the size at which it holds its
    /// whole demand: 0 gives every table that does not fill the same size and the rest what the
    /// small ones leave (`cap`), 1 gives each the same share of its demand (`prop`)
    Pow(f64),
    /// the sizes that, by `curves`, leave the fewest misses: each doubling goes to the table it
    /// saves the most misses per byte
    Marginal,
}

impl Rule {
    pub fn parse(s: &str) -> Option<Rule> {
        match s {
            "flat" => Some(Rule::Flat),
            "cap" => Some(Rule::Pow(0.0)),
            "prop" => Some(Rule::Pow(1.0)),
            "marginal" => Some(Rule::Marginal),
            _ => s.strip_prefix("pow:").and_then(|a| a.parse::<f64>().ok()).filter(|a| (0.0..=1.0).contains(a)).map(Rule::Pow),
        }
    }

    pub fn name(self) -> String {
        match self {
            Rule::Flat => "flat".into(),
            Rule::Marginal => "marginal".into(),
            Rule::Pow(a) if a == 0.0 => "cap".into(),
            Rule::Pow(a) if a == 1.0 => "prop".into(),
            Rule::Pow(a) => format!("pow:{a}"),
        }
    }
}

/// The smallest and largest table, in bits: 64 buckets (4 KB) to 2^30 (64 GB).
const MIN_BITS: u32 = 6;
const MAX_BITS: u32 = 30;

/// The bits of each table, given its demand (distinct slots) and a budget in bytes: the sizes
/// that, by `rule`, spend the budget and no more. A bucket is 64 bytes and holds two slots, so a
/// table of `b` bits holds `2^(b+1)` slots; the size at which a table holds its whole demand twice
/// over (`need`) is as much as it is ever given.
pub fn allocate(demand: &[f64], budget: u64, rule: Rule) -> Result<Vec<u32>, String> {
    let n = demand.len();
    let cost = |b: u32| 64u64 << b;
    if n as u64 * cost(MIN_BITS) > budget {
        return Err(format!("{budget} bytes cannot hold {n} tables of {} bytes", cost(MIN_BITS)));
    }
    match rule {
        Rule::Flat => {
            let mut b = MIN_BITS;
            while b < MAX_BITS && n as u64 * cost(b + 1) <= budget {
                b += 1;
            }
            Ok(vec![b; n])
        }
        Rule::Marginal => Err("the marginal rule needs the curves, not the demand".into()),
        Rule::Pow(alpha) => {
            let need: Vec<u32> = demand.iter().map(|&d| (d.max(2.0).log2().ceil() as u32).clamp(MIN_BITS, MAX_BITS)).collect();
            let ideal = |t: usize, s: f64| alpha * need[t] as f64 + s;
            let bits_at = |s: f64| -> Vec<u32> { (0..n).map(|t| (ideal(t, s).round().max(MIN_BITS as f64) as u32).min(need[t])).collect() };
            let total = |v: &[u32]| v.iter().map(|&b| cost(b)).sum::<u64>();
            if total(&need) <= budget {
                return Ok(need);
            }
            let (mut lo, mut hi) = (-64.0f64, 64.0f64);
            for _ in 0..60 {
                let mid = (lo + hi) / 2.0;
                if total(&bits_at(mid)) <= budget {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let mut bits = bits_at(lo);
            let mut left = budget - total(&bits);
            loop {
                let gap = |t: usize| ideal(t, lo) - bits[t] as f64;
                let pick = (0..n).filter(|&t| bits[t] < need[t] && cost(bits[t]) <= left).max_by(|&a, &b| gap(a).partial_cmp(&gap(b)).unwrap().then(need[a].cmp(&need[b])).then(b.cmp(&a)));
                match pick {
                    Some(t) => {
                        left -= cost(bits[t]);
                        bits[t] += 1;
                    }
                    None => break,
                }
            }
            Ok(bits)
        }
    }
}

/// What each table of a chain would miss at each of a range of sizes, seen on a sample: every table
/// is run, for each size from `lo` to `hi` bits, as a `Sim` `2^sample` times smaller, over the
/// contexts whose scrambled hash is 0 modulo `2^sample`. `misses[table][size - lo][interval]` and
/// `lookups[table][interval]` count the lookups of the sample, while the tables counted, in each of
/// the intervals between `marks`.
pub struct Curves {
    pub lo: u32,
    pub hi: u32,
    pub sample: u32,
    pub marks: Vec<usize>,
    pub lookups: Vec<Vec<u64>>,
    pub misses: Vec<Vec<Vec<u64>>>,
}

impl Curves {
    /// The misses (in sampled lookups) of table `t` at `bits`, over the last interval: the last half
    /// of the text, when the tables are no longer filling.
    pub fn steady(&self, t: usize, bits: u32) -> f64 {
        *self.misses[t][(bits - self.lo) as usize].last().unwrap_or(&0) as f64
    }

    pub fn to_text(&self, progs: &[Prog]) -> String {
        let marks: Vec<String> = self.marks.iter().map(|m| m.to_string()).collect();
        let mut s = format!("abacus-curves 1\nstages {}\nmarks {}\nrange {} {} {}\n", progs.len(), marks.join(" "), self.lo, self.hi, self.sample);
        for (t, (stage, parent)) in table_order(progs).into_iter().enumerate() {
            s += &format!("table {stage} {}\n", parent as u8);
            let l: Vec<String> = self.lookups[t].iter().map(|v| v.to_string()).collect();
            s += &format!("l {}\n", l.join(" "));
            for (k, m) in self.misses[t].iter().enumerate() {
                let m: Vec<String> = m.iter().map(|v| v.to_string()).collect();
                s += &format!("m {} {}\n", self.lo + k as u32, m.join(" "));
            }
        }
        s
    }

    pub fn from_text(text: &str, progs: &[Prog], len: usize) -> Result<Curves, String> {
        let mut lines = text.lines();
        if lines.next() != Some("abacus-curves 1") {
            return Err("not a curves file".into());
        }
        let stages: usize = lines.next().and_then(|l| l.strip_prefix("stages ")).and_then(|v| v.parse().ok()).ok_or("no stage count")?;
        if stages != progs.len() {
            return Err(format!("made for {stages} stages, the model has {}", progs.len()));
        }
        let marks: Vec<usize> = lines.next().and_then(|l| l.strip_prefix("marks ")).map(|v| v.split(' ').filter_map(|m| m.parse().ok()).collect()).ok_or("no marks")?;
        if marks.last() != Some(&len) {
            return Err(format!("made for a text of {} bytes, this one is {len}", marks.last().copied().unwrap_or(0)));
        }
        let range: Vec<u32> = lines.next().and_then(|l| l.strip_prefix("range ")).map(|v| v.split(' ').filter_map(|m| m.parse().ok()).collect()).ok_or("no range")?;
        if range.len() != 3 {
            return Err("bad range".into());
        }
        let (lo, hi, sample) = (range[0], range[1], range[2]);
        let nums = |l: &str, prefix: &str| -> Option<Vec<u64>> { l.strip_prefix(prefix).map(|v| v.split(' ').filter_map(|m| m.parse().ok()).collect()) };
        let (mut lookups, mut misses) = (Vec::new(), Vec::new());
        for (stage, parent) in table_order(progs) {
            if lines.next() != Some(&format!("table {stage} {}", parent as u8)) {
                return Err("the tables are not those of this model".into());
            }
            let l = nums(lines.next().ok_or("too few lines")?, "l ").ok_or("bad lookups")?;
            let mut per_size = Vec::new();
            for b in lo..=hi {
                let m = nums(lines.next().ok_or("too few lines")?, &format!("m {b} ")).ok_or("bad misses")?;
                per_size.push(m);
            }
            lookups.push(l);
            misses.push(per_size);
        }
        Ok(Curves { lo, hi, sample, marks, lookups, misses })
    }
}

/// Run every table of `progs` over `text` at each size from `lo` to `hi` bits, on the sample of
/// one context in `2^sample` (`Curves`). The tables are shared among up to four threads, each
/// reading the atoms of every byte itself (the tables must see the bytes in order), so this costs
/// about what reading the atoms does.
#[allow(clippy::too_many_arguments)]
pub fn curves(progs: &[Prog], hp: &Hp, learned: &Learned, text: &[u8], threads: usize, lo: u32, hi: u32, sample: u32) -> Curves {
    assert!(lo >= sample + 4 && lo <= hi, "the smallest sample table has 16 buckets");
    let len = text.len();
    let mut marks: Vec<usize> = [len / 8, len / 4, len / 2, len].into_iter().filter(|&m| m > 0).collect();
    marks.dedup();
    let order = table_order(progs);
    let ntab = order.len();
    let sizes = (hi - lo + 1) as usize;
    let mask = (1u64 << sample) - 1;
    let threads = threads.clamp(1, 4);
    let patoms: Vec<Vec<usize>> = progs.iter().map(|p| if p.x & X_PARENT != 0 { p.parent_atoms() } else { Vec::new() }).collect();
    let mut copies = vec![Atoms::new(learned)];
    for _ in 1..threads {
        copies.push(copies[0].clone());
    }
    // for each thread, for each table it owns: the sample's lookups and each size's misses so far, at each mark
    type Part = Vec<(usize, Vec<u64>, Vec<Vec<u64>>)>;
    let parts: Vec<Part> = std::thread::scope(|scope| {
        let (marks, order, patoms) = (&marks, &order, &patoms);
        let handles: Vec<_> = copies
            .into_iter()
            .enumerate()
            .map(|(k, mut atoms)| {
                scope.spawn(move || {
                    let owned: Vec<usize> = (0..ntab).filter(|t| t % threads == k).collect();
                    let mut sims: Vec<Vec<Sim>> = owned.iter().map(|_| (lo..=hi).map(|b| Sim::new(b - sample, hp)).collect()).collect();
                    let mut asked = vec![0u64; owned.len()];
                    let mut out: Part = owned.iter().map(|&t| (t, Vec::new(), vec![Vec::new(); sizes])).collect();
                    let mut row = [0u32; NATOMS];
                    let mut m = 0usize;
                    for (i, &b) in text.iter().enumerate() {
                        atoms.get(&mut row);
                        let (n0, n1) = ((b >> 4) as u32, (b & 15) as u32);
                        for (o, &t) in owned.iter().enumerate() {
                            let (s, parent) = order[t];
                            let key = if parent { key_of(&patoms[s], |a| row[a]) } else { key_of(&progs[s].atoms, |a| row[a]) };
                            for (nctx, nibble) in [(0u32, n0), (16 | n0, n1)] {
                                if scramble(mix(key, nctx)) & mask == 0 {
                                    asked[o] += 1;
                                    for sim in sims[o].iter_mut() {
                                        sim.access(key, nctx, nibble);
                                    }
                                }
                            }
                        }
                        atoms.push(b, true);
                        if i + 1 == marks[m] {
                            for (o, (_, l, per_size)) in out.iter_mut().enumerate() {
                                l.push(asked[o]);
                                for (si, v) in per_size.iter_mut().enumerate() {
                                    v.push(sims[o][si].tally().misses[0]);
                                }
                            }
                            m += 1;
                        }
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut lookups = vec![Vec::new(); ntab];
    let mut misses = vec![Vec::new(); ntab];
    for (t, l, per_size) in parts.into_iter().flatten() {
        let diff = |v: &[u64]| -> Vec<u64> { v.iter().enumerate().map(|(i, &x)| x - if i > 0 { v[i - 1] } else { 0 }).collect() };
        lookups[t] = diff(&l);
        misses[t] = per_size.iter().map(|v| diff(v)).collect();
    }
    Curves { lo, hi, sample, marks, lookups, misses }
}

/// The bits of each table that, by the sampled `curves`, leave the fewest misses in `budget` bytes:
/// every table starts at the smallest size, and the budget is spent a doubling (or two, or three) at a
/// time on the table that saves the most misses for the bytes it costs, until none saves any.
pub fn allocate_marginal(c: &Curves, budget: u64) -> Result<Vec<u32>, String> {
    let n = c.misses.len();
    let cost = |b: u32| 64u64 << b;
    let mut bits = vec![c.lo; n];
    let floor = n as u64 * cost(c.lo);
    if floor > budget {
        return Err(format!("{budget} bytes cannot hold {n} tables of {} bytes", cost(c.lo)));
    }
    let mut left = budget - floor;
    loop {
        let mut best: Option<(f64, usize, u32)> = None;
        for t in 0..n {
            for step in 1..=3u32 {
                let next = bits[t] + step;
                if next > c.hi || cost(next) - cost(bits[t]) > left {
                    break;
                }
                let gain = c.steady(t, bits[t]) - c.steady(t, next);
                let ratio = gain / (cost(next) - cost(bits[t])) as f64;
                if best.is_none_or(|b| ratio > b.0) {
                    best = Some((ratio, t, next));
                }
            }
        }
        match best {
            Some((ratio, t, next)) if ratio > 0.0 => {
                left -= cost(next) - cost(bits[t]);
                bits[t] = next;
            }
            _ => break,
        }
    }
    Ok(bits)
}
