//! abacus: a sequence learner that trains by counting and by discrete search.
//!
//!   abacus search <train-text> <model-out>   grow a chain; the last ninth of the text scores candidates
//!   abacus select <train-text> <model> <out>  keep a model's context sets, give each stage its best selector
//!   abacus gate   <train-text> <model>       fit on the first eight ninths, code the last ninth, decode it back
//!   abacus eval   <text> <model>             fit on the first 90%, code the rest, decode it back; recorded in the ledger
//!   abacus compress <in> <out> <model>       code a whole file, learning as it goes
//!   abacus decompress <in> <out>
//!   abacus sample <text> <model>             write text from a trained model
//!   abacus classes <text> <k> <vocab>        learn word classes and print them
//!   abacus states <text> <s2,s4,s8,s16>      learn byte states and print what they explain and hold
//!   abacus tables <train-text> <model>       fit as `gate` does and say, for every table, what it was asked for and what it did
//!   abacus compare <a.f32> <b.f32>           paired difference of two per-character loss files
//!
//! `search` and `gate` are given training text only. Text held back for a final measurement
//! is read by `eval` alone, and every `eval` appends a line to the ledger.
//!
//! `gate`, `eval`, `compress` and `sample` fit the chain on `--threads` threads (by default the
//! machine's, but no more than the chain has stages plus one; 1 is the plain sequential path): the
//! atoms on one thread, the stages on the others, as a pipeline over blocks of bytes (see
//! `Chain::pipeline`). `compress`, and `gate` and `eval` while the counts are frozen, code the
//! text by the same pipeline; a decoder cannot, and runs bit by bit. The results are the same to
//! the bit. `--stats` says where the time went; with `--check`, `gate` and `eval` also fit
//! sequentially and require the same tables.
//!
//! A code length is reported from the arithmetic coder's output after the decoder has
//! reproduced the text from it, so it cannot come from a prediction that saw its own answer.
//!
//! Table sizes. Every stage's slot table has `--bits` (`@bits`) buckets as a power of two, as it always
//! has. `--mem <megabytes>` (`@mem`) instead gives all the tables one budget, shared out by `--alloc`
//! (`flat`, `cap`, `prop`, `pow:A`, `marginal`; see `tables.rs`) once the fitting text is known: `gate`
//! and `eval` size the tables from the fitting text, which their decoder has too, and `compress` from the
//! file it is given and writes the sizes into the archive (`@tables`, format 6), so `decompress` counts
//! nothing. `--demand <file>` keeps what the sizing counted for the next run on the same text. How a
//! table holds its contexts: `--narrow` (`@narrow`; four 16-byte slots a bucket), `--ghost` (`@ghost`;
//! a context takes a slot on its second sight), `--guard N` (`@guard`; a slot visited N times is left
//! alone), `--narrow-over R` (with `--mem`, only tables whose demand is more than R times what a wide
//! table of their size holds). Each is off unless given, and a model without them is what it was.

mod atoms;
mod classes;
mod coder;
mod model;
mod states;
mod tables;

use atoms::{atom_index, build_cols, Atoms, Learned, ATOM_NAMES, CLASS_ATOMS, NATOMS, STATE_ATOMS};
use classes::{is_word_byte, word_hash_step, ClassMap};
use coder::{Decoder, Encoder};
use model::{bits_per_byte, run_stage, Chain, Hp, Prog, RowSource, Size, Stage, Tally, TableInfo, LUT, P_ONE, STATS, X_DIV, X_PARENT};
use states::{StateMaps, LEVELS, MAX_STATES};
use tables::{allocate, allocate_marginal, curves, demand, layout_of, narrow_over, sizes_from, table_order, Curves, Demand, Rule};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const LN2: f64 = std::f64::consts::LN_2;
/// How hard `search` looks for each stage.
#[derive(Clone)]
struct Effort {
    max_stages: usize,
    threads: usize,
    /// stop when the best next stage gains less than this many bits per character
    min_gain: f64,
    /// programs kept for extension at each depth
    beam: usize,
    /// a program grows by one atom per depth, from pairs
    depths: usize,
    /// what the model may do with the held-out text while candidates are scored on it
    mode: Mode,
    /// the best this many programs of a stage are also tried with every atom as its selector (0: none)
    select: usize,
    /// a selector is kept only if it shortens the held-out code by more than this many bits per character
    sel_gain: f64,
    /// each stage is also tried with the extra calibration indexes (`Prog::x`)
    kinds: bool,
    /// an extra index is kept only if it shortens the held-out code by more than this many bits per character
    kind_gain: f64,
    /// the extra indexes tried, as `kind_trials` reads them
    kind_set: String,
}
/// Formats 3, 4 and 5 each added to the one before and changed nothing else (selectors and byte
/// states; the atoms from 39 up; the extra calibration indexes after a `^` and `@xprior`), so an
/// older archive is read by the same code.
const MAGIC: &[u8; 8] = b"ABACUS5\n";
const MAGIC_OLDER: [&[u8; 8]; 3] = [b"ABACUS4\n", b"ABACUS3\n", b"ABACUS2\n"];
/// Format 6 is format 5 with the table sizes `@tables` names; an archive of a model that names none
/// is still written as format 5.
const MAGIC6: &[u8; 8] = b"ABACUS6\n";

fn die(msg: &str) -> ! {
    eprintln!("abacus: {msg}");
    std::process::exit(64);
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| die(&format!("cannot read {path}: {e}")))
}

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3))
}

/// A model: the chain's context programs, the hand-set numbers, and the class maps and byte-state maps to learn.
#[derive(Clone)]
struct Model {
    progs: Vec<Prog>,
    hp: Hp,
    /// (classes, vocabulary) of each class map, learned from the fitting text
    classes: Vec<(usize, usize)>,
    /// states at each level of the byte-state hierarchy (s2, s4, s8, s16), 0 where a level is not built
    states: [usize; LEVELS],
    /// a context seen fewer times than this in the fitting text is left out of the state maps (its state is "never seen")
    state_min: u32,
    /// the size of each stage's tables, from `@tables` (empty: every table `hp.bits`)
    tables: Vec<Size>,
    /// a budget in megabytes for all the tables' slots, from `@mem`, to be shared out by `alloc`
    /// once the fitting text is known (0: none)
    mem: u64,
    alloc: Rule,
    /// with `@mem`: the tables to lay out narrow are those whose demand exceeds this many times the
    /// slots a wide table of their size holds (0: every table takes `hp.narrow`'s layout)
    narrow_over: f64,
}

fn prog_name(prog: &Prog) -> String {
    let atoms = if prog.atoms.is_empty() { "-".to_string() } else { prog.atoms.iter().map(|&a| ATOM_NAMES[a]).collect::<Vec<_>>().join(",") };
    let mut name = match prog.sel {
        Some(a) => format!("{atoms}/{}", ATOM_NAMES[a]),
        None => atoms,
    };
    if prog.x != 0 {
        name.push('^');
        for (bit, letter) in X_LETTERS {
            if prog.x & bit != 0 {
                name.push(letter);
            }
        }
        if prog.x & X_PARENT != 0 {
            name.push('p');
            for i in 0..9u8 {
                if prog.drop >> i & 1 != 0 {
                    name.push((b'1' + i) as char);
                }
            }
        }
    }
    name
}

/// The extra calibration indexes a stage may name after a `^`, and the letter of each.
const X_LETTERS: [(u8, char); 1] = [(X_DIV, 'd')];

/// The states at each level count from the first level up, with no gap.
fn check_states(states: &[usize; LEVELS], origin: &str) {
    let built = states.iter().take_while(|&&s| s > 0).count();
    if states[built..].iter().any(|&s| s > 0) || states.iter().any(|&s| s == 1 || s > MAX_STATES) {
        die(&format!("{origin}: states take counts from 2 to {MAX_STATES} at each level from the first, with no gap"));
    }
}

/// "256,256,256,256": the states at each level; fewer than four leave the upper levels unbuilt.
fn parse_states(text: &str) -> [usize; LEVELS] {
    let n: Vec<usize> = text.split(',').map(|x| x.trim().parse().unwrap_or_else(|_| die("states take counts like 256,256,256,256"))).collect();
    if n.len() > LEVELS {
        die("states take at most four counts");
    }
    let mut s = [0; LEVELS];
    s[..n.len()].copy_from_slice(&n);
    check_states(&s, "states");
    s
}

impl Model {
    fn parse(text: &str, origin: &str) -> Model {
        let mut m = Model { progs: Vec::new(), hp: Hp::default(), classes: Vec::new(), states: [0; LEVELS], state_min: 1, tables: Vec::new(), mem: 0, alloc: Rule::Pow(0.0), narrow_over: 0.0 };
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            if let Some(rest) = line.strip_prefix('@') {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                let num = |i: usize| -> usize {
                    parts.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| die(&format!("{origin}: bad directive '{line}'")))
                };
                match parts[0] {
                    "bits" => m.hp.bits = num(1) as u32,
                    "limit" => m.hp.limit = num(1) as u32,
                    "prior" => m.hp.prior = num(1) as u32,
                    "decay" => m.hp.decay = num(1) != 0,
                    "sel" => {
                        m.hp.sel = num(1) as u32;
                        if !(1..=1024).contains(&m.hp.sel) {
                            die(&format!("{origin}: @sel takes 1 to 1024"));
                        }
                    }
                    "sprior" => m.hp.sprior = num(1) as u32,
                    "classes" => m.classes.push((num(1), num(2))),
                    "states" => {
                        for l in 0..LEVELS {
                            m.states[l] = if l + 1 < parts.len() { num(l + 1) } else { 0 };
                        }
                        check_states(&m.states, origin);
                    }
                    "statemin" => m.state_min = num(1) as u32,
                    "xprior" => m.hp.xprior = num(1) as u32,
                    "mem" => m.mem = num(1) as u64,
                    "ghost" => m.hp.ghost = num(1) != 0,
                    "guard" => m.hp.guard = num(1) as u32,
                    "narrow" => m.hp.narrow = num(1) != 0,
                    "narrowover" => m.narrow_over = parts.get(1).and_then(|v| v.parse().ok()).unwrap_or_else(|| die(&format!("{origin}: bad directive '{line}'"))),
                    "alloc" => m.alloc = Rule::parse(parts.get(1).copied().unwrap_or("")).unwrap_or_else(|| die(&format!("{origin}: bad directive '{line}'"))),
                    "tables" => {
                        m.tables = parts[1..]
                            .iter()
                            .map(|t| {
                                let (own, parent) = t.split_once('/').unwrap_or((t, t));
                                let side = |s: &str| {
                                    let (digits, narrow) = s.strip_suffix('n').map_or((s, false), |d| (d, true));
                                    (digits.parse::<u32>().ok().filter(|b| (4..=34).contains(b)).unwrap_or_else(|| die(&format!("{origin}: bad directive '{line}'"))), narrow)
                                };
                                let ((bits, narrow), (pbits, pnarrow)) = (side(own), side(parent));
                                Size { bits, pbits, narrow, pnarrow }
                            })
                            .collect();
                    }
                    _ => die(&format!("{origin}: unknown directive '{line}'")),
                }
            } else {
                let (line, x, drop) = match line.split_once('^') {
                    Some((l, k)) => {
                        let (mut x, mut drop) = (0u8, 0u16);
                        let mut chars = k.trim().chars().peekable();
                        while let Some(c) = chars.next() {
                            if c == 'p' {
                                while let Some(d) = chars.peek().and_then(|c| c.to_digit(10)).filter(|d| (1..=9).contains(d)) {
                                    drop |= 1 << (d - 1);
                                    chars.next();
                                }
                                if drop == 0 {
                                    die(&format!("{origin}: 'p' takes the positions of the atoms the parent leaves out, in '{line}'"));
                                }
                                x |= X_PARENT;
                            } else {
                                x |= X_LETTERS.iter().find(|l| l.1 == c).map_or_else(|| die(&format!("{origin}: unknown index '{c}' in '{line}'")), |l| l.0);
                            }
                        }
                        (l.trim(), x, drop)
                    }
                    None => (line, 0, 0),
                };
                let (ctx, sel) = match line.split_once('/') {
                    Some((c, s)) => (c.trim(), Some(s.trim())),
                    None => (line, None),
                };
                let atom = |name: &str| atom_index(name).unwrap_or_else(|| die(&format!("{origin}: unknown atom '{name}'")));
                let atoms = if ctx == "-" { Vec::new() } else { ctx.split(',').map(|name| atom(name.trim())).collect() };
                if x & X_PARENT != 0 && drop >> atoms.len() != 0 {
                    die(&format!("{origin}: the parent leaves out an atom '{line}' does not have (it has {})", atoms.len()));
                }
                m.progs.push(Prog { atoms, sel: sel.map(atom), x, drop });
            }
        }
        m.check(origin);
        m
    }

    /// A split cell (`^d`, `^p`) answers with pseudo-observations at the estimate of the cell it
    /// splits, so `@xprior` must be above 0, and a selected one likewise needs `@sprior` above 0.
    fn check(&self, origin: &str) {
        if self.hp.ghost && self.hp.narrow {
            die(&format!("{origin}: @ghost and @narrow are two ways to hold more contexts; take one"));
        }
        if !self.tables.is_empty() && self.tables.len() != self.progs.len() {
            die(&format!("{origin}: @tables gives {} sizes for {} stages", self.tables.len(), self.progs.len()));
        }
        if self.progs.iter().any(|p| p.x != 0) && self.hp.xprior == 0 {
            die(&format!("{origin}: a stage with an extra index needs @xprior above 0"));
        }
        if self.progs.iter().any(|p| p.x != 0 && p.sel.is_some()) && self.hp.sprior == 0 {
            die(&format!("{origin}: a stage with an extra index and a selector needs @sprior above 0"));
        }
    }

    fn to_text(&self) -> String {
        let mut s = format!("@bits {}\n@limit {}\n@prior {}\n@decay {}\n", self.hp.bits, self.hp.limit, self.hp.prior, self.hp.decay as u32);
        if self.progs.iter().any(|p| p.sel.is_some()) {
            s += &format!("@sel {}\n@sprior {}\n", self.hp.sel, self.hp.sprior);
        }
        if self.progs.iter().any(|p| p.x != 0) {
            s += &format!("@xprior {}\n", self.hp.xprior);
        }
        if self.hp.ghost {
            s += "@ghost 1\n";
        }
        if self.hp.guard > 0 {
            s += &format!("@guard {}\n", self.hp.guard);
        }
        if self.hp.narrow {
            s += "@narrow 1\n";
        }
        if self.mem > 0 {
            s += &format!("@mem {}\n@alloc {}\n", self.mem, self.alloc.name());
            if self.narrow_over > 0.0 {
                s += &format!("@narrowover {}\n", self.narrow_over);
            }
        }
        if !self.tables.is_empty() {
            let side = |bits: u32, narrow: bool| format!("{bits}{}", if narrow { "n" } else { "" });
            let sizes: Vec<String> = self.progs.iter().zip(&self.tables).map(|(p, z)| if p.x & X_PARENT != 0 { format!("{}/{}", side(z.bits, z.narrow), side(z.pbits, z.pnarrow)) } else { side(z.bits, z.narrow) }).collect();
            s += &format!("@tables {}\n", sizes.join(" "));
        }
        for (k, v) in &self.classes {
            s += &format!("@classes {k} {v}\n");
        }
        if self.states[0] > 0 {
            s += &format!("@states {} {} {} {}\n", self.states[0], self.states[1], self.states[2], self.states[3]);
            s += &format!("@statemin {}\n", self.state_min);
        }
        for p in &self.progs {
            s += &prog_name(p);
            s.push('\n');
        }
        s
    }

    /// Everything the model learns from the fitting text before the pass.
    fn learn_classes(&self, fit: &[u8]) -> Learned {
        Learned {
            classes: self.classes.iter().map(|&(k, v)| Arc::new(ClassMap::learn(fit, k, v))).collect(),
            states: Arc::new(StateMaps::learn(fit, self.states, self.state_min)),
        }
    }

    /// `learn_classes`, with each class map and the byte states (which do not depend on one
    /// another) learned on a thread of its own when `threads` is above 1. Each is the same
    /// function of the text as before, so the maps are the same to the bit.
    fn learn_classes_par(&self, fit: &[u8], threads: usize) -> Learned {
        if threads < 2 {
            return self.learn_classes(fit);
        }
        std::thread::scope(|scope| {
            let maps: Vec<_> = self.classes.iter().map(|&(k, v)| scope.spawn(move || Arc::new(ClassMap::learn(fit, k, v)))).collect();
            let states = Arc::new(StateMaps::learn(fit, self.states, self.state_min));
            Learned { classes: maps.into_iter().map(|h| h.join().unwrap()).collect(), states }
        })
    }
}

/// Predict and count every byte of `text`.
fn train(chain: &mut Chain, atoms: &mut Atoms, text: &[u8]) {
    let mut row = [0u32; NATOMS];
    for &b in text {
        atoms.get(&mut row);
        chain.begin(&row, true);
        for k in 0..8 {
            chain.predict();
            chain.update((b as u32 >> (7 - k)) & 1, true);
        }
        atoms.push(b, true);
    }
}

/// A fresh chain; with `threads` above 1 its stages' tables are made side by side.
fn new_chain(model: &Model, threads: usize) -> Chain {
    if threads > 1 {
        Chain::new_par(&model.progs, model.hp, &model.tables)
    } else {
        Chain::new(&model.progs, model.hp, &model.tables)
    }
}

/// The demand of the fitting text `fit` for each table of `model`: read from `file` if it is there
/// (and was made for this chain and text), else counted, and written to `file` if one is named.
fn demand_of(model: &Model, fit: &[u8], learned: Option<&Learned>, threads: usize, file: Option<&str>) -> Demand {
    if let Some(f) = file {
        if let Ok(text) = std::fs::read_to_string(f) {
            return Demand::from_text(&text, &model.progs, fit.len()).unwrap_or_else(|e| die(&format!("{f}: {e}")));
        }
    }
    let own;
    let learned = match learned {
        Some(l) => l,
        None => {
            own = model.learn_classes_par(fit, threads);
            &own
        }
    };
    let t0 = Instant::now();
    let d = demand(&model.progs, learned, fit, threads);
    eprintln!("abacus: demand counted over {} bytes in {:.1} s", fit.len(), t0.elapsed().as_secs_f64());
    if let Some(f) = file {
        std::fs::write(f, d.to_text(&model.progs)).unwrap_or_else(|e| die(&format!("cannot write {f}: {e}")));
    }
    d
}

/// Share the budget `model.mem` among its tables by its rule, as the demand `dem` says.
fn plan_tables(model: &mut Model, dem: &Demand) {
    let want = dem.whole();
    let bits = allocate(&want, model.mem << 20, model.alloc).unwrap_or_else(|e| die(&e));
    set_tables(model, bits, Some(&want));
}

/// Record the sizes `bits` (one for each table, in order) in `model.tables`, which then replace the
/// budget and are what an archive keeps. Tables are laid out as `hp.narrow` says, or, with `narrow_over`
/// and the demand, narrow where they are oversubscribed.
fn set_tables(model: &mut Model, bits: Vec<u32>, demand: Option<&[f64]>) {
    let used: u64 = bits.iter().map(|&b| 64u64 << b).sum();
    let narrow = match demand {
        Some(d) if model.narrow_over > 0.0 => narrow_over(d, &bits, model.narrow_over),
        _ => vec![model.hp.narrow; bits.len()],
    };
    let listed: Vec<String> = bits.iter().zip(&narrow).map(|(b, &n)| format!("{b}{}", if n { "n" } else { "" })).collect();
    eprintln!("abacus: --mem {} by rule {}: {} tables, {:.1} MB of slots; bits {}", model.mem, model.alloc.name(), bits.len(), used as f64 / 1048576.0, listed.join(" "));
    model.tables = sizes_from(&model.progs, &bits, &narrow);
    model.mem = 0;
    model.narrow_over = 0.0;
}

/// The sizes `curves` looks at for a budget of `mem` megabytes over `tables` tables: up to eight times
/// an equal share, on a sample thin enough that its largest table has 2^18 buckets (never thinner than 1 in 64).
fn curve_range(mem: u64, tables: usize) -> (u32, u32, u32) {
    let share = ((mem << 20) / tables as u64 / 64).max(1);
    let hi = (63 - share.leading_zeros() + 3).min(30);
    let sample = 6u32.max(hi.saturating_sub(18));
    let lo = (sample + 4).max(hi.saturating_sub(12)).min(hi);
    (lo, hi, sample)
}

/// The sampled miss curves of the tables of `model` on the fitting text `fit`: read from the file `file` names
/// with the range added (`file.curves10-21-6`) if it is there (and was made for this chain and text), else
/// counted, and written there if a file is named.
fn curves_of(model: &Model, fit: &[u8], learned: Option<&Learned>, threads: usize, file: Option<&str>, (lo, hi, sample): (u32, u32, u32)) -> Curves {
    let policy = format!("{}{}{}", if model.hp.narrow { "-narrow" } else { "" }, if model.hp.ghost { "-ghost" } else { "" }, if model.hp.guard > 0 { format!("-guard{}", model.hp.guard) } else { String::new() });
    let cache = file.map(|f| format!("{f}.curves{lo}-{hi}-{sample}{policy}"));
    if let Some(f) = &cache {
        if let Ok(text) = std::fs::read_to_string(f) {
            return Curves::from_text(&text, &model.progs, fit.len()).unwrap_or_else(|e| die(&format!("{f}: {e}")));
        }
    }
    let own;
    let learned = match learned {
        Some(l) => l,
        None => {
            own = model.learn_classes_par(fit, threads);
            &own
        }
    };
    let t0 = Instant::now();
    let c = curves(&model.progs, &model.hp, learned, fit, threads, lo, hi, sample);
    eprintln!("abacus: curves for sizes {lo} to {hi} bits on a sample of 1 in {} counted over {} bytes in {:.1} s", 1u64 << sample, fit.len(), t0.elapsed().as_secs_f64());
    if let Some(f) = &cache {
        std::fs::write(f, c.to_text(&model.progs)).unwrap_or_else(|e| die(&format!("cannot write {f}: {e}")));
    }
    c
}

/// With `--mem`: size the tables for the text they are to be fitted on. A decoder is given the
/// result (`@tables` in the archive), so it counts nothing; `gate` and `eval` have the same fitting
/// text on both sides.
fn resolve_tables(model: &mut Model, fit: &[u8], threads: usize, file: Option<&str>) {
    if model.mem == 0 {
        return;
    }
    if model.alloc == Rule::Marginal {
        let range = curve_range(model.mem, table_order(&model.progs).len());
        let c = curves_of(model, fit, None, threads, file, range);
        let bits = allocate_marginal(&c, model.mem << 20).unwrap_or_else(|e| die(&e));
        set_tables(model, bits, None);
    } else {
        let dem = demand_of(model, fit, None, threads, file);
        plan_tables(model, &dem);
    }
}

/// `abacus tables`: fit the model on the first eight ninths of `data` (what `gate` fits), read the
/// last ninth with the counts frozen, and print for each table what it was asked for and what it did.
/// With `--curves` (or the marginal rule) it also prints what each table would miss at other sizes.
fn tables_report(model: &mut Model, data: &[u8], threads: usize, args: &Args, preloaded: Option<Demand>) {
    let (file, no_fit) = (args.text("--demand"), args.flag.contains("--no-fit"));
    let fit = data.len() * 8 / 9;
    let learned = model.learn_classes_par(&data[..fit], threads);
    let dem = match preloaded {
        Some(d) => d,
        None => demand_of(model, &data[..fit], Some(&learned), threads, file),
    };
    let tables = table_order(&model.progs).len();
    let marginal = model.mem > 0 && model.alloc == Rule::Marginal;
    let mut seen = None;
    if marginal || args.flag.contains("--curves") {
        let range = if marginal {
            curve_range(model.mem, tables)
        } else {
            let sample = args.num("--sample").unwrap_or(6u32);
            let (lo, hi) = match args.text("--sizes").and_then(|s| s.split_once(',')) {
                Some((a, b)) => (a.parse().unwrap_or_else(|_| die("--sizes takes LO,HI")), b.parse().unwrap_or_else(|_| die("--sizes takes LO,HI"))),
                None => ((sample + 4).max(model.hp.bits.saturating_sub(4)), model.hp.bits + 6),
            };
            (lo, hi, sample)
        };
        let c = curves_of(model, &data[..fit], Some(&learned), threads, file, range);
        if marginal {
            let bits = allocate_marginal(&c, model.mem << 20).unwrap_or_else(|e| die(&e));
            set_tables(model, bits, None);
        }
        seen = Some(c);
    }
    if model.mem > 0 {
        plan_tables(model, &dem);
    }
    let info: Vec<TableInfo> = if no_fit {
        let layout = layout_of(&model.progs, &model.tables, &model.hp);
        table_order(&model.progs).into_iter().zip(layout).map(|((stage, parent), (bits, narrow))| TableInfo { stage, parent, bits, narrow, in_use: 0, tally: Tally::default() }).collect()
    } else {
        let t0 = Instant::now();
        let mut chain = new_chain(model, threads);
        let mut atoms = Atoms::new(&learned);
        train_par(&mut chain, &mut atoms, &data[..fit], threads);
        eprintln!("abacus: fitted at {:.1} s", t0.elapsed().as_secs_f64());
        let held = &data[fit..];
        if !held.is_empty() {
            chain.pipeline(held, threads, false, |copies| row_sources(&mut atoms, held, false, copies), |_, _| {});
        }
        eprintln!("abacus: frozen text read at {:.1} s", t0.elapsed().as_secs_f64());
        chain.table_info()
    };
    print_tables(model, &info, &dem, fit, data.len() - fit);
    if let Some(c) = &seen {
        print_curves(model, c);
    }
}

/// The share of lookups that missed, on the sample, over the last half of the fitting text, for each
/// table at each size in bits: what bytes would buy it.
fn print_curves(model: &Model, c: &Curves) {
    println!("miss% in the last half of the fit, by table size in bits, on a sample of 1 in {}", 1u64 << c.sample);
    let mut head = format!("{:>3} {:>3} {:<28}", "st", "tab", "atoms");
    for b in c.lo..=c.hi {
        head += &format!(" {b:>5}");
    }
    println!("{head}");
    for (t, (stage, parent)) in table_order(&model.progs).into_iter().enumerate() {
        let prog = &model.progs[stage];
        let atoms = if parent { prog.parent_atoms() } else { prog.atoms.clone() };
        let names: Vec<&str> = atoms.iter().map(|&a| ATOM_NAMES[a]).collect();
        let looks = (*c.lookups[t].last().unwrap_or(&0)).max(1) as f64;
        let mut row = format!("{:>3} {:>3} {:<28}", stage + 1, if parent { "par" } else { "own" }, names.join(","));
        for b in c.lo..=c.hi {
            row += &format!(" {:>5.1}", 100.0 * c.steady(t, b) / looks);
        }
        println!("{row}");
    }
}

/// One line per table. `demand` is the slots (a context and a nibble) the fitting text asks the
/// table for, in millions, at an eighth, a quarter, a half and all of it; `D/slots` is the whole
/// demand over the slots the table has. `miss` is the share of lookups that found no slot while
/// the table counted, `cap` the part of that which is not a first sight (misses less the demand), `evict` the share
/// of claimed slots that displaced a context, and `frozen` the share of lookups that found no slot in the last ninth.
fn print_tables(model: &Model, info: &[TableInfo], dem: &Demand, fit: usize, held: usize) {
    println!("fit {fit} bytes, read {held}; demand in millions of slots at {:?} bytes", dem.marks);
    println!(
        "{:>3} {:>3} {:<28} {:>4} {:>6} | {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7} {:>6} | {:>8} {:>6} {:>6} {:>6} {:>8} | {:>6}",
        "st", "tab", "atoms", "bits", "MB", "D/8", "D/4", "D/2", "D", "slots", "D/slot", "used%", "lookups", "miss%", "cap%", "evict%", "evictions", "frozen"
    );
    let (mut mb, mut lookups, mut misses, mut caps, mut evictions, mut fl, mut fm) = (0.0, 0u64, 0f64, 0f64, 0u64, 0u64, 0u64);
    for (t, i) in info.iter().enumerate() {
        let prog = &model.progs[i.stage];
        let names = if i.parent { prog.parent_atoms() } else { prog.atoms.clone() };
        let names: Vec<&str> = names.iter().map(|&a| ATOM_NAMES[a]).collect();
        let slots = 2.0 * (1u64 << i.bits) as f64;
        let d = &dem.counts[t];
        let m = |v: f64| format!("{:>7.2}", v / 1e6);
        let tl = &i.tally;
        let whole = *d.last().unwrap();
        let cap = (tl.misses[0] as f64 - whole).max(0.0);
        let pct = |a: f64, b: f64| if b > 0.0 { 100.0 * a / b } else { 0.0 };
        println!(
            "{:>3} {:>3} {:<28} {:>4} {:>6.0} | {} {} {} {} | {:>7.2} {:>7.2} {:>6.1} | {:>8.2} {:>6.1} {:>6.1} {:>6.1} {:>8.2} | {:>6.1}",
            i.stage + 1,
            if i.parent { "par" } else { "own" },
            names.join(","),
            format!("{}{}", i.bits, if i.narrow { "n" } else { "" }),
            (64u64 << i.bits) as f64 / 1048576.0,
            m(d[0]),
            m(d[d.len().saturating_sub(3).min(d.len() - 1)]),
            m(d[d.len().saturating_sub(2).min(d.len() - 1)]),
            m(whole),
            slots / 1e6,
            whole / slots,
            pct(i.in_use as f64, slots),
            tl.lookups[0] as f64 / 1e6,
            pct(tl.misses[0] as f64, tl.lookups[0] as f64),
            pct(cap, tl.lookups[0] as f64),
            pct(tl.evictions as f64, tl.claims as f64),
            tl.evictions as f64 / 1e6,
            pct(tl.misses[1] as f64, tl.lookups[1] as f64),
        );
        mb += (64u64 << i.bits) as f64 / 1048576.0;
        lookups += tl.lookups[0];
        misses += tl.misses[0] as f64;
        caps += cap;
        evictions += tl.evictions;
        fl += tl.lookups[1];
        fm += tl.misses[1];
    }
    println!(
        "total {:.0} MB of slots in {} tables; learning: {:.2}% of lookups missed, {:.2}% beyond a first sight, {:.1} M evictions; frozen: {:.2}% missed",
        mb,
        info.len(),
        if lookups > 0 { 100.0 * misses / lookups as f64 } else { 0.0 },
        if lookups > 0 { 100.0 * caps / lookups as f64 } else { 0.0 },
        evictions as f64 / 1e6,
        if fl > 0 { 100.0 * fm as f64 / fl as f64 } else { 0.0 }
    );
}

/// The row sources of a pipeline over `text` (`Chain::pipeline`): `atoms` itself, and `copies - 1`
/// copies of it as it stands, made side by side. Each takes in every byte (`push`) and reads the
/// row (`get`) only for the bytes it is handed a row for. `get` reads the state and changes
/// nothing, so a copy that skips the rows that are not its own is left in the state it would be
/// in had it read them, and the pipeline reads the rows of different bytes on different copies.
fn row_sources<'a>(atoms: &'a mut Atoms, text: &'a [u8], index: bool, copies: usize) -> Vec<RowSource<'a>> {
    let from: &Atoms = atoms;
    // The rows a pipeline hands out are the blocks', not the one `get` wrote for the byte before, so
    // `get` must write every entry. An entry it never writes shows as two different rows here.
    let (mut one, mut other) = ([0u32; NATOMS], [u32::MAX; NATOMS]);
    from.get(&mut one);
    from.get(&mut other);
    assert!(one == other, "Atoms::get leaves an entry of the row unwritten");
    let made: Vec<Atoms> = std::thread::scope(|scope| {
        let makers: Vec<_> = (1..copies).map(|_| scope.spawn(|| from.clone())).collect();
        makers.into_iter().map(|m| m.join().unwrap()).collect()
    });
    let mut sources: Vec<RowSource<'a>> = Vec::with_capacity(copies);
    sources.push(Box::new(move |i, row| {
        if let Some(row) = row {
            atoms.get(row);
        }
        atoms.push(text[i], index);
    }));
    for mut copy in made {
        sources.push(Box::new(move |i, row| {
            if let Some(row) = row {
                copy.get(row);
            }
            copy.push(text[i], index);
        }));
    }
    sources
}

/// `train`, with the stages spread over `threads` threads: the atoms are read on one or more
/// threads, and the stages count what they are handed on the others (`Chain::pipeline`). The
/// chain and the atoms are left as `train` leaves them.
fn train_par(chain: &mut Chain, atoms: &mut Atoms, text: &[u8], threads: usize) {
    if threads < 2 || chain.stage_count() == 0 || text.is_empty() {
        return train(chain, atoms, text);
    }
    chain.pipeline(text, threads, true, |copies| row_sources(atoms, text, true, copies), |_, _| {});
}

/// Code `text`. Answers the stream and the summed code length the predictions imply
/// (16.16 fixed-point bits); `costs`, when given, receives each byte's share in nats.
/// `learn` lets the stages count; `index` lets the atoms' repeat indexes record.
fn encode(chain: &mut Chain, atoms: &mut Atoms, text: &[u8], learn: bool, index: bool, mut costs: Option<&mut Vec<f32>>) -> (Vec<u8>, u64) {
    let mut enc = Encoder::new();
    let mut row = [0u32; NATOMS];
    let mut total = 0u64;
    for &b in text {
        atoms.get(&mut row);
        chain.begin(&row, learn);
        let mut cost = 0u64;
        for k in 0..8 {
            let bit = (b as u32 >> (7 - k)) & 1;
            let p = chain.predict();
            enc.encode(bit, p);
            cost += LUT.cost[if bit == 1 { p } else { P_ONE - p } as usize] as u64;
            chain.update(bit, learn);
        }
        atoms.push(b, index);
        total += cost;
        if let Some(c) = costs.as_deref_mut() {
            c.push((cost as f64 / 65536.0 * LN2) as f32);
        }
    }
    (enc.finish(), total)
}

/// `encode`, with the stages spread over `threads` threads: every bit of `text` is known, so the
/// stages run as a pipeline (`Chain::pipeline`) and this thread codes what the last of them
/// gives. The stream, the code length and `costs` are `encode`'s.
#[allow(clippy::too_many_arguments)]
fn encode_par(chain: &mut Chain, atoms: &mut Atoms, text: &[u8], learn: bool, index: bool, mut costs: Option<&mut Vec<f32>>, threads: usize) -> (Vec<u8>, u64) {
    let mut enc = Encoder::new();
    let mut total = 0u64;
    let lut = &*LUT;
    chain.pipeline(
        text,
        threads,
        learn,
        |copies| row_sources(atoms, text, index, copies),
        |start, probs| {
            for (&b, bits) in text[start..].iter().zip(probs.chunks_exact(8)) {
                let mut cost = 0u64;
                for (k, &p) in bits.iter().enumerate() {
                    let (bit, p) = ((b as u32 >> (7 - k)) & 1, p as u32);
                    enc.encode(bit, p);
                    cost += lut.cost[if bit == 1 { p } else { P_ONE - p } as usize] as u64;
                }
                total += cost;
                if let Some(c) = costs.as_deref_mut() {
                    c.push((cost as f64 / 65536.0 * LN2) as f32);
                }
            }
        },
    );
    (enc.finish(), total)
}

/// Recover `n` bytes from `stream`. It is handed no text: everything it conditions on is
/// what the chain and the atoms already hold, and the bytes it has itself recovered.
fn decode(chain: &mut Chain, atoms: &mut Atoms, stream: &[u8], n: usize, learn: bool, index: bool) -> Vec<u8> {
    let mut dec = Decoder::new(stream);
    let mut row = [0u32; NATOMS];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        atoms.get(&mut row);
        chain.begin(&row, learn);
        let mut c = 1u32;
        for _ in 0..8 {
            let bit = dec.decode(chain.predict());
            chain.update(bit, learn);
            c = c * 2 + bit;
        }
        let b = (c & 255) as u8;
        atoms.push(b, index);
        out.push(b);
    }
    out
}

struct Measured {
    n: usize,
    stream_bytes: usize,
    est_cost: u64,
    costs: Vec<f32>,
    secs: f64,
}

impl Measured {
    fn nats(&self) -> f64 {
        self.stream_bytes as f64 * 8.0 / self.n as f64 * LN2
    }
    fn est_nats(&self) -> f64 {
        bits_per_byte(self.est_cost, self.n) * LN2
    }
}

/// What the model may do with text past the end of its training.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// Nothing is recorded: the text is read as context and no more.
    Frozen,
    /// The counts stay frozen, but the repeat indexes behind `mb`, `ml` and `m4` go on
    /// recording, so the model can find an earlier occurrence in the text it is reading.
    Recall,
    /// Counting never stops.
    Adaptive,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Frozen => "frozen",
            Mode::Recall => "recall",
            Mode::Adaptive => "adaptive",
        }
    }

    fn from_flags(flags: &HashSet<String>) -> Mode {
        if flags.contains("--adaptive") {
            Mode::Adaptive
        } else if flags.contains("--recall") {
            Mode::Recall
        } else {
            Mode::Frozen
        }
    }
}

/// Fit on `text[..fit]`, read `text[fit..from]`, code `text[from..to]`, and decode it back.
/// When the counts go on changing, the decoder is rebuilt from `text[..from]` alone first.
/// With `threads` above 1 the fit runs as a pipeline, and so does the coding while the counts are
/// frozen (the decoder always runs bit by bit: it has no text to run ahead on); `check_fit` then
/// also fits sequentially and requires the same tables.
#[allow(clippy::too_many_arguments)]
fn measure(model: &Model, text: &[u8], fit: usize, from: usize, to: usize, mode: Mode, threads: usize, check_fit: bool) -> Measured {
    let t0 = Instant::now();
    let (adaptive, index) = (mode == Mode::Adaptive, mode != Mode::Frozen);
    // A long run says where its time goes, on standard error.
    let stats = STATS.load(Ordering::Relaxed);
    let note = |what: &str| {
        if fit >= 1 << 24 || stats {
            eprintln!("abacus: {what} at {:.1} s", t0.elapsed().as_secs_f64());
        }
    };
    let classes = model.learn_classes_par(&text[..fit], threads);
    note("classes and states learned");
    // The counts stop at `fit`, or never stop; either way what they count is one run of the text.
    let prepare = |upto: usize, threads: usize| -> (Chain, Atoms) {
        let mut chain = new_chain(model, threads);
        let mut atoms = Atoms::new(&classes);
        train_par(&mut chain, &mut atoms, &text[..if adaptive { upto } else { fit }], threads);
        if !adaptive {
            for &b in &text[fit..upto] {
                atoms.push(b, index);
            }
        }
        (chain, atoms)
    };
    let (mut chain, mut atoms) = prepare(from, threads);
    note("fitted");
    if check_fit && threads > 1 {
        let (plain, _) = prepare(from, 1);
        if let Some(k) = chain.first_difference(&plain) {
            eprintln!("abacus: the pipelined fit and the sequential fit disagree: stage {} holds different tables", k + 1);
            std::process::exit(70);
        }
        eprintln!("check: the pipelined fit and the sequential fit hold exactly the same tables");
    }
    let at_start = (!adaptive).then(|| atoms.clone());
    let mut costs = Vec::with_capacity(to - from);
    let (stream, est_cost) = if threads > 1 && !adaptive && chain.stage_count() > 0 {
        encode_par(&mut chain, &mut atoms, &text[from..to], false, index, Some(&mut costs), threads)
    } else {
        encode(&mut chain, &mut atoms, &text[from..to], adaptive, index, Some(&mut costs))
    };
    note("coded");
    let back = match at_start {
        // Frozen counts are only read while coding, so the decoder may use the same chain.
        Some(mut atoms) => decode(&mut chain, &mut atoms, &stream, to - from, false, index),
        None => {
            drop((chain, atoms));
            let (mut chain, mut atoms) = prepare(from, threads);
            decode(&mut chain, &mut atoms, &stream, to - from, true, true)
        }
    };
    note("decoded");
    if back != text[from..to] {
        eprintln!("abacus: ROUND TRIP FAILED: the decoder did not reproduce the text; no code length is reported");
        std::process::exit(70);
    }
    Measured { n: to - from, stream_bytes: stream.len(), est_cost, costs, secs: t0.elapsed().as_secs_f64() }
}

/// A reference, not part of the model: what a combiner trained by gradient descent makes of
/// the same stages. Each stage's predictions are computed as usual (by counting); a logistic
/// mixer, one weight per stage in each of 255 sets chosen by the bits of the byte so far,
/// then learns online to combine them, as the PAQ compressors do. Its weights stop moving
/// at `fit`, like the counts. Two sets of inputs are tried: every stage predicting alone,
/// and the chain's own successive outputs.
fn mix_reference(model: &Model, text: &[u8], fit: usize) {
    let classes = model.learn_classes(&text[..fit]);
    let cols = build_cols(text, fit, &classes);
    let flat = vec![2048u16; text.len() * 8];
    let held = text.len() - fit;
    let mut alone: Vec<Vec<u16>> = Vec::new();
    let mut chained: Vec<Vec<u16>> = Vec::new();
    let mut chain_cost = 0u64;
    for prog in &model.progs {
        let mut out = vec![0u16; flat.len()];
        run_stage(&mut Stage::new(prog.clone(), &model.hp), &model.hp, &cols, text, &flat, fit, fit, Some(&mut out));
        alone.push(out);
        let mut out = vec![0u16; flat.len()];
        let before = chained.last().unwrap_or(&flat);
        chain_cost = run_stage(&mut Stage::new(prog.clone(), &model.hp), &model.hp, &cols, text, before, fit, fit, Some(&mut out));
        chained.push(out);
    }
    println!("chain, as the model uses it (counting only):      {:.4} nats/char", bits_per_byte(chain_cost, held) * LN2);
    for (name, inputs) in [("stages predicting alone, gradient mixer", &alone), ("the chain's successive outputs, gradient mixer", &chained)] {
        for rate in [0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005] {
            let k = inputs.len();
            let mut w = vec![1.0f64 / k as f64; 256 * k];
            let mut x = vec![0.0f64; k];
            let mut cost = 0.0f64;
            for (i, &b) in text.iter().enumerate() {
                let mut c0 = 1usize;
                for bitpos in 0..8 {
                    let bit = ((b >> (7 - bitpos)) & 1) as f64;
                    let ws = &mut w[c0 * k..(c0 + 1) * k];
                    let mut dot = 0.0;
                    for j in 0..k {
                        x[j] = model::stretch(inputs[j][i * 8 + bitpos] as u32) as f64 / 256.0;
                        dot += ws[j] * x[j];
                    }
                    let p = (1.0 / (1.0 + (-dot).exp())).clamp(1.0 / 4096.0, 4095.0 / 4096.0);
                    if i >= fit {
                        cost -= if bit == 1.0 { p.ln() } else { (1.0 - p).ln() };
                    } else {
                        for j in 0..k {
                            ws[j] += rate * (bit - p) * x[j];
                        }
                    }
                    c0 = c0 * 2 + bit as usize;
                }
            }
            println!("{name}, rate {rate}: {:.4} nats/char", cost / held as f64);
        }
    }
}

/// The same measurement by the search's path: one stage at a time over the whole text.
/// The counts stop at `fit`; the repeat indexes stop at `index_until`.
fn stagewise_cost(model: &Model, text: &[u8], fit: usize, index_until: usize) -> u64 {
    let classes = model.learn_classes(&text[..fit]);
    let cols = build_cols(text, index_until, &classes);
    let mut p = vec![2048u16; text.len() * 8];
    let mut out = vec![0u16; p.len()];
    let mut cost = (((text.len() - fit) as u64) * 8) << 16;
    for (k, prog) in model.progs.iter().enumerate() {
        let size = model.tables.get(k).copied().unwrap_or(Size { bits: model.hp.bits, pbits: model.hp.bits, narrow: model.hp.narrow, pnarrow: model.hp.narrow });
        let mut stage = Stage::sized(prog.clone(), &model.hp, size);
        cost = run_stage(&mut stage, &model.hp, &cols, text, &p, fit, fit, Some(&mut out));
        std::mem::swap(&mut p, &mut out);
    }
    cost
}

/// Score every candidate as the next stage: fit on the text below `fit`, return the
/// frozen code length of the rest.
#[allow(clippy::too_many_arguments)]
fn score_all(cands: &[Prog], hp: &Hp, cols: &[Vec<u32>], text: &[u8], p_in: &[u16], learn_until: usize, fit: usize, threads: usize) -> Vec<u64> {
    let next = AtomicUsize::new(0);
    let costs = Mutex::new(vec![u64::MAX; cands.len()]);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(cands.len()).max(1) {
            scope.spawn(|| {
                let mut stage = Stage::new(Prog::default(), hp);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= cands.len() {
                        break;
                    }
                    stage.reset(&cands[i], hp);
                    let cost = run_stage(&mut stage, hp, cols, text, p_in, learn_until, fit, None);
                    costs.lock().unwrap()[i] = cost;
                }
            });
        }
    });
    costs.into_inner().unwrap()
}

/// The atoms a program may use: all of them, less the class atoms of a class map the model
/// lacks and the state atoms of levels it has not learned.
fn usable_atoms(learned: &atoms::Learned) -> Vec<usize> {
    (0..NATOMS)
        .filter(|a| !CLASS_ATOMS.iter().enumerate().any(|(i, r)| r.contains(a) && i >= learned.classes.len()))
        .filter(|a| !STATE_ATOMS.contains(a) || a - STATE_ATOMS.start < learned.states.levels())
        .collect()
}

/// Every program of `tops` with each usable atom as its selector, scored as the next
/// stage, cheapest first.
#[allow(clippy::too_many_arguments)]
fn with_selectors(tops: &[&Vec<usize>], usable: &[usize], hp: &Hp, cols: &[Vec<u32>], text: &[u8], p_in: &[u16], learn_until: usize, fit: usize, threads: usize) -> Vec<(u64, Prog)> {
    let cands: Vec<Prog> = tops.iter().flat_map(|atoms| usable.iter().map(move |&a| Prog { atoms: (*atoms).clone(), sel: Some(a), ..Prog::default() })).collect();
    let mut tried: Vec<(u64, Prog)> = score_all(&cands, hp, cols, text, p_in, learn_until, fit, threads).into_iter().zip(cands).collect();
    tried.sort_by_key(|t| t.0);
    tried
}

/// Bits per character that a code length `cost` saves over `base`, on `held` characters.
fn saved(base: u64, cost: u64, held: usize) -> f64 {
    (base as f64 - cost as f64) / 65536.0 / held as f64
}

/// The three best selectors tried and what each saves over the plain stage.
fn selector_note(tried: &[(u64, Prog)], base: u64, held: usize) -> String {
    let top: Vec<String> = tried.iter().take(3).map(|(c, p)| format!("{} {:+.4}", prog_name(p), saved(base, *c, held))).collect();
    format!("selectors: {}", top.join("   "))
}

/// The extra indexes tried on a stage that has its context set and selector, as `Args` names
/// them (`d,p,dp,q`): none, then one stage for each of these. `p` is tried once for each atom
/// the parent may leave out, and `q` once for each pair of atoms.
fn kind_trials(set: &str, prog: &Prog) -> Vec<Prog> {
    let mut out = vec![Prog { x: 0, drop: 0, ..prog.clone() }];
    let n = prog.atoms.len();
    for token in set.split(',').filter(|t| !t.is_empty()) {
        let x = token.chars().fold(0u8, |x, c| x | if c == 'p' || c == 'q' { X_PARENT } else { X_LETTERS.iter().find(|l| l.1 == c).map_or_else(|| die(&format!("unknown index '{c}' in --kind-set")), |l| l.0) });
        if token.contains('q') {
            out.extend((0..n).flat_map(|a| (a + 1..n).map(move |b| 1u16 << a | 1 << b)).map(|drop| Prog { x, drop, ..prog.clone() }));
        } else if x & X_PARENT != 0 {
            out.extend((0..n).map(|a| Prog { x, drop: 1 << a, ..prog.clone() }));
        } else {
            out.push(Prog { x, drop: 0, ..prog.clone() });
        }
    }
    out
}

/// `prog` with the extra index that shortens the held-out code most, if it shortens it by more
/// than `gain` bits per character over none, and what each saves.
#[allow(clippy::too_many_arguments)]
fn with_kind(prog: &Prog, set: &str, gain: f64, hp: &Hp, cols: &[Vec<u32>], text: &[u8], p_in: &[u16], learn_until: usize, fit: usize, held: usize, threads: usize) -> (Prog, String) {
    let cands = kind_trials(set, prog);
    let costs = score_all(&cands, hp, cols, text, p_in, learn_until, fit, threads);
    let top = (1..cands.len()).min_by_key(|&i| costs[i]).unwrap();
    let note = (1..cands.len()).map(|i| format!("{} {:+.4}", prog_name(&cands[i]), saved(costs[0], costs[i], held))).collect::<Vec<_>>().join("   ");
    (if saved(costs[0], costs[top], held) > gain { cands[top].clone() } else { cands[0].clone() }, format!("indexes: {note}"))
}

/// Keep each stage's context set and give it the selector, if any, that shortens the
/// held-out code by more than `sel_gain` bits per character. Stages are taken in order,
/// each on the probabilities the stages before it, with their selectors, hand it. A
/// selector the file already names is dropped and chosen afresh, unless `keep_sel`. With
/// `kind` (a gain in bits per character, the indexes to try, the first stage to try them on),
/// the extra index (if any) of each stage from there on is chosen afresh too.
#[allow(clippy::too_many_arguments)]
fn select(train_text: &[u8], model: &mut Model, threads: usize, sel_gain: f64, keep_sel: bool, kind: Option<(f64, &str, usize)>, mode: Mode, out_path: &str) {
    if kind.is_some() && (model.hp.xprior == 0 || model.hp.sprior == 0) {
        die("--kinds needs @xprior and @sprior above 0");
    }
    let n = train_text.len();
    // Scored as `search` scores in the same mode.
    let (learn_until, fit, held) = if mode == Mode::Adaptive { (n, 0, n) } else { (n * 8 / 9, n * 8 / 9, n - n * 8 / 9) };
    let classes = model.learn_classes(&train_text[..learn_until]);
    let cols = build_cols(train_text, if mode == Mode::Frozen { fit } else { n }, &classes);
    let usable = usable_atoms(&classes);
    let mut p = vec![2048u16; train_text.len() * 8];
    let mut out = vec![0u16; p.len()];
    println!("select ({}): counts stop at {learn_until}, scored from {fit} ({held} bytes), {} atoms, {} tables, {threads} threads", mode.name(), usable.len(), model.hp.sel);
    println!("{:>5}  {:>9}  {:>9}  {:>8}  program", "stage", "plain", "chosen", "saved");
    for k in 0..model.progs.len() {
        let atoms = model.progs[k].atoms.clone();
        let kind_here = kind.filter(|&(_, _, from)| k >= from);
        let own = Prog { atoms: atoms.clone(), sel: if keep_sel { model.progs[k].sel } else { None }, x: if kind_here.is_some() { 0 } else { model.progs[k].x }, drop: if kind_here.is_some() { 0 } else { model.progs[k].drop } };
        let mut stage = Stage::new(own.clone(), &model.hp);
        let plain = run_stage(&mut stage, &model.hp, &cols, train_text, &p, learn_until, fit, None);
        let mut best = own;
        let mut sel_note = String::new();
        if !keep_sel {
            let tried = with_selectors(&[&atoms], &usable, &model.hp, &cols, train_text, &p, learn_until, fit, threads);
            if saved(plain, tried[0].0, held) > sel_gain {
                best = Prog { x: best.x, drop: best.drop, ..tried[0].1.clone() };
            }
            sel_note = selector_note(&tried, plain, held);
        }
        let mut kind_note = String::new();
        if let Some((gain, set, _)) = kind_here {
            (best, kind_note) = with_kind(&best, set, gain, &model.hp, &cols, train_text, &p, learn_until, fit, held, threads);
        }
        let mut stage = Stage::new(best.clone(), &model.hp);
        let cost = run_stage(&mut stage, &model.hp, &cols, train_text, &p, learn_until, fit, Some(&mut out));
        std::mem::swap(&mut p, &mut out);
        println!("{:>5}  {:>9.4}  {:>9.4}  {:>+8.4}  {}", k + 1, bits_per_byte(plain, held), bits_per_byte(cost, held), saved(plain, cost, held), prog_name(&best));
        if !sel_note.is_empty() {
            println!("       {sel_note}");
        }
        if !kind_note.is_empty() {
            println!("       {kind_note}");
        }
        std::io::stdout().flush().ok();
        model.progs[k] = best;
    }
    std::fs::write(out_path, model.to_text()).unwrap_or_else(|e| die(&format!("cannot write {out_path}: {e}")));
    println!("wrote {} stages to {out_path}", model.progs.len());
}

/// Grow a chain greedily. Each stage is the context program that most shortens the code
/// length of the held-out ninth of the training text, given every stage before it. The
/// model file is rewritten after every stage, so a search that is cut short can go on.
fn search(train_text: &[u8], model: &mut Model, effort: &Effort, out_path: &str) {
    let Effort { max_stages, threads, min_gain, beam, depths, mode, select, sel_gain, kinds, kind_gain, .. } = *effort;
    let kind_set = effort.kind_set.as_str();
    if kinds && (model.hp.xprior == 0 || model.hp.sprior == 0) {
        die("--kinds needs @xprior and @sprior above 0");
    }
    let n = train_text.len();
    // Frozen and recall: fit on the first eight ninths, score the last. Adaptive: the model
    // is counting throughout and every prediction is made before its byte is counted, so
    // the whole text is scored and nothing needs holding out.
    let (learn_until, fit, held) = if mode == Mode::Adaptive { (n, 0, n) } else { (n * 8 / 9, n * 8 / 9, n - n * 8 / 9) };
    let classes = model.learn_classes(&train_text[..learn_until]);
    let cols = build_cols(train_text, if mode == Mode::Frozen { fit } else { n }, &classes);
    let usable = usable_atoms(&classes);
    let mut p = vec![2048u16; train_text.len() * 8];
    let mut out = vec![0u16; p.len()];
    let mut cur = ((held as u64) * 8) << 16;
    println!("search ({}): counts stop at {learn_until}, scored from {fit} ({held} bytes), {} atoms, {threads} threads", mode.name(), usable.len());
    println!("{:>5}  {:>9}  {:>9}  {:>8}  {:>6}  {:>6}  program", "stage", "bits/char", "nats/char", "gain", "tried", "secs");
    // Stages already in the model are kept and extended.
    for prog in &model.progs {
        let mut stage = Stage::new(prog.clone(), &model.hp);
        cur = run_stage(&mut stage, &model.hp, &cols, train_text, &p, learn_until, fit, Some(&mut out));
        std::mem::swap(&mut p, &mut out);
    }
    for k in model.progs.len()..max_stages {
        let t0 = Instant::now();
        let mut seen: HashSet<Vec<usize>> = HashSet::new();
        let mut scored: Vec<(u64, Vec<usize>)> = Vec::new();
        let mut frontier: Vec<Vec<usize>> = vec![Vec::new()];
        for (i, &a) in usable.iter().enumerate() {
            frontier.push(vec![a]);
            frontier.extend(usable[i + 1..].iter().map(|&b| vec![a, b]));
        }
        for _ in 0..depths {
            let fresh: Vec<Vec<usize>> = frontier.into_iter().filter(|c| seen.insert(c.clone())).collect();
            if fresh.is_empty() {
                break;
            }
            let progs: Vec<Prog> = fresh.iter().map(|c| Prog { atoms: c.clone(), ..Prog::default() }).collect();
            let costs = score_all(&progs, &model.hp, &cols, train_text, &p, learn_until, fit, threads);
            scored.extend(costs.into_iter().zip(fresh));
            scored.sort();
            frontier = scored
                .iter()
                .take(beam)
                .flat_map(|(_, c)| {
                    usable.iter().filter(|a| !c.contains(a)).map(|&a| {
                        let mut grown = c.clone();
                        grown.push(a);
                        grown.sort_unstable();
                        grown
                    })
                })
                .collect();
        }
        // The best context set; with selectors allowed, the best of the first `select`
        // sets, and of the empty set, with every atom as their selector, if it beats the
        // best set without one.
        let mut best = Prog { atoms: scored[0].1.clone(), ..Prog::default() };
        let mut note = String::new();
        if select > 0 {
            let empty = Vec::new();
            let mut tops: Vec<&Vec<usize>> = scored.iter().take(select).map(|(_, c)| c).collect();
            if !tops.contains(&&empty) {
                tops.push(&empty);
            }
            let tried = with_selectors(&tops, &usable, &model.hp, &cols, train_text, &p, learn_until, fit, threads);
            note = selector_note(&tried, scored[0].0, held);
            if saved(scored[0].0, tried[0].0, held) > sel_gain {
                best = tried[0].1.clone();
            }
        }
        let mut kind_note = String::new();
        if kinds {
            (best, kind_note) = with_kind(&best, kind_set, kind_gain, &model.hp, &cols, train_text, &p, learn_until, fit, held, threads);
        }
        let mut stage = Stage::new(best.clone(), &model.hp);
        let cost = run_stage(&mut stage, &model.hp, &cols, train_text, &p, learn_until, fit, Some(&mut out));
        let gain = (cur as f64 - cost as f64) / 65536.0 / held as f64;
        let bpc = bits_per_byte(cost, held);
        println!(
            "{:>5}  {:>9.4}  {:>9.4}  {:>8.4}  {:>6}  {:>6.1}  {}",
            k + 1,
            bpc,
            bpc * LN2,
            gain,
            scored.len(),
            t0.elapsed().as_secs_f64(),
            prog_name(&best)
        );
        if !note.is_empty() {
            println!("       {note}");
        }
        if !kind_note.is_empty() {
            println!("       {kind_note}");
        }
        std::io::stdout().flush().ok();
        if gain < min_gain {
            println!("stop: the best next stage gains {gain:.4} bits/char, under {min_gain}");
            break;
        }
        std::mem::swap(&mut p, &mut out);
        cur = cost;
        model.progs.push(best);
        std::fs::write(out_path, model.to_text()).unwrap_or_else(|e| die(&format!("cannot write {out_path}: {e}")));
    }
}

/// Train on `text[..fit]` and write `n` bytes from the frozen model.
fn sample(model: &Model, text: &[u8], fit: usize, n: usize, seed: u64, prompt: &str, threads: usize) {
    let classes = model.learn_classes_par(&text[..fit], threads);
    let mut chain = new_chain(model, threads);
    let mut atoms = Atoms::new(&classes);
    train_par(&mut chain, &mut atoms, &text[..fit], threads);
    for &b in prompt.as_bytes() {
        atoms.push(b, false);
    }
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut row = [0u32; NATOMS];
    let mut out = prompt.as_bytes().to_vec();
    for _ in 0..n {
        atoms.get(&mut row);
        chain.begin(&row, false);
        let mut c = 1u32;
        for _ in 0..8 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let bit = (((rng >> 40) % 4096) as u32) < chain.predict();
            chain.update(bit as u32, false);
            c = c * 2 + bit as u32;
        }
        atoms.push((c & 255) as u8, false);
        out.push((c & 255) as u8);
    }
    println!("{}", String::from_utf8_lossy(&out));
}

fn compress(model: &Model, data: &[u8], threads: usize) -> Vec<u8> {
    let classes = model.learn_classes_par(data, threads);
    let text = model.to_text();
    let mut out = if model.tables.is_empty() && !model.hp.ghost && !model.hp.narrow && model.hp.guard == 0 { MAGIC } else { MAGIC6 }.to_vec();
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    for map in &classes.classes {
        out.extend_from_slice(&map.to_bytes());
    }
    if model.states[0] > 0 {
        out.extend_from_slice(&classes.states.to_bytes());
    }
    let mut chain = new_chain(model, threads);
    let mut atoms = Atoms::new(&classes);
    let coded = if threads > 1 && chain.stage_count() > 0 {
        encode_par(&mut chain, &mut atoms, data, true, true, None, threads)
    } else {
        encode(&mut chain, &mut atoms, data, true, true, None)
    };
    out.extend_from_slice(&coded.0);
    out
}

fn decompress(packed: &[u8]) -> Vec<u8> {
    const BAD: &str = "not an abacus file, or a damaged one";
    if packed.len() < 20 || (&packed[..8] != MAGIC && &packed[..8] != MAGIC6 && !MAGIC_OLDER.iter().any(|m| &packed[..8] == *m)) {
        die(BAD);
    }
    let n = u64::from_le_bytes(packed[8..16].try_into().unwrap()) as usize;
    let text_len = u32::from_le_bytes(packed[16..20].try_into().unwrap()) as usize;
    let text = packed.get(20..20 + text_len).and_then(|t| std::str::from_utf8(t).ok()).unwrap_or_else(|| die(BAD));
    let model = Model::parse(text, "archive");
    let mut at = 20 + text_len;
    let mut classes = Vec::new();
    for _ in &model.classes {
        let (map, used) = ClassMap::from_bytes(&packed[at..]).unwrap_or_else(|| die(BAD));
        classes.push(Arc::new(map));
        at += used;
    }
    let mut states = StateMaps::none();
    if model.states[0] > 0 {
        let (maps, used) = StateMaps::from_bytes(&packed[at..]).unwrap_or_else(|| die(BAD));
        if maps.sizes != model.states {
            die(BAD);
        }
        states = maps;
        at += used;
    }
    let classes = Learned { classes, states: Arc::new(states) };
    let mut chain = Chain::new(&model.progs, model.hp, &model.tables);
    let mut atoms = Atoms::new(&classes);
    decode(&mut chain, &mut atoms, &packed[at..], n, true, true)
}

/// Learn word classes over `text` and print each class's most frequent words.
fn show_classes(text: &[u8], k: usize, vocab: usize) {
    let map = ClassMap::learn(text, k, vocab);
    let mut freq: HashMap<u32, (u32, String)> = HashMap::new();
    let (mut h, mut word) = (0u32, String::new());
    for &b in text.iter().chain(std::iter::once(&b' ')) {
        if is_word_byte(b) {
            h = word_hash_step(h, b);
            word.push(b.to_ascii_lowercase() as char);
        } else if !word.is_empty() {
            freq.entry(h).or_insert_with(|| (0, word.clone())).0 += 1;
            h = 0;
            word.clear();
        }
    }
    let mut members: Vec<Vec<(u32, &str)>> = vec![Vec::new(); k];
    for (w, (count, text)) in &freq {
        if map.map.contains_key(w) {
            members[map.class_of(*w) as usize].push((*count, text));
        }
    }
    for (c, m) in members.iter_mut().enumerate() {
        m.sort_unstable_by(|a, b| b.cmp(a));
        let total: u64 = m.iter().map(|x| x.0 as u64).sum();
        let shown: Vec<&str> = m.iter().take(14).map(|x| x.1).collect();
        println!("{c:>3}{} {:>5} words {total:>8} uses  {}", if c == map.rare as usize { "*" } else { " " }, m.len(), shown.join(" "));
    }
    println!("(* is also the class of every word outside the {} kept)", map.map.len());
}

/// Paired comparison of two per-character loss files (raw little-endian f32, nats).
/// The standard error is from means of consecutive blocks, since neighbouring characters'
/// losses are not independent.
fn compare(a: &[u8], b: &[u8], block: usize) {
    let load = |x: &[u8]| -> Vec<f64> { x.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect() };
    let (a, b) = (load(a), load(b));
    if a.len() != b.len() || a.is_empty() {
        die(&format!("the files hold {} and {} values", a.len(), b.len()));
    }
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let block_se = |x: &[f64]| -> f64 {
        let means: Vec<f64> = x.chunks_exact(block).map(mean).collect();
        let m = mean(&means);
        (means.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (means.len() - 1) as f64 / means.len() as f64).sqrt()
    };
    let d: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
    println!("n {}  blocks of {block}: {}", a.len(), a.len() / block);
    println!("a      {:.4} +- {:.4}", mean(&a), block_se(&a));
    println!("b      {:.4} +- {:.4}", mean(&b), block_se(&b));
    println!("a - b  {:+.4} +- {:.4}  ({:+.1} standard errors)", mean(&d), block_se(&d), mean(&d) / block_se(&d));
}

struct Args {
    pos: Vec<String>,
    val: HashMap<String, Vec<String>>,
    flag: HashSet<String>,
}

impl Args {
    fn parse() -> Args {
        const VALUED: [&str; 36] = [
            "--stages", "--threads", "--min-gain", "--bits", "--limit", "--prior", "--classes", "--fit", "--from", "--to", "--dump",
            "--ledger", "--n", "--seed", "--prompt", "--block", "--note", "--beam", "--depths", "--states", "--statemin",
            "--sel", "--sprior", "--select", "--sel-gain", "--kind-gain", "--kind-set", "--kind-from", "--mem", "--alloc", "--demand", "--only", "--guard", "--sizes", "--sample", "--narrow-over",
        ];
        const FLAGS: [&str; 11] = ["--no-decay", "--adaptive", "--check", "--recall", "--kinds", "--keep-sel", "--stats", "--no-fit", "--ghost", "--narrow", "--curves"];
        let mut a = Args { pos: Vec::new(), val: HashMap::new(), flag: HashSet::new() };
        let mut it = std::env::args().skip(1);
        while let Some(x) = it.next() {
            if VALUED.contains(&x.as_str()) {
                let v = it.next().unwrap_or_else(|| die(&format!("{x} needs a value")));
                a.val.entry(x).or_default().push(v);
            } else if FLAGS.contains(&x.as_str()) {
                a.flag.insert(x);
            } else if x.starts_with("--") {
                die(&format!("unknown option {x}"));
            } else {
                a.pos.push(x);
            }
        }
        a
    }

    fn num<T: std::str::FromStr>(&self, name: &str) -> Option<T> {
        self.val.get(name).and_then(|v| v.last()).map(|s| s.parse().unwrap_or_else(|_| die(&format!("{name} takes a number"))))
    }

    fn text(&self, name: &str) -> Option<&str> {
        self.val.get(name).and_then(|v| v.last()).map(String::as_str)
    }

    /// How many threads a fit may use: as many as the machine has, but no more than a stage
    /// each and one for the atoms, unless `--threads` says otherwise.
    fn fit_threads(&self, stages: usize) -> usize {
        self.num("--threads").unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()).min(stages + 1)).max(1)
    }

    /// Hand-set numbers and class maps given on the command line replace the model's.
    fn apply(&self, m: &mut Model) {
        if let Some(v) = self.num("--bits") {
            m.hp.bits = v;
            m.tables.clear();
            m.mem = 0;
        }
        if let Some(v) = self.num::<u64>("--mem") {
            m.mem = v;
            m.tables.clear();
        }
        if let Some(v) = self.text("--alloc") {
            m.alloc = Rule::parse(v).unwrap_or_else(|| die("--alloc takes flat, cap, prop or pow:A with A from 0 to 1"));
        }
        if let Some(v) = self.num::<f64>("--narrow-over") {
            m.narrow_over = v;
        }
        if self.flag.contains("--ghost") {
            m.hp.ghost = true;
        }
        if self.flag.contains("--narrow") {
            m.hp.narrow = true;
        }
        if let Some(v) = self.num("--guard") {
            m.hp.guard = v;
        }
        if let Some(v) = self.num("--limit") {
            m.hp.limit = v;
        }
        if let Some(v) = self.num::<u32>("--prior") {
            m.hp.prior = v.max(1);
        }
        if self.flag.contains("--no-decay") {
            m.hp.decay = false;
        }
        if let Some(v) = self.num::<u32>("--sel") {
            if !(1..=1024).contains(&v) {
                die("--sel takes 1 to 1024");
            }
            m.hp.sel = v;
        }
        if let Some(v) = self.num::<u32>("--sprior") {
            m.hp.sprior = v;
        }
        if let Some(sets) = self.val.get("--classes") {
            m.classes = sets
                .iter()
                .map(|s| {
                    let kv: Vec<usize> = s.split(',').map(|x| x.parse().unwrap_or_else(|_| die("--classes takes K,VOCAB"))).collect();
                    if kv.len() != 2 || !(2..=255).contains(&kv[0]) || kv[1] < 2 {
                        die("--classes takes K,VOCAB with K from 2 to 255");
                    }
                    (kv[0], kv[1])
                })
                .collect();
            if m.classes.len() > CLASS_ATOMS.len() {
                die("at most two class maps");
            }
        }
        if let Some(v) = self.text("--states") {
            m.states = parse_states(v);
        }
        if let Some(v) = self.num("--statemin") {
            m.state_min = v;
        }
    }
}

fn main() {
    let args = Args::parse();
    STATS.store(args.flag.contains("--stats"), Ordering::Relaxed);
    let pos: Vec<&str> = args.pos.iter().map(String::as_str).collect();
    let load_model = |path: &str| -> Model {
        let mut m = Model::parse(&String::from_utf8_lossy(&read(path)), path);
        args.apply(&mut m);
        m.check(path);
        m
    };
    match pos.as_slice() {
        ["search", text, out] => {
            let data = read(text);
            let mut model = if std::path::Path::new(out).exists() { load_model(out) } else { Model::parse("", out) };
            args.apply(&mut model);
            if model.mem > 0 || !model.tables.is_empty() {
                die("search sizes its tables with --bits alone");
            }
            let effort = Effort {
                max_stages: args.num("--stages").unwrap_or(32),
                threads: args.num("--threads").unwrap_or(12),
                min_gain: args.num("--min-gain").unwrap_or(0.002),
                beam: args.num("--beam").unwrap_or(24),
                depths: args.num("--depths").unwrap_or(5),
                mode: Mode::from_flags(&args.flag),
                select: args.num("--select").unwrap_or(0),
                sel_gain: args.num("--sel-gain").unwrap_or(0.0),
                kinds: args.flag.contains("--kinds"),
                kind_gain: args.num("--kind-gain").unwrap_or(0.0005),
                kind_set: args.text("--kind-set").unwrap_or("d,p").to_string(),
            };
            search(&data, &mut model, &effort, out);
            std::fs::write(out, model.to_text()).unwrap_or_else(|e| die(&format!("cannot write {out}: {e}")));
            println!("wrote {} stages to {out}", model.progs.len());
        }
        ["select", text, model_path, out] => {
            let data = read(text);
            let kind = args.flag.contains("--kinds").then(|| (args.num("--kind-gain").unwrap_or(0.0005), args.text("--kind-set").unwrap_or("d,p"), args.num("--kind-from").unwrap_or(0)));
            let mut model = load_model(model_path);
            if model.mem > 0 || !model.tables.is_empty() {
                die("select sizes its tables with --bits alone");
            }
            select(&data, &mut model, args.num("--threads").unwrap_or(12), args.num("--sel-gain").unwrap_or(0.0), args.flag.contains("--keep-sel"), kind, Mode::from_flags(&args.flag), out);
        }
        ["gate", text, model_path] => {
            let data = read(text);
            let mut model = load_model(model_path);
            let fit = data.len() * 8 / 9;
            let mode = Mode::from_flags(&args.flag);
            let threads = args.fit_threads(model.progs.len());
            resolve_tables(&mut model, &data[..fit], threads, args.text("--demand"));
            let m = measure(&model, &data, fit, fit, data.len(), mode, args.fit_threads(model.progs.len()), args.flag.contains("--check"));
            if let Some(path) = args.text("--dump") {
                let raw: Vec<u8> = m.costs.iter().flat_map(|c| c.to_le_bytes()).collect();
                std::fs::write(path, raw).unwrap_or_else(|e| die(&format!("cannot write {path}: {e}")));
            }
            if args.flag.contains("--check") && mode != Mode::Adaptive {
                let staged = stagewise_cost(&model, &data, fit, if mode == Mode::Recall { data.len() } else { fit });
                if staged != m.est_cost {
                    eprintln!("abacus: the two paths disagree: bit-by-bit {}, stage-by-stage {staged}", m.est_cost);
                    std::process::exit(70);
                }
                eprintln!("check: bit-by-bit and stage-by-stage predictions agree exactly");
            }
            println!(
                "{{\"heldout_nats\":{:.5},\"predicted_nats\":{:.5},\"stream_bytes\":{},\"chars\":{},\"stages\":{},\"round_trip\":true,\"secs\":{:.1}}}",
                m.nats(),
                m.est_nats(),
                m.stream_bytes,
                m.n,
                model.progs.len(),
                m.secs
            );
        }
        ["eval", text, model_path] => {
            let data = read(text);
            let mut model = load_model(model_path);
            let fit = args.num("--fit").unwrap_or(data.len() * 9 / 10);
            let from = args.num("--from").unwrap_or(fit);
            let to = args.num("--to").unwrap_or(data.len());
            if !(fit <= from && from < to && to <= data.len()) {
                die("need fit <= from < to <= length");
            }
            let mode = Mode::from_flags(&args.flag);
            let threads = args.fit_threads(model.progs.len());
            resolve_tables(&mut model, &data[..if mode == Mode::Adaptive { from } else { fit }], threads, args.text("--demand"));
            let m = measure(&model, &data, fit, from, to, mode, args.fit_threads(model.progs.len()), args.flag.contains("--check"));
            let mode = mode.name();
            println!(
                "{mode}: {:.4} nats/char = {:.4} bits/char over {} chars ({} bytes coded and decoded back; predictions imply {:.4} nats); {} stages, {:.1} s",
                m.nats(),
                m.nats() / LN2,
                m.n,
                m.stream_bytes,
                m.est_nats(),
                model.progs.len(),
                m.secs
            );
            if let Some(path) = args.text("--dump") {
                let raw: Vec<u8> = m.costs.iter().flat_map(|c| c.to_le_bytes()).collect();
                std::fs::write(path, raw).unwrap_or_else(|e| die(&format!("cannot write {path}: {e}")));
            }
            let ledger = args.text("--ledger").unwrap_or("bench/validation-ledger.jsonl");
            let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let line = format!(
                "{{\"unix\":{ts},\"text\":\"{text}\",\"text_fnv64\":\"{:016x}\",\"model\":\"{model_path}\",\"model_fnv64\":\"{:016x}\",\"mode\":\"{mode}\",\"fit\":{fit},\"from\":{from},\"to\":{to},\"stages\":{},\"bits\":{},\"limit\":{},\"prior\":{},\"decay\":{},\"stream_bytes\":{},\"nats_per_char\":{:.5},\"note\":\"{}\"}}\n",
                fnv64(&data),
                fnv64(model.to_text().as_bytes()),
                model.progs.len(),
                model.hp.bits,
                model.hp.limit,
                model.hp.prior,
                model.hp.decay,
                m.stream_bytes,
                m.nats(),
                args.text("--note").unwrap_or("").replace(['"', '\\'], "'")
            );
            let appended = std::fs::OpenOptions::new().create(true).append(true).open(ledger).and_then(|mut f| f.write_all(line.as_bytes()));
            appended.unwrap_or_else(|e| die(&format!("the run is not recorded: cannot append to {ledger}: {e}")));
        }
        ["compress", input, out, model_path] => {
            let data = read(input);
            let t0 = Instant::now();
            let mut model = load_model(model_path);
            let threads = args.fit_threads(model.progs.len());
            resolve_tables(&mut model, &data, threads, None);
            let packed = compress(&model, &data, args.fit_threads(model.progs.len()));
            std::fs::write(out, &packed).unwrap_or_else(|e| die(&format!("cannot write {out}: {e}")));
            println!(
                "{} -> {} bytes ({:.4} bits/char), {:.1} s",
                data.len(),
                packed.len(),
                packed.len() as f64 * 8.0 / data.len().max(1) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
        ["decompress", input, out] => {
            let t0 = Instant::now();
            let data = decompress(&read(input));
            std::fs::write(out, &data).unwrap_or_else(|e| die(&format!("cannot write {out}: {e}")));
            println!("{} bytes, {:.1} s", data.len(), t0.elapsed().as_secs_f64());
        }
        ["sample", text, model_path] => {
            let data = read(text);
            let fit = args.num("--fit").unwrap_or(data.len() * 9 / 10);
            let mut model = load_model(model_path);
            let threads = args.fit_threads(model.progs.len());
            resolve_tables(&mut model, &data[..fit], threads, None);
            sample(&model, &data, fit, args.num("--n").unwrap_or(600), args.num("--seed").unwrap_or(1), args.text("--prompt").unwrap_or(""), args.fit_threads(model.progs.len()));
        }
        ["classes", text, k, vocab] => {
            let parse = |s: &str| s.parse::<usize>().unwrap_or_else(|_| die("classes takes <text> <k> <vocab>"));
            show_classes(&read(text), parse(k), parse(vocab));
        }
        ["tables", text, model_path] => {
            let data = read(text);
            let mut model = load_model(model_path);
            let mut part = None;
            if let Some(list) = args.text("--only") {
                let mut keep = Vec::new();
                for item in list.split(',') {
                    let (a, b) = item.split_once('-').unwrap_or((item, item));
                    let (a, b): (usize, usize) = (a.parse().unwrap_or(0), b.parse().unwrap_or(0));
                    if a == 0 || a > b || b > model.progs.len() {
                        die("--only takes the stages to keep, as A, A-B or a list of them, counted from 1");
                    }
                    keep.extend(a - 1..b);
                }
                // the demand of the whole chain, if it was kept, serves any part of it
                if let Some(Ok(whole)) = args.text("--demand").and_then(|f| std::fs::read_to_string(f).ok()).map(|t| Demand::from_text(&t, &model.progs, data.len() * 8 / 9)) {
                    part = Some(whole.select(&model.progs, &keep));
                }
                model.progs = keep.iter().map(|&i| model.progs[i].clone()).collect();
                model.tables.clear();
            }
            let threads = args.fit_threads(model.progs.len()).max(2);
            tables_report(&mut model, &data, threads, &args, part);
        }
        ["mixref", text, model_path] => {
            let data = read(text);
            mix_reference(&load_model(model_path), &data, data.len() * 8 / 9);
        }
        ["states", text, sizes] => states::report(&read(text), parse_states(sizes), args.num("--statemin").unwrap_or(1), args.num("--n").unwrap_or(6)),
        ["compare", a, b] => compare(&read(a), &read(b), args.num("--block").unwrap_or(1024)),
        _ => die("usage: abacus search|select|gate|eval|compress|decompress|sample|classes|states|tables|compare (see the head of src/main.rs)"),
    }
}
