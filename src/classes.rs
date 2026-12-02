//! Word classes, found by exchange.
//!
//! A class map sends each frequent word to one of `k` classes, chosen so that knowing the
//! class of one word says as much as possible about the class of the next. The measure is
//! the likelihood of the text under a class bigram model, which is a sum over counts:
//!
//!   L = sum f(N[c][d]) - sum f(N1[c]) - sum f(N2[d]),   f(x) = x ln x
//!
//! where N[c][d] counts a class-c word followed by a class-d word and N1, N2 are the
//! totals of each class as the first and second word. Words start in classes dealt by
//! frequency rank; then each word in turn is moved to the class that raises L most, until
//! a pass moves nothing. No class is named or seeded by hand: what a class means is
//! whatever the moves leave together.

use std::collections::HashMap;

pub fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'\''
}

/// One step of the case-folded word hash the atoms use.
pub fn word_hash_step(h: u32, b: u8) -> u32 {
    (h ^ (b.to_ascii_lowercase() as u32 + 1)).wrapping_mul(0x2F0B_4A47)
}

pub struct ClassMap {
    /// classes are 0..k
    pub k: usize,
    /// the class of every word outside the map
    pub rare: u8,
    pub map: HashMap<u32, u8>,
}

fn f(x: i64) -> f64 {
    if x <= 0 {
        0.0
    } else {
        let x = x as f64;
        x * x.ln()
    }
}

impl ClassMap {
    pub fn class_of(&self, word: u32) -> u32 {
        *self.map.get(&word).unwrap_or(&self.rare) as u32
    }

    /// Learn `k` classes over the `vocab - 1` most frequent words of `text`; every other
    /// word counts as one more word, "rare", which is classed like the rest.
    pub fn learn(text: &[u8], k: usize, vocab: usize) -> ClassMap {
        assert!((2..=255).contains(&k) && vocab >= 2);
        let mut words: Vec<u32> = Vec::new();
        let mut h = 0u32;
        let mut in_word = false;
        for &b in text.iter().chain(std::iter::once(&b' ')) {
            if is_word_byte(b) {
                h = word_hash_step(h, b);
                in_word = true;
            } else if in_word {
                words.push(h);
                h = 0;
                in_word = false;
            }
        }
        let mut freq: HashMap<u32, u32> = HashMap::new();
        for &w in &words {
            *freq.entry(w).or_insert(0) += 1;
        }
        let mut ranked: Vec<(u32, u32)> = freq.into_iter().collect();
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(vocab - 1);
        // id 0 is "rare"; ids 1.. are the kept words by rank.
        let id_of: HashMap<u32, u32> = ranked.iter().enumerate().map(|(i, &(w, _))| (w, i as u32 + 1)).collect();
        let n = ranked.len() + 1;
        let ids: Vec<u32> = words.iter().map(|w| *id_of.get(w).unwrap_or(&0)).collect();

        let mut pairs: HashMap<(u32, u32), i64> = HashMap::new();
        for w in ids.windows(2) {
            *pairs.entry((w[0], w[1])).or_insert(0) += 1;
        }
        let mut succ: Vec<Vec<(u32, i64)>> = vec![Vec::new(); n];
        let mut pred: Vec<Vec<(u32, i64)>> = vec![Vec::new(); n];
        let mut own: Vec<i64> = vec![0; n];
        let mut sorted: Vec<((u32, u32), i64)> = pairs.into_iter().collect();
        sorted.sort_unstable();
        for ((a, b), c) in sorted {
            if a == b {
                own[a as usize] = c;
            } else {
                succ[a as usize].push((b, c));
                pred[b as usize].push((a, c));
            }
        }

        let mut class: Vec<usize> = (0..n).map(|i| i % k).collect();
        let mut nn = vec![0i64; k * k];
        let mut n1 = vec![0i64; k];
        let mut n2 = vec![0i64; k];
        for a in 0..n {
            let ca = class[a];
            for &(b, c) in &succ[a] {
                let cb = class[b as usize];
                nn[ca * k + cb] += c;
                n1[ca] += c;
                n2[cb] += c;
            }
            nn[ca * k + ca] += own[a];
            n1[ca] += own[a];
            n2[ca] += own[a];
        }

        let mut right = vec![0i64; k];
        let mut left = vec![0i64; k];
        for _pass in 0..30 {
            let mut moved = 0usize;
            for w in 0..n {
                let a = class[w];
                right.fill(0);
                left.fill(0);
                let (mut r, mut l) = (own[w], own[w]);
                for &(v, c) in &succ[w] {
                    right[class[v as usize]] += c;
                    r += c;
                }
                for &(u, c) in &pred[w] {
                    left[class[u as usize]] += c;
                    l += c;
                }
                // Take w out of its class.
                for d in 0..k {
                    nn[a * k + d] -= right[d];
                    nn[d * k + a] -= left[d];
                }
                nn[a * k + a] -= own[w];
                n1[a] -= r;
                n2[a] -= l;
                let live: Vec<usize> = (0..k).filter(|&d| right[d] != 0 || left[d] != 0).collect();
                // What L gains by putting w into class b.
                let mut best = (f64::NEG_INFINITY, a);
                for b in 0..k {
                    let mut gain = 0.0;
                    for &d in &live {
                        if d != b {
                            gain += f(nn[b * k + d] + right[d]) - f(nn[b * k + d]);
                            gain += f(nn[d * k + b] + left[d]) - f(nn[d * k + b]);
                        }
                    }
                    gain += f(nn[b * k + b] + right[b] + left[b] + own[w]) - f(nn[b * k + b]);
                    gain -= f(n1[b] + r) - f(n1[b]);
                    gain -= f(n2[b] + l) - f(n2[b]);
                    // The class it came from wins a tie, so a settled word stays put.
                    if gain > best.0 + 1e-9 || (b == a && gain >= best.0 - 1e-9) {
                        best = (gain, b);
                    }
                }
                let b = best.1;
                for d in 0..k {
                    nn[b * k + d] += right[d];
                    nn[d * k + b] += left[d];
                }
                nn[b * k + b] += own[w];
                n1[b] += r;
                n2[b] += l;
                if b != a {
                    class[w] = b;
                    moved += 1;
                }
            }
            if moved == 0 {
                break;
            }
        }
        ClassMap { k, rare: class[0] as u8, map: ranked.iter().enumerate().map(|(i, &(w, _))| (w, class[i + 1] as u8)).collect() }
    }

    /// The map as bytes: k, the rare class, then five bytes for each word.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut entries: Vec<(u32, u8)> = self.map.iter().map(|(&w, &c)| (w, c)).collect();
        entries.sort_unstable();
        let mut out = vec![self.k as u8, self.rare];
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (w, c) in entries {
            out.extend_from_slice(&w.to_le_bytes());
            out.push(c);
        }
        out
    }

    /// Read a map written by `to_bytes`; answers the map and the bytes it took.
    pub fn from_bytes(src: &[u8]) -> Option<(ClassMap, usize)> {
        let n = u32::from_le_bytes(src.get(2..6)?.try_into().ok()?) as usize;
        let body = src.get(6..6 + n * 5)?;
        let map = body.chunks_exact(5).map(|e| (u32::from_le_bytes([e[0], e[1], e[2], e[3]]), e[4])).collect();
        Some((ClassMap { k: src[0] as usize, rare: src[1], map }, 6 + n * 5))
    }
}
