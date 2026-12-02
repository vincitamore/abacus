"""Where a frozen model's loss falls, by kind of token.

  python bench/loss_anatomy.py <text> <fit-bytes> <losses.f32>

<text> is training text; the model was fitted on its first <fit-bytes> bytes and <losses.f32> holds
its loss in nats for each byte after that (written by `abacus eval --dump`). A token is a run of
non-blank bytes together with the blanks after it. Each held-out token is classed by how often the
fitted text has it, by whether the fitted text has it after the same one or two tokens, and by
whether the article has already used it. Reads no validation text: give it training text only.
"""
import collections, math, re, sys
import numpy as np

path, fit, dump = sys.argv[1], int(sys.argv[2]), sys.argv[3]
loss = np.fromfile(dump, dtype=np.float32).astype(np.float64)
with open(path, "rb") as f:
    data = f.read(fit + len(loss))      # never past the dumped part: a joined file may hold validation text after it
held = data[fit:]
assert len(loss) == len(held), (len(loss), len(held))
cum = np.concatenate([[0.0], np.cumsum(loss)])

spans = [(m.start(), m.end(), m.group(1)) for m in re.finditer(rb"([^ \n]+)[ \n]*", held)]
words = [w for _, _, w in spans]
want1 = set(words)
want2 = set(zip(words, words[1:]))
want3 = set(zip(words, words[1:], words[2:]))
c1 = collections.Counter(); c2 = set(); c3 = set()
step = 1 << 26
p2 = p1 = None
pos = 0
while pos < fit:
    end = min(fit, pos + step)
    if end < fit:
        end = data.rfind(b" ", pos, end) + 1
    for w in data[pos:end].split():
        if w in want1:
            c1[w] += 1
            if (p1, w) in want2:
                c2.add((p1, w))
                if (p2, p1, w) in want3:
                    c3.add((p2, p1, w))
        p2, p1 = p1, w
    pos = end

def kind(w):
    if w == b"<unk>": return "unk"
    if re.fullmatch(rb"[0-9][0-9.,]*", w): return "number"
    if not re.search(rb"[A-Za-z0-9]", w) or w.startswith(b"@"): return "punctuation"
    return "name" if w[:1].isupper() else "word"

total = loss.sum(); ntok = len(spans)
tables = {k: collections.defaultdict(lambda: [0, 0.0, 0.0]) for k in ("kind", "frequency in the fitted text", "context in the fitted text", "in this article")}
seen_here = set()
for i, (a, b, w) in enumerate(spans):
    if w == b"=" and held[max(0, a - 2):a] == b"\n " and i + 2 < len(words) and words[i + 1] != b"=":
        seen_here = set()            # a level-one heading opens an article
    k = kind(w); n = c1.get(w, 0)
    f = "never" if n == 0 else "1 to 9" if n < 10 else "10 to 99" if n < 100 else "100 to 999" if n < 1000 else "1,000 to 99,999" if n < 100000 else "100,000 or more"
    if i >= 2 and (words[i - 2], words[i - 1], w) in c3: c = "seen after the same two tokens"
    elif i >= 1 and (words[i - 1], w) in c2: c = "seen after the same one token only"
    elif n: c = "token seen, never after this one"
    else: c = "token never seen"
    r = "used earlier in the article" if w in seen_here else "first use in the article"
    seen_here.add(w)
    whole = cum[b] - cum[a]; first = loss[a]
    for name, key in (("kind", k), ("frequency in the fitted text", f), ("context in the fitted text", c), ("in this article", r if k in ("word", "name", "number") else "(punctuation, unk)")):
        t = tables[name][key]; t[0] += 1; t[1] += whole; t[2] += first

print(f"{len(held):,} bytes, {ntok:,} tokens, {total / len(held) / math.log(2):.4f} bits per byte, {total / ntok:.3f} nats per token (perplexity {math.exp(total / ntok):.1f})")
for name, rows in tables.items():
    print(f"\n{name:38s} {'tokens %':>8} {'loss %':>7} {'nats/token':>10} {'perplexity':>10} {'first byte %':>12}")
    for key, (n, whole, first) in sorted(rows.items(), key=lambda kv: -kv[1][1]):
        print(f"{key:38s} {100 * n / ntok:8.1f} {100 * whole / total:7.1f} {whole / n:10.2f} {math.exp(whole / n):10.1f} {100 * first / whole:12.1f}")
