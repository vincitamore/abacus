"""Cut a search sample from across a large text, in whole articles.

`abacus search` fits on the first eight ninths of one text and scores the last ninth. Given the
first megabytes of a corpus it sees one stretch of it. This writes a text of about `--bytes`
made of `--slices` pieces taken at even spacing through the source, each piece starting at an
article heading and ending before one, so the search fits on eight ninths of the pieces and is
scored on articles from elsewhere in the corpus.

An article heading in the WikiText files is a line of the form " = Title = " after a blank line
(a line holding one space). Sub-headings begin " = = " and are not boundaries.

    python bench/sample_across.py wiki.train.tokens out.search --bytes 16000000 --slices 36
    python bench/sample_across.py wiki.train.tokens out.train  --gate-of out.search --slices 36

The second form writes the text `abacus gate` reads: the search text followed by a gate text
one eighth its length, so the search text is exactly the first eight ninths. The gate text is
drawn half a spacing away from the search slices and shares no article with them.
"""

import argparse
import mmap

HEAD = b"\n \n = "
BOUNDARY = None


def next_article(m, at):
    """The offset of the first article heading at or after `at`, or the end of the text."""
    if BOUNDARY:
        i = m.find(BOUNDARY, at)
        return len(m) if i < 0 else i + 1
    while True:
        i = m.find(HEAD, at)
        if i < 0:
            return len(m)
        start = i + 3
        if m[start + 3 : start + 5] != b"= ":
            return start
        at = i + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--bytes", type=int)
    ap.add_argument("--slices", type=int, default=36)
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--gate-of", help="a search text written by this script with the same --slices")
    ap.add_argument("--boundary", help="cut at this literal text (after its first byte) in place of WikiText headings, e.g. '\\n  <page>' for a Wikipedia dump")
    a = ap.parse_args()
    if a.boundary:
        global BOUNDARY
        BOUNDARY = a.boundary.encode().decode("unicode_escape").encode("latin-1")

    head = b""
    if a.gate_of:
        head = open(a.gate_of, "rb").read()
        # The longest text whose first eight ninths (rounded down) is exactly the search text.
        n = len(head) * 9 // 8
        while n * 8 // 9 < len(head):
            n += 1
        a.bytes, a.offset = n - len(head), 0.5

    with open(a.source, "rb") as f, open(a.out, "wb") as out:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        spacing = len(m) // a.slices
        want = -(-a.bytes // a.slices)
        total = 0
        out.write(head)
        for k in range(a.slices):
            start = next_article(m, int((k + a.offset) * spacing))
            end = next_article(m, min(start + want, len(m) - 1))
            if a.gate_of:
                end = min(start + want, end, start + a.bytes - total)
            if end <= start:
                continue
            out.write(m[start:end])
            total += end - start
            print(f"slice {k}: {start}..{end} ({end - start} bytes)")
        print(f"wrote {len(head) + total} bytes ({total} in {a.slices} slices) to {a.out}")


if __name__ == "__main__":
    main()
