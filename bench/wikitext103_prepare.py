"""Rebuild the WikiText-103 token files from the parquet release.

The original zip (wikitext-103-v1.zip) is no longer served from its first home. The same text
is published as parquet at huggingface.co/datasets/Salesforce/wikitext (wikitext-103-v1), one
row per line of the original files, with blank lines stored as empty strings. This writes
wiki.train.tokens, wiki.valid.tokens and wiki.test.tokens with each blank line restored to the
form the original files use (a space and a newline), then prints what a reader needs to check
the result: sizes, hashes, and the token counts. The dataset's paper gives 103,227,021 /
217,646 / 245,569 tokens; those counts include one end-of-line token for every line, so the
check is that the whitespace-separated tokens plus the lines come to the published figure.

    python bench/wikitext103_prepare.py data/wikitext103
"""

import hashlib
import sys
from pathlib import Path

import pyarrow.parquet as pq

PARTS = {
    "wiki.train.tokens": ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
    "wiki.valid.tokens": ["validation-00000-of-00001.parquet"],
    "wiki.test.tokens": ["test-00000-of-00001.parquet"],
}
PUBLISHED_TOKENS = {"wiki.train.tokens": 103_227_021, "wiki.valid.tokens": 217_646, "wiki.test.tokens": 245_569}


def main(root: Path) -> int:
    ok = True
    for name, parts in PARTS.items():
        digest = hashlib.sha256()
        size = tokens = lines = 0
        with open(root / name, "wb") as out:
            for part in parts:
                table = pq.ParquetFile(root / part)
                for batch in table.iter_batches(columns=["text"], batch_size=65536):
                    for text in batch.column(0).to_pylist():
                        line = (text if text else " \n").encode("utf-8")
                        out.write(line)
                        digest.update(line)
                        size += len(line)
                        tokens += len(line.split())
                        lines += 1
        match = tokens + lines == PUBLISHED_TOKENS[name]
        ok &= match
        print(f"{name}: {size} bytes, {lines} lines, {tokens} tokens; with one end token a line {tokens + lines} ({'as published' if match else 'NOT the published ' + str(PUBLISHED_TOKENS[name])}), sha256 {digest.hexdigest()}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
