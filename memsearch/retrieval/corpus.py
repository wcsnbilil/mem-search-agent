"""Corpus access by line number without loading the whole file into RAM.

The wiki-18 corpus has about 21M passages and is 14GB uncompressed. Rather than load it
all, this keeps only the byte offset of each line (one int64 array, about 170MB) and
reads passages on demand.
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterator

import numpy as np


def parse_passage(row: dict[str, Any]) -> dict[str, Any]:
    """Accept both wiki-18 style {"id", "contents": '"Title"\\ntext'} and {"id", "title", "text"}."""
    if "contents" in row:
        title, _, text = str(row["contents"]).partition("\n")
        return {"id": str(row.get("id", "")), "title": title.strip().strip('"'), "text": text.strip()}
    return {"id": str(row.get("id", "")), "title": str(row.get("title", "")), "text": str(row.get("text", ""))}


def iter_corpus(path: str) -> Iterator[dict[str, Any]]:
    """Yields every passage in a JSONL corpus, normalized by parse_passage()."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield parse_passage(json.loads(line))


class Corpus:
    """Random access to a JSONL corpus by line index, backed by a cached offset table."""
    def __init__(self, path: str):
        self.path = path
        off_path = path + ".offsets.npy"
        if os.path.exists(off_path) and os.path.getmtime(off_path) >= os.path.getmtime(path):
            self.offsets = np.load(off_path)
        else:
            offsets, pos = [], 0
            with open(path, "rb") as f:
                for line in f:
                    if line.strip():
                        offsets.append(pos)
                    pos += len(line)
            self.offsets = np.asarray(offsets, dtype=np.int64)
            try:
                np.save(off_path, self.offsets)
            except OSError:
                pass
        self._f = open(path, "rb")  # noqa: SIM115 - kept open for the lifetime of the server

    def __len__(self) -> int:
        return len(self.offsets)

    def get(self, idx: int) -> dict[str, Any]:
        """Returns the passage at the given line index."""
        self._f.seek(int(self.offsets[idx]))
        return parse_passage(json.loads(self._f.readline()))
