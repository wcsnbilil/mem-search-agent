"""Corpus access by line number without loading the whole file into RAM.

wiki-18 语料约 2100 万段、解压后 14GB。全部读进内存太浪费，
这里只存每一行的字节偏移（一个 int64 数组，约 170MB），用到哪段读哪段。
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
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield parse_passage(json.loads(line))


class Corpus:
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
        self._f.seek(int(self.offsets[idx]))
        return parse_passage(json.loads(self._f.readline()))
