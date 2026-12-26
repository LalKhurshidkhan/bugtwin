"""Step 2: convert text to vectors with the all-MiniLM-L6-v2 language model.

The model runs on this computer. It is downloaded once (about 80 MB).
"""
from __future__ import annotations

import hashlib
import re
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from bugtwin.errors import BugTwinError

# The ONNX build of sentence-transformers/all-MiniLM-L6-v2 that Chroma publishes.
MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MAX_TOKENS = 256  # the length this model was made for; later text is ignored
BATCH = 32


def report_text(report: dict) -> str:
    """The part of a report that describes the bug."""
    body = re.sub(r"<!--.*?-->", " ", report["body"], flags=re.DOTALL)  # issue-template hints
    return f"{report['title']}\n{body}".strip()


class Embedder:
    def __init__(self, home: Path):
        import onnxruntime
        from tokenizers import Tokenizer

        folder = _ensure_model(home)
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._tokenizer.enable_padding()
        self._session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one length-1 vector per text."""
        # Batching texts of similar length avoids wasted padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), BATCH):
            rows = order[start : start + BATCH]
            vectors[rows] = self._embed_batch([texts[i] for i in rows])
        return vectors

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        tokens = self._session.run(None, inputs)[0]
        weights = mask[:, :, None].astype(np.float32)
        mean = (tokens * weights).sum(axis=1) / weights.sum(axis=1)
        return mean / np.linalg.norm(mean, axis=1, keepdims=True)


def _ensure_model(home: Path) -> Path:
    folder = home / "model" / "onnx"
    if folder.is_dir():
        return folder
    print("Downloading the language model (about 80 MB, first run only)...", file=sys.stderr)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        archive = Path(temp) / "model.tar.gz"
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response, archive.open("wb") as out:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
        except OSError as error:
            raise BugTwinError(f"Could not download the language model: {error}") from error
        if digest.hexdigest() != MODEL_SHA256:
            raise BugTwinError("The downloaded language model is damaged. Please try again.")
        with tarfile.open(archive) as tar:
            tar.extractall(temp, filter="data")
        (Path(temp) / "onnx").rename(folder)  # last, so a stopped download leaves nothing behind
    return folder
