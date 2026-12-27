"""Open-weight models on the CPU. Free, and no text leaves the machine.

`voyage-4-nano` shares its vector space with the hosted `voyage-4-lite`, so a corpus embedded with one can be
searched with the other.
"""

import math
import os
import shutil
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import structlog
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from tokenizers import CompiledTokenizer, Padding, Tokenizer, Truncation

from answers.config import DIMENSIONS
from answers.models.base import Embedded, ModelError, Scored, family_of

log = structlog.get_logger()

QUERY_PROMPT = "Represent the query for retrieving supporting documents: "
DOCUMENT_PROMPT = "Represent the document for retrieval: "
MAX_RERANK_TOKENS = 512

_DOWNLOAD_LOCK = threading.Lock()
_ORT_ERRORS: tuple[type[Exception], ...] = tuple(
    error
    for name in (
        "EPFail",
        "EngineError",
        "Fail",
        "InvalidArgument",
        "InvalidGraph",
        "InvalidProtobuf",
        "RuntimeException",
    )
    if isinstance(error := getattr(ort.capi.onnxruntime_pybind11_state, name, None), type)
    and issubclass(error, Exception)
)
_DOWNLOAD_ERRORS: tuple[type[Exception], ...] = (OSError, RuntimeError, ValueError, EntryNotFoundError)
_INFER_ERRORS: tuple[type[Exception], ...] = (OSError, RuntimeError, ValueError, *_ORT_ERRORS)


@dataclass(frozen=True)
class ModelFiles:
    """A model at a fixed commit, so that the same name always means the same weights."""

    folder: str
    repository: str
    revision: str
    files: tuple[tuple[str, str], ...]  # path in the repository, local name


EMBEDDER_FILES = ModelFiles(
    "voyage-4-nano",
    "onnx-community/voyage-4-nano-ONNX",
    "fb6f32cceb63b6eac92e1fdc08e00d03c41cdf5a",
    (
        ("onnx/model_q4.onnx", "model_q4.onnx"),
        ("onnx/model_q4.onnx_data", "model_q4.onnx_data"),
        ("tokenizer.json", "tokenizer.json"),
    ),
)
RERANKERS = {
    "gte-reranker-modernbert-base-int8": ModelFiles(
        "gte-modernbert",
        "Alibaba-NLP/gte-reranker-modernbert-base",
        "f7481e6055501a30fb19d090657df9ec1f79ab2c",
        (("onnx/model_int8.onnx", "model.onnx"), ("tokenizer.json", "tokenizer.json")),
    ),
    # Ten times faster, but its scores do not tell answerable questions from unanswerable ones.
    "ms-marco-MiniLM-L6-v2-quint8": ModelFiles(
        "minilm-l6",
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        (("onnx/model_quint8_avx2.onnx", "model.onnx"), ("tokenizer.json", "tokenizer.json")),
    ),
}


def download(model: ModelFiles, root: Path) -> Path:
    # Weights are pinned to a repository commit; SHA-256 checksums are not pinned here because upstream digests
    # cannot be verified offline. Verify downloaded files before trusting them in high-security deployments.
    folder = root / model.folder
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ModelError(f"failed to create model directory {folder}: {error}") from error
    with _DOWNLOAD_LOCK:
        for remote, local in model.files:
            target = folder / local
            if target.exists():
                continue
            log.info("model_download", repository=model.repository, file=remote)
            staging = Path(tempfile.mkdtemp(prefix=".download-", dir=folder))
            try:
                cached = hf_hub_download(
                    model.repository,
                    remote,
                    revision=model.revision,
                    local_dir=staging,
                    token=False,  # do not send an ambient HF_TOKEN for public model weights
                )
                os.replace(cached, target)
            except _DOWNLOAD_ERRORS as error:
                raise ModelError(f"failed to download {model.repository}/{remote}: {error}") from error
            finally:
                shutil.rmtree(staging, ignore_errors=True)
    return folder


def _session(path: Path) -> Any:
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    try:
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except _INFER_ERRORS as error:
        raise ModelError(f"failed to load ONNX model {path.name}: {error}") from error


def _tokenizer(path: Path, truncation: Truncation) -> CompiledTokenizer:
    """A compiled tokenizer cannot change, so threads can share it."""
    try:
        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.padding = Padding()
        tokenizer.truncation = truncation
        return tokenizer.compile()
    except (OSError, RuntimeError, ValueError) as error:
        raise ModelError(f"failed to load tokenizer {path.name}: {error}") from error


class LocalEmbedder:
    model = "voyage-4-nano-q4"
    family = family_of(model)

    def __init__(
        self, root: Path, batch_size: int = 1
    ) -> None:  # on a CPU, padding costs more than batching saves
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        folder = download(EMBEDDER_FILES, root)
        self._session = _session(folder / "model_q4.onnx")
        self._tokenizer = _tokenizer(folder / "tokenizer.json", Truncation(4096))
        self._batch_size = batch_size
        self._inference_lock = threading.Semaphore(1)

    def _embed(self, prompt: str, texts: Sequence[str]) -> Embedded:
        if not texts:
            return Embedded([], 0)
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), self._batch_size):
            batch = [prompt + t for t in texts[start : start + self._batch_size]]
            try:
                encoded = self._tokenizer.encode_batch(batch)
                mask = np.array([item.attention_mask for item in encoded], dtype=np.int64)
                ids = np.array([item.ids for item in encoded], dtype=np.int64)
                with self._inference_lock:
                    output = self._session.run(["pooler_output"], {"input_ids": ids, "attention_mask": mask})[0]
            except _INFER_ERRORS as error:
                raise ModelError(f"local embedder inference failed: {error}") from error
            # The first values of a vector are a shorter vector of their own (Matryoshka training).
            array = np.asarray(output, dtype=np.float32)
            if array.ndim != 2 or array.shape[1] < DIMENSIONS:
                raise ModelError(f"local embedder returned unexpected shape: {array.shape}")
            short = array[:, :DIMENSIONS]
            if not np.all(np.isfinite(short)):
                raise ModelError("local embedder produced non-finite values")
            norms = np.linalg.norm(short, axis=1, keepdims=True)
            if not np.all(np.isfinite(norms)):
                raise ModelError("local embedder produced non-finite norms")
            normalized = short / np.maximum(norms, 1e-12)
            if not np.all(np.isfinite(normalized)):
                raise ModelError("local embedder produced non-finite normalized vectors")
            vectors.extend(normalized.tolist())
            tokens += int(mask.sum())
        return Embedded(vectors, tokens)

    def embed_documents(self, texts: Sequence[str]) -> Embedded:
        return self._embed(DOCUMENT_PROMPT, texts)

    def embed_query(self, text: str) -> Embedded:
        return self._embed(QUERY_PROMPT, [text])


class LocalReranker:
    def __init__(self, root: Path, model: str) -> None:
        if model not in RERANKERS:
            expected = ", ".join(sorted(RERANKERS))
            raise ValueError(f"unknown local reranker {model!r}; expected one of {expected}")
        self.model = model
        folder = download(RERANKERS[model], root)
        self._session = _session(folder / "model.onnx")
        self._inputs = {item.name for item in self._session.get_inputs()}
        self._tokenizer = _tokenizer(folder / "tokenizer.json", Truncation(MAX_RERANK_TOKENS, "only_second"))
        self._inference_lock = threading.Semaphore(1)

    def score(self, question: str, texts: Sequence[str]) -> Scored:
        """One pair at a time. These models are quantised with ranges that depend on the whole batch, so in a
        batch the score of a text would change with its neighbours. On a CPU it is also faster: nothing is padded.
        """
        if not texts:
            return Scored([], 0)
        scores: list[float] = []
        tokens = 0
        for text in texts:
            try:
                encoded = self._tokenizer.encode((question, text))
            except _INFER_ERRORS as error:
                raise ModelError(f"local reranker tokenization failed: {error}") from error
            if len(encoded) >= MAX_RERANK_TOKENS:
                log.warning(
                    "reranker_input_at_max_length",
                    model=self.model,
                    max_length=MAX_RERANK_TOKENS,
                )
            inputs: dict[str, Any] = {}
            for name in self._inputs:
                if name == "input_ids":
                    inputs[name] = np.array([encoded.ids], dtype=np.int64)
                elif name == "attention_mask":
                    inputs[name] = np.array([encoded.attention_mask], dtype=np.int64)
                elif name == "token_type_ids":
                    inputs[name] = np.array([encoded.type_ids], dtype=np.int64)
                else:
                    raise ModelError(f"unsupported reranker input: {name}")
            try:
                with self._inference_lock:
                    logits = self._session.run(None, inputs)[0]
            except _INFER_ERRORS as error:
                raise ModelError(f"local reranker inference failed: {error}") from error
            values = np.asarray(logits).reshape(-1)
            if values.size == 0:
                raise ModelError("local reranker returned empty output")
            score = float(values[0])
            if not math.isfinite(score):
                raise ModelError("local reranker produced non-finite score")
            scores.append(score)
            tokens += len(encoded)
        return Scored(scores, tokens)
