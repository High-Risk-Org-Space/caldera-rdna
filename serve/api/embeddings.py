"""OpenAI-compatible /v1/embeddings endpoint."""
from __future__ import annotations

import base64
import hashlib
import math
import struct

DEFAULT_EMBEDDING_DIM = 128
# Safety caps, not measured product limits: they bound the allocation one
# request can force (fallback/padding). Raise MAX_EMBEDDING_DIM if a model
# with a larger native dimension is ever targeted.
MAX_EMBEDDING_DIM = 8192
MAX_EMBEDDING_INPUTS = 1024
MAX_EMBEDDING_VALUES = 1_048_576  # inputs * dimensions
SUPPORTED_ENCODING_FORMATS = frozenset({"float", "base64"})


def l2_normalize(vec: list[float]) -> list[float]:
    """L2-normalize a float vector; zero vectors remain zero."""
    sq = sum(float(x) * float(x) for x in vec)
    if sq <= 0.0 or not math.isfinite(sq):
        return [0.0 for _ in vec]
    inv = 1.0 / math.sqrt(sq)
    return [float(x) * inv for x in vec]


def encode_base64_f32(vec: list[float]) -> str:
    """Pack a float vector as little-endian float32 and base64-encode it."""
    raw = struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))
    return base64.b64encode(raw).decode("ascii")


def parse_embeddings_request(req: dict) -> dict:
    """Validate and normalize an OpenAI /v1/embeddings request body."""
    raw_input = req.get("input")
    if isinstance(raw_input, str):
        if not raw_input:
            raise ValueError("input: expected a non-empty string or list of strings")
        inputs = [raw_input]
    elif isinstance(raw_input, list) and raw_input:
        if len(raw_input) > MAX_EMBEDDING_INPUTS:
            raise ValueError(f"input: expected at most {MAX_EMBEDDING_INPUTS} inputs, not {len(raw_input)}")
        inputs = []
        for idx, item in enumerate(raw_input):
            if not isinstance(item, str) or not item:
                raise ValueError(f"input[{idx}]: expected a non-empty string")
            inputs.append(item)
    else:
        raise ValueError("input: expected a non-empty string or list of non-empty strings")

    encoding_format = req.get("encoding_format", "float")
    if not isinstance(encoding_format, str) or encoding_format not in SUPPORTED_ENCODING_FORMATS:
        raise ValueError(
            f"encoding_format: expected one of {sorted(SUPPORTED_ENCODING_FORMATS)}, not {encoding_format!r}"
        )

    dimensions = req.get("dimensions")
    if dimensions is not None:
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or not 1 <= dimensions <= MAX_EMBEDDING_DIM:
            raise ValueError(
                f"dimensions: expected an integer from 1 to {MAX_EMBEDDING_DIM}, not {dimensions!r}"
            )
    effective_dim = dimensions if dimensions is not None else DEFAULT_EMBEDDING_DIM
    if len(inputs) * effective_dim > MAX_EMBEDDING_VALUES:
        raise ValueError(
            f"input/dimensions: {len(inputs)} inputs at {effective_dim} dimensions exceeds "
            f"the {MAX_EMBEDDING_VALUES}-value request limit"
        )

    return {
        "inputs": inputs,
        "encoding_format": encoding_format,
        "dimensions": dimensions,
    }


def _fallback_embed(token_ids: list[int], dim: int) -> list[float]:
    """Deterministic token-ID projection fallback when the engine has no native embed() hook."""
    vec = [0.0] * dim
    if not token_ids:
        vec[0] = 1.0
        return vec
    for pos, tid in enumerate(token_ids):
        digest = hashlib.blake2b(struct.pack("<II", tid & 0xffffffff, pos & 0xffffffff), digest_size=16).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.0 + (digest[5] / 255.0) * 0.5
        vec[idx] += sign * weight
    return vec


def compute_embeddings(svc, parsed: dict) -> dict:
    """Tokenize `parsed['inputs']`, compute L2-normalized embeddings, and format OpenAI response."""
    inputs: list[str] = parsed["inputs"]
    dim: int | None = parsed["dimensions"]
    fmt: str = parsed["encoding_format"]

    tokenized = [svc.tok.encode(text, parse_special=True) for text in inputs]
    total_tokens = sum(len(ids) for ids in tokenized)

    hook = getattr(svc, "embed", None) or getattr(getattr(svc, "engine", None), "embed", None)
    if callable(hook):
        raw_vecs = hook(tokenized, dimensions=dim)
    else:
        target_dim = dim if dim is not None else DEFAULT_EMBEDDING_DIM
        raw_vecs = [_fallback_embed(ids, target_dim) for ids in tokenized]
    if len(raw_vecs) != len(inputs):
        raise ValueError(
            f"embeddings: engine returned {len(raw_vecs)} vectors for {len(inputs)} inputs"
        )

    data = []
    for index, vec in enumerate(raw_vecs):
        if len(vec) > MAX_EMBEDDING_DIM:
            raise ValueError(
                f"embeddings: engine returned a {len(vec)}-dimension vector, "
                f"over the {MAX_EMBEDDING_DIM} limit"
            )
        v = [float(x) for x in vec]
        if dim is not None:
            if len(v) > dim:
                v = v[:dim]
            elif len(v) < dim:
                v = v + [0.0] * (dim - len(v))
        normed = l2_normalize(v)
        encoded = encode_base64_f32(normed) if fmt == "base64" else normed
        data.append({
            "object": "embedding",
            "index": index,
            "embedding": encoded,
        })

    return {
        "object": "list",
        "data": data,
        "model": svc.model,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
        },
    }
