"""FastAPI backend for the interactive byte-level BPE tokenizer demo.

Exposes stateless endpoints to:
- Check service health (GET /api/health)
- List available allowlisted BPE models (GET /api/models)
- Tokenize text with a selected model (POST /api/tokenize)
- Compare a selected model against tiktoken cl100k_base (POST /api/compare)

Run locally:
    uvicorn backend.app:app --reload --port 8000
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import tiktoken
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from bpe import BPETokenizer

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIKTOKEN_ENCODING = "cl100k_base"
MAX_TEXT_LENGTH = 50_000

# Allowlisted model registry. API requests can only select keys from this map;
# arbitrary filesystem paths are never accepted.
MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "demo_v289": {
        "label": "Demo Baseline",
        "path": os.path.join(BASE_DIR, "merges.json"),
    },
    "bpe_v512": {
        "label": "Multilingual BPE (target 512)",
        "path": os.path.join(BASE_DIR, "artifacts", "bpe_v512.json"),
    },
    "bpe_v1024": {
        "label": "Multilingual BPE (target 1,024)",
        "path": os.path.join(BASE_DIR, "artifacts", "bpe_v1024.json"),
    },
    "bpe_v2048": {
        "label": "Multilingual BPE (target 2,048)",
        "path": os.path.join(BASE_DIR, "artifacts", "bpe_v2048.json"),
    },
    "bpe_v4096": {
        "label": "Multilingual BPE (target 4,096)",
        "path": os.path.join(BASE_DIR, "artifacts", "bpe_v4096.json"),
    },
}

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


# ----------------------------------------------------------------------
# Pydantic Request / Response Schemas
# ----------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str
    models_loaded: int
    tiktoken_encoding: str


class ModelInfo(BaseModel):
    id: str
    label: str
    vocab_size: int
    ordinary_vocab_size: int
    merges_count: int
    special_tokens: dict[str, int]


class ModelListResponse(BaseModel):
    models: list[ModelInfo]


class TokenDetail(BaseModel):
    id: int
    text: str | None = Field(
        description="Strict UTF-8 decoded string when standalone valid, otherwise null."
    )
    display: str = Field(
        description="Readable representation (decoded UTF-8 text or hex bytes like '0xe0 0xa4')."
    )
    bytes_hex: list[str]
    is_valid_utf8: bool
    is_special: bool


class TokenizeRequest(BaseModel):
    text: str = Field(default="", max_length=MAX_TEXT_LENGTH)
    model: str = Field(default="bpe_v4096", min_length=1)


class TokenizeResponse(BaseModel):
    model: str
    vocab_size: int
    text: str
    token_ids: list[int]
    tokens: list[TokenDetail]
    token_count: int
    byte_count: int
    char_count: int
    bytes_per_token: float
    chars_per_token: float


class TiktokenResult(BaseModel):
    encoding: str
    vocab_size: int
    token_ids: list[int]
    tokens: list[TokenDetail]
    token_count: int
    bytes_per_token: float
    chars_per_token: float


class CompareResponse(BaseModel):
    text: str
    byte_count: int
    char_count: int
    custom: TokenizeResponse
    tiktoken: TiktokenResult
    token_ratio: float = Field(
        description="custom.token_count / tiktoken.token_count (0.0 if tiktoken count is 0)."
    )


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _make_token_detail(
    token_id: int, raw_bytes: bytes, special_text: str | None = None
) -> TokenDetail:
    hex_list = [f"{b:02x}" for b in raw_bytes]
    if special_text is not None:
        return TokenDetail(
            id=token_id,
            text=special_text,
            display=special_text,
            bytes_hex=hex_list,
            is_valid_utf8=True,
            is_special=True,
        )
    try:
        decoded = raw_bytes.decode("utf-8", errors="strict")
        return TokenDetail(
            id=token_id,
            text=decoded,
            display=decoded,
            bytes_hex=hex_list,
            is_valid_utf8=True,
            is_special=False,
        )
    except UnicodeDecodeError:
        hex_display = " ".join(f"0x{h}" for h in hex_list)
        return TokenDetail(
            id=token_id,
            text=None,
            display=hex_display,
            bytes_hex=hex_list,
            is_valid_utf8=False,
            is_special=False,
        )


def _describe_custom_token(tok: BPETokenizer, token_id: int) -> TokenDetail:
    if token_id in tok.inverse_special_tokens:
        special_str = tok.inverse_special_tokens[token_id]
        return _make_token_detail(
            token_id, special_str.encode("utf-8"), special_text=special_str
        )
    return _make_token_detail(token_id, tok.vocab[token_id])


def _describe_tiktoken_token(enc: Any, token_id: int) -> TokenDetail:
    raw_bytes = enc.decode_single_token_bytes(token_id)
    return _make_token_detail(token_id, raw_bytes)


def _load_models(
    registry: dict[str, dict[str, str]],
) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for model_id, entry in registry.items():
        path = entry["path"]
        if not os.path.exists(path):
            logger.warning("Skipping missing tokenizer artifact for %r: %s", model_id, path)
            continue
        try:
            tok = BPETokenizer.load(path)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Skipping invalid tokenizer artifact for %r (%s): %s", model_id, path, exc)
            continue
        loaded[model_id] = {
            "label": entry["label"],
            "tokenizer": tok,
        }
    return loaded


def _tokenize_with_custom(
    model_id: str, tok: BPETokenizer, text: str
) -> TokenizeResponse:
    token_ids = tok.encode(text)
    tokens = [_describe_custom_token(tok, tid) for tid in token_ids]
    n_bytes = len(text.encode("utf-8"))
    n_chars = len(text)
    n_tokens = len(token_ids)
    vocab_size = len(tok.vocab) + len(tok.special_tokens)

    return TokenizeResponse(
        model=model_id,
        vocab_size=vocab_size,
        text=text,
        token_ids=token_ids,
        tokens=tokens,
        token_count=n_tokens,
        byte_count=n_bytes,
        char_count=n_chars,
        bytes_per_token=round(n_bytes / n_tokens, 4) if n_tokens > 0 else 0.0,
        chars_per_token=round(n_chars / n_tokens, 4) if n_tokens > 0 else 0.0,
    )


def _tokenize_with_tiktoken(enc: Any, text: str) -> TiktokenResult:
    token_ids = enc.encode(text)
    tokens = [_describe_tiktoken_token(enc, tid) for tid in token_ids]
    n_bytes = len(text.encode("utf-8"))
    n_chars = len(text)
    n_tokens = len(token_ids)

    return TiktokenResult(
        encoding=TIKTOKEN_ENCODING,
        vocab_size=enc.n_vocab,
        token_ids=token_ids,
        tokens=tokens,
        token_count=n_tokens,
        bytes_per_token=round(n_bytes / n_tokens, 4) if n_tokens > 0 else 0.0,
        chars_per_token=round(n_chars / n_tokens, 4) if n_tokens > 0 else 0.0,
    )


# ----------------------------------------------------------------------
# Application Factory
# ----------------------------------------------------------------------
def _resolve_cors_origins(explicit: list[str] | None = None) -> list[str]:
    """Resolve allowed CORS origins from explicit arg, CORS_ORIGINS env var, and defaults."""
    if explicit is not None:
        return explicit
    raw_env = os.getenv("CORS_ORIGINS", "")
    env_origins = [origin.strip() for origin in raw_env.split(",") if origin.strip()]
    if not env_origins:
        return list(DEFAULT_CORS_ORIGINS)
    # Preserve localhost dev origins alongside any configured production origins.
    return list(dict.fromkeys([*DEFAULT_CORS_ORIGINS, *env_origins]))


def create_app(
    model_registry: dict[str, dict[str, str]] | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    registry = MODEL_REGISTRY if model_registry is None else model_registry
    origins = _resolve_cors_origins(cors_origins)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.models = _load_models(registry)
        application.state.tiktoken_enc = tiktoken.get_encoding(TIKTOKEN_ENCODING)
        yield

    application = FastAPI(
        title="BPE Tokenizer Demo API",
        description=(
            "Stateless API for exploring a byte-level BPE tokenizer from scratch "
            "and comparing it against tiktoken (cl100k_base)."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def _get_model_or_404(model_id: str) -> BPETokenizer:
        entry = application.state.models.get(model_id)
        if entry is None:
            available = ", ".join(sorted(application.state.models.keys()))
            raise HTTPException(
                status_code=404,
                detail=f"Unknown or unavailable model {model_id!r}. Available: [{available}]",
            )
        return entry["tokenizer"]

    @application.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            models_loaded=len(application.state.models),
            tiktoken_encoding=TIKTOKEN_ENCODING,
        )

    @application.get("/api/models", response_model=ModelListResponse, tags=["models"])
    def list_models() -> ModelListResponse:
        models: list[ModelInfo] = []
        for model_id, entry in application.state.models.items():
            tok: BPETokenizer = entry["tokenizer"]
            models.append(
                ModelInfo(
                    id=model_id,
                    label=entry["label"],
                    vocab_size=len(tok.vocab) + len(tok.special_tokens),
                    ordinary_vocab_size=len(tok.vocab),
                    merges_count=len(tok.merges),
                    special_tokens=dict(tok.special_tokens),
                )
            )
        return ModelListResponse(models=models)

    @application.post("/api/tokenize", response_model=TokenizeResponse, tags=["tokenize"])
    def tokenize(payload: TokenizeRequest) -> TokenizeResponse:
        tok = _get_model_or_404(payload.model)
        return _tokenize_with_custom(payload.model, tok, payload.text)

    @application.post("/api/compare", response_model=CompareResponse, tags=["tokenize"])
    def compare(payload: TokenizeRequest) -> CompareResponse:
        tok = _get_model_or_404(payload.model)
        custom = _tokenize_with_custom(payload.model, tok, payload.text)
        tik = _tokenize_with_tiktoken(application.state.tiktoken_enc, payload.text)
        ratio = (
            round(custom.token_count / tik.token_count, 4)
            if tik.token_count > 0
            else 0.0
        )
        return CompareResponse(
            text=payload.text,
            byte_count=custom.byte_count,
            char_count=custom.char_count,
            custom=custom,
            tiktoken=tik,
            token_ratio=ratio,
        )

    return application


app = create_app()
