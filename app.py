import json
import hashlib
import logging
import os
import re
import time
import traceback
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from threading import Lock, RLock
from typing import Callable
from urllib.parse import urlparse

import numpy as np
from bson import ObjectId
from flask import Flask, request, jsonify, g
from flask_cors import CORS
from dotenv import load_dotenv

from vector_store import EmbeddingIndex, MetaRepository
from services import (
    DocumentLoader,
    DocumentDownloadError,
    DocumentParseError,
    UploadStore,
    UploadNotFoundError,
    ContentDocumentStore,
    IndexJobConflictError,
    normalize_index_options,
)
from services.company_index import (
    PER_COMPANY_FAISS_ENABLED as _PER_COMPANY_FAISS_ENABLED,
    company_index_path,
    sanitize_company_id,
)
from services.embedding_engine import EmbeddingEngine
from services.error_logger import EmbeddingErrorLogger
from services.mongo_store import MongoStore
from services.fetcher_store import FetcherStore
from services.index_quota import mutate_index_quota
from services.tinnten_server_client import QuotaServiceError
from constants import FeatureFlags
from services.rabbit_publisher import RabbitPublisher
from services.keycloak_service import get_keycloak_service, KeycloakError, KeycloakTokenError
from services.inbound_service_auth import (
    ServiceCallerForbidden,
    authorize_service_claims,
    service_caller_required,
    validate_quota_runtime_config,
)
from init.db import get_database

load_dotenv()

BASE_DIR = os.path.dirname(__file__) or "."
logger = logging.getLogger("tinnten.embedding")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)
embedding_error_logger = EmbeddingErrorLogger(component="api")
_startup_warmup_lock = Lock()
_startup_warmup_done = False


def _path_from_env(*keys, default: str) -> str:
    for key in keys:
        if not key:
            continue
        value = os.getenv(key)
        if value and value.strip():
            return value.strip()
    return default


def _default_meta_path(index_path: str, fallback: str) -> str:
    base_dir = os.path.dirname(index_path) or "."
    return os.path.join(base_dir, fallback)


def _resolve_index_path(raw_path: str | None, default: str, *, base_dir: str = BASE_DIR) -> str:
    """
    Normalize index paths so they consistently resolve relative to the service base dir.
    """
    candidate = (raw_path or "").strip() or default
    candidate = os.path.expanduser(candidate)
    if not os.path.isabs(candidate):
        candidate = os.path.abspath(os.path.join(base_dir, candidate))
    return candidate


CHUNK_INDEX_PATH = _path_from_env(
    "CHUNK_INDEX_PATH",
    "CONTENT_INDEX_PATH",
    "FAISS_INDEX_PATH",
    "INDEX_PATH",
    default="faiss.index",
)
GENERAL_INDEX_PATH = _path_from_env("GENERAL_INDEX_PATH", default="general.index")
GENERAL_META_PATH = _path_from_env("GENERAL_META_PATH", default=_default_meta_path(GENERAL_INDEX_PATH, "general_meta.json"))
CATEGORY_INDEX_PATH = _path_from_env(
    "CATEGORY_INDEX_PATH",
    default=os.path.join(os.path.dirname(GENERAL_INDEX_PATH) or ".", "category.index"),
)
CATEGORY_META_PATH = _path_from_env(
    "CATEGORY_META_PATH",
    default=_default_meta_path(CATEGORY_INDEX_PATH, "category_meta.json"),
)
ATTRIBUTE_INDEX_PATH = _path_from_env(
    "ATTRIBUTE_INDEX_PATH",
    default=os.path.join(os.path.dirname(GENERAL_INDEX_PATH) or ".", "attribute.index"),
)
ATTRIBUTE_META_PATH = _path_from_env(
    "ATTRIBUTE_META_PATH",
    default=_default_meta_path(ATTRIBUTE_INDEX_PATH, "attribute_meta.json"),
)
DEFAULT_CHUNK_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
MODEL_NAME = os.getenv("MODEL_NAME", DEFAULT_CHUNK_MODEL)
CHUNK_MODEL_NAME = os.getenv("CHUNK_MODEL_NAME", DEFAULT_CHUNK_MODEL)
CATEGORY_MODEL_NAME = os.getenv("CATEGORY_MODEL_NAME", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
ATTRIBUTE_MODEL_NAME = os.getenv("ATTRIBUTE_MODEL_NAME", CATEGORY_MODEL_NAME)
CATEGORY_META_DB_NAME = os.getenv("CATEGORY_META_DB_NAME")
CATEGORY_META_COLLECTION = os.getenv("CATEGORY_META_COLLECTION", "category_faiss_metadata")
ATTRIBUTE_META_DB_NAME = os.getenv("ATTRIBUTE_META_DB_NAME")
ATTRIBUTE_META_COLLECTION = os.getenv("ATTRIBUTE_META_COLLECTION", "attribute_faiss_metadata")
DEFAULT_INDEX_CHUNK_SIZE = int(os.getenv("EMBED_CHUNK_SIZE") or 1200)
DEFAULT_INDEX_CHUNK_OVERLAP = int(os.getenv("EMBED_CHUNK_OVERLAP") or 200)
DEFAULT_INDEX_MIN_CHARS = int(os.getenv("EMBED_MIN_CHARS") or 80)
# Tek dokümanın indekslenebilecek en uzun metni. ALT sınır (MIN_CHARS) yıllardır
# vardı, ÜST sınır yoktu: 2026-07-30'da elle.com.tr'nin sonsuz galeri döngüsüne
# düşmüş tek bir sayfası 9.999.918 karakterle geldi (o firmanın normalde en uzun
# sayfası 58K). Chunk'lanması 19 dakika %600 CPU sürdü ve blok boyunca firmanın
# 322MB FAISS index'inin süreçler-arası kilidini tuttuğu için İKİ ingest worker
# da dondu — 16.335 mesajlık kuyruğun tamamı tek sayfa yüzünden durdu.
# Kırpmak reddetmekten iyidir: kaçak sayfaların baş kısmı genelde gerçek içerik,
# kuyruğu tekrar eden çöptür. `metadata.truncatedFrom` ile iz bırakılır.
MAX_INDEX_TEXT_CHARS = int(os.getenv("EMBED_MAX_TEXT_CHARS") or 300000)
DEFAULT_WEBSEARCH_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
WEBSEARCH_MODEL_NAME = os.getenv("WEBSEARCH_MODEL") or os.getenv("CHUNK_MODEL_NAME") or DEFAULT_WEBSEARCH_MODEL
WEBSEARCH_INDEX_PATH = _resolve_index_path(os.getenv("WEBSEARCH_INDEX_PATH"), os.path.join(BASE_DIR, "websearch.index"))
REQUIRE_KEYCLOAK_AUTH = (os.getenv("REQUIRE_KEYCLOAK_AUTH") or "true").strip().lower() not in {"0", "false", "no", "off"}
CONTENT_INDEX_PUBLISH_RETRIES = int(os.getenv("CONTENT_INDEX_PUBLISH_RETRIES") or 3)
CONTENT_INDEX_PUBLISH_RETRY_DELAY_SECONDS = float(os.getenv("CONTENT_INDEX_PUBLISH_RETRY_DELAY_SECONDS") or 2.0)
ALLOW_UNAUTH_CONTENT_INDEX = (os.getenv("ALLOW_UNAUTH_CONTENT_INDEX") or "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "y",
    "on",
}
CONTENT_REMOVE_MODE = (os.getenv("CONTENT_REMOVE_MODE") or "soft").strip().lower()
if CONTENT_REMOVE_MODE not in {"soft", "hard"}:
    CONTENT_REMOVE_MODE = "soft"
INDEX_QUOTA_ENABLED = (os.getenv("INDEX_QUOTA_ENABLED") or "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

# Identical fail-closed validation under gunicorn/wsgi and direct execution.
validate_quota_runtime_config(api_process=True)

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Ana metin, kategori ve attribute için ayrı FAISS + gerekirse farklı modeller
store = EmbeddingIndex(
    model_name=MODEL_NAME,
    index_path=GENERAL_INDEX_PATH,
    meta_path=GENERAL_META_PATH,
)
# [DEVRE DIŞI] Kategori ve attribute FAISS store'ları kaldırıldı.
# Kategoriler ve attribute'lar artık ana DB + ES üzerinden yönetilecek.
category_meta_repo = None
category_store = None
category_lookup_lock = RLock()
category_external_id_index: dict[str, set[int]] = {}
category_slug_index: dict[str, set[int]] = {}
attribute_meta_repo = None
attribute_store = None
upload_store = UploadStore()
document_loader = DocumentLoader()
content_store = ContentDocumentStore()
job_publisher = RabbitPublisher()
chunk_store = MongoStore()

# Website-RAG önizleme görselleri (og:image) için crawl store'a SALT-OKUNUR erişim.
# Lazy + tek-denemelik: init başarısızsa (fetcher DB erişilemez) bir daha denenmez
# ve arama akışı görselsiz sürer. FetcherStore kendi MongoClient'ını
# FETCHER_MONGO_URI/MONGO_URI üzerinden kurar (chunk index DB'sinden ayrı).
_search_fetcher_store = None
_search_fetcher_store_failed = False


def _get_search_fetcher_store():
    global _search_fetcher_store, _search_fetcher_store_failed
    if _search_fetcher_store is not None:
        return _search_fetcher_store
    if _search_fetcher_store_failed:
        return None
    try:
        _search_fetcher_store = FetcherStore()
    except Exception as exc:  # pragma: no cover - env/bağlantı hatası
        _search_fetcher_store_failed = True
        logger.warning("RAG preview images disabled — FetcherStore init failed: %s", exc)
        return None
    return _search_fetcher_store


@lru_cache(maxsize=1)
def get_chunk_engine() -> EmbeddingEngine:
    # Chunk modeli sadece ilgili endpoint'ler ilk kez kullanıldığında yüklenir.
    return EmbeddingEngine(model_name=CHUNK_MODEL_NAME, index_path=CHUNK_INDEX_PATH)


def _get_cached_chunk_engine() -> EmbeddingEngine | None:
    cache_info = get_chunk_engine.cache_info()
    if cache_info.currsize <= 0:
        return None
    return get_chunk_engine()


def _company_chunk_index_path(company_id: str | None) -> str:
    """
    Firma-scope chunk FAISS index yolu. company_id yoksa/boşsa GLOBAL chunk
    index'e düşer (personal/company'siz içerik orada kalır). Per-company index'ler
    global index'in yanında `company/<companyId>.index` olarak tutulur.

    Yol üretimi `services.company_index`'te TEKTİR — ingest worker ve migration
    script'i de aynı fonksiyonu kullanır (bkz. o modülün docstring'i).
    """
    return company_index_path(CHUNK_INDEX_PATH, company_id)


# Per-company FAISS: ARTIK SABİT (True), env'den okunmaz. Tanım
# `services.company_index`'te — ingest worker AYNI sabiti oradan alır, böylece
# iki process'in farklı değer görmesi imkânsız hâle gelir.
#
# GERİ ALMA: env override YOK — geri dönüş kod revert + rebuild ile olur.
# Buna karşılık okuma yolu `PER_COMPANY_FAISS_DUAL_READ` ile korunuyor: firma
# index'i henüz doldurulmamışsa arama global'e düşer, yani migration koşmadan
# deploy edilse bile retrieval kesilmez (bkz. `resolve_search_engines`).
PER_COMPANY_FAISS_ENABLED = _PER_COMPANY_FAISS_ENABLED

# FAZ 5 — hybrid retrieval + opsiyonel reranker (varsayılan KAPALI; açılmadıkça
# davranış birebir korunur). HYBRID_SEARCH_ENABLED açıkken metin sorgularında
# dense (FAISS) + lexical ($text) sonuçları RRF ile birleştirilir. RERANKER_MODEL
# set edilirse (ör. BAAI/bge-reranker-v2-m3) füzyon sonrası cross-encoder rerank.
HYBRID_SEARCH_ENABLED = (os.getenv("HYBRID_SEARCH_ENABLED") or "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
HYBRID_OVERFETCH = max(1, int(os.getenv("HYBRID_OVERFETCH") or 4))
FILTERED_SEARCH_OVERFETCH = max(1, int(os.getenv("FILTERED_SEARCH_OVERFETCH") or 200))
FILTERED_SEARCH_MIN_CANDIDATES = max(
    1, int(os.getenv("FILTERED_SEARCH_MIN_CANDIDATES") or 5000)
)
FILTERED_SEARCH_MAX_CANDIDATES = max(
    FILTERED_SEARCH_MIN_CANDIDATES,
    int(os.getenv("FILTERED_SEARCH_MAX_CANDIDATES") or 5000),
)
RRF_K_CONSTANT = max(1, int(os.getenv("RRF_K_CONSTANT") or 60))
RERANKER_MODEL = (os.getenv("RERANKER_MODEL") or "").strip()
RERANK_TOP_N = max(1, int(os.getenv("RERANK_TOP_N") or 30))


# Her cache'lenmiş engine kendi FAISS index'ini bellekte tutar (üretimde ~195MB).
# Eski 128'lik sınır ~25GB'lik bir tavan demekti ve bayrak açıldığı gün ulaşılabilir
# hale geliyordu. Sınır SAYIya göre, bayta göre değil — kutuya göre ayarlayın.
COMPANY_ENGINE_CACHE_SIZE = max(1, int(os.getenv("COMPANY_ENGINE_CACHE_SIZE") or 16))


@lru_cache(maxsize=COMPANY_ENGINE_CACHE_SIZE)
def _get_company_chunk_engine_cached(company_id: str) -> EmbeddingEngine:
    return EmbeddingEngine(
        model_name=CHUNK_MODEL_NAME, index_path=_company_chunk_index_path(company_id)
    )


def get_company_chunk_engine(company_id: str | None) -> EmbeddingEngine:
    """
    Firma-scope chunk engine (per-company FAISS). İzolasyon YAPISAL: her firma
    yalnız kendi index'inde arar → global paylaşımlı index'in over-fetch /
    kalabalıklaşma sorunu ortadan kalkar. Model paylaşımlı
    (EmbeddingEngine._get_shared_model) olduğundan çok firma OOM yapmaz.
    Bayrak KAPALI veya company_id yoksa GLOBAL chunk engine'e delege eder
    (cache'lenmez — global engine kendi lru_cache'inde; test izolasyonu da korunur).
    """
    cid = str(company_id or "").strip()
    if not cid or not PER_COMPANY_FAISS_ENABLED:
        return get_chunk_engine()
    return _get_company_chunk_engine_cached(cid)


# Dual-read fallback: bayrak geçişini geri alınabilir kılar.
# Bayrak AÇILDIĞINDA migration henüz koşmadıysa firma index'i boştur ve arama
# sessizce {"results": []} + HTTP 200 döner — hata yok, log yok: firma başına TAM
# retrieval kesintisi, çağırana "eşleşme yok" gibi görünür. Fallback bunu kapatır.
# SİMETRİK olması kritik: bayrak KAPALIYKEN de firma index'i fallback olarak
# okunur, böylece yazımlar per-company'ye düştükten sonra yapılan bir geri alma
# da o vektörleri bulur. Geçiş bittiğinde (global_fallback oranı 0 olunca) kapatılır.
PER_COMPANY_FAISS_DUAL_READ = (
    os.getenv("PER_COMPANY_FAISS_DUAL_READ") or "true"
).strip().lower() in {"1", "true", "yes", "on"}

_FALLBACK_LOG_TTL = float(os.getenv("PER_COMPANY_FALLBACK_LOG_TTL") or 300)
_fallback_log_seen: dict[str, float] = {}


def _log_index_fallback(company_id: str | None, scope: str, reason: str, index_path: str) -> None:
    """Firma başına en fazla TTL'de bir logla — tek bozuk firma logu boğmasın."""
    key = f"{company_id}:{scope}:{reason}"
    now = time.time()
    last = _fallback_log_seen.get(key, 0.0)
    if now - last < _FALLBACK_LOG_TTL:
        return
    _fallback_log_seen[key] = now
    app.logger.warning(
        "per_company_index_fallback companyId=%s scope=%s reason=%s index=%s",
        company_id,
        scope,
        reason,
        index_path,
    )


def resolve_search_engines(company_id: str | None) -> list[tuple[str, Callable[[], EmbeddingEngine]]]:
    """
    Arama için sıralı okuma planı: [(scope, engine_factory), ...] — ilk isabet kazanır.

    Factory'ler TEMBELdir: fallback motoru yalnızca gerçekten gerekirse kurulur.
    Aksi halde her sorgu, hiç kullanılmayacak ikinci bir index'i diskten okurdu.

    Birincil motor her iki bayrak durumunda da `get_company_chunk_engine` ile
    çözülür (bayrak kapalıyken zaten global'e delege ediyor) — tek çözüm noktası.

    YALNIZCA okuma yolunda kullanılır. Yazma/silme yolu asla fallback yapmamalı,
    yoksa aynı vektör iki index dosyasına dağılır ve silme muhasebesi bozulur.
    """
    cid = str(company_id or "").strip()
    if not cid:
        return [("global", get_chunk_engine)]

    primary = lambda: get_company_chunk_engine(cid)  # noqa: E731
    if PER_COMPANY_FAISS_ENABLED:
        plan: list[tuple[str, Callable[[], EmbeddingEngine]]] = [("company", primary)]
        if PER_COMPANY_FAISS_DUAL_READ:
            plan.append(("global_fallback", get_chunk_engine))
    else:
        plan = [("global", primary)]
        if PER_COMPANY_FAISS_DUAL_READ:
            plan.append(("company_fallback", lambda: _get_company_chunk_engine_cached(cid)))
    return plan


def warmup_embedding_models() -> None:
    """
    Eagerly initialise API-facing embedding models during worker boot so the first
    request does not block on model download/loading.
    """
    global _startup_warmup_done
    if _startup_warmup_done:
        return
    with _startup_warmup_lock:
        if _startup_warmup_done:
            return

        started_at = time.time()
        logger.info("Startup model warmup started.")
        warmup_steps = (
            ("general_store", store.warmup_model),
            # [DEVRE DIŞI] category_store ve attribute_store kaldırıldı
            ("chunk_engine", get_chunk_engine),
        )
        for name, loader in warmup_steps:
            step_started_at = time.time()
            logger.info("Warmup loading %s...", name)
            loader()
            logger.info("Warmup finished %s in %.2fs", name, time.time() - step_started_at)

        # Reranker'ı boot'ta yükle (RERANKER_MODEL set ise). İlk sorgu, ~2GB
        # cross-encoder'ın indirme/yükleme cezasını ödemesin. `_get_reranker`
        # başarısızlığı YUTAR (servis healthy kalır, arama güvenli düşer); sonuç
        # `_reranker_status()` ile /config'te görünür → sessiz degrade değil.
        # RERANKER_MODEL boşsa _get_reranker anında None döner (no-op).
        if RERANKER_MODEL:
            step_started_at = time.time()
            logger.info("Warmup loading reranker (%s)...", RERANKER_MODEL)
            reranker = _get_reranker()
            if reranker is not None:
                logger.info("Warmup finished reranker in %.2fs", time.time() - step_started_at)
            else:
                logger.warning(
                    "Reranker warmup FAILED (%s); search will run without rerank. "
                    "See GET /api/v10/config -> reranker_load_error",
                    _RERANKER_LOAD_ERROR or "unknown",
                )

        _startup_warmup_done = True
        logger.info("Startup model warmup completed in %.2fs", time.time() - started_at)


@lru_cache(maxsize=4)
def _get_websearch_engine(model_name: str, index_path: str) -> EmbeddingEngine:
    return EmbeddingEngine(model_name=model_name, index_path=index_path)


def _should_require_auth() -> bool:
    if not REQUIRE_KEYCLOAK_AUTH:
        return False
    if request.method == "OPTIONS":
        return False
    if request.method == "GET":
        if request.path in {"/", "/healthz"}:
            return False
        category_paths = (
            "/api/v10/categories",
            "/categories",
            "/embedding/categories",
        )
        if any(
            request.path == base or request.path.startswith(f"{base}/")
            for base in category_paths
        ):
            return False
    if ALLOW_UNAUTH_CONTENT_INDEX and request.path in {
        "/api/v10/content/index",
        "/api/v10/content/index/fetcher",
        "/api/v10/content/index/fetcher/pages",
    }:
        return False
    return True


@app.before_request
def enforce_keycloak_auth():
    if not _should_require_auth():
        return None
    try:
        token_info = get_keycloak_service().validate_bearer_header(request.headers.get("Authorization"))
        if service_caller_required():
            authorize_service_claims(token_info)
        g.token_info = token_info
    except ServiceCallerForbidden as exc:
        return jsonify({"error": "forbidden_service_client", "reason": str(exc)}), 403
    except KeycloakTokenError as exc:
        return jsonify({"error": "unauthorized", "reason": str(exc)}), 401
    except KeycloakError as exc:
        return jsonify({"error": "keycloak_error", "reason": str(exc)}), 503
    return None


def _get_payload_value(data: dict, *keys: str):
    if not isinstance(data, dict):
        return None
    for key in keys:
        if key in data:
            return data[key]
    lowered = {k.lower(): v for k, v in data.items() if isinstance(k, str)}
    for key in keys:
        lowered_key = key.lower()
        if lowered_key in lowered:
            return lowered[lowered_key]
        stripped = lowered_key.replace("_", "")
        if stripped in lowered:
            return lowered[stripped]
    return None


def _summarize_payload(payload: dict | None) -> dict:
    if not isinstance(payload, dict):
        return {}
    summary = {}
    for key in (
        "type",
        "target",
        "id",
        "external_id",
        "companyId",
        "company_id",
        "companyid",
        "categoryId",
        "category_id",
        "attributeId",
        "attribute_id",
        "documentId",
        "document_id",
        "doc_id",
        "jobId",
        "job_id",
        "uploadId",
        "upload_id",
        "trigger",
        "domain",
    ):
        value = payload.get(key)
        if value is None:
            continue
        if isinstance(value, (dict, list)):
            summary[key] = type(value).__name__
        else:
            summary[key] = str(value)
    return summary


def _request_log_context() -> dict:
    request_id = request.headers.get("X-Request-Id") or request.headers.get("x-request-id")
    remote_addr = request.headers.get("X-Forwarded-For") or request.remote_addr
    context = {
        "path": request.path,
        "method": request.method,
    }
    if request_id:
        context["requestId"] = request_id
    if remote_addr:
        context["remoteAddr"] = str(remote_addr)
    return context


def _log_api_error(
    event: str,
    *,
    exc: Exception | None = None,
    status: int | None = None,
    context: dict | None = None,
) -> None:
    payload = {
        "event": str(event or "api_error"),
    }
    if status is not None:
        payload["status"] = int(status)
    merged_context = dict(context or {})
    try:
        merged_context["request"] = _request_log_context()
    except Exception:
        pass
    if merged_context:
        payload["context"] = merged_context

    if exc is not None:
        payload["error"] = str(exc)
        payload["exceptionType"] = type(exc).__name__
        payload["traceback"] = traceback.format_exc()
        logger.exception("Embedding API error (%s): %s", payload["event"], exc)
    else:
        logger.error("Embedding API error (%s)", payload["event"])

    try:
        embedding_error_logger.append(payload)
    except Exception as log_exc:  # noqa: BLE001
        logger.warning("Failed to persist embedding error log (%s): %s", payload["event"], log_exc)


def _normalize_domain_value(raw_value) -> str:
    raw = str(raw_value or "").strip()
    if not raw:
        return ""
    candidate = raw
    parsed = urlparse(candidate if "://" in candidate else f"https://{candidate}")
    host = (parsed.netloc or parsed.path or "").strip().lower()
    if not host:
        return ""
    if "@" in host:
        host = host.rsplit("@", 1)[-1]
    if ":" in host:
        host = host.split(":", 1)[0]
    return host.strip(".")


def _normalize_page_url_value(raw_value) -> str:
    raw = str(raw_value or "").strip()
    if not raw:
        return ""
    if "#" in raw:
        raw = raw.split("#", 1)[0].strip()
    parsed = urlparse(raw)
    if parsed.scheme and parsed.netloc:
        scheme = parsed.scheme.lower()
        netloc = parsed.netloc.lower()
        path = parsed.path or "/"
        out = f"{scheme}://{netloc}{path}"
        if parsed.query:
            out = f"{out}?{parsed.query}"
        return out
    return raw


def _extract_page_urls(raw_value) -> list[str]:
    values = raw_value
    if values is None:
        return []
    if isinstance(values, str):
        maybe_json = values.strip()
        if not maybe_json:
            return []
        if maybe_json.startswith("["):
            try:
                values = json.loads(maybe_json)
            except Exception:
                values = [maybe_json]
        else:
            values = [part.strip() for part in maybe_json.split(",") if part.strip()]
    elif isinstance(values, dict):
        values = [values]
    elif not isinstance(values, list):
        return []

    normalized: list[str] = []
    seen: set[str] = set()
    for item in values:
        if isinstance(item, dict):
            raw_url = (
                item.get("url")
                or item.get("href")
                or item.get("link")
                or item.get("pageUrl")
                or item.get("page_url")
            )
        else:
            raw_url = item
        normalized_url = _normalize_page_url_value(raw_url)
        if not normalized_url:
            continue
        if normalized_url in seen:
            continue
        seen.add(normalized_url)
        normalized.append(normalized_url)
    return normalized


def _parse_int(value, default: int, minimum: int | None = None) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None and parsed < minimum:
        return minimum
    return parsed


def _coerce_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _is_invalid_object_placeholder(value) -> bool:
    raw = str(value or "").strip()
    if not raw:
        return True
    normalized = raw.lower()
    return raw == "[object Object]" or normalized == "object-object"


def _extract_display_text(value, visited: set[int] | None = None) -> str:
    if value is None:
        return ""

    if isinstance(value, (str, int, float, bool)):
        normalized = str(value).strip()
        return "" if _is_invalid_object_placeholder(normalized) else normalized

    if visited is None:
        visited = set()

    value_id = id(value)
    if value_id in visited:
        return ""
    visited.add(value_id)

    if isinstance(value, (list, tuple, set)):
        for item in value:
            normalized = _extract_display_text(item, visited)
            if normalized:
                return normalized
        return ""

    if isinstance(value, dict):
        preferred_keys = (
            "tr",
            "TR",
            "name",
            "text",
            "title",
            "label",
            "value",
            "displayName",
            "display",
            "slug",
            "en",
            "EN",
        )
        for key in preferred_keys:
            if key not in value:
                continue
            normalized = _extract_display_text(value.get(key), visited)
            if normalized:
                return normalized

        nested_keys = ("metadata", "translation", "translations", "item")
        for key in nested_keys:
            nested = value.get(key)
            normalized = _extract_display_text(nested, visited)
            if normalized:
                return normalized

        for nested in value.values():
            normalized = _extract_display_text(nested, visited)
            if normalized:
                return normalized
        return ""

    normalized = str(value).strip()
    return "" if _is_invalid_object_placeholder(normalized) else normalized


def _normalize_slug(value) -> str:
    raw = _extract_display_text(value).lower()
    if not raw:
        return ""
    slug = re.sub(r"[^a-z0-9\s-]", "", raw)
    slug = re.sub(r"\s+", "-", slug)
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug


def _resolve_slug_from_category_entry(entry: dict | None) -> str:
    if not entry:
        return ""
    metadata = entry.get("metadata") or {}
    direct = _normalize_slug(entry.get("slug") or metadata.get("slug"))
    if direct:
        return direct
    return _normalize_slug(entry.get("text"))


def _category_entry_matches_slug(entry: dict | None, slug: str) -> bool:
    normalized_slug = _normalize_slug(slug)
    if not normalized_slug:
        return False
    return _resolve_slug_from_category_entry(entry) == normalized_slug


def _category_lookup_entry_id(entry: dict | None) -> int | None:
    if not isinstance(entry, dict):
        return None
    raw_id = entry.get("id") or entry.get("_id") or entry.get("faiss_id")
    try:
        return int(raw_id)
    except (TypeError, ValueError):
        return None


def _category_lookup_register(index: dict[str, set[int]], key: str | None, faiss_id: int) -> None:
    normalized = str(key or "").strip()
    if not normalized:
        return
    index.setdefault(normalized, set()).add(int(faiss_id))


def _category_lookup_remove(faiss_id: int) -> None:
    with category_lookup_lock:
        for index in (category_external_id_index, category_slug_index):
            empty_keys = []
            for key, ids in index.items():
                ids.discard(int(faiss_id))
                if not ids:
                    empty_keys.append(key)
            for key in empty_keys:
                index.pop(key, None)


def _register_category_lookup_entry(entry: dict | None) -> None:
    faiss_id = _category_lookup_entry_id(entry)
    if faiss_id is None or not isinstance(entry, dict):
        return
    _category_lookup_remove(faiss_id)
    with category_lookup_lock:
        _category_lookup_register(
            category_external_id_index,
            entry.get("external_id") or entry.get("categoryId") or entry.get("externalId"),
            faiss_id,
        )
        _category_lookup_register(
            category_slug_index,
            _resolve_slug_from_category_entry(entry),
            faiss_id,
        )


def _rebuild_category_lookup_indexes() -> None:
    # [DEVRE DIŞI] category_store kaldırıldı
    if category_store is None:
        return
    external_index: dict[str, set[int]] = {}
    slug_index: dict[str, set[int]] = {}
    _, items = category_store.list_entries(offset=0, limit=None, simple_filter=None)
    for item in items:
        faiss_id = _category_lookup_entry_id(item)
        if faiss_id is None:
            continue
        _category_lookup_register(
            external_index,
            item.get("external_id") or item.get("categoryId") or item.get("externalId"),
            faiss_id,
        )
        _category_lookup_register(slug_index, _resolve_slug_from_category_entry(item), faiss_id)

    with category_lookup_lock:
        global category_external_id_index, category_slug_index
        category_external_id_index = external_index
        category_slug_index = slug_index


def _category_ids_from_index(index: dict[str, set[int]], key: str) -> list[int]:
    normalized = str(key or "").strip()
    if not normalized:
        return []
    with category_lookup_lock:
        ids = index.get(normalized, set())
        return sorted(int(fid) for fid in ids)


def _category_entries_match_filter(entry: dict, filter_arg: dict | None) -> bool:
    if not filter_arg:
        return True

    metadata = entry.get("metadata") or {}
    for key, value in filter_arg.items():
        if key in {"external_id", "externalId"}:
            if str(entry.get("external_id") or "").strip() != str(value).strip():
                return False
            continue
        if key in {"companyId", "company_id", "companyid"}:
            if str(entry.get("companyId") or "").strip() != str(value).strip():
                return False
            continue
        if key in {"parentId", "parent_id", "parentid"}:
            if str(metadata.get("parentId") or "").strip() != str(value).strip():
                return False
            continue
        if key == "slug":
            if _resolve_slug_from_category_entry(entry) != _normalize_slug(value):
                return False
            continue
        if key.startswith("metadata."):
            sub_key = key.split(".", 1)[1]
            current = metadata.get(sub_key)
            if sub_key in {"companyId", "company_id", "companyid"}:
                current = entry.get("companyId") or current
            elif sub_key in {"parentId", "parent_id", "parentid"}:
                current = metadata.get("parentId")
            if str(current) != str(value):
                return False
            continue
        current = entry.get(key)
        if current is None:
            current = metadata.get(key)
        if current is None and str(value).strip():
            return False
        if current is not None and str(current) != str(value):
            return False
    return True


_rebuild_category_lookup_indexes()


def _parse_filter_arg(raw_value):
    if raw_value is None:
        return None
    if isinstance(raw_value, dict):
        return raw_value
    if isinstance(raw_value, str):
        if not raw_value.strip():
            return None
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError:
            return "__invalid__"
        return parsed
    return None


def _should_use_external_id():
    by = (request.args.get("by") or "").strip().lower()
    if by in {"external_id", "externalid", "external"}:
        return True
    if "external_id" in request.args or "externalId" in request.args:
        return True
    return False


def _should_include_category_attributes() -> bool:
    raw_value = request.args.get("includeAttributes")
    if raw_value is None:
        raw_value = request.args.get("include_attributes")
    if raw_value is None:
        raw_value = request.args.get("brief")
        if raw_value is not None:
            return str(raw_value).strip().lower() in {"0", "false", "no", "off"}
        return True
    normalized = str(raw_value).strip().lower()
    if normalized in {"0", "false", "no", "off"}:
        return False
    if normalized in {"1", "true", "yes", "on"}:
        return True
    return True


def _resolve_ids_for_identifier(target_store, identifier: str, use_external: bool):
    if use_external or not str(identifier).isdigit():
        ids = target_store.find_ids_by_external_id(str(identifier))
        return ids, "external_id"
    return [int(identifier)], "id"


def _find_category_ids_by_slug(slug: str) -> list[int]:
    normalized_slug = _normalize_slug(slug)
    if not normalized_slug:
        return []
    return _category_ids_from_index(category_slug_index, normalized_slug)


def _resolve_category_ids_for_identifier(identifier: str, use_external: bool):
    normalized_identifier = str(identifier or "").strip()
    if not normalized_identifier:
        return [], "external_id"

    if use_external or not normalized_identifier.isdigit():
        ids = _category_ids_from_index(category_external_id_index, normalized_identifier)
        if ids:
            return ids, "external_id"
        return _find_category_ids_by_slug(normalized_identifier), "slug"

    return [int(normalized_identifier)], "id"


def _safe_object_id(value):
    try:
        return ObjectId(str(value))
    except Exception:
        return None


def _validate_company_user(company_id: str | None, user_id: str | None):
    if not company_id:
        # companyId opsiyonel — personal kullanıcılar için
        return True, None
    if not user_id:
        return False, "userId is required"

    db = get_database()
    companies = db["companies"]

    company_filters = [{"companyId": str(company_id)}, {"companyid": str(company_id)}, {"id": str(company_id)}]
    oid = _safe_object_id(company_id)
    if oid:
        company_filters.append({"_id": oid})

    query = {
        "$and": [
            {"$or": company_filters},
            {"active": True},
            {"adminActive": True},
        ]
    }
    company = companies.find_one(query, {"_id": 1, "userId": 1, "user_id": 1, "userid": 1, "active": 1, "adminActive": 1})
    if not company:
        return False, "company_not_found_or_inactive"

    company_user = company.get("userId") or company.get("user_id") or company.get("userid")
    if company_user is None:
        return False, "company_user_missing"

    def _match(a, b):
        a_oid = _safe_object_id(a)
        b_oid = _safe_object_id(b)
        if a_oid and b_oid:
            return a_oid == b_oid
        return str(a) == str(b)

    if not _match(company_user, user_id):
        return False, "user_mismatch"

    return True, None


def _normalize_category_payload(payload: dict) -> dict:
    meta_payload = payload.get("metadata") or {}
    if meta_payload and not isinstance(meta_payload, dict):
        raise ValueError("metadata must be an object")

    meta_payload = dict(meta_payload)
    for key in ("companyId", "company_id", "companyid"):
        meta_payload.pop(key, None)

    parent_id = payload.get("parentId") or payload.get("parent_id") or payload.get("parent")
    if parent_id is not None:
        meta_payload["parentId"] = str(parent_id)

    resolved_text = _extract_display_text(
        payload.get("text")
        or payload.get("name")
        or payload.get("title")
        or payload.get("label")
        or meta_payload.get("label")
        or meta_payload.get("name")
        or meta_payload.get("text")
    )
    if not resolved_text:
        raise ValueError("category text must be a non-empty string")

    payload["text"] = resolved_text
    payload["name"] = _extract_display_text(payload.get("name")) or resolved_text
    payload["title"] = _extract_display_text(payload.get("title")) or payload["name"]
    meta_payload["label"] = _extract_display_text(payload.get("label") or meta_payload.get("label")) or payload["name"]

    description = _extract_display_text(
        payload.get("description")
        or payload.get("desc")
        or meta_payload.get("description")
    )
    if description:
        meta_payload["description"] = description
    else:
        meta_payload.pop("description", None)

    slug = payload.get("slug") or meta_payload.get("slug") or resolved_text
    normalized_slug = _normalize_slug(slug)
    if normalized_slug:
        payload["slug"] = normalized_slug
        meta_payload["slug"] = normalized_slug
    else:
        payload.pop("slug", None)
        meta_payload.pop("slug", None)

    if "isSystem" in payload:
        meta_payload["isSystem"] = _coerce_bool(payload.get("isSystem"), False)
    elif "is_system" in payload:
        meta_payload["isSystem"] = _coerce_bool(payload.get("is_system"), False)

    company_id = payload.get("companyId") or payload.get("company_id") or payload.get("companyid")
    if company_id is not None:
        payload["companyId"] = str(company_id)

    payload["metadata"] = meta_payload
    return payload


def _map_category_entry_basic(entry: dict | None) -> dict | None:
    if not entry:
        return None
    metadata = dict(entry.get("metadata") or {})
    external_id = entry.get("external_id")
    fallback_id = str(external_id or "").strip() or None
    text_value = _extract_display_text(
        entry.get("text")
        or entry.get("name")
        or entry.get("title")
        or metadata.get("text")
        or metadata.get("name")
        or metadata.get("label")
    ) or fallback_id
    name_value = _extract_display_text(
        entry.get("name")
        or entry.get("title")
        or metadata.get("name")
        or metadata.get("label")
        or text_value
    ) or text_value
    label_value = _extract_display_text(entry.get("label") or metadata.get("label")) or name_value
    slug = _resolve_slug_from_category_entry(entry)
    if slug:
        metadata["slug"] = slug
    elif fallback_id:
        slug = _normalize_slug(fallback_id)
    out = {
        "categoryId": external_id,
        "id": external_id,
        "externalId": external_id,
        "text": text_value,
        "name": name_value,
        "title": name_value,
        "label": label_value,
        "companyId": entry.get("companyId"),
        "description": metadata.get("description"),
        "metadata": metadata,
    }
    if slug:
        out["slug"] = slug
    if entry.get("score") is not None:
        out["score"] = entry.get("score")
    return out


def _get_category_by_external_id(external_id: str | None):
    if not external_id:
        return None
    ids = _category_ids_from_index(category_external_id_index, str(external_id))
    for cid in ids:
        entry = category_store.get_entry(cid)
        if entry:
            return entry
    return None


@lru_cache(maxsize=4096)
def _get_category_brief_by_external_id(external_id: str) -> dict | None:
    entry = _get_category_by_external_id(external_id)
    return _map_category_entry_basic(entry) if entry else None


def _clear_category_lookup_cache():
    _get_category_brief_by_external_id.cache_clear()


def _build_category_parent_chain(entry: dict | None) -> list[dict]:
    parents: list[dict] = []
    if not entry:
        return parents
    seen: set[str] = set()
    parent_id = (entry.get("metadata") or {}).get("parentId")
    while parent_id:
        if parent_id in seen:
            break
        seen.add(parent_id)
        parent_entry = _get_category_by_external_id(parent_id)
        mapped = _map_category_entry_basic(parent_entry)
        if not mapped:
            break
        parents.append(mapped)
        parent_id = (parent_entry.get("metadata") or {}).get("parentId")
    # reverse to have root-first ordering
    parents.reverse()
    return parents


def _map_category_entry(entry: dict | None, include_parents: bool = True, include_attributes: bool = False) -> dict | None:
    base = _map_category_entry_basic(entry)
    if not base:
        return None

    if include_parents:
        parents = _build_category_parent_chain(entry)
        if parents:
            base["parents"] = parents
        path_parts = [p.get("text") for p in (parents or []) if p.get("text")]
        if base.get("text"):
            path_parts.append(base.get("text"))
        if path_parts:
            base["path"] = path_parts
        if len(path_parts) > 1:
            base["parentPath"] = ".".join(path_parts[:-1])

    if include_attributes:
        base["attributes"] = _fetch_attributes_for_category(base.get("categoryId"), base.get("companyId"), entry)

    return base


def _fetch_attributes_for_category(category_external_id: str | None, company_id: str | None, entry: dict | None = None):
    """
    Fetch attributes for a category, including attributes from all parent categories.
    Returns combined list: parent attributes first (root -> descendants), then current category's attributes.
    """
    if not category_external_id:
        return []
    
    # Collect all category IDs to fetch attributes for (parents + current)
    category_ids = []
    
    # If entry is provided, use parent chain
    if entry:
        parents = _build_category_parent_chain(entry)
        for parent in parents:
            parent_id = parent.get("categoryId")
            if parent_id:
                category_ids.append(str(parent_id))
    
    # Add current category at the end
    category_ids.append(str(category_external_id))
    
    # Remove duplicates while preserving order
    seen = set()
    unique_category_ids = []
    for cid in category_ids:
        if cid not in seen:
            seen.add(cid)
            unique_category_ids.append(cid)
    
    # Fetch attributes for all categories
    all_attributes = []
    seen_attribute_codes = set()
    
    for cat_id in unique_category_ids:
        filt = {"metadata.categoryId": str(cat_id)}
        if company_id:
            filt["companyId"] = str(company_id)
        total, items = attribute_store.list_entries(limit=None, simple_filter=filt)
        for item in items:
            mapped = _map_attribute_entry(item)
            if mapped:
                # Use code as unique identifier to avoid duplicates
                code = mapped.get("code") or mapped.get("text")
                if code and code not in seen_attribute_codes:
                    seen_attribute_codes.add(code)
                    all_attributes.append(mapped)
    
    return all_attributes



def _normalize_attribute_payload(payload: dict) -> dict:
    meta_payload = payload.get("metadata") or {}
    if meta_payload and not isinstance(meta_payload, dict):
        raise ValueError("metadata must be an object")

    meta_payload = dict(meta_payload)
    for key in ("companyId", "company_id", "companyid"):
        meta_payload.pop(key, None)

    category_id = payload.get("categoryId") or payload.get("category_id") or payload.get("category")
    if category_id is not None:
        meta_payload["categoryId"] = str(category_id)

    if "isSystem" in payload:
        meta_payload["isSystem"] = _coerce_bool(payload.get("isSystem"), False)
    elif "is_system" in payload:
        meta_payload["isSystem"] = _coerce_bool(payload.get("is_system"), False)

    company_id = payload.get("companyId") or payload.get("company_id") or payload.get("companyid")
    if company_id is not None:
        payload["companyId"] = str(company_id)

    payload["metadata"] = meta_payload
    return payload


def _map_attribute_entry(entry: dict | None) -> dict | None:
    if not entry:
        return None
    metadata = dict(entry.get("metadata") or {})
    external_id = entry.get("external_id")
    text_value = entry.get("text")
    name_value = (
        entry.get("name")
        or entry.get("title")
        or metadata.get("name")
        or metadata.get("label")
        or text_value
    )
    category_id = (
        metadata.get("categoryId")
        or metadata.get("category_id")
        or metadata.get("category")
    )
    category_id = str(category_id) if category_id is not None else None
    category_name = metadata.get("categoryName") or metadata.get("category_name")
    category_slug = metadata.get("categorySlug") or metadata.get("category_slug")

    category_ref = None
    if category_id:
        mapped_category = _get_category_brief_by_external_id(category_id)
        if mapped_category:
            category_name = category_name or mapped_category.get("name") or mapped_category.get("text")
            category_slug = category_slug or mapped_category.get("slug")
            category_ref = {
                "categoryId": mapped_category.get("categoryId"),
                "id": mapped_category.get("id"),
                "name": mapped_category.get("name") or mapped_category.get("text"),
                "text": mapped_category.get("text"),
                "slug": mapped_category.get("slug"),
            }

    out = {
        "attributeId": external_id,
        "id": external_id,
        "externalId": external_id,
        "text": text_value,
        "name": name_value,
        "title": name_value,
        "label": metadata.get("label") or name_value,
        "companyId": entry.get("companyId"),
        "categoryId": category_id,
        "categoryName": category_name,
        "categorySlug": category_slug,
        "category": category_ref,
        "metadata": metadata,
    }
    if entry.get("score") is not None:
        out["score"] = entry.get("score")
    return out


def _map_category_upsert_result(out: dict | None) -> dict:
    out = out or {}
    _clear_category_lookup_cache()
    faiss_id = out.get("id")
    if faiss_id is not None:
        try:
            entry = category_store.get_entry(int(faiss_id))
            mapped = _map_category_entry(entry, include_parents=False, include_attributes=False)
            if mapped:
                _register_category_lookup_entry(entry)
                return mapped
        except Exception:
            pass

    external_id = out.get("external_id")
    return {
        "categoryId": external_id,
        "id": external_id,
        "externalId": external_id,
        "name": None,
        "text": None,
    }


def _map_attribute_upsert_result(out: dict | None) -> dict:
    out = out or {}
    faiss_id = out.get("id")
    if faiss_id is not None:
        try:
            entry = attribute_store.get_entry(int(faiss_id))
            mapped = _map_attribute_entry(entry)
            if mapped:
                return mapped
        except Exception:
            pass

    external_id = out.get("external_id")
    return {
        "attributeId": external_id,
        "id": external_id,
        "externalId": external_id,
        "name": None,
        "text": None,
    }


def _resolve_upload_s3_location(upload_doc, file_doc):
    bucket_default = os.getenv("AWS_S3_BUCKET")
    candidates = []
    if isinstance(upload_doc, dict):
        candidates.append(upload_doc.get("file") or {})
        candidates.append(upload_doc.get("data") or {})
    if isinstance(file_doc, dict):
        candidates.append(file_doc)

    name_sources = []
    if isinstance(file_doc, dict):
        name_sources.append(file_doc)
    if isinstance(upload_doc, dict):
        name_sources.append(upload_doc)
        name_sources.extend(
            blob
            for blob in (upload_doc.get("file"), upload_doc.get("data"))
            if isinstance(blob, dict)
        )
    filename_candidates = []
    for blob in name_sources:
        for field in ("originalname", "originalName", "fileName", "filename", "name"):
            value = str(blob.get(field) or "").strip()
            if value and value not in filename_candidates:
                filename_candidates.append(value)
    preferred_filename = next(
        (value for value in filename_candidates if os.path.splitext(value)[1]),
        filename_candidates[0] if filename_candidates else "",
    )

    for blob in candidates:
        if not isinstance(blob, dict):
            continue
        bucket = (
            blob.get("bucket")
            or blob.get("Bucket")
            or blob.get("bucket_name")
            or bucket_default
        )
        key = blob.get("key") or blob.get("Key") or blob.get("path") or blob.get("s3Key")
        if key:
            filename = preferred_filename or os.path.basename(key)
            return bucket, key, filename

    if not bucket_default:
        raise RuntimeError("Unable to determine S3 bucket and AWS_S3_BUCKET is not set.")
    raise RuntimeError("Unable to resolve S3 object key for upload.")


def _vector_upsert_response(
    target_store,
    label: str = "upsert",
    payload: dict | None = None,
    transform=None,
):
    request_payload = payload if isinstance(payload, dict) else None
    try:
        payload = request_payload if request_payload is not None else (request.get_json() or {})
        request_payload = payload if isinstance(payload, dict) else request_payload
        text = payload.get("text")
        vector = payload.get("vector")
        external_id = payload.get("external_id")
        metadata = payload.get("metadata") or {}
        if metadata and not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        company_id = payload.get("companyId") or payload.get("company_id") or payload.get("companyid")
        metadata = dict(metadata or {})
        int_id = payload.get("id")
        out = target_store.upsert_vector(text, vector, external_id, metadata, int_id, company_id)
        if transform:
            out = transform(out)
        return jsonify(out)
    except Exception as exc:  # noqa: BLE001
        _log_api_error(
            "vector_upsert_failed",
            exc=exc,
            status=400,
            context={"label": label, "payload": _summarize_payload(request_payload)},
        )
        return jsonify({"error": f"{label} failed: {exc}"}), 400


def _vector_search_response(target_store, label: str = "search", payload: dict | None = None, transform=None):
    request_payload = payload if isinstance(payload, dict) else None
    try:
        payload = request_payload if request_payload is not None else (request.get_json() or {})
        request_payload = payload if isinstance(payload, dict) else request_payload
        text = payload.get("text")
        vector = payload.get("vector")
        k = int(payload.get("k") or 5)
        filt = payload.get("filter") or {}
        results = target_store.search(text, vector, k, filt)
        if transform:
            transformed = []
            for item in results:
                mapped = transform(item)
                if mapped:
                    transformed.append(mapped)
            results = transformed
        # Include multiple keys for backward compatibility with clients
        # that expect either `results`, `items`, raw list-like wrappers, or `data`.
        return jsonify({"results": results, "items": results, "data": results})
    except Exception as exc:  # noqa: BLE001
        _log_api_error(
            "vector_search_failed",
            exc=exc,
            status=400,
            context={"label": label, "payload": _summarize_payload(request_payload)},
        )
        return jsonify({"error": f"{label} failed: {exc}"}), 400


def _chunk_company_id(chunk: dict) -> str | None:
    """
    Chunk'ın firma kimliği İKİ yerde olabilir: ana ingest yolu üst seviye
    `company_id` yazar, pre-embed (`_process_embedded_chunks`) ve legacy yollar
    yalnızca `metadata.companyId` bırakır. Yalnız birine bakmak, o yollarla
    yazılmış chunk'ları HER firma filtreli aramada görünmez kılar.
    """
    top = chunk.get("company_id")
    if top:
        return str(top)
    meta = chunk.get("metadata") or {}
    val = meta.get("companyId") or meta.get("company_id")
    return str(val) if val else None


_COMPANY_FILTER_KEYS = (
    "company_id",
    "companyId",
    "companyid",
    "metadata.companyId",
    "metadata.company_id",
)


def _company_id_from_filters(filters: dict | None) -> str | None:
    """
    Arama filtresinden ROUTING için firma kimliğini çıkarır.

    `metadata.companyId` formunu da kabul etmek ZORUNLU: `_passes_chunk_filters`
    ve `MongoStore._translate_chunk_filters` bu formu zaten anlıyor, ama routing
    yalnız top-level anahtarlara bakıyordu. Aradaki boşluk sessizdi — bu formu
    gönderen çağıran firma index'i yerine global'i sorgular, hata almaz, sadece
    0 sonuç görür.

    Değer tek bir string'e indirgenemiyorsa (çok firmalı `$in`, dict, liste)
    None döner: o durumda tek bir firma index'ine yönlendirmek YANLIŞ olurdu,
    global + dual-read yolu doğru cevabı verir.
    """
    for key in _COMPANY_FILTER_KEYS:
        if key not in (filters or {}):
            continue
        val = (filters or {})[key]
        if isinstance(val, dict):
            candidates = val.get("$in")
            # Tek elemanlı $in yönlendirilebilir; çoklu olan yönlendirilemez.
            if isinstance(candidates, (list, tuple)) and len(candidates) == 1:
                val = candidates[0]
            else:
                return None
        if isinstance(val, (list, tuple)):
            if len(val) != 1:
                return None
            val = val[0]
        if isinstance(val, (str, int)):
            text = str(val).strip()
            if text:
                return text
    return None


def _passes_chunk_filters(chunk: dict, filters: dict) -> bool:
    for key, val in (filters or {}).items():
        if key in ("company_id", "companyId", "companyid"):
            chunk_val = _chunk_company_id(chunk)
        elif key.startswith("metadata."):
            sub = key.split(".", 1)[1]
            chunk_val = (chunk.get("metadata") or {}).get(sub)
        else:
            chunk_val = chunk.get(key)

        if isinstance(val, dict) and "$in" in val:
            if chunk_val not in val["$in"]:
                return False
        else:
            if chunk_val != val:
                return False
    return True


def _reconstruct_from_chunks(chunks: list[dict]) -> str:
    """
    Rebuild text from overlapping chunks using their char_start offsets.
    Pads gaps with spaces; trims overlapping prefix from each subsequent chunk.
    """
    if not chunks:
        return ""
    ordered = sorted(
        chunks,
        key=lambda c: (
            int(c.get("char_start") or c.get("chunk_index") or 0),
            int(c.get("chunk_index") or 0),
        ),
    )
    buffer: list[str] = []
    current_len = 0
    for chunk in ordered:
        raw_text = chunk.get("body_text") if chunk.get("body_text") is not None else chunk.get("text") or ""
        prefix_chars = 0 if chunk.get("body_text") is not None else int(chunk.get("context_prefix_chars") or 0)
        text = raw_text[prefix_chars:]
        start = int(chunk.get("char_start") or current_len)
        if start > current_len:
            buffer.append(" " * (start - current_len))
            current_len += start - current_len
        overlap = current_len - start
        if overlap < len(text):
            buffer.append(text[overlap:])
            current_len += len(text) - overlap
    return "".join(buffer)


def _serialize_chunk_document(doc: dict) -> dict:
    out = {k: v for k, v in doc.items() if k != "_id"}
    for key in ("created_at", "updated_at"):
        value = out.get(key)
        if hasattr(value, "isoformat"):
            out[key] = value.isoformat()
    return out


def _serialize_chunk_entry(chunk: dict) -> dict:
    out = {k: v for k, v in chunk.items() if k != "_id"}
    value = out.get("created_at")
    if hasattr(value, "isoformat"):
        out["created_at"] = value.isoformat()
    return out


def _assemble_chunk_result(
    chunk: dict | None,
    faiss_id: int,
    score: float,
    filters: dict,
    radius: int,
    doc_status_map: dict,
    doc_chunk_cache: dict,
) -> dict | None:
    """
    Tek bir chunk'ı arama sonucuna dönüştürür: doküman durumu (disabled/removed)
    ve `_passes_chunk_filters` elemesini uygular, radius>0 ise komşu chunk'larla
    metni yeniden birleştirir. Elenen chunk için None döner. Dense ve lexical
    yollar AYNI pipeline'dan geçsin diye çıkarıldı (füzyon tutarlılığı).
    """
    if not chunk:
        return None
    doc_info = doc_status_map.get(chunk.get("doc_id"))
    if doc_info and str(doc_info.get("status")).lower() in {"disabled", "removed"}:
        return None
    # Yalnız AKTİF ingest sürümünü göster. Re-ingest "önce ekle, sonra eskiyi
    # kaldır" sırasıyla çalıştığı için eski ve yeni sürüm chunk'ları kısa bir
    # pencerede FAISS'te birlikte yaşar; bu süzgeç olmadan arama aynı içeriği
    # iki kez döndürür. `active_ingest_version` yoksa (legacy doküman, sürüm
    # etiketi hiç yazılmamış) süzme YAPILMAZ → geriye dönük uyumlu.
    if doc_info:
        active_version = doc_info.get("active_ingest_version")
        if active_version and chunk.get("ingest_version") != active_version:
            return None
    if not _passes_chunk_filters(chunk, filters):
        return None
    matched_text = chunk.get("text") or ""
    combined_text = matched_text
    context_chunk_ids = [str(chunk.get("chunk_id"))] if chunk.get("chunk_id") else []
    context_start = chunk.get("char_start")
    context_end = chunk.get("char_end")
    if radius > 0:
        doc_id = str(chunk.get("doc_id") or "")
        chunk_index = chunk.get("chunk_index") if "chunk_index" in chunk else chunk.get("index")
        if doc_id and chunk_index is not None:
            if doc_id not in doc_chunk_cache:
                doc_chunk_cache[doc_id] = chunk_store.get_chunks_by_doc(doc_id)
            all_chunks = doc_chunk_cache.get(doc_id) or []
            # During versioned ingest, old and new chunks briefly coexist.
            # Parent/neighbor context must never stitch two revisions together.
            # A neighbouring chunk must independently pass the same tenant,
            # revision and resource filters as the hit (including URL and space).
            all_chunks = [
                c for c in all_chunks
                if c.get("ingest_version") == chunk.get("ingest_version")
                and _passes_chunk_filters(c, filters)
            ]
            try:
                target_idx = next(
                    i for i, c in enumerate(all_chunks) if int(c.get("chunk_index", -1)) == int(chunk_index)
                )
                start = max(0, target_idx - radius)
                end = min(len(all_chunks), target_idx + radius + 1)
                context_chunks = all_chunks[start:end]
                combined_body = _reconstruct_from_chunks(context_chunks)
                combined_text = f"{chunk.get('context_header') or ''}{combined_body}"
                context_chunk_ids = [str(c.get("chunk_id")) for c in context_chunks if c.get("chunk_id")]
                starts = [int(c["char_start"]) for c in context_chunks if c.get("char_start") is not None]
                ends = [int(c["char_end"]) for c in context_chunks if c.get("char_end") is not None]
                context_start = min(starts) if starts else context_start
                context_end = max(ends) if ends else context_end
            except StopIteration:
                combined_text = matched_text
    return {
        "type": "chunk",
        "id": int(faiss_id),
        "score": float(score),
        "chunk_id": chunk.get("chunk_id"),
        "doc_id": chunk.get("doc_id"),
        "text": combined_text,
        "match_text": matched_text,
        "context_expanded": len(context_chunk_ids) > 1,
        "context_chunk_ids": context_chunk_ids,
        "context_start": context_start,
        "context_end": context_end,
        "heading_path": chunk.get("heading_path") or [],
        "context_header": chunk.get("context_header") or "",
        "content_fingerprint": chunk.get("content_fingerprint") or "",
        "metadata": chunk.get("metadata") or {},
        "char_start": chunk.get("char_start"),
        "char_end": chunk.get("char_end"),
        "doc_type": chunk.get("doc_type"),
        "source": chunk.get("source"),
        "radius": radius,
    }


def _safe_index_generation_id(engine) -> str | None:
    try:
        value = engine.generation_id()
        return value if isinstance(value, str) and value else None
    except (AttributeError, OSError, RuntimeError):
        return None


def _rrf_fuse(dense: list[dict], lexical: list[dict], *, k_const: int = 60) -> list[dict]:
    """
    Reciprocal Rank Fusion — iki alaka-sıralı listeyi (0=en iyi) tek listede
    birleştirir. Her aday için `score = Σ 1/(k_const + rank)`; aynı chunk iki
    listede de varsa skorları toplanır. Anahtar `chunk_id` (yoksa `id:doc_id`).
    Saf fonksiyon — I/O yok, deterministik → birim test edilebilir (plan #9).
    Aynı chunk'ın hem dense hem lexical kaydı varsa DENSE kaydı korunur (FAISS
    skoru/id'si taşınır); dense önce işlendiği için ilk-görülen odur.
    """
    fused: dict[str, dict] = {}
    first_pos: dict[str, int] = {}
    seq = 0
    for source in (dense, lexical):
        for rank, res in enumerate(source):
            key = res.get("chunk_id") or f"{res.get('id')}:{res.get('doc_id')}"
            entry = fused.get(key)
            if entry is None:
                fused[key] = {"result": res, "score": 0.0}
                first_pos[key] = seq
                seq += 1
                entry = fused[key]
            entry["score"] += 1.0 / (k_const + rank)
    ranked = sorted(fused.keys(), key=lambda kk: (-fused[kk]["score"], first_pos[kk]))
    out: list[dict] = []
    for kk in ranked:
        res = dict(fused[kk]["result"])
        res["rrf_score"] = round(fused[kk]["score"], 6)
        out.append(res)
    return out


_RERANKER = None
_RERANKER_LOADED = False
# Yükleme DENENDI mi + neden başarısız oldu. `/config` bunları YAN ETKİSİZ okur
# (read-only endpoint model indirmeyi tetiklememeli), böylece "reranker açık
# sanıyorduk ama sessizce kapalıymış" durumu deploy'da görünür olur.
_RERANKER_LOAD_ATTEMPTED = False
_RERANKER_LOAD_ERROR: str | None = None


def _get_reranker():
    """
    Lazy CrossEncoder singleton. `RERANKER_MODEL` boşsa None (reranker kapalı).
    Yükleme başarısızsa None'a düşer (arama füzyonla devam eder) — tek denemede
    işaretlenir, her istekte yeniden denenmez.
    """
    global _RERANKER, _RERANKER_LOADED, _RERANKER_LOAD_ATTEMPTED, _RERANKER_LOAD_ERROR
    if _RERANKER_LOADED:
        return _RERANKER
    _RERANKER_LOADED = True
    if not RERANKER_MODEL:
        _RERANKER = None
        return None
    _RERANKER_LOAD_ATTEMPTED = True
    try:
        from sentence_transformers import CrossEncoder

        _RERANKER = CrossEncoder(RERANKER_MODEL)
        _RERANKER_LOAD_ERROR = None
    except Exception as exc:  # noqa: BLE001
        print(f"[reranker] load failed model={RERANKER_MODEL}: {exc}")
        _RERANKER = None
        _RERANKER_LOAD_ERROR = str(exc)
    return _RERANKER


def _reranker_status() -> dict:
    """
    Reranker durumunun YAN ETKİSİZ görüntüsü — `_get_reranker()` ÇAĞIRMAZ.
    `/config` bunu kullanır; aksi halde read-only bir istek ~2GB model indirmeyi
    tetikleyebilirdi.
    """
    return {
        "reranker_model": RERANKER_MODEL or None,
        "reranker_configured": bool(RERANKER_MODEL),
        "reranker_load_attempted": _RERANKER_LOAD_ATTEMPTED,
        "reranker_loaded": _RERANKER is not None,
        "reranker_load_error": _RERANKER_LOAD_ERROR,
    }


def _maybe_rerank(
    query_text: str | None, results: list[dict], *, enabled: bool = True
) -> tuple[list[dict], bool]:
    """
    Opsiyonel cross-encoder rerank: ilk `RERANK_TOP_N` adayı (query, text) çiftiyle
    yeniden skorlar, kalan kuyruğu olduğu gibi bırakır. Reranker yoksa/kapalıysa ya
    da skorlama patlarsa girdi sırası korunur (güvenli düşüş).

    `(results, applied)` döner. `applied` YALNIZ model çağrısı başarıyla tamamlanıp
    skorlar sonuçlara uygulandığında True — sessiz fallback (model yok / predict
    patladı) çağıranca ayırt edilebilsin diye. Bu ayrım olmadan "hybrid+rerank"
    ölçümü gerçekte yalnız hybrid çalıştırıyor olabilir ve fark edilmez.
    """
    if not enabled or not query_text or not results:
        return results, False
    reranker = _get_reranker()
    if reranker is None:
        return results, False
    head = results[:RERANK_TOP_N]
    tail = results[RERANK_TOP_N:]
    pairs = [(query_text, r.get("text") or "") for r in head]
    try:
        scores = reranker.predict(pairs)
    except Exception as exc:  # noqa: BLE001
        print(f"[reranker] predict failed: {exc}")
        return results, False
    for r, s in zip(head, scores):
        r["rerank_score"] = float(s)
    head_sorted = sorted(head, key=lambda r: -float(r.get("rerank_score") or 0.0))
    return head_sorted + tail, True


def _promote_title_matches(query_text: str | None, results: list[dict], *, chunk_level: bool = False) -> list[dict]:
    """Promote the source page whose own heading/title matches the query.

    Large sites repeat recommendation/sidebar links on thousands of pages. A
    title query can therefore retrieve many unrelated source URLs containing
    the same link before the article's own chunk. Markdown headings and
    metadata.title are stronger evidence than an inline occurrence.
    """
    if not query_text or not results:
        return results

    def normalize(value) -> str:
        return re.sub(r"[^\w]+", " ", str(value or "").casefold()).strip()

    query_norm = normalize(query_text)
    if len(query_norm) < 3:
        return results

    ranked = []
    for position, row in enumerate(results):
        metadata = row.get("metadata") or {}
        text = str(row.get("text") or "")
        title_norm = normalize(metadata.get("title"))
        headings = [
            normalize(line.lstrip("#").strip())
            for line in text.splitlines()
            if line.lstrip().startswith("#")
        ]
        strong_match = bool(
            (title_norm and (query_norm in title_norm or title_norm in query_norm))
            or any(query_norm in heading or heading in query_norm for heading in headings if heading)
        )
        inline_match = query_norm in normalize(text)
        rank = 2 if strong_match else (1 if inline_match else 0)
        enriched = dict(row)
        if rank:
            enriched["title_match"] = rank
        ranked.append((rank, float(row.get("score") or 0.0), -position, enriched))

    if chunk_level:
        # The incoming order already contains RRF/cross-encoder ranking.
        # Raw scores from different retrieval branches are not comparable.
        # Stable sort only by title evidence; let the caller pack chunks.
        ranked.sort(key=lambda item: -item[0])
        return [item[3] for item in ranked]

    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2]))

    # One result per source document keeps repeated adjacent chunks from
    # consuming the whole result page.
    deduped = []
    seen_docs = set()
    for _, _, _, row in ranked:
        doc_key = str(row.get("doc_id") or row.get("chunk_id") or row.get("id"))
        if doc_key in seen_docs:
            continue
        seen_docs.add(doc_key)
        deduped.append(row)
    return deduped


def _enrich_preview_images(results: list[dict]) -> list[dict]:
    """Website-RAG sonuçlarına og:image ekle (query-time, best-effort, in-place).

    Yalnız sayfa URL'si taşıyan (taranmış web) sonuçlar için `crawl_results`'tan
    og:image batch çekilir; yüklenen dosyalarda eşleşme olmadığından no-op'tur.
    Bayrak kapalıysa, sonuç yoksa ya da fetcher store erişilemezse liste olduğu
    gibi döner — arama ASLA görsel yüzünden kırılmaz. Yalnız top-K çağrılır, yani
    lookup en fazla K URL'dir.
    """
    if not FeatureFlags.RAG_PREVIEW_IMAGES_ENABLED or not results:
        return results
    url_by_index: dict[int, str] = {}
    for i, row in enumerate(results):
        meta = row.get("metadata")
        if not isinstance(meta, dict) or meta.get("og_image"):
            continue
        url = str(meta.get("url") or row.get("url") or "").strip()
        if url:
            url_by_index[i] = url
    if not url_by_index:
        return results
    store = _get_search_fetcher_store()
    if store is None:
        return results
    try:
        images = store.preview_images_by_urls(list(set(url_by_index.values())))
    except Exception as exc:  # pragma: no cover - best-effort
        logger.warning("RAG preview image lookup failed: %s", exc)
        return results
    for i, url in url_by_index.items():
        image = images.get(url)
        if image:
            results[i]["metadata"]["og_image"] = image
    return results


def _chunk_search_response(payload: dict):
    k = int(payload.get("k") or 5)
    if k <= 0:
        return jsonify({"error": "k must be positive"}), 400

    # Per-company FAISS: arama, filtredeki companyId'nin KENDİ index'inde yapılır.
    # İzolasyon yapısal olduğundan over-fetch gerekmez; company_id yoksa global
    # chunk index'e düşer (personal / company'siz içerik).
    filters = payload.get("filter") or {}
    company_id = _company_id_from_filters(filters)
    search_plan = resolve_search_engines(company_id)
    engine = search_plan[0][1]()  # birincil motor: sorgu vektörünü de bu üretir

    timings = {"queryEmbedding": 0, "vectorSearch": 0, "indexFallback": 0, "rerank": 0}

    def elapsed(start):
        return round((time.perf_counter() - start) * 1000, 3)

    vector = payload.get("vector")
    raw_text = payload.get("text")
    text_query = raw_text.strip() if isinstance(raw_text, str) and raw_text.strip() else None
    if vector is None:
        if not text_query:
            return jsonify({"error": "Provide either 'text' or 'vector'."}), 400
        started = time.perf_counter()
        query_vec = engine.encode([text_query], batch_size=1)
        timings["queryEmbedding"] = elapsed(started)
    else:
        arr = np.array(vector, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            return jsonify({"error": "vector must be 1D or 2D array"}), 400
        query_vec = arr.astype(np.float32, copy=False)

    radius = int(payload.get("radius") or 0)
    if radius < 0:
        return jsonify({"error": "radius must be >= 0"}), 400

    # Hybrid retrieval: yalnız metin sorgusunda ($text lexical arama metin ister) ve
    # bayrak/istek açıkken. Vektör-only sorguda daima saf dense (davranış korunur).
    hybrid_requested = payload.get("hybrid")
    do_hybrid = bool(
        text_query
        and (hybrid_requested if hybrid_requested is not None else HYBRID_SEARCH_ENABLED)
    )
    chunk_level = payload.get("chunk_level") is True
    n_dense = k * HYBRID_OVERFETCH if do_hybrid else k
    # Filters are evaluated after FAISS returns candidates.  When per-company
    # FAISS is disabled (the current global-index rollout state), asking FAISS
    # for only `k` neighbours can yield zero rows after company/domain filters
    # even though matching vectors exist.  Over-fetch a bounded candidate set;
    # the common unfiltered path remains unchanged.
    if filters:
        filtered_candidates = max(
            FILTERED_SEARCH_MIN_CANDIDATES,
            k * FILTERED_SEARCH_OVERFETCH,
        )
        n_dense = max(
            n_dense,
            min(filtered_candidates, FILTERED_SEARCH_MAX_CANDIDATES),
        )

    # Okuma planını sırayla dene: isabet gelen ilk index kazanır.
    scores = ids = None
    served_scope: str | None = None
    fallback_reason: str | None = None

    for plan_index, (scope, make_engine) in enumerate(search_plan):
        started = time.perf_counter()
        candidate = engine if plan_index == 0 else make_engine()
        try:
            cand_scores, cand_ids = candidate.search(query_vec, n_dense)
        except RuntimeError:
            # Index dosyası yok ya da boş — sessizce yutmak yerine görünür kıl.
            fallback_reason = "index_missing_or_empty"
            _log_index_fallback(company_id, scope, fallback_reason, candidate.index_path)
            continue
        except ValueError as exc:
            # Boyut uyuşmazlığı bir KONFİGÜRASYON hatasıdır; fallback yapmak onu
            # gizler. Eskiden olduğu gibi 400 dönüyoruz.
            index_obj = getattr(candidate, "_index", None)
            index_dim = getattr(index_obj, "d", None)
            return (
                jsonify(
                    {
                        "error": str(exc),
                        "hint": "Embedding dimension mismatch: ensure CHUNK_MODEL_NAME matches the model used to build the index.",
                        "index_path": candidate.index_path,
                        "model_name": getattr(get_chunk_engine(), "model_name", None),
                        "index_dim": index_dim,
                        "query_dim": int(query_vec.shape[1]),
                    }
                ),
                400,
            )

        finally:
            timings["indexFallback" if plan_index else "vectorSearch"] += elapsed(started)

        has_hits = any(int(x) != -1 for x in cand_ids[0])
        if scores is None or has_hits:
            scores, ids, served_scope, engine = cand_scores, cand_ids, scope, candidate
        if has_hits:
            break
        if fallback_reason is None:
            fallback_reason = "empty_results"
        if scope != search_plan[-1][0]:
            _log_index_fallback(company_id, scope, "empty_results", candidate.index_path)

    if scores is None:
        # Plandaki hiçbir index arama yapamadı.
        return jsonify(
            {
                "results": [],
                "retrieval_meta": {
                    "timings_ms": timings,
                    "index_scope": None,
                    "fallback_reason": fallback_reason or "index_missing_or_empty",
                },
            }
        )

    started = time.perf_counter()
    faiss_ids = [int(i) for i in ids[0] if i != -1]
    chunk_docs = chunk_store.get_chunks_by_faiss_ids(faiss_ids)
    doc_status_map = chunk_store.get_documents_by_ids({c.get("doc_id") for c in chunk_docs.values() if c})
    doc_chunk_cache: dict[str, list[dict]] = {}

    dense_results: list[dict] = []
    for idx, score in zip(ids[0], scores[0]):
        if idx == -1:
            continue
        row = _assemble_chunk_result(
            chunk_docs.get(int(idx)), int(idx), float(score), filters, radius, doc_status_map, doc_chunk_cache
        )
        if row is not None:
            dense_results.append(row)

    timings["hydrate"] = elapsed(started)
    if not do_hybrid:
        started = time.perf_counter()
        dense_results = _promote_title_matches(text_query, dense_results, chunk_level=chunk_level)
        timings["rerank"] = elapsed(started)
        for row in dense_results:
            row["retrieval"] = "dense"
        return jsonify(
            {
                "results": _enrich_preview_images(dense_results[:k]),
                "retrieval_meta": {
                    "timings_ms": timings,
                    "retrieval": "dense",
                    "hybrid_applied": False,
                    "rerank_requested": False,
                    "rerank_applied": False,
                    "dense_count": len(dense_results),
                    "lexical_count": 0,
                    # Rollout metriği: "global_fallback" oranı 0'a inmeden
                    # PER_COMPANY_FAISS_DUAL_READ kapatılmamalı.
                    "index_scope": served_scope,
                    "index_generation_id": _safe_index_generation_id(engine),
                    "fallback_reason": fallback_reason,
                    **_reranker_status(),
                },
            }
        )

    # Lexical dal — $text sonuçlarını AYNI pipeline'dan geçir (durum + filtre + radius).
    started = time.perf_counter()
    lexical_docs = chunk_store.text_search_chunks(text_query, filters, limit=n_dense)
    missing_status = {
        c.get("doc_id") for c in lexical_docs if c.get("doc_id") and c.get("doc_id") not in doc_status_map
    }
    if missing_status:
        doc_status_map.update(chunk_store.get_documents_by_ids(missing_status))
    lexical_results: list[dict] = []
    for chunk in lexical_docs:
        faiss_id = chunk.get("faiss_id")
        row = _assemble_chunk_result(
            chunk,
            int(faiss_id) if isinstance(faiss_id, (int, float)) else -1,
            float(chunk.get("score") or 0.0),
            filters,
            radius,
            doc_status_map,
            doc_chunk_cache,
        )
        if row is not None:
            lexical_results.append(row)

    fused = _rrf_fuse(dense_results, lexical_results, k_const=RRF_K_CONSTANT)
    timings["lexicalFusion"] = elapsed(started)
    started = time.perf_counter()
    rerank_enabled = payload.get("rerank") is not False
    fused, rerank_applied = _maybe_rerank(text_query, fused, enabled=rerank_enabled)
    fused = _promote_title_matches(text_query, fused, chunk_level=chunk_level)
    timings["rerank"] = elapsed(started)
    for row in fused:
        row["retrieval"] = "hybrid"
    return jsonify(
        {
            "results": _enrich_preview_images(fused[:k]),
            "retrieval_meta": {
                "timings_ms": timings,
                "retrieval": "hybrid",
                "hybrid_applied": True,
                "rerank_requested": bool(rerank_enabled),
                "rerank_applied": rerank_applied,
                "rerank_top_n": RERANK_TOP_N,
                "rrf_k_constant": RRF_K_CONSTANT,
                "dense_count": len(dense_results),
                "lexical_count": len(lexical_results),
                "index_scope": served_scope,
                "index_generation_id": _safe_index_generation_id(engine),
                "fallback_reason": fallback_reason,
                **_reranker_status(),
            },
        }
    )


def _websearch_faiss_search(query: str, k: int, model_name: str, index_path: str):
    engine = _get_websearch_engine(model_name, os.path.abspath(index_path))
    query_vec = engine.encode([query], batch_size=1)
    scores, ids = engine.search(query_vec, int(k))
    return scores[0].tolist(), [int(i) for i in ids[0]]


def _short_text_for_log(text: str | None, max_len: int = 160) -> str:
    if not text:
        return ""
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3] + "..."


def _deactivate_index_state(company_id: str | None, document_id: str, state: str) -> None:
    try:
        content_store.update_index_fields(
            company_id=company_id,
            document_id=document_id,
            state=state,
            error=None,
        )
    except Exception:
        # Avoid blocking the API on index state updates
        pass


def _snapshot_document_index_quota(
    document_id: str, fallback_company_id: str | None = None
) -> list[dict]:
    """Capture active logical usage before a destructive index transition."""
    if not INDEX_QUOTA_ENABLED:
        return []
    document = chunk_store.get_document(str(document_id)) or {}
    if str(document.get("status") or "").lower() in {"disabled", "removed"}:
        return []
    chunks = chunk_store.get_active_chunks_by_doc(str(document_id))
    by_company: dict[str, list[dict]] = {}
    for chunk in chunks:
        company_id = _chunk_company_id(chunk) or str(fallback_company_id or "").strip()
        if company_id:
            by_company.setdefault(company_id, []).append(chunk)
    snapshots = []
    for company_id, company_chunks in by_company.items():
        if not company_chunks:
            continue
        active_version = str(document.get("active_ingest_version") or "").strip()
        if active_version:
            revision = f"version:{active_version}"
        else:
            legacy_identity = "\n".join(
                sorted(
                    f"{chunk.get('faiss_id')}:{chunk.get('embedding_dimension')}"
                    for chunk in company_chunks
                )
            )
            revision = "legacy:" + hashlib.sha256(
                legacy_identity.encode("utf-8")
            ).hexdigest()
        fallback_dimension = None
        if any(not chunk.get("embedding_dimension") for chunk in company_chunks):
            try:
                engine = get_company_chunk_engine(company_id)
                fallback_dimension = (
                    engine.index_dimension() or engine.model_dimension()
                )
            except Exception:  # noqa: BLE001
                fallback_dimension = None
        bootstrap_usage = chunk_store.get_company_active_index_usage(
            company_id, fallback_dimension=fallback_dimension
        )
        snapshots.append(
            {
                "company_id": company_id,
                "revision": revision,
                "documents": 1,
                "vectorBytes": chunk_store.logical_vector_bytes(
                    company_chunks, fallback_dimension=fallback_dimension
                ),
                "bootstrap": {
                    "documents": int(bootstrap_usage.get("documents") or 0),
                    "vectorBytes": int(bootstrap_usage.get("vectorBytes") or 0),
                },
            }
        )
    return snapshots


def _prepare_document_index_quota_release(
    document_id: str,
    fallback_company_id: str | None = None,
    *,
    purpose: str,
) -> dict:
    """Return an existing retry intent or durably stage the current usage."""
    if not INDEX_QUOTA_ENABLED:
        return {"purpose": str(purpose), "snapshots": []}
    document = chunk_store.get_document(str(document_id)) or {}
    if not document:
        virtual_document = chunk_store.get_chunk_document(
            str(document_id), company_id=fallback_company_id
        )
        if virtual_document:
            chunk_store.create_document(
                doc_id=str(document_id),
                source=virtual_document.get("source") or "fetcher_page",
                metadata=virtual_document.get("metadata") or {},
                company_id=(
                    str(fallback_company_id or virtual_document.get("company_id") or "")
                    or None
                ),
                user_id=virtual_document.get("user_id"),
                title=virtual_document.get("title"),
                status="ready",
            )
            document = chunk_store.get_document(str(document_id)) or {}
    pending = document.get("quota_release_pending")
    if isinstance(pending, dict) and isinstance(pending.get("snapshots"), list):
        return pending
    snapshots = _snapshot_document_index_quota(document_id, fallback_company_id)
    if not snapshots:
        return {"purpose": str(purpose), "snapshots": []}
    return chunk_store.stage_document_quota_release(
        str(document_id), purpose=str(purpose), snapshots=snapshots
    )


def _release_document_index_quota(
    document_id: str,
    intent: dict,
) -> dict:
    """Release a staged intent; keep it durable until every metric succeeds."""
    intent = intent if isinstance(intent, dict) else {}
    purpose = str(intent.get("purpose") or "remove")
    snapshots = intent.get("snapshots") or []
    failures = []
    released = 0
    for snapshot in snapshots:
        for metric in ("documents", "vectorBytes"):
            amount = int(snapshot.get(metric) or 0)
            if amount <= 0:
                continue
            bootstrap = snapshot.get("bootstrap") or {}
            bootstrap_used = (
                int(bootstrap.get(metric) or 0)
                if isinstance(bootstrap, dict) and metric in bootstrap
                else None
            )
            try:
                mutate_index_quota(
                    metric=metric,
                    action="release",
                    company_id=snapshot["company_id"],
                    document_id=str(document_id),
                    revision=str(snapshot.get("revision") or purpose),
                    amount=amount,
                    bootstrap_used=bootstrap_used,
                    purpose=purpose,
                    metadata={"reason": purpose},
                )
                released += 1
            except QuotaServiceError as exc:
                failures.append(
                    {
                        "companyId": snapshot.get("company_id"),
                        "metric": metric,
                        "amount": amount,
                        "error": str(exc),
                    }
                )
                app.logger.error(
                    "index quota release failed companyId=%s documentId=%s "
                    "metric=%s amount=%s err=%s",
                    snapshot.get("company_id"),
                    document_id,
                    metric,
                    amount,
                    exc,
                )
    if not failures and snapshots:
        try:
            marked = chunk_store.mark_document_index_quota_released(str(document_id))
            if marked is False:
                failures.append({"error": "quota_release_marker_not_persisted"})
            else:
                chunk_store.clear_document_quota_release(
                    str(document_id), purpose=purpose
                )
        except Exception as exc:  # noqa: BLE001
            failures.append({"error": f"quota_release_marker_failed:{exc}"})
    return {
        "ok": not failures,
        "purpose": purpose,
        "released": released,
        "failed": failures,
    }


@app.route("/", methods=["GET"])
@app.route("/healthz", methods=["GET"])
def root():
    """Health check: returns basic status text and current FAISS index size."""
    general_size = int(store.index.ntotal) if store.index is not None else 0
    chunk_engine = _get_cached_chunk_engine()
    chunk_engine_loaded = chunk_engine is not None
    chunk_size = None
    chunk_index_dim = None
    chunk_model_dim = None
    if chunk_engine is not None:
        try:
            chunk_size = chunk_engine.count()
        except Exception:
            chunk_size = None
        try:
            chunk_index_dim = chunk_engine.index_dimension()
            chunk_model_dim = chunk_engine.model_dimension()
        except Exception:
            chunk_index_dim = None
            chunk_model_dim = None
    return jsonify(
        {
            "message": "tinnten-embedding up",
            "index_size": general_size,
            "chunk_index_size": chunk_size,
            "chunk_index_path": CHUNK_INDEX_PATH,
            "chunk_model_name": CHUNK_MODEL_NAME,
            "chunk_index_dim": chunk_index_dim,
            "chunk_model_dim": chunk_model_dim,
            "chunk_engine_loaded": chunk_engine_loaded,
        }
    )

@app.route("/api/v10/config", methods=["GET"])
def retrieval_config():
    """
    Etkin retrieval yapılandırmasını döner — eval harness'i KOŞMADAN ÖNCE
    yeteneği doğrulasın diye (ör. "reranker açık mı, yüklendi mi?").

    AUTH KORUMALI: model adı ve runtime config anonim açılmaz — `/healthz` gibi
    allowlist'e EKLENMEZ (bkz. `_should_require_auth`, GET allowlist'i yalnız
    "/" ve "/healthz").

    YAN ETKİSİZ: reranker durumu `_reranker_status()` ile mevcut singleton'dan
    okunur; `_get_reranker()` çağrılmaz (read-only bir istek ~2GB model
    indirmeyi tetiklememeli).
    """
    return jsonify(
        {
            "hybrid_search_enabled": HYBRID_SEARCH_ENABLED,
            "hybrid_overfetch": HYBRID_OVERFETCH,
            "rrf_k_constant": RRF_K_CONSTANT,
            "rerank_top_n": RERANK_TOP_N,
            "chunk_model_name": CHUNK_MODEL_NAME,
            "per_company_faiss_enabled": PER_COMPANY_FAISS_ENABLED,
            **_reranker_status(),
        }
    )


@app.route("/api/v10/llm/vector", methods=["POST"])
def generate_vector():
    """
    Encode raw text into an embedding vector.

    JSON body:
        text (str, required): Content to vectorize.
    """
    data = {}
    try:
        data = request.get_json() or {}
        text = data.get("text")
        vec = store.vectorize_text(text)
        return jsonify({
            "vector": vec,
            "model": MODEL_NAME,
            "dimension": len(vec),
        })
    except Exception as e:
        _log_api_error(
            "vectorization_failed",
            exc=e,
            status=400,
            context={"payload": _summarize_payload(data if isinstance(data, dict) else None)},
        )
        return jsonify({"error": f"vectorization failed: {str(e)}"}), 400

@app.route("/api/v10/vector/upsert", methods=["POST"])
def upsert_vector():
    """
    Insert or update a single vector in FAISS.

    JSON body:
        text (str, optional): Will be encoded if vector not provided.
        vector (list[float], optional): Raw vector to upsert.
        external_id (str, optional): Reference identifier to store with metadata.
        metadata (dict, optional): Arbitrary metadata payload.
        id (int | str, optional): Existing FAISS ID to overwrite; accepts custom text keys too.
    """
    return _vector_upsert_response(store, label="vector upsert")

@app.route("/api/v10/vector/search", methods=["POST"])
def search_vector():
    """
    Run a similarity search against the FAISS index.

    JSON body:
        type (str, optional): "chunk" (default), "category", "attribute", or "vector"
        text / vector (optional): Query input; vector skips encoding
        k (int, optional): Number of results to return (default 5).
        filter (dict, optional): Metadata filters applied to stored entries.
    """
    payload = request.get_json() or {}
    target = (payload.get("type") or payload.get("target") or "chunk").strip().lower()

    if target in {"chunk", "chunks", "content"}:
        return _chunk_search_response(payload)
    if target in {"category", "categories"}:
        return _vector_search_response(
            category_store,
            label="category search",
            payload=payload,
            transform=_map_category_entry,
        )
    if target in {"attribute", "attributes"}:
        return _vector_search_response(
            attribute_store,
            label="attribute search",
            payload=payload,
            transform=_map_attribute_entry,
        )

    # Fallback to legacy/vector search against the general index
    return _vector_search_response(store, label="vector search", payload=payload)


@app.route("/api/v10/websearch/search", methods=["POST"])
def search_web_index():
    """
    Run a similarity search against the websearch FAISS index built from tur_Latn.
    """
    payload = request.get_json() or {}
    text = (payload.get("text") or payload.get("query") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400

    k = int(payload.get("k") or 5)
    if k <= 0:
        return jsonify({"error": "k must be positive"}), 400
    radius = int(payload.get("radius") or 0)
    if radius < 0:
        return jsonify({"error": "radius must be >= 0"}), 400

    filters = payload.get("filter") or {}
    if filters and not isinstance(filters, dict):
        return jsonify({"error": "filter must be an object"}), 400

    model_name = payload.get("model_name") or payload.get("modelName") or WEBSEARCH_MODEL_NAME
    index_path = _resolve_index_path(payload.get("index_path") or payload.get("indexPath"), WEBSEARCH_INDEX_PATH)
    if not os.path.exists(index_path):
        return jsonify({"error": "websearch index not found", "index_path": index_path}), 400

    try:
        scores, ids = _websearch_faiss_search(text, k, model_name, index_path)
        app.logger.info("Websearch: text='%s' k=%d model='%s' index='%s' -> found %d IDs", text, k, model_name, index_path, len(ids))
    except Exception as exc:  # noqa: BLE001
        _log_api_error(
            "websearch_failed",
            exc=exc,
            status=400,
            context={"k": k, "model": model_name, "indexPath": index_path},
        )
        app.logger.error("Websearch failed: %s", exc)
        return jsonify({"error": f"websearch failed: {exc}"}), 400

    faiss_ids = [int(i) for i in ids if i != -1]
    chunk_docs = chunk_store.get_chunks_by_faiss_ids(faiss_ids)
    doc_status_map = chunk_store.get_documents_by_ids({c.get("doc_id") for c in chunk_docs.values() if c})
    doc_chunk_cache: dict[str, list[dict]] = {}

    results = []
    for idx, score in zip(ids, scores):
        if idx == -1:
            continue
        chunk = chunk_docs.get(int(idx))
        if not chunk:
            app.logger.warning("Websearch: Chunk not found for FAISS ID %d", idx)
            continue
        doc_info = doc_status_map.get(chunk.get("doc_id"))
        status = str(doc_info.get("status") if doc_info else "unknown").lower()
        if doc_info and status in {"disabled", "removed"}:
            app.logger.info("Websearch: Skipping chunk %d (doc_id=%s status=%s)", idx, chunk.get("doc_id"), status)
            continue
        if filters and not _passes_chunk_filters(chunk, filters):
            app.logger.info("Websearch: Skipping chunk %d (doc_id=%s) due to filters (metadata=%s)", idx, chunk.get("doc_id"), chunk.get("metadata"))
            continue

        combined_text = chunk.get("text")
        if radius > 0:
            doc_id = str(chunk.get("doc_id") or "")
            chunk_index = chunk.get("chunk_index") if "chunk_index" in chunk else chunk.get("index")
            if doc_id and chunk_index is not None:
                if doc_id not in doc_chunk_cache:
                    doc_chunk_cache[doc_id] = chunk_store.get_chunks_by_doc(doc_id)
                all_chunks = doc_chunk_cache.get(doc_id) or []
                try:
                    target_idx = next(
                        i for i, c in enumerate(all_chunks) if int(c.get("chunk_index", -1)) == int(chunk_index)
                    )
                    start = max(0, target_idx - radius)
                    end = min(len(all_chunks), target_idx + radius + 1)
                    combined_text = _reconstruct_from_chunks(all_chunks[start:end])
                except StopIteration:
                    combined_text = chunk.get("text")

        results.append(
            {
                "type": "websearch",
                "id": int(idx),
                "score": float(score),
                "chunk_id": chunk.get("chunk_id"),
                "doc_id": chunk.get("doc_id"),
                "text": combined_text,
                "metadata": chunk.get("metadata") or {},
                "char_start": chunk.get("char_start"),
                "char_end": chunk.get("char_end"),
                "doc_type": chunk.get("doc_type"),
                "source": chunk.get("source"),
                "radius": radius,
            }
        )

    if results:
        log_items = []
        for item in results[:5]:
            text_snippet = _short_text_for_log(item.get("text"))
            log_items.append(
                {
                    "id": item.get("id"),
                    "score": float(item.get("score", 0)),
                    "doc_id": item.get("doc_id"),
                    "source": item.get("source"),
                    "text": text_snippet,
                }
            )
        logger.info(
            "websearch response count=%s index=%s model=%s items=%s",
            len(results),
            index_path,
            model_name,
            log_items,
        )

    return jsonify({"results": results})


@app.route("/api/v10/categories/upsert", methods=["POST"])
def upsert_category_vector():
    """
    [DEPRECATED] category_store devre disi. Bu endpoint artik kullanilmiyor.
    Insert or update a category vector in its dedicated FAISS index.

    JSON body:
        parentId (str, optional): Parent category identifier; stored under metadata.parentId.
        companyId (str, required): Firma kimliği; metadata yerine üst seviyede tutulur.
        userId (str, required): Şirket sahibi kullanıcı.
    """
    payload = request.get_json() or {}
    company_id = payload.get("companyId") or payload.get("company_id") or payload.get("companyid")
    user_id = payload.get("userId") or payload.get("user_id") or payload.get("userid")
    if company_id is not None and user_id is not None:
        ok, reason = _validate_company_user(str(company_id), str(user_id))
        if not ok:
            status = 400 if reason in {"companyId is required", "userId is required"} else 403
            return jsonify({"error": reason}), status
    try:
        payload = _normalize_category_payload(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return _vector_upsert_response(
        category_store,
        label="category upsert",
        payload=payload,
        transform=_map_category_upsert_result,
    )


@app.route("/api/v10/categories/search", methods=["POST"])
def search_category_vector():
    """
    [DEPRECATED] category_store devre disi. Bu endpoint artik kullanilmiyor.
    Run a similarity search on the category FAISS index.
    """
    return _vector_search_response(category_store, label="category search", transform=_map_category_entry)

@app.route("/api/v10/categories", methods=["GET"])
@app.route("/categories", methods=["GET"])
@app.route("/embedding/categories", methods=["GET"])
def list_categories():
    """[DEPRECATED] category_store devre disi. Bu endpoint artik kullanilmiyor."""
    limit = _parse_int(request.args.get("limit"), 100, minimum=0)
    offset = _parse_int(request.args.get("offset"), 0, minimum=0)
    filter_arg = _parse_filter_arg(request.args.get("filter"))
    if filter_arg == "__invalid__":
        return jsonify({"error": "filter must be valid JSON"}), 400
    if filter_arg is not None and not isinstance(filter_arg, dict):
        return jsonify({"error": "filter must be an object"}), 400

    external_id = request.args.get("external_id") or request.args.get("externalId")
    if external_id is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["external_id"] = str(external_id)

    text = request.args.get("text")
    if text is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["text"] = str(text)

    # companyId filter desteği
    company_id = request.args.get("companyId") or request.args.get("company_id") or request.args.get("companyid")
    if company_id is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["companyId"] = str(company_id)
    # eski format filtre anahtarı gelirse normalize et
    if filter_arg and "metadata.companyId" in filter_arg:
        filter_arg["companyId"] = str(filter_arg.pop("metadata.companyId"))

    # parentId filter desteği (alt kategorileri getirmek için)
    parent_id = request.args.get("parentId") or request.args.get("parent_id") or request.args.get("parentid")
    if parent_id is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["parentId"] = str(parent_id)
    # eski format filtre anahtarı gelirse normalize et
    if filter_arg and "metadata.parentId" in filter_arg:
        filter_arg["parentId"] = str(filter_arg.pop("metadata.parentId"))

    slug = request.args.get("slug")
    slug_filter = _normalize_slug(slug) if slug is not None else ""

    if slug_filter:
        candidate_ids = _category_ids_from_index(category_slug_index, slug_filter)
        if candidate_ids:
            items = []
            for fid in candidate_ids:
                entry = category_store.get_entry(fid)
                if not entry:
                    continue
                if not _category_entries_match_filter(entry, filter_arg):
                    continue
                items.append(entry)
            total = len(items)
            if offset > 0:
                items = items[offset:]
            if limit is not None:
                items = items[:limit]
            mapped = [_map_category_entry(item) for item in items]
            mapped = [m for m in mapped if m]
            return jsonify({"total": total, "offset": offset, "limit": limit, "items": mapped})

    total, items = category_store.list_entries(
        offset=offset,
        limit=limit,
        simple_filter=filter_arg,
    )
    mapped = [_map_category_entry(item) for item in items]
    mapped = [m for m in mapped if m]
    return jsonify({"total": total, "offset": offset, "limit": limit, "items": mapped})

@app.route("/api/v10/categories/stats", methods=["GET"])
def category_stats():
    """
    [DEPRECATED] category_store devre disi. Bu endpoint artik kullanilmiyor.
    Category stats endpoint.
    Compatible with legacy shape and extended with additional breakdowns.
    """
    filter_arg = _parse_filter_arg(request.args.get("filter"))
    if filter_arg == "__invalid__":
        return jsonify({"error": "filter must be valid JSON"}), 400
    if filter_arg is not None and not isinstance(filter_arg, dict):
        return jsonify({"error": "filter must be an object"}), 400

    company_id = request.args.get("companyId") or request.args.get("company_id") or request.args.get("companyid")
    if company_id is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["companyId"] = str(company_id)

    parent_id = request.args.get("parentId") or request.args.get("parent_id") or request.args.get("parentid")
    if parent_id is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["parentId"] = str(parent_id)

    slug = request.args.get("slug")
    slug_filter = _normalize_slug(slug) if slug is not None else ""

    text = request.args.get("text")
    if text is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["text"] = str(text)

    total, items = category_store.list_entries(offset=0, limit=None, simple_filter=filter_arg)
    if slug_filter:
        items = [item for item in items if _category_entry_matches_slug(item, slug_filter)]
        total = len(items)

    by_company: dict[str, int] = {}
    by_type: dict[str, int] = {"product": 0, "service": 0, "general": 0}
    by_status: dict[str, int] = {}

    active_count = 0
    inactive_count = 0
    featured_count = 0
    public_count = 0
    private_count = 0
    system_count = 0
    user_count = 0
    root_count = 0
    child_count = 0

    for item in items:
        metadata = item.get("metadata") or {}

        company_val = item.get("companyId") or metadata.get("companyId")
        if company_val is not None and str(company_val).strip():
            key = str(company_val).strip()
            by_company[key] = by_company.get(key, 0) + 1

        category_type = metadata.get("categoryType") or metadata.get("type") or "general"
        type_key = str(category_type).strip().lower() or "general"
        by_type[type_key] = by_type.get(type_key, 0) + 1

        status = metadata.get("status") or item.get("status") or "unknown"
        status_key = str(status).strip().lower() or "unknown"
        by_status[status_key] = by_status.get(status_key, 0) + 1
        if status_key == "active":
            active_count += 1
        elif status_key == "inactive":
            inactive_count += 1

        if _coerce_bool(metadata.get("featured"), False):
            featured_count += 1

        is_public = _coerce_bool(metadata.get("isPublic"), False)
        if is_public:
            public_count += 1
        else:
            private_count += 1

        is_system = _coerce_bool(metadata.get("isSystem"), False)
        if is_system:
            system_count += 1
        else:
            user_count += 1

        parent_id = metadata.get("parentId")
        if parent_id is None or str(parent_id).strip() == "":
            root_count += 1
        else:
            child_count += 1

    return jsonify(
        {
            "total": int(total),
            "active": int(active_count),
            "inactive": int(inactive_count),
            "featured": int(featured_count),
            "byType": by_type,
            "byCompany": by_company,
            "byStatus": by_status,
            "byVisibility": {"public": int(public_count), "private": int(private_count)},
            "system": {"system": int(system_count), "user": int(user_count)},
            "hierarchy": {"root": int(root_count), "child": int(child_count)},
        }
    )

@app.route("/api/v10/categories", methods=["POST"])
@app.route("/categories", methods=["POST"])
@app.route("/embedding/categories", methods=["POST"])
def create_category():
    """[DEPRECATED] category_store devre disi. Bu endpoint artik kullanilmiyor."""
    payload = request.get_json() or {}
    
    # companyId zorunluluğu
    company_id = payload.get("companyId") or payload.get("company_id") or payload.get("companyid")
    user_id = payload.get("userId") or payload.get("user_id") or payload.get("userid")
    if company_id is not None and user_id is not None:
        ok, reason = _validate_company_user(str(company_id), str(user_id))
        if not ok:
            status = 400 if reason in {"companyId is required", "userId is required"} else 403
            return jsonify({"error": reason}), status
    
    try:
        payload = _normalize_category_payload(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    text = payload.get("text")
    if text:
        # Check for duplicates by exact text match within the same company
        duplicate_filter = {"text": text}
        if company_id is not None:
            duplicate_filter["companyId"] = str(company_id)
        total, exists = category_store.list_entries(limit=1, simple_filter=duplicate_filter)
        if total > 0:
            return jsonify({
                "error": "duplicate_entry",
                "message": f"Category with name '{text}' already exists in this company.",
                "existing_categoryId": exists[0].get("external_id")
            }), 409
    return _vector_upsert_response(
        category_store,
        label="category create",
        payload=payload,
        transform=_map_category_upsert_result,
    )

@app.route("/api/v10/categories/<category_id>", methods=["GET"])
@app.route("/categories/<category_id>", methods=["GET"])
@app.route("/embedding/categories/<category_id>", methods=["GET"])
def get_category(category_id: str):
    """[DEPRECATED] category_store devre disi. Bu endpoint artik kullanilmiyor."""
    if not category_id:
        return jsonify({"error": "category_id is required"}), 400

    use_external = _should_use_external_id()
    ids, id_kind = _resolve_category_ids_for_identifier(category_id, use_external)
    if not ids:
        return jsonify({"error": "not_found"}), 404

    if id_kind in {"external_id", "slug"}:
        entries = [category_store.get_entry(fid) for fid in ids]
        entries = [entry for entry in entries if entry]
        include_attributes = _should_include_category_attributes()
        if len(entries) == 1:
            mapped = _map_category_entry(entries[0], include_attributes=include_attributes)
            return jsonify(mapped)
        mapped = []
        for e in entries:
            obj = _map_category_entry(e, include_attributes=include_attributes)
            if obj:
                mapped.append(obj)
        return jsonify({"items": mapped, "count": len(mapped)})

    entry = category_store.get_entry(ids[0])
    if not entry:
        return jsonify({"error": "not_found"}), 404
    mapped_entry = _map_category_entry(entry, include_attributes=_should_include_category_attributes())
    return jsonify(mapped_entry)

@app.route("/api/v10/categories/<category_id>", methods=["PUT", "PATCH"])
@app.route("/categories/<category_id>", methods=["PUT", "PATCH"])
@app.route("/embedding/categories/<category_id>", methods=["PUT", "PATCH"])
def update_category(category_id: str):
    """[DEPRECATED] category_store devre disi. Bu endpoint artik kullanilmiyor."""
    if not category_id:
        return jsonify({"error": "category_id is required"}), 400

    use_external = _should_use_external_id()
    ids, id_kind = _resolve_category_ids_for_identifier(category_id, use_external)
    if not ids:
        return jsonify({"error": "not_found"}), 404
    if id_kind in {"external_id", "slug"} and len(ids) > 1:
        return jsonify({"error": "multiple_matches", "count": len(ids)}), 409

    resolved_id = ids[0]
    existing_entry = category_store.get_entry(resolved_id)
    if not existing_entry:
        return jsonify({"error": "not_found"}), 404

    payload = request.get_json() or {}
    
    # companyId validasyonu
    company_id = payload.get("companyId") or payload.get("company_id") or payload.get("companyid")
    user_id = payload.get("userId") or payload.get("user_id") or payload.get("userid")
    existing_company_id = existing_entry.get("companyId")
    
    # Eğer mevcut kategorinin companyId'si varsa, gönderilen companyId eşleşmeli
    if existing_company_id and company_id and str(existing_company_id) != str(company_id):
        return jsonify({"error": "forbidden", "message": "Bu kategoriyi düzenleme yetkiniz yok."}), 403
    target_company_id = company_id or existing_company_id
    if target_company_id is not None and user_id is not None:
        ok, reason = _validate_company_user(str(target_company_id), str(user_id))
        if not ok:
            status = 400 if reason in {"companyId is required", "userId is required"} else 403
            return jsonify({"error": reason}), status
    
    payload["id"] = payload.get("id") or resolved_id
    if not _extract_display_text(
        payload.get("text")
        or payload.get("name")
        or payload.get("title")
        or payload.get("label")
    ):
        payload["text"] = existing_entry.get("text")
        existing_metadata = existing_entry.get("metadata") or {}
        if not payload.get("slug") and not (payload.get("metadata") or {}).get("slug"):
            payload["slug"] = existing_metadata.get("slug") or existing_entry.get("slug")
    try:
        payload = _normalize_category_payload(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return _vector_upsert_response(
        category_store,
        label="category update",
        payload=payload,
        transform=_map_category_upsert_result,
    )

@app.route("/api/v10/categories/<category_id>", methods=["DELETE"])
@app.route("/categories/<category_id>", methods=["DELETE"])
@app.route("/embedding/categories/<category_id>", methods=["DELETE"])
def delete_category(category_id: str):
    """[DEPRECATED] category_store devre disi. Bu endpoint artik kullanilmiyor."""
    if not category_id:
        return jsonify({"error": "category_id is required"}), 400

    # companyId validasyonu (query parameter veya header)
    company_id = request.args.get("companyId") or request.args.get("company_id") or request.args.get("companyid")

    use_external = _should_use_external_id()
    ids, id_kind = _resolve_category_ids_for_identifier(category_id, use_external)
    if not ids:
        return jsonify({"error": "not_found"}), 404
    if id_kind == "slug" and len(ids) > 1:
        return jsonify({"error": "multiple_matches", "count": len(ids)}), 409
    
    external_ids: list[str | None] = []
    # Her ID için companyId kontrolü
    if company_id:
        for fid in ids:
            entry = category_store.get_entry(fid)
            if entry:
                existing_company_id = entry.get("companyId")
                if existing_company_id and str(existing_company_id) != str(company_id):
                    return jsonify({"error": "forbidden", "message": "Bu kategoriyi silme yetkiniz yok."}), 403
                external_ids.append(entry.get("external_id"))
            else:
                external_ids.append(None)
    else:
        for fid in ids:
            entry = category_store.get_entry(fid)
            external_ids.append((entry or {}).get("external_id"))
    
    try:
        removed = category_store.delete_by_ids(ids)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 500

    for fid in ids:
        _category_lookup_remove(int(fid))
    clean_external = [eid for eid in external_ids if eid is not None]
    _clear_category_lookup_cache()
    return jsonify({"removed": removed, "categoryIds": clean_external, "identifierType": id_kind})


@app.route("/api/v10/attributes/upsert", methods=["POST"])
def upsert_attribute_vector():
    """
    [DEPRECATED] attribute_store devre disi. Bu endpoint artik kullanilmiyor.
    Insert or update an attribute vector in its dedicated FAISS index.

    JSON body:
        categoryId (str, optional): Link attribute to a category; stored under metadata.categoryId.
        companyId (str, required): Firma kimliği; metadata yerine üst seviyede tutulur.
        userId (str, required): Şirket sahibi kullanıcı.
    """
    payload = request.get_json() or {}
    company_id = payload.get("companyId") or payload.get("company_id") or payload.get("companyid")
    user_id = payload.get("userId") or payload.get("user_id") or payload.get("userid")
    if company_id is not None and user_id is not None:
        ok, reason = _validate_company_user(str(company_id), str(user_id))
        if not ok:
            status = 400 if reason in {"companyId is required", "userId is required"} else 403
            return jsonify({"error": reason}), status
    try:
        payload = _normalize_attribute_payload(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return _vector_upsert_response(
        attribute_store,
        label="attribute upsert",
        payload=payload,
        transform=_map_attribute_upsert_result,
    )


@app.route("/api/v10/attributes/search", methods=["POST"])
def search_attribute_vector():
    """
    [DEPRECATED] attribute_store devre disi. Bu endpoint artik kullanilmiyor.
    Run a similarity search on the attribute FAISS index.
    """
    return _vector_search_response(attribute_store, label="attribute search", transform=_map_attribute_entry)

@app.route("/api/v10/attributes", methods=["GET"])
def list_attributes():
    """[DEPRECATED] attribute_store devre disi. Bu endpoint artik kullanilmiyor."""
    limit = _parse_int(request.args.get("limit"), 100, minimum=0)
    offset = _parse_int(request.args.get("offset"), 0, minimum=0)
    filter_arg = _parse_filter_arg(request.args.get("filter"))
    if filter_arg == "__invalid__":
        return jsonify({"error": "filter must be valid JSON"}), 400
    if filter_arg is not None and not isinstance(filter_arg, dict):
        return jsonify({"error": "filter must be an object"}), 400

    external_id = request.args.get("external_id") or request.args.get("externalId")
    if external_id is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["external_id"] = str(external_id)

    text = request.args.get("text")
    if text is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["text"] = str(text)

    # companyId filter desteği
    company_id = request.args.get("companyId") or request.args.get("company_id") or request.args.get("companyid")
    if company_id is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["companyId"] = str(company_id)

    # categoryId filter desteği
    category_id = request.args.get("categoryId") or request.args.get("category_id") or request.args.get("categoryid")
    if category_id is not None:
        filter_arg = dict(filter_arg or {})
        filter_arg["metadata.categoryId"] = str(category_id)

    # eski format filtre anahtarı gelirse normalize et
    if filter_arg and "metadata.companyId" in filter_arg:
        filter_arg["companyId"] = str(filter_arg.pop("metadata.companyId"))

    total, items = attribute_store.list_entries(
        offset=offset,
        limit=limit,
        simple_filter=filter_arg,
    )
    mapped = [_map_attribute_entry(item) for item in items]
    mapped = [m for m in mapped if m]
    return jsonify({"total": total, "offset": offset, "limit": limit, "items": mapped})

@app.route("/api/v10/attributes", methods=["POST"])
def create_attribute():
    """[DEPRECATED] attribute_store devre disi. Bu endpoint artik kullanilmiyor."""
    payload = request.get_json() or {}
    
    # companyId zorunluluğu
    company_id = payload.get("companyId") or payload.get("company_id") or payload.get("companyid")
    user_id = payload.get("userId") or payload.get("user_id") or payload.get("userid")
    if company_id is not None and user_id is not None:
        ok, reason = _validate_company_user(str(company_id), str(user_id))
        if not ok:
            status = 400 if reason in {"companyId is required", "userId is required"} else 403
            return jsonify({"error": reason}), status
    
    try:
        payload = _normalize_attribute_payload(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    text = payload.get("text")
    if text:
        # Check for duplicates by exact text match within the same company
        duplicate_filter = {"text": text}
        if company_id is not None:
            duplicate_filter["companyId"] = str(company_id)
        total, exists = attribute_store.list_entries(limit=1, simple_filter=duplicate_filter)
        if total > 0:
            return jsonify({
                "error": "duplicate_entry",
                "message": f"Attribute with name '{text}' already exists in this company.",
                "existing_attributeId": exists[0].get("external_id")
            }), 409

    return _vector_upsert_response(
        attribute_store,
        label="attribute create",
        payload=payload,
        transform=_map_attribute_upsert_result,
    )

@app.route("/api/v10/attributes/<attribute_id>", methods=["GET"])
def get_attribute(attribute_id: str):
    """[DEPRECATED] attribute_store devre disi. Bu endpoint artik kullanilmiyor."""
    if not attribute_id:
        return jsonify({"error": "attribute_id is required"}), 400

    use_external = _should_use_external_id()
    ids, id_kind = _resolve_ids_for_identifier(attribute_store, attribute_id, use_external)
    if not ids:
        return jsonify({"error": "not_found"}), 404

    if id_kind == "external_id":
        entries = [attribute_store.get_entry(fid) for fid in ids]
        entries = [entry for entry in entries if entry]
        if len(entries) == 1:
            return jsonify(_map_attribute_entry(entries[0]))
        mapped = [_map_attribute_entry(e) for e in entries]
        mapped = [m for m in mapped if m]
        return jsonify({"items": mapped, "count": len(mapped)})

    entry = attribute_store.get_entry(ids[0])
    if not entry:
        return jsonify({"error": "not_found"}), 404
    return jsonify(_map_attribute_entry(entry))

@app.route("/api/v10/attributes/<attribute_id>", methods=["PUT", "PATCH"])
def update_attribute(attribute_id: str):
    """[DEPRECATED] attribute_store devre disi. Bu endpoint artik kullanilmiyor."""
    if not attribute_id:
        return jsonify({"error": "attribute_id is required"}), 400

    use_external = _should_use_external_id()
    ids, id_kind = _resolve_ids_for_identifier(attribute_store, attribute_id, use_external)
    if not ids:
        return jsonify({"error": "not_found"}), 404
    if id_kind == "external_id" and len(ids) > 1:
        return jsonify({"error": "multiple_matches", "count": len(ids)}), 409

    resolved_id = ids[0]
    existing_entry = attribute_store.get_entry(resolved_id)
    if not existing_entry:
        return jsonify({"error": "not_found"}), 404

    payload = request.get_json() or {}
    
    # companyId validasyonu
    company_id = payload.get("companyId") or payload.get("company_id") or payload.get("companyid")
    user_id = payload.get("userId") or payload.get("user_id") or payload.get("userid")
    existing_company_id = existing_entry.get("companyId")
    
    # Eğer mevcut attribute'un companyId'si varsa, gönderilen companyId eşleşmeli
    if existing_company_id and company_id and str(existing_company_id) != str(company_id):
        return jsonify({"error": "forbidden", "message": "Bu attribute'ü düzenleme yetkiniz yok."}), 403
    target_company_id = company_id or existing_company_id
    if target_company_id is not None and user_id is not None:
        ok, reason = _validate_company_user(str(target_company_id), str(user_id))
        if not ok:
            status = 400 if reason in {"companyId is required", "userId is required"} else 403
            return jsonify({"error": reason}), status
    
    payload["id"] = payload.get("id") or resolved_id
    try:
        payload = _normalize_attribute_payload(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return _vector_upsert_response(
        attribute_store,
        label="attribute update",
        payload=payload,
        transform=_map_attribute_upsert_result,
    )

@app.route("/api/v10/attributes/<attribute_id>", methods=["DELETE"])
def delete_attribute(attribute_id: str):
    """[DEPRECATED] attribute_store devre disi. Bu endpoint artik kullanilmiyor."""
    if not attribute_id:
        return jsonify({"error": "attribute_id is required"}), 400

    # companyId validasyonu (query parameter)
    company_id = request.args.get("companyId") or request.args.get("company_id") or request.args.get("companyid")

    use_external = _should_use_external_id()
    ids, id_kind = _resolve_ids_for_identifier(attribute_store, attribute_id, use_external)
    if not ids:
        return jsonify({"error": "not_found"}), 404
    
    external_ids: list[str | None] = []
    # Her ID için companyId kontrolü
    if company_id:
        for fid in ids:
            entry = attribute_store.get_entry(fid)
            if entry:
                existing_company_id = entry.get("companyId")
                if existing_company_id and str(existing_company_id) != str(company_id):
                    return jsonify({"error": "forbidden", "message": "Bu attribute'ü silme yetkiniz yok."}), 403
                external_ids.append(entry.get("external_id"))
            else:
                external_ids.append(None)
    else:
        for fid in ids:
            entry = attribute_store.get_entry(fid)
            external_ids.append((entry or {}).get("external_id"))
    
    try:
        removed = attribute_store.delete_by_ids(ids)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 500

    clean_external = [eid for eid in external_ids if eid is not None]
    return jsonify({"removed": removed, "attributeIds": clean_external, "identifierType": id_kind})


@app.route("/api/v10/content/search", methods=["POST"])
def search_content_chunks():
    """
    Run a similarity search on the chunk/content FAISS index created via `/api/v10/content/index`.

    JSON body:
        text / vector (optional): Query input; vector skips encoding
        k (int, optional): Number of results to return (default 5).
        filter (dict, optional): Metadata filters applied to stored chunks.
        radius (int, optional): Reconstruct surrounding chunks for more context.
    """
    payload = request.get_json() or {}
    return _chunk_search_response(payload)


@app.route("/api/v10/vector/ingest-web", methods=["POST"])
def ingest_web_legacy():
    """
    Backward-compatible ingest endpoint used by the previous embedding.py service.
    """
    payload = request.get_json() or {}
    text = str(_get_payload_value(payload, "text") or "").strip()
    url = str(_get_payload_value(payload, "url") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400
    if not url:
        return jsonify({"error": "url is required"}), 400

    chunk_size = _parse_int(
        _get_payload_value(payload, "chunk_size", "target_chars"),
        DEFAULT_INDEX_CHUNK_SIZE,
        minimum=1,
    )
    chunk_overlap = _parse_int(
        _get_payload_value(payload, "chunk_overlap", "overlap_chars"),
        DEFAULT_INDEX_CHUNK_OVERLAP,
        minimum=0,
    )
    min_chars = _parse_int(_get_payload_value(payload, "min_chars"), DEFAULT_INDEX_MIN_CHARS, minimum=1)
    if chunk_overlap >= chunk_size:
        return jsonify({"error": "chunk_overlap must be >=0 and smaller than chunk_size"}), 400

    metadata = payload.get("metadata") or {}
    if metadata and not isinstance(metadata, dict):
        return jsonify({"error": "metadata must be an object"}), 400
    metadata = dict(metadata)
    metadata.setdefault("url", url)
    metadata.setdefault("source", "web")

    doc_id = chunk_store.create_document(
        doc_id=_get_payload_value(payload, "doc_id", "docId"),
        doc_type="web",
        source="web",
        metadata=metadata,
    )

    message = {
        "ingest_type": "web",
        "doc_id": doc_id,
        "doc_type": "web",
        "text": text,
        "url": url,
        "metadata": metadata,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "min_chars": min_chars,
    }
    try:
        job_publisher.publish(message)
    except Exception as exc:  # noqa: BLE001
        _log_api_error(
            "ingest_web_enqueue_failed",
            exc=exc,
            status=500,
            context={"docId": doc_id, "url": url},
        )
        chunk_store.update_document_status(doc_id, status="failed", error=str(exc))
        return jsonify({"error": "failed_to_enqueue", "message": str(exc)}), 500

    return jsonify({"doc_id": doc_id, "status": "queued"})


@app.route("/api/v10/vector/ingest-upload", methods=["POST"])
def ingest_upload_legacy():
    """
    Backward-compatible upload ingest endpoint used by the previous embedding.py service.
    """
    payload = request.get_json() or {}
    upload_id = str(_get_payload_value(payload, "upload_id", "uploadId") or "").strip()
    if not upload_id:
        return jsonify({"error": "upload_id is required"}), 400

    try:
        upload_doc = upload_store.get_upload_by_id(upload_id)
    except UploadNotFoundError as exc:
        return jsonify({"error": "upload_not_found", "message": str(exc)}), 404

    chunk_size = _parse_int(
        _get_payload_value(payload, "chunk_size", "target_chars"),
        DEFAULT_INDEX_CHUNK_SIZE,
        minimum=1,
    )
    chunk_overlap = _parse_int(
        _get_payload_value(payload, "chunk_overlap", "overlap_chars"),
        DEFAULT_INDEX_CHUNK_OVERLAP,
        minimum=0,
    )
    min_chars = _parse_int(_get_payload_value(payload, "min_chars"), DEFAULT_INDEX_MIN_CHARS, minimum=1)
    if chunk_overlap >= chunk_size:
        return jsonify({"error": "chunk_overlap must be >=0 and smaller than chunk_size"}), 400

    metadata = payload.get("metadata") or {}
    if metadata and not isinstance(metadata, dict):
        return jsonify({"error": "metadata must be an object"}), 400
    metadata = dict(metadata)
    metadata.setdefault("upload_id", upload_id)
    metadata.setdefault("upload_type", upload_doc.get("uploadType"))

    doc_id = chunk_store.create_document(
        doc_id=_get_payload_value(payload, "doc_id", "docId"),
        doc_type="document",
        source="upload",
        metadata=metadata,
    )
    upload_store.update_upload_status(
        upload_id,
        index_status="pending",
        is_file_opened=False,
        file_open_error=None,
        embedding_doc_id=doc_id,
    )

    message = {
        "ingest_type": "upload",
        "doc_id": doc_id,
        "doc_type": "document",
        "upload_id": upload_id,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "min_chars": min_chars,
        "metadata": metadata,
    }
    try:
        job_publisher.publish(message)
    except Exception as exc:  # noqa: BLE001
        _log_api_error(
            "ingest_upload_enqueue_failed",
            exc=exc,
            status=500,
            context={"docId": doc_id, "uploadId": upload_id},
        )
        chunk_store.update_document_status(doc_id, status="failed", error=str(exc))
        upload_store.update_upload_status(
            upload_id,
            index_status="failed",
            is_file_opened=False,
            file_open_error=str(exc),
        )
        return jsonify({"error": "failed_to_enqueue", "message": str(exc)}), 500

    return jsonify({"doc_id": doc_id, "status": "queued"})


@app.route("/api/v10/vector/chunk-documents/search", methods=["POST"])
def search_chunk_documents():
    """List crawl-page documents derived directly from persisted chunks."""
    payload = request.get_json(silent=True) or {}
    company_id = _get_payload_value(payload, "companyId", "company_id", "companyid")
    if not company_id:
        return jsonify({"error": "companyId is required"}), 400
    try:
        page = max(1, int(payload.get("page") or 1))
        limit = min(5000, max(1, int(payload.get("limit") or 20)))
    except (TypeError, ValueError):
        return jsonify({"error": "page and limit must be integers"}), 400
    scopes = payload.get("scopes") or []
    domains = payload.get("domains") or []
    if not isinstance(scopes, list) or not isinstance(domains, list):
        return jsonify({"error": "scopes and domains must be arrays"}), 400
    result = chunk_store.list_chunk_documents(
        company_id=str(company_id),
        scopes=[scope for scope in scopes if isinstance(scope, dict)],
        domains=[str(domain) for domain in domains],
        page=page,
        limit=limit,
        query=str(payload.get("q") or ""),
        state=str(payload.get("state") or ""),
    )
    return jsonify(result)


@app.route("/api/v10/vector/document/<doc_id>", methods=["GET"])
def get_vector_document_legacy(doc_id: str):
    """
    Backward-compatible document status endpoint used by the previous embedding.py service.
    """
    company_id = (
        request.args.get("companyId")
        or request.args.get("company_id")
        or request.args.get("companyid")
    )
    doc = chunk_store.get_document(doc_id)
    if doc and company_id:
        doc_company_id = str(
            doc.get("company_id")
            or (doc.get("metadata") or {}).get("companyId")
            or ""
        )
        if doc_company_id and doc_company_id != str(company_id):
            return jsonify({"error": "not_found"}), 404
    if not doc and company_id:
        # Legacy direct-fetcher ingestion wrote valid chunks without a parent
        # embedding_documents row. The audit API treats the chunk group as a
        # virtual parent instead of requiring a ContentDocument.
        doc = chunk_store.get_chunk_document(doc_id, company_id=str(company_id))
    if not doc:
        return jsonify({"error": "not_found"}), 404

    response = _serialize_chunk_document(doc)
    include_chunks = (request.args.get("include_chunks") or "").strip().lower() in {"1", "true", "yes"}
    if include_chunks:
        raw_page = request.args.get("page")
        raw_limit = request.args.get("limit")
        if raw_page is not None or raw_limit is not None:
            try:
                page = max(1, int(raw_page or 1))
                limit = min(100, max(1, int(raw_limit or 20)))
            except (TypeError, ValueError):
                return jsonify({"error": "page and limit must be integers"}), 400
            chunk_page = chunk_store.get_chunks_page_by_doc(
                doc_id,
                page=page,
                limit=limit,
                query=request.args.get("q") or "",
                ingest_version=doc.get("active_ingest_version"),
            )
            response["chunks"] = [_serialize_chunk_entry(chunk) for chunk in chunk_page["chunks"]]
            response["previous_chunk"] = (
                _serialize_chunk_entry(chunk_page["previous_chunk"])
                if chunk_page["previous_chunk"]
                else None
            )
            response["total"] = chunk_page["total"]
            response["document_total"] = chunk_page["document_total"]
            response["page"] = chunk_page["page"]
            response["limit"] = chunk_page["limit"]
            response["total_pages"] = chunk_page["total_pages"]
        else:
            # Legacy callers keep receiving the complete list when no paging
            # parameters are supplied.
            chunks = chunk_store.get_chunks_by_doc(
                doc_id,
                ingest_version=doc.get("active_ingest_version"),
            )
            response["chunks"] = [_serialize_chunk_entry(chunk) for chunk in chunks]
    return jsonify(response)


@app.route("/api/v10/content/index/deactivate", methods=["POST"])
def deactivate_document():
    """
    Soft-disable a document's embeddings without touching FAISS.

    JSON body:
        documentId (str, required)
        companyId (str, optional): Used to update contentdocuments.index.state
    """
    payload = request.get_json() or {}
    document_id = _get_payload_value(payload, "documentId", "document_id", "documentid")
    company_id = _get_payload_value(payload, "companyId", "company_id", "companyid")
    if not document_id:
        return jsonify({"error": "documentId is required"}), 400

    quota_intent = _prepare_document_index_quota_release(
        str(document_id),
        str(company_id) if company_id else None,
        purpose="deactivate",
    )
    # Mark embedding_documents as disabled
    try:
        updated = chunk_store.update_document_status(str(document_id), status="disabled")
        if not updated:
            virtual_document = chunk_store.get_chunk_document(
                str(document_id),
                company_id=str(company_id) if company_id else None,
            )
            if not virtual_document:
                return jsonify({"error": "not_found"}), 404
            chunk_store.create_document(
                doc_id=str(document_id),
                source=virtual_document.get("source") or "fetcher_page",
                metadata=virtual_document.get("metadata") or {},
                company_id=str(company_id or virtual_document.get("company_id") or "") or None,
                user_id=virtual_document.get("user_id"),
                title=virtual_document.get("title"),
                status="disabled",
            )
    except Exception as exc:  # noqa: BLE001
        _log_api_error(
            "deactivate_document_failed",
            exc=exc,
            status=500,
            context={"documentId": str(document_id)},
        )
        return jsonify({"error": f"failed to update document status: {exc}"}), 500

    _deactivate_index_state(company_id, str(document_id), state="disabled")
    quota_release = _release_document_index_quota(str(document_id), quota_intent)
    if not quota_release.get("ok"):
        return jsonify({
            "error": "index_quota_release_failed",
            "documentId": str(document_id),
            "state": "disabled",
            "retryable": True,
            "details": quota_release.get("failed"),
        }), 502
    return jsonify({"documentId": str(document_id), "state": "disabled"})


@app.route("/api/v10/content/document/<doc_id>/reconstruct", methods=["GET"])
def reconstruct_document(doc_id: str):
    """
    Rebuild and return the concatenated text for a document from its stored chunks.
    """
    doc_info = chunk_store.get_documents_by_ids([doc_id]).get(doc_id)
    if doc_info and str(doc_info.get("status")).lower() in {"disabled", "removed"}:
        return jsonify({"error": "document_disabled", "documentId": doc_id, "status": doc_info.get("status")}), 409

    chunks = chunk_store.get_chunks_by_doc(doc_id)
    if not chunks:
        return jsonify({"error": "not_found", "documentId": doc_id}), 404

    text = _reconstruct_from_chunks(chunks)
    return jsonify(
        {
            "documentId": doc_id,
            "status": (doc_info or {}).get("status"),
            "chunkCount": len(chunks),
            "text": text,
        }
    )


def _remove_chunk_vectors(chunks: list[dict], fallback_company_id) -> tuple[int, dict[str, int]]:
    """
    Chunk'ların vektörlerini AİT OLDUKLARI firma index'inden siler.

    Neden gruplama: `companyId` bu endpoint'te OPSİYONEL ve tinnten-server onu
    her zaman göndermiyor. Eskiden gönderilmediğinde `get_company_chunk_engine(None)`
    global engine'e düşüyordu; per-company açıkken bu, silmeyi SESSİZ bir no-op
    yapardı — chunk metadata gider, vektör firma index'inde SONSUZA DEK kalırdı
    (kimliği de kaybolduğu için sonradan toplanamaz, ancak tam yeniden inşa ile).
    Bu yüzden firmayı payload'a değil, chunk'ın KENDİSİNE soruyoruz; payload
    yalnızca chunk'ta firma bilgisi hiç yoksa yedek olarak kullanılır.

    Dönüş: (toplam_silinen, firma_bazlı_silinen).
    """
    by_company: dict[str, list[int]] = {}
    for chunk in chunks:
        if "faiss_id" not in chunk:
            continue
        cid = _chunk_company_id(chunk) or (str(fallback_company_id or "").strip() or "")
        by_company.setdefault(cid, []).append(int(chunk["faiss_id"]))

    removed_total = 0
    removed_by_company: dict[str, int] = {}
    for cid, ids in by_company.items():
        unique_ids = sorted(set(ids))
        removed = get_company_chunk_engine(cid or None).remove_ids(unique_ids)
        removed_total += removed
        removed_by_company[cid or "__global__"] = removed
        if removed < len(unique_ids):
            app.logger.warning(
                "faiss remove incomplete companyId=%s requested=%s removed=%s index=%s",
                cid or "(global)",
                len(unique_ids),
                removed,
                _company_chunk_index_path(cid or None),
            )
    return removed_total, removed_by_company


@app.route("/api/v10/content/index/remove", methods=["POST"])
def remove_document():
    """
    Remove a document from content search.

    Modes:
        soft       — keep FAISS vectors, delete chunk metadata, mark removed.
                     DEFAULT, and the mode tinnten-server sends.
                     UYARI: yetim vektörlerin ID'leri KALICI OLARAK KAYBOLUR —
                     onları taşıyan chunk satırları aynı istekte siliniyor ve
                     hiçbir yerde kalıcılaştırılmıyor. Dolayısıyla bunları
                     toplayacak bir "janitor" işi YAZILAMAZ; biriken israfın
                     tek çaresi firma indeksinin TAM YENİDEN İNŞASIDIR.
                     Drift `GET /api/v10/company/<id>/index-stats` ile ölçülür.
        deactivate — remove FAISS vectors so the doc no longer appears in
                     semantic search, but keep chunk metadata in Mongo for
                     audit/history. This is the right choice when a user
                     "deletes" a tracked website from their dashboard.
        hard       — remove FAISS vectors AND chunk metadata. Use for full
                     cleanup (e.g. GDPR erasure).

    JSON body:
        documentId (str, required)
        companyId (str, optional): Used to update contentdocuments.index.state
        mode (str, optional): soft|deactivate|hard
    """
    payload = request.get_json() or {}
    document_id = _get_payload_value(payload, "documentId", "document_id", "documentid")
    company_id = _get_payload_value(payload, "companyId", "company_id", "companyid")
    if not document_id:
        return jsonify({"error": "documentId is required"}), 400

    raw_mode = (
        request.args.get("mode")
        or _get_payload_value(payload, "mode", "removeMode", "remove_mode")
        or CONTENT_REMOVE_MODE
    )
    remove_mode = str(raw_mode or "").strip().lower()
    if remove_mode not in {"soft", "deactivate", "hard"}:
        return jsonify({"error": "mode must be one of: soft, deactivate, hard"}), 400
    if INDEX_QUOTA_ENABLED and remove_mode == "soft":
        # Soft delete drops the chunk→FAISS id map but leaves physical vectors
        # behind. Releasing vectorBytes after that would make exact quota usage
        # lower than the real index and the orphan could only be fixed by a full
        # rebuild, so quota-enabled deployments must use deactivate or hard.
        return jsonify({
            "error": "soft_remove_disabled_with_index_quota",
            "allowedModes": ["deactivate", "hard"],
        }), 409

    doc_id_str = str(document_id)
    quota_intent = _prepare_document_index_quota_release(
        doc_id_str,
        str(company_id) if company_id else None,
        purpose="remove",
    )
    chunks = chunk_store.get_chunks_by_doc(doc_id_str)
    faiss_ids = sorted({int(c["faiss_id"]) for c in chunks if "faiss_id" in c})

    should_remove_faiss = remove_mode in {"hard", "deactivate"}
    should_delete_chunks = remove_mode in {"soft", "hard"}

    faiss_removed = 0
    faiss_removed_by_company: dict[str, int] = {}
    if should_remove_faiss:
        app.logger.info(
            "%s remove requested for documentId=%s faiss_ids=%s",
            remove_mode.capitalize(),
            doc_id_str,
            len(faiss_ids),
        )
        try:
            # Per-company FAISS: vektörler AİT OLDUKLARI firmanın index'inden
            # silinir — firma payload'dan değil chunk'tan çözülür, çünkü
            # `companyId` opsiyonel ve her zaman gönderilmiyor (bkz.
            # `_remove_chunk_vectors`). Böylece bir firmanın silmesi diğer
            # firmaların index'ine dokunmaz ve sessiz no-op olmaz.
            faiss_removed, faiss_removed_by_company = _remove_chunk_vectors(chunks, company_id)
        except Exception as exc:  # noqa: BLE001
            _log_api_error(
                f"{remove_mode}_remove_failed",
                exc=exc,
                status=500,
                context={"documentId": doc_id_str, "faissIdCount": len(faiss_ids)},
            )
            return jsonify({"error": f"failed to remove from FAISS: {exc}"}), 500
    else:
        app.logger.warning(
            "Soft remove applied for documentId=%s (skipping FAISS mutation, "
            "orphaned_vectors=%s — recoverable only by full index rebuild)",
            doc_id_str,
            len(faiss_ids),
        )

    # Keep chunk metadata until the central release succeeds. If the quota
    # service is temporarily unavailable, the durable intent plus these rows
    # make the same DELETE safely retryable instead of leaking used quota.
    deleted_chunks = 0
    chunk_store.update_document_status(doc_id_str, status="removed", error=None)

    _deactivate_index_state(company_id, doc_id_str, state="removed")
    quota_release = _release_document_index_quota(doc_id_str, quota_intent)
    if not quota_release.get("ok"):
        return jsonify({
            "error": "index_quota_release_failed",
            "documentId": doc_id_str,
            "state": "removed",
            "retryable": True,
            "details": quota_release.get("failed"),
        }), 502

    if should_delete_chunks:
        # soft/hard: chunk metadata is wiped only after quota settlement.
        deleted_chunks = chunk_store.delete_chunks_by_doc(doc_id_str)
        chunk_store.update_document_status(
            doc_id_str, status="removed", chunk_count=0, error=None
        )

    return jsonify(
        {
            "documentId": doc_id_str,
            "mode": remove_mode,
            "faissRequested": len(faiss_ids),
            "faissRemoved": faiss_removed,
            # "pending" DEĞİL: bunlar bekleyen iş değil, kalıcı yetim vektörler.
            "faissOrphaned": max(0, len(faiss_ids) - faiss_removed),
            # Hangi firma index'inden kaç vektör düştü — silme sessizce global'e
            # kaymışsa burada "__global__" olarak görünür.
            "faissRemovedByCompany": faiss_removed_by_company,
            "chunksDeleted": deleted_chunks,
            "chunksRetained": len(chunks) - deleted_chunks,
            "state": "removed",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )


@app.route("/api/v10/content/index/remove/domain", methods=["POST"])
def remove_domain_index():
    """
    Bir firmanın bir DOMAIN'e ait TÜM per-sayfa doc'larını index'ten kaldırır.

    Per-company FAISS'te vektörler firmanın KENDİ index'inden silinir; aynı
    domaini paylaşan DİĞER firmaların index'ine dokunulmaz. Crawl verisine de
    dokunmaz (o fetcher tarafında owner-scoped yönetilir). Böylece "kullanıcı
    domaini silince heryerden siliniyor" sorunu çözülür — sadece silen firma.

    Body: { companyId (req), domain (req), mode: soft|deactivate|hard (default hard) }
      hard       — FAISS vektörleri + chunk metadata silinir (tam temizlik).
      deactivate — FAISS vektörleri silinir, chunk'lar audit için kalır.
      soft       — chunk'lar silinir, FAISS mutasyonu yok. Yetim vektörler kalıcıdır
                   (kimlikleri kaybolur); temizlik yalnızca tam yeniden inşa ile.
    """
    payload = request.get_json(silent=True) or {}
    company_id = _get_payload_value(payload, "companyId", "company_id", "companyid")
    domain = _normalize_domain_value(_get_payload_value(payload, "domain"))
    if not company_id or not domain:
        return jsonify({"error": "companyId and domain are required"}), 400
    remove_mode = str(payload.get("mode") or "hard").lower()
    if remove_mode not in {"soft", "deactivate", "hard"}:
        return jsonify({"error": "mode must be one of: soft, deactivate, hard"}), 400
    if INDEX_QUOTA_ENABLED and remove_mode == "soft":
        return jsonify({
            "error": "soft_remove_disabled_with_index_quota",
            "allowedModes": ["deactivate", "hard"],
        }), 409

    info = chunk_store.get_chunk_index_by_company_domain(company_id, domain)
    faiss_ids = info["faiss_ids"]
    doc_ids = info["doc_ids"]
    quota_intents = {
        str(doc_id): _prepare_document_index_quota_release(
            str(doc_id), str(company_id), purpose="remove-domain"
        )
        for doc_id in doc_ids
    }

    should_remove_faiss = remove_mode in {"hard", "deactivate"}
    should_delete_chunks = remove_mode in {"soft", "hard"}

    faiss_removed = 0
    if should_remove_faiss and faiss_ids:
        try:
            # SADECE bu firmanın index'inden sil.
            faiss_removed = get_company_chunk_engine(company_id).remove_ids(faiss_ids)
        except Exception as exc:  # noqa: BLE001
            _log_api_error(
                "remove_domain_faiss_failed",
                exc=exc,
                status=500,
                context={"companyId": company_id, "domain": domain, "faissIdCount": len(faiss_ids)},
            )
            return jsonify({"error": f"failed to remove from FAISS: {exc}"}), 500

    quota_failures = []
    for did in doc_ids:
        chunk_store.update_document_status(did, status="removed", error=None)
        _deactivate_index_state(company_id, did, state="removed")
        quota_release = _release_document_index_quota(
            str(did), quota_intents.get(str(did)) or {}
        )
        if not quota_release.get("ok"):
            quota_failures.append(
                {"documentId": str(did), "details": quota_release.get("failed")}
            )

    if quota_failures:
        return jsonify({
            "error": "index_quota_release_failed",
            "companyId": company_id,
            "domain": domain,
            "state": "removed",
            "retryable": True,
            "details": quota_failures,
        }), 502

    deleted_chunks = 0
    if should_delete_chunks:
        deleted_chunks = chunk_store.delete_chunks_by_company_domain(company_id, domain)

    return jsonify(
        {
            "companyId": company_id,
            "domain": domain,
            "mode": remove_mode,
            "docs": len(doc_ids),
            "faissRemoved": faiss_removed,
            "chunksDeleted": deleted_chunks,
            "state": "removed",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )


def _publish_content_index_message(
    *,
    company_id: str,
    document_id: str,
    options: dict,
    trigger: str,
    job_id: str,
    user_id: str | None,
    attempt: int | None = None,
) -> str | None:
    message = {
        "companyId": company_id,
        "documentIds": [document_id],
        "options": options,
        "trigger": trigger,
        "jobId": job_id,
    }
    if user_id:
        message["userId"] = user_id
    if attempt is not None:
        message["attempt"] = int(attempt)

    app.logger.info(
        "Publishing content index job (queue=%s companyId=%s documentId=%s jobId=%s)",
        getattr(job_publisher, "queue_name", None),
        company_id,
        document_id,
        job_id,
    )

    publish_retries = max(1, int(CONTENT_INDEX_PUBLISH_RETRIES or 1))
    publish_delay = float(CONTENT_INDEX_PUBLISH_RETRY_DELAY_SECONDS or 0)
    last_exc: Exception | None = None
    for attempt in range(1, publish_retries + 1):
        try:
            job_publisher.publish(message)
            last_exc = None
            app.logger.info(
                "Content index job published (queue=%s companyId=%s documentId=%s jobId=%s)",
                getattr(job_publisher, "queue_name", None),
                company_id,
                document_id,
                job_id,
            )
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < publish_retries and publish_delay > 0:
                app.logger.warning(
                    "Failed to enqueue indexing job (attempt %s/%s); retrying in %ss: %s",
                    attempt,
                    publish_retries,
                    publish_delay,
                    exc,
                )
                time.sleep(publish_delay)

    if last_exc is None:
        return None
    _log_api_error(
        "content_index_publish_failed",
        exc=last_exc,
        status=503,
        context={"companyId": company_id, "documentId": document_id, "jobId": job_id},
    )
    return f"failed to enqueue indexing job: {last_exc}"


def _queue_content_index_payload(payload: dict, *, default_trigger: str) -> tuple:
    company_id = _get_payload_value(payload, "companyId", "company_id", "companyid")
    company_id = str(company_id) if company_id else None

    document_id = _get_payload_value(payload, "documentId", "document_id", "documentid")
    if document_id:
        document_id = str(document_id)
    else:
        document_id = str(uuid.uuid4())

    user_id = _get_payload_value(payload, "userId", "user_id", "userid")
    if user_id is not None:
        user_id = str(user_id)

    trigger = _get_payload_value(payload, "trigger") or default_trigger
    job_id = _get_payload_value(payload, "jobId", "job_id")
    if job_id:
        job_id = str(job_id)
    else:
        job_id = str(uuid.uuid4())

    raw_attempt = _get_payload_value(
        payload, "attempt", "attemptVersion", "attempt_version"
    )
    attempt = None
    if raw_attempt is not None:
        try:
            attempt = int(raw_attempt)
        except (TypeError, ValueError):
            return jsonify({"error": "attempt must be a positive integer"}), 400
        if attempt < 1:
            return jsonify({"error": "attempt must be a positive integer"}), 400

    raw_options = payload.get("indexOptions") or payload.get("options") or {}
    try:
        options = normalize_index_options(
            raw_options,
            default_chunk_size=DEFAULT_INDEX_CHUNK_SIZE,
            default_chunk_overlap=DEFAULT_INDEX_CHUNK_OVERLAP,
            default_min_chars=DEFAULT_INDEX_MIN_CHARS,
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"invalid index options: {exc}"}), 400

    metadata_payload = payload.get("metadata") or {}
    if metadata_payload and not isinstance(metadata_payload, dict):
        return jsonify({"error": "metadata must be an object"}), 400

    existing_doc = content_store.get_document(company_id, document_id)
    existing_index = existing_doc.get("index") if isinstance(existing_doc, dict) else None
    # Sayfa bazli "indexten cikar" kalici bir kullanici kararidir. Fetcher daha
    # sonra ayni URL'de icerik degisikligi gorurse normal fan-out istegi 202 alir
    # fakat dokumani sessizce yeniden aktive etmez. Acik kullanici reindex'i
    # farkli trigger ile gelir ve bu kapidan bilincli olarak gecer.
    if (
        isinstance(existing_index, dict)
        and existing_index.get("enabled") is False
        and str(trigger or "") in {"fetcher_page", "fetcher_initial"}
    ):
        return jsonify({
            "queued": False,
            "documentId": document_id,
            "state": "disabled",
            "skipped": "document_disabled",
        }), 202
    metadata = {}
    if isinstance(existing_doc, dict) and isinstance(existing_doc.get("metadata"), dict):
        metadata.update(existing_doc["metadata"])
    metadata.update(metadata_payload)

    # Identity and tenancy fields are not caller-defined metadata.  Search has
    # to read legacy chunks through ``metadata.companyId`` as well as the
    # canonical top-level field, so retaining a stale/injected value here can
    # make one company's chunk visible to another company's query.  Stamp the
    # request/document identity authoritatively and remove aliases which could
    # otherwise disagree with it.
    for alias in (
        "companyId", "company_id", "companyid",
        "documentId", "document_id", "documentid",
        "userId", "user_id", "userid",
        "jobId", "job_id",
        "indexAttempt", "attempt", "attemptVersion", "attempt_version",
    ):
        metadata.pop(alias, None)
    if company_id:
        metadata["companyId"] = company_id
    metadata["documentId"] = document_id
    metadata["jobId"] = job_id
    if attempt is not None:
        metadata["indexAttempt"] = attempt

    authoritative_user_id = None
    if isinstance(existing_doc, dict):
        authoritative_user_id = _get_payload_value(
            existing_doc, "userId", "user_id", "userid"
        )
    authoritative_user_id = authoritative_user_id or user_id
    if authoritative_user_id:
        authoritative_user_id = str(authoritative_user_id)
        metadata["userId"] = authoritative_user_id
        user_id = authoritative_user_id

    # Existing ContentDocument scope is server-owned.  For a new direct
    # document the supplied metadata remains the only available scope hint;
    # once a row exists its top-level value wins over stale legacy metadata.
    for canonical, aliases in (
        ("spaceId", ("spaceId", "space_id", "spaceid")),
        ("collectionId", ("collectionId", "collection_id", "collectionid")),
        ("fileId", ("fileId", "file_id", "fileid")),
    ):
        supplied = next((metadata_payload.get(key) for key in aliases if metadata_payload.get(key)), None)
        stored = (
            _get_payload_value(existing_doc, *aliases)
            if isinstance(existing_doc, dict)
            else None
        )
        for alias in aliases:
            metadata.pop(alias, None)
        resolved = stored or supplied
        if resolved:
            metadata[canonical] = str(resolved)

    requested_upload_id = _get_payload_value(payload, "uploadId", "upload_id", "uploadid")
    stored_upload_id = (
        _get_payload_value(existing_doc, "uploadId", "upload_id", "uploadid")
        if isinstance(existing_doc, dict)
        else None
    )
    if stored_upload_id and requested_upload_id and str(stored_upload_id) != str(requested_upload_id):
        return jsonify({"error": "uploadId does not match the existing document"}), 409
    upload_id = stored_upload_id or requested_upload_id
    if upload_id:
        upload_id = str(upload_id)

    text = payload.get("text")
    if text is not None and not isinstance(text, str):
        return jsonify({"error": "text must be a string"}), 400

    url = payload.get("url")
    if url is not None and not isinstance(url, str):
        return jsonify({"error": "url must be a string"}), 400
    if not url and isinstance(existing_doc, dict):
        existing_url = existing_doc.get("url")
        if isinstance(existing_url, str) and existing_url.strip():
            url = existing_url

    source_payload = payload.get("source")
    if source_payload is not None and not isinstance(source_payload, dict):
        return jsonify({"error": "source must be an object"}), 400

    source = None
    if isinstance(source_payload, dict) and source_payload:
        source = dict(source_payload)
    elif upload_id:
        source = {"type": "upload", "uploadId": upload_id}
    elif text:
        cleaned_text = text.strip()
        if not cleaned_text:
            return jsonify({"error": "text cannot be empty"}), 400
        source = {"type": "text", "text": text}
        metadata.setdefault("textSize", len(text))
    elif url:
        trimmed_url = url.strip()
        if not trimmed_url:
            return jsonify({"error": "url cannot be empty"}), 400
        source = {"type": "import_url", "url": trimmed_url}
        metadata.setdefault("url", trimmed_url)
    elif (
        isinstance(existing_index, dict)
        and isinstance(existing_index.get("source"), dict)
    ):
        # The Node model owns top-level `source` as a string enum. Embedding
        # request details live below index.source, so a later reindex without
        # an explicit source must read the canonical nested value.
        source = dict(existing_index["source"])
    elif isinstance(existing_doc, dict) and isinstance(existing_doc.get("source"), dict):
        source = dict(existing_doc["source"])
    else:
        return jsonify({"error": "uploadId, text, url, or source is required for new documents"}), 400

    source_type = source.get("type") or source.get("source")
    source_type = str(source_type or "text").lower()
    if source_type in {"fetcher", "crawler"}:
        source_type = "fetcher_crawl"
    source["type"] = source_type
    source["source"] = source_type

    if source_type in {"import_url", "url", "web"}:
        source["type"] = "import_url"
        source["source"] = "import_url"
        source_url = source.get("url") or url
        source_url = str(source_url or "").strip()
        if not source_url:
            return jsonify({"error": "url source requires url"}), 400
        source["url"] = source_url
        metadata.setdefault("url", source_url)

    if source_type == "upload":
        source_upload_id = (
            source.get("uploadId")
            or source.get("upload_id")
            or source.get("uploadid")
            or upload_id
        )
        source_upload_id = str(source_upload_id or "").strip()
        if not source_upload_id:
            return jsonify({"error": "upload source requires uploadId"}), 400
        if upload_id and source_upload_id != upload_id:
            return jsonify({"error": "upload source does not match document uploadId"}), 409
        upload_id = upload_id or source_upload_id
        source["uploadId"] = source_upload_id
        for alias in ("uploadId", "upload_id", "uploadid"):
            metadata.pop(alias, None)
        metadata["uploadId"] = source_upload_id

    if source_type == "text":
        source_text = source.get("text")
        if source_text is None:
            source_text = text
        if not isinstance(source_text, str) or not source_text.strip():
            return jsonify({"error": "text source requires non-empty text"}), 400
        # Üst sınır: bkz. MAX_INDEX_TEXT_CHARS. Kuyruğa girmeden ÖNCE kırpılır —
        # worker'a ulaşan bir kaçak doküman tüm pipeline'ı kilitler.
        original_len = len(source_text)
        if MAX_INDEX_TEXT_CHARS > 0 and original_len > MAX_INDEX_TEXT_CHARS:
            source_text = source_text[:MAX_INDEX_TEXT_CHARS]
            metadata["truncatedFrom"] = original_len
            metadata["truncatedReason"] = "max_index_text_chars"
            app.logger.warning(
                "[content-index] metin kırpıldı: %s -> %s karakter (url=%s company=%s)",
                original_len,
                MAX_INDEX_TEXT_CHARS,
                metadata.get("url"),
                metadata.get("companyId"),
            )
        source["text"] = source_text
        metadata.setdefault("textSize", len(source_text))

    if source_type == "fetcher_crawl":
        raw_domain = (
            source.get("domain")
            or source.get("domainId")
            or source.get("domain_id")
            or _get_payload_value(payload, "domain", "domainId", "domain_id")
            or metadata.get("domain")
            or metadata.get("fetcherDomain")
        )
        domain = _normalize_domain_value(raw_domain)
        if not domain:
            return jsonify({"error": "fetcher_crawl source requires domain"}), 400
        source["domain"] = domain
        metadata.setdefault("domain", domain)
        metadata.setdefault("fetcherDomain", domain)

        fetcher_key_aliases = {
            "pageLimit": ("pageLimit", "limit", "maxPages"),
            "fetchedFrom": ("fetchedFrom", "startDate"),
            "fetchedTo": ("fetchedTo", "endDate"),
            "storagePreference": ("storagePreference", "preferStorage", "storage"),
        }
        for canonical_key, aliases in fetcher_key_aliases.items():
            value = _get_payload_value(source, *aliases)
            if value is None:
                value = _get_payload_value(payload, *aliases)
            if value is None:
                continue
            if canonical_key == "pageLimit":
                value = _parse_int(value, 50, minimum=1)
            source[canonical_key] = value

        raw_page_urls = (
            _get_payload_value(source, "pageUrls", "page_urls", "urls", "pages", "crawlPages")
            or _get_payload_value(payload, "pageUrls", "page_urls", "urls", "pages", "crawlPages")
        )
        page_urls = _extract_page_urls(raw_page_urls)
        if page_urls:
            source["pageUrls"] = page_urls
            metadata.setdefault("requestedPageCount", len(page_urls))

    doc_type = options.get("scope")
    if not doc_type and isinstance(existing_doc, dict):
        doc_type = existing_doc.get("docType") or existing_doc.get("type")
    if doc_type:
        source.setdefault("docType", doc_type)
        metadata.setdefault("scope", doc_type)

    title = payload.get("title") or metadata.get("title")
    if not title and isinstance(existing_doc, dict):
        title = existing_doc.get("title") or existing_doc.get("name")

    app.logger.info(
        "Content index request received (companyId=%s documentId=%s jobId=%s source=%s)",
        company_id,
        document_id,
        job_id,
        source_type,
    )

    try:
        doc = content_store.upsert_document_with_source(
            company_id=company_id,
            document_id=document_id,
            source=source,
            metadata=metadata,
            options=options,
            job_id=job_id,
            user_id=user_id,
            trigger=trigger,
            title=title,
            doc_type=doc_type,
            attempt=attempt,
            expected_job_id=(
                existing_index.get("jobId")
                if isinstance(existing_index, dict)
                else None
            ),
        )
    except IndexJobConflictError as exc:
        return jsonify({
            "error": "a newer index request already owns this document",
            "queued": False,
            "documentId": document_id,
            "jobId": job_id,
            "currentJobId": exc.current_job_id,
            "currentAttempt": exc.current_attempt,
            "state": "superseded",
        }), 409
    except Exception as exc:  # noqa: BLE001
        _log_api_error(
            "content_index_prepare_failed",
            exc=exc,
            status=500,
            context={
                "companyId": company_id,
                "documentId": document_id,
                "jobId": job_id,
                "source": source.get("type"),
            },
        )
        if source_type == "upload" and str(trigger).strip().lower() == "upload_scan_clean":
            try:
                upload_store.update_upload_status(
                    str(source.get("uploadId") or upload_id),
                    index_status="failed",
                    is_file_opened=False,
                    file_open_error=f"failed to prepare document: {exc}",
                )
            except Exception:
                pass
        return jsonify({"error": f"failed to prepare document: {exc}"}), 500

    try:
        content_store.append_log_entry(
            company_id=company_id,
            document_id=document_id,
            job_id=job_id,
            level="info",
            message="Index job queued via API.",
            state="queued",
            user_id=user_id,
            trigger=trigger,
            details={"source": source.get("type"), "options": options},
        )
    except Exception:
        pass

    publish_error = _publish_content_index_message(
        company_id=company_id,
        document_id=document_id,
        options=options,
        trigger=trigger,
        job_id=job_id,
        user_id=user_id,
        attempt=attempt,
    )
    if publish_error is not None:
        try:
            content_store.update_index_fields(
                company_id=company_id,
                document_id=document_id,
                state="failed",
                error=publish_error,
                job_id=job_id,
                trigger=trigger,
                options=options,
                user_id=user_id,
            )
        except Exception as state_exc:  # noqa: BLE001
            app.logger.warning(
                "Failed to persist publish failure state for %s: %s",
                document_id,
                state_exc,
            )
        try:
            content_store.append_log_entry(
                company_id=company_id,
                document_id=document_id,
                job_id=job_id,
                level="error",
                message=publish_error,
                state="failed",
                user_id=user_id,
                trigger=trigger,
            )
        except Exception:
            pass
        if source_type == "upload" and str(trigger).strip().lower() == "upload_scan_clean":
            try:
                upload_store.update_upload_status(
                    str(source.get("uploadId") or upload_id),
                    index_status="failed",
                    is_file_opened=False,
                    file_open_error=publish_error,
                )
            except Exception:
                pass
        return jsonify({"error": publish_error}), 503

    index_state = doc.get("index", {}) if isinstance(doc, dict) else {}
    response = {
        "queued": True,
        "documentId": document_id,
        "jobId": job_id,
        "attempt": attempt,
        "state": index_state.get("state", "queued"),
        "source": source_type,
        "options": options,
    }
    return jsonify(response), 202


@app.route("/api/v10/content/index", methods=["POST"])
def queue_content_index():
    """
    Queue a content document for indexing.

    JSON body:
        companyId (str, required)
        documentId (str, optional - generates UUID if omitted)
        uploadId (str, optional)
        text (str, optional)
        url (str, optional)
        source (dict, optional): supports fetcher_crawl with domain/pageLimit/fetchedFrom/fetchedTo/storagePreference
        indexOptions / options (dict, optional)
        metadata (dict, optional)
        trigger (str, optional)
        userId (str, optional)
    """
    try:
        payload = request.get_json(force=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON payload"}), 400
    return _queue_content_index_payload(payload, default_trigger="api")


@app.route("/api/v10/company/<company_id>/provision-faiss", methods=["POST"])
def provision_company_faiss(company_id):
    """
    Firma oluşturulduğunda o firmanın per-company FAISS index'ini ÖN-OLUŞTURUR
    (spec: firma-create → FAISS). İdempotent + best-effort: server bunu
    fire-and-forget çağırır, başarısızlık firma oluşturmayı BLOKLAMAZ.
    PER_COMPANY_FAISS_ENABLED KAPALIYKEN no-op 200 döner (ingest zaten lazy-create
    yapar; bayrak açılınca boş index önceden var olur → firma-create doğrulanabilir
    bir sinyal + ilk ingest'te "index yok" gecikmesi olmaz).
    """
    cid = str(company_id or "").strip()
    if not cid:
        return jsonify({"error": "company_id required"}), 400
    # Sanitizasyondan sonra boşalan id (ör. "..", "!!!") firma index'i ÜRETEMEZ —
    # `_company_chunk_index_path` böyle bir id'de GLOBAL yola düşer. Erken
    # reddetmezsek burada global index'i "firma provision'ı" diye yaratırdık.
    if not sanitize_company_id(cid):
        return jsonify({"error": "company_id is not a valid index identifier"}), 400
    if not PER_COMPANY_FAISS_ENABLED:
        return jsonify({"ok": True, "companyId": cid, "skipped": "feature_disabled"}), 200
    try:
        engine = get_company_chunk_engine(cid)
        info = engine.ensure_index_persisted()
        return jsonify({"ok": True, "companyId": cid, **info}), 200
    except Exception as exc:  # noqa: BLE001
        _log_api_error("provision_company_faiss", exc=exc)
        return jsonify({"ok": False, "companyId": cid, "error": str(exc)}), 500


@app.route("/api/v10/company/<company_id>/index-stats", methods=["GET"])
def company_index_stats(company_id):
    """
    Firma indeks sağlığı — CMS drift göstergesinin veri kaynağı.

    İŞARET KONVANSİYONU (CMS bunlara göre iki AYRI alarm gösterir):
      drift = mongoActiveChunks - ntotal
        > 0 → Mongo'da olup FAISS'te olmayan chunk'lar = ARAMA İÇERİK KAÇIRIYOR (acil)
      orphanEstimate = max(0, ntotal - mongoActiveChunks)
        > 0 → FAISS'te karşılığı olmayan yetim vektörler = ALAN İSRAFI (rutin)

    Yetim vektörlerin KİMLİĞİ geri kazanılamaz (soft delete'te chunk satırı aynı
    istekte siliniyor), bu yüzden burada bir sayı döneriz, liste değil. Düzeltmenin
    tek yolu tam yeniden inşadır.

    ntotal `ensure_index_persisted()` üzerinden okunur: diskten reload eder, yani
    ayrı process olan ingest worker'ın yazdığını da görür. `EmbeddingEngine.count()`
    reload etmediği için burada KULLANILAMAZ (bayat değer döner).
    YAN ETKİ: index dosyası yoksa boş bir index yaratır (idempotent provision).
    """
    cid = str(company_id or "").strip()
    if not cid:
        return jsonify({"error": "company_id required"}), 400
    # Geçersiz id global index'e düşer ve GLOBAL ntotal'ı bu firmanınmış gibi
    # raporlardık — CMS'teki drift alarmını tamamen yanlış beslerdi.
    if not sanitize_company_id(cid):
        return jsonify({"error": "company_id is not a valid index identifier"}), 400

    try:
        engine = get_company_chunk_engine(cid)
        info = engine.ensure_index_persisted()
        ntotal = int(info.get("ntotal") or 0)
        index_path = info.get("path") or engine.index_path
        try:
            index_bytes = int(os.path.getsize(index_path))
        except OSError:
            index_bytes = None

        mongo_chunks = chunk_store.count_chunks_by_company(cid)
        mongo_active = chunk_store.count_active_chunks_by_company(cid)
        duplicate_stats = chunk_store.active_chunk_duplicate_stats_by_company(
            cid, int(request.args.get("duplicate_samples") or 50000)
        )
        embedding_profile = chunk_store.active_chunk_embedding_profile_by_company(
            cid, int(request.args.get("profile_samples") or 50000)
        )
        drift = mongo_active - ntotal
        denom = mongo_active or ntotal or 0

        return jsonify({
            "ok": True,
            "companyId": cid,
            "indexPath": index_path,
            "ntotal": ntotal,
            "indexBytes": index_bytes,
            "indexDim": engine.index_dimension(),
            "generationId": _safe_index_generation_id(engine),
            "modelDim": engine.model_dimension(),
            "mongoChunks": mongo_chunks,
            "mongoActiveChunks": mongo_active,
            "drift": drift,
            "driftPct": round((drift / denom) * 100, 2) if denom else 0.0,
            "orphanEstimate": max(0, ntotal - mongo_active),
            "duplicateVectorRatio": duplicate_stats.get("ratio"),
            "duplicateChunkCount": int(duplicate_stats.get("duplicates") or 0),
            "duplicateScanCount": int(duplicate_stats.get("scanned") or 0),
            "duplicateMeasurementSampled": bool(duplicate_stats.get("sampled")),
            "indexModel": str(getattr(engine, "model_name", "") or "") or None,
            "embeddingModels": embedding_profile.get("models") or [],
            "embeddingDimensions": embedding_profile.get("dimensions") or [],
            "embeddingProfileScanCount": int(embedding_profile.get("scanned") or 0),
            "embeddingProfileSampled": bool(embedding_profile.get("sampled")),
            "embeddingUnknownCount": int(embedding_profile.get("unknown") or 0),
            "embeddingUnknownRatio": embedding_profile.get("unknownRatio"),
            "perCompanyEnabled": PER_COMPANY_FAISS_ENABLED,
        }), 200
    except Exception as exc:  # noqa: BLE001
        _log_api_error("company_index_stats", exc=exc, context={"companyId": cid})
        return jsonify({"ok": False, "companyId": cid, "error": str(exc)}), 500


def _audit_faiss_candidates(company_id: str, faiss_ids: list[int]) -> dict:
    """Classify raw ANN hits before normal retrieval filters hide dead vectors."""
    ids = [int(value) for value in faiss_ids if int(value) != -1]
    chunks = chunk_store.get_chunks_by_faiss_ids(ids)
    documents = chunk_store.get_documents_by_ids({row.get("doc_id") for row in chunks.values() if row})
    valid_ids: list[int] = []
    reasons = {"missing_chunk": 0, "disabled_document": 0, "stale_version": 0, "foreign_company": 0}
    for faiss_id in ids:
        chunk = chunks.get(faiss_id)
        if not chunk:
            reasons["missing_chunk"] += 1
            continue
        if not _passes_chunk_filters(chunk, {"company_id": company_id}):
            reasons["foreign_company"] += 1
            continue
        document = documents.get(chunk.get("doc_id"))
        if document and str(document.get("status") or "").lower() in {"disabled", "removed"}:
            reasons["disabled_document"] += 1
            continue
        active_version = document.get("active_ingest_version") if document else None
        if active_version and chunk.get("ingest_version") != active_version:
            reasons["stale_version"] += 1
            continue
        valid_ids.append(faiss_id)
    return {
        "rawCount": len(ids),
        "validCount": len(valid_ids),
        "deadCount": len(ids) - len(valid_ids),
        "validIds": valid_ids,
        "deadReasons": reasons,
    }


@app.route("/api/v10/company/<company_id>/retrieval-health", methods=["GET"])
def company_retrieval_health(company_id):
    """Measure how inactive/orphan vectors affect real top-M ANN results.

    The probe derives queries from a bounded sample of active tenant chunks, so
    it has no LLM/question-generation cost and persists no customer text.
    """
    cid = str(company_id or "").strip()
    if not cid or not sanitize_company_id(cid):
        return jsonify({"error": "company_id is not a valid index identifier"}), 400
    try:
        sample_count = max(1, min(int(request.args.get("samples") or 8), 24))
        target_k = max(1, min(int(request.args.get("k") or 10), 50))
        raw_m = max(target_k, min(int(request.args.get("raw_m") or 50), 250))
        samples = chunk_store.sample_active_chunks_by_company(cid, sample_count)
        texts = [str(row.get("text") or "").strip()[:1000] for row in samples]
        texts = [text for text in texts if text]
        if not texts:
            return jsonify({
                "ok": True, "companyId": cid, "queryCount": 0,
                "deadHitRate": None, "resultFillRate": None, "p95LatencyMs": None,
                "annRecallAtK": None, "activeRecallAtK": None,
                "indexType": None, "indexWrapper": None, "exactSearch": None,
                "exactReferenceAvailable": False, "exactReferenceReason": "no_active_probe_chunks",
                "exactReferenceVectorCount": 0,
                "rawCandidateCount": 0, "validCandidateCount": 0, "deadCandidateCount": 0,
                "deadReasons": {}, "targetK": target_k, "rawM": raw_m,
                "reason": "no_active_probe_chunks",
            }), 200

        engine = get_company_chunk_engine(cid)
        engine.ensure_index_persisted()
        profile_candidate = engine.index_profile()
        index_profile = profile_candidate if isinstance(profile_candidate, dict) else {}
        vectors = engine.encode(texts, batch_size=min(8, len(texts)))
        total_raw = total_valid = total_dead = 0
        filled = 0
        latencies: list[float] = []
        ann_valid_rows: list[list[int]] = []
        reason_totals = {"missing_chunk": 0, "disabled_document": 0, "stale_version": 0, "foreign_company": 0}
        for vector in vectors:
            started = time.perf_counter()
            _, ids = engine.search(vector.reshape(1, -1), raw_m)
            latencies.append((time.perf_counter() - started) * 1000)
            audited = _audit_faiss_candidates(cid, [int(value) for value in ids[0] if int(value) != -1])
            total_raw += audited["rawCount"]
            total_valid += audited["validCount"]
            total_dead += audited["deadCount"]
            filled += min(target_k, audited["validCount"])
            ann_valid_rows.append(audited["validIds"])
            for key, value in audited["deadReasons"].items():
                reason_totals[key] += value

        query_count = len(texts)
        result_fill_rate = round(filled / (query_count * target_k), 6)
        exact_search = bool(index_profile.get("exact"))
        reference_limit = max(100, min(int(request.args.get("exact_reference_max") or 10000), 50000))
        if exact_search:
            exact_reference = {
                "available": True,
                "reason": "native_exact_index",
                "recallAtK": 1.0,
                "activeVectorCount": chunk_store.count_active_chunks_by_company(cid),
            }
        else:
            active_count = chunk_store.count_active_chunks_by_company(cid)
            if active_count > reference_limit:
                exact_reference = {
                    "available": False,
                    "reason": "exact_reference_too_large",
                    "recallAtK": None,
                    "activeVectorCount": active_count,
                    "maxVectors": reference_limit,
                }
            else:
                active_ids = list(chunk_store.iter_active_faiss_ids_by_company(cid))
                exact_reference = engine.exact_reference_recall(
                    vectors, active_ids, ann_valid_rows, k=target_k, max_vectors=reference_limit
                )
        return jsonify({
            "ok": True,
            "companyId": cid,
            "measuredAt": datetime.now(timezone.utc).isoformat(),
            "queryCount": query_count,
            "targetK": target_k,
            "rawM": raw_m,
            "rawCandidateCount": total_raw,
            "validCandidateCount": total_valid,
            "deadCandidateCount": total_dead,
            "deadHitRate": round(total_dead / total_raw, 6) if total_raw else 0.0,
            "resultFillRate": result_fill_rate,
            # Flat indexes are exhaustive: ANN recall is exact by design.  The
            # active recall reports the separate, operational loss caused by
            # dead candidates that are removed after the FAISS search.
            "annRecallAtK": exact_reference.get("recallAtK"),
            "activeRecallAtK": result_fill_rate,
            "exactReferenceAvailable": bool(exact_reference.get("available")),
            "exactReferenceReason": exact_reference.get("reason"),
            "exactReferenceVectorCount": int(exact_reference.get("activeVectorCount") or 0),
            "exactReferenceMaxVectors": int(exact_reference.get("maxVectors") or reference_limit),
            "indexType": index_profile.get("base"),
            "indexWrapper": index_profile.get("wrapper"),
            "exactSearch": exact_search,
            "indexGenerationId": index_profile.get("generationId"),
            "p95LatencyMs": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
            "deadReasons": reason_totals,
            "reason": None,
        }), 200
    except (TypeError, ValueError):
        return jsonify({"error": "samples, k and raw_m must be integers"}), 400
    except Exception as exc:  # noqa: BLE001
        _log_api_error("company_retrieval_health", exc=exc, context={"companyId": cid})
        return jsonify({"ok": False, "companyId": cid, "error": str(exc)}), 500


@app.route("/api/v10/company/<company_id>/rebuild-index", methods=["POST"])
def rebuild_company_index(company_id):
    """
    Firmanın FAISS index'ini Mongo'daki AKTİF chunk'lardan sıfırdan kurar.

    Soft delete FAISS'e dokunmadığı için yetim vektörler birikir ve kimlikleri
    geri kazanılamaz — "artıkları topla" mümkün değildir. Temizliğin TEK yolu
    budur: hâlâ karşılığı olan id'lerden temiz bir index kurmak.

    Body: { dryRun (varsayılan TRUE), batchSize, allowEmpty }
    dryRun bilerek varsayılan: yıkıcı olan tarafı çağıranın açıkça istemesi gerekir.

    UYARI: işlem boyunca o firmanın index yazma kilidi tutulur — büyük tenant'ta
    dakikalar sürebilir ve o firmanın ingest'i kuyrukta bekler (kaybolmaz).
    """
    cid = str(company_id or "").strip()
    if not cid:
        return jsonify({"error": "company_id required"}), 400
    if not PER_COMPANY_FAISS_ENABLED:
        # Global index'i "bir firma için" yeniden kurmak diğer firmaları silerdi.
        return jsonify({
            "ok": False,
            "companyId": cid,
            "error": "per-company FAISS disabled; refusing to rebuild the shared global index",
        }), 409

    payload = request.get_json(silent=True) or {}
    dry_run = payload.get("dryRun")
    dry_run = True if dry_run is None else bool(dry_run)
    batch_size = max(1, int(payload.get("batchSize") or 5000))
    allow_empty = bool(payload.get("allowEmpty"))

    started = time.time()
    try:
        engine = get_company_chunk_engine(cid)
        result = engine.rebuild_from_ids(
            chunk_store.iter_active_faiss_ids_by_company(cid, batch_size=batch_size),
            dry_run=dry_run,
            batch_size=batch_size,
            allow_empty=allow_empty,
        )
        result["companyId"] = cid
        result["mongoActiveChunks"] = chunk_store.count_active_chunks_by_company(cid)
        result["durationMs"] = int((time.time() - started) * 1000)
        if result.get("missingReconstruct"):
            # Mongo'da var ama FAISS'te yok: dual-read açıkken global'de olabilir,
            # kapandıktan sonra bu KALICI retrieval kaybıdır.
            app.logger.warning(
                "rebuild_index missing_reconstruct companyId=%s missing=%s dualRead=%s",
                cid,
                result["missingReconstruct"],
                PER_COMPANY_FAISS_DUAL_READ,
            )
        status = 200 if result.get("ok") else 409
        return jsonify(result), status
    except Exception as exc:  # noqa: BLE001
        _log_api_error("rebuild_company_index", exc=exc, context={"companyId": cid})
        return jsonify({"ok": False, "companyId": cid, "error": str(exc)}), 500


@app.route("/api/v10/content/index/fetcher", methods=["POST"])
def queue_content_index_fetcher():
    """
    Queue a fetcher domain crawl for indexing using existing ingest worker pipeline.

    JSON body:
        companyId (str, required)
        domain (str, required): domain or URL. Normalized to hostname.
        documentId (str, optional)
        pageUrls / urls / pages (array, optional): if set, only these crawled URLs are indexed.
        pageLimit / limit / maxPages (int, optional)
        fetchedFrom / fetchedTo (ISO datetime, optional)
        storagePreference / preferStorage / storage (list|csv, optional)
        indexOptions / options (dict, optional)
        metadata (dict, optional)
        trigger (str, optional)
        userId (str, optional)
    """
    try:
        payload = request.get_json(force=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON payload"}), 400

    if not isinstance(payload, dict):
        return jsonify({"error": "payload must be an object"}), 400

    domain_value = _get_payload_value(payload, "domain", "domainId", "domain_id")
    normalized_domain = _normalize_domain_value(domain_value)
    if not normalized_domain:
        return jsonify({"error": "domain is required"}), 400

    source = payload.get("source") if isinstance(payload.get("source"), dict) else {}
    source = dict(source)
    source["type"] = "fetcher_crawl"
    source["domain"] = normalized_domain

    for key in ("pageLimit", "limit", "maxPages", "fetchedFrom", "fetchedTo", "startDate", "endDate"):
        value = _get_payload_value(payload, key)
        if value is not None:
            source[key] = value

    page_urls = _extract_page_urls(
        _get_payload_value(payload, "pageUrls", "page_urls", "urls", "pages", "crawlPages")
    )
    if page_urls:
        source["pageUrls"] = page_urls

    storage_value = _get_payload_value(payload, "storagePreference", "preferStorage", "storage")
    if storage_value is not None:
        source["storagePreference"] = storage_value

    payload_with_source = dict(payload)
    payload_with_source["source"] = source
    payload_with_source.setdefault("trigger", "fetcher_api")
    return _queue_content_index_payload(payload_with_source, default_trigger="fetcher_api")


@app.route("/api/v10/content/index/fetcher/pages", methods=["POST"])
def queue_content_index_fetcher_pages():
    """
    Queue indexing only for selected crawled page URLs of a fetcher domain.

    JSON body:
        companyId (str, required)
        domain (str, required): domain or URL. Normalized to hostname.
        pageUrls / urls / pages (array, required): crawled page URLs to index.
        documentId (str, optional)
        indexOptions / options (dict, optional)
        metadata (dict, optional)
        trigger (str, optional)
        userId (str, optional)
    """
    try:
        payload = request.get_json(force=True) or {}
    except Exception:
        return jsonify({"error": "invalid JSON payload"}), 400

    if not isinstance(payload, dict):
        return jsonify({"error": "payload must be an object"}), 400

    domain_value = _get_payload_value(payload, "domain", "domainId", "domain_id")
    normalized_domain = _normalize_domain_value(domain_value)
    if not normalized_domain:
        return jsonify({"error": "domain is required"}), 400

    page_urls = _extract_page_urls(
        _get_payload_value(payload, "pageUrls", "page_urls", "urls", "pages", "crawlPages")
    )
    if not page_urls:
        return jsonify({"error": "pageUrls (or urls/pages) is required and must be a non-empty array"}), 400

    source = payload.get("source") if isinstance(payload.get("source"), dict) else {}
    source = dict(source)
    source["type"] = "fetcher_crawl"
    source["domain"] = normalized_domain
    source["pageUrls"] = page_urls

    storage_value = _get_payload_value(payload, "storagePreference", "preferStorage", "storage")
    if storage_value is not None:
        source["storagePreference"] = storage_value

    payload_with_source = dict(payload)
    payload_with_source["source"] = source
    payload_with_source.setdefault("trigger", "fetcher_pages_api")
    return _queue_content_index_payload(payload_with_source, default_trigger="fetcher_pages_api")


@app.route("/api/v10/ingest/markdown", methods=["POST"])
def ingest_markdown():
    """
    Ingest markdown content by chunking and embedding it into FAISS.

    JSON body:
        url (str, required): Source URL of the markdown.
        raw_markdown (str, required): Markdown document content.
        options (dict, optional):
            doc_type (str): Logical grouping label (default 'service').
            target_chars (int): Desired chunk size (default 1100).
            overlap_chars (int): Character overlap between chunks (default 180).
    """
    data = {}
    try:
        data = request.get_json() or {}
        url = (data.get("url") or "").strip()
        raw_md = data.get("raw_markdown") or ""
        opts = data.get("options") or {}
        doc_type = (opts.get("doc_type") or "service").lower()
        target = int(opts.get("target_chars") or 1100)
        overlap = int(opts.get("overlap_chars") or 180)

        result = store.ingest_markdown(
            url=url,
            raw_markdown=raw_md,
            doc_type=doc_type,
            target_chars=target,
            overlap_chars=overlap,
        )
        return jsonify(result)
    except Exception as e:
        _log_api_error(
            "ingest_markdown_failed",
            exc=e,
            status=400,
            context={"url": (data.get("url") if isinstance(data, dict) else None)},
        )
        return jsonify({"success": False, "error": f"ingest failed: {str(e)}"}), 400


@app.route("/api/v10/uploads/<upload_id>/text", methods=["GET"])
def get_upload_text(upload_id):
    """
    Fetch plain text extracted from the uploaded document on S3.

    Path params:
        upload_id (str): Unique identifier for the upload record.
    """
    try:
        upload_doc = upload_store.get_upload_by_id(upload_id)
    except UploadNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404

    file_doc = upload_store.get_file_by_upload_id(upload_id)
    try:
        bucket, key, filename = _resolve_upload_s3_location(upload_doc, file_doc)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        document = document_loader.fetch_text(
            key, bucket=bucket, filename_hint=filename
        )
    except DocumentDownloadError as exc:
        _log_api_error(
            "upload_text_download_failed",
            exc=exc,
            status=502,
            context={"uploadId": upload_id, "bucket": bucket, "key": key},
        )
        return jsonify({"error": f"download failed: {exc}"}), 502
    except DocumentParseError as exc:
        _log_api_error(
            "upload_text_parse_failed",
            exc=exc,
            status=422,
            context={"uploadId": upload_id, "bucket": bucket, "key": key},
        )
        return jsonify({"error": f"parse failed: {exc}"}), 422
    except Exception as exc:
        _log_api_error(
            "upload_text_unexpected_failed",
            exc=exc,
            status=500,
            context={"uploadId": upload_id, "bucket": bucket, "key": key},
        )
        return jsonify({"error": f"unexpected error: {exc}"}), 500

    payload = {
        "upload_id": upload_id,
        "bucket": document.bucket,
        "key": document.key,
        "filename": document.filename or filename,
        "content_type": document.content_type,
        "text": document.text,
    }
    return jsonify(payload)

if __name__ == "__main__":
    port = int(os.getenv("EMBED_PORT", "5003"))
    debug = os.getenv("FLASK_DEBUG", "False").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)
