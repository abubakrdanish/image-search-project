import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import asyncio
import logging
import pickle
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import sys

import faiss
import numpy as np
import pyodbc
from PIL import Image

import aiohttp
from aiohttp import ClientTimeout
from dotenv import load_dotenv

# Ensure project root is importable when run as a standalone script
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import get_mssql_conn_str
import re

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s builder %(levelname)s: %(message)s")
log = logging.getLogger("builder")

# ─────────────────────────────────────────────────────────────────────────────
# Paths & Config
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_ROOT.parent
DATA_DIR = PROJECT_ROOT / "data"; DATA_DIR.mkdir(parents=True, exist_ok=True)
# Store image-related artifacts under a dedicated subfolder
IMAGES_DIR = DATA_DIR / "images"; IMAGES_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path(os.getenv("IMAGE_CACHE_DIR", PROJECT_ROOT / "cache" / "images")); CACHE_DIR.mkdir(parents=True, exist_ok=True)

INDEX_IMAGE    = IMAGES_DIR / os.getenv("FAISS_IMAGE_INDEX_PATH",   "product_image.index")
INDEX_TEXT     = IMAGES_DIR / os.getenv("FAISS_TEXT_INDEX_PATH",    "product_text.index")
INDEX_COMBINED = IMAGES_DIR / os.getenv("FAISS_INDEX_PATH",         "product_img_text.index")
META_PATH      = IMAGES_DIR / os.getenv("FAISS_METADATA_PATH",      "faiss_metadata_multimodal.pkl")
FULL_PATH      = IMAGES_DIR / os.getenv("FULL_PRODUCTS_DATA_PATH",  "full_products_data.pkl")
BRAND_PATH     = IMAGES_DIR / os.getenv("BRAND_LEXICON_PATH",       "brand_lexicon.pkl")
BM25_PATH      = IMAGES_DIR / os.getenv("BM25_STATS_PATH",          "bm25_stats.pkl")

IMAGE_BACKBONE = os.getenv("IMAGE_BACKBONE", "openclip").lower()
KERAS_BACKBONE = os.getenv("KERAS_BACKBONE", "resnet50").lower()
TEXT_EMBEDDER  = os.getenv("TEXT_EMBEDDER", "clip").lower()

FAISS_INDEX_KIND = os.getenv("FAISS_INDEX_KIND", "hnsw").lower()   # hnsw | ivfpq | flat
HNSW_M = int(os.getenv("FAISS_HNSW_M", "32"))
HNSW_EFCONSTR = int(os.getenv("FAISS_EFCONSTR", "200"))
IVF_LISTS = int(os.getenv("IVF_LISTS", "4096"))
PQ_M = int(os.getenv("PQ_M", "64"))
PQ_BITS = int(os.getenv("PQ_BITS", "8"))

IMG_EMBED_BATCH = int(os.getenv("IMG_EMBED_BATCH", "32"))
IMG_READ_BATCH  = int(os.getenv("IMG_READ_BATCH", "64"))
TXT_EMBED_BATCH = int(os.getenv("TXT_EMBED_BATCH", "512"))

IMG_DL_CONCURRENCY = int(os.getenv("IMG_DL_CONCURRENCY", "24"))
IMG_DL_PER_HOST    = int(os.getenv("IMG_DL_PER_HOST", "10"))
IMG_DL_TIMEOUT_S   = float(os.getenv("IMG_DL_TIMEOUT_S", "18"))
IMG_DL_CONNECT_S   = float(os.getenv("IMG_DL_CONNECT_S", "7"))
IMG_DL_RETRIES     = int(os.getenv("IMG_DL_RETRIES", "3"))

OPENCLIP_NAME = os.getenv("OPENCLIP_NAME", "ViT-L-14-336")
OPENCLIP_PRETRAINED = os.getenv("OPENCLIP_PRETRAINED", "openai")
CLIP_NAME = os.getenv("CLIP_NAME", "ViT-B/32")

HEADERS = {
    "User-Agent": "ImageIndexer/2.0",
    "Accept": "*/*",
}

TOKEN_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-&']{1,}")

def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RX.findall(text or "")]

# ─────────────────────────────────────────────────────────────────────────────
# DB Connection
# ─────────────────────────────────────────────────────────────────────────────

def _connect_sql() -> pyodbc.Connection:
    errs: List[str] = []
    # Try configured 18 driver string first
    try:
        conn = pyodbc.connect(get_mssql_conn_str(), timeout=10)
        log.info("Connected via ODBC Driver 18")
        return conn
    except Exception as e:
        errs.append(f"ODBC 18: {e}")
    # Fallback to 17 by replacing the driver in the DSN
    try:
        dsn17 = get_mssql_conn_str().replace("ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server")
        conn = pyodbc.connect(dsn17, timeout=10)
        log.info("Connected via ODBC Driver 17")
        return conn
    except Exception as e:
        errs.append(f"ODBC 17: {e}")
    raise RuntimeError("Failed to connect to SQL Server. " + " | ".join(errs))

# ─────────────────────────────────────────────────────────────────────────────
# Catalog Query & Grouping
# ─────────────────────────────────────────────────────────────────────────────

def query_catalog_with_variants() -> List[Dict[str, Any]]:
    # << UPDATED: Added a JOIN to the Brands table to fetch brand_name
    sql = r"""
        SELECT
            p.product_id, p.product_name, p.product_shopify_category, p.product_custom_category_id,
            p.product_custom_category, p.product_metafields, p.product_shopify_id, p.product_shop_id,
            p.product_description, p.product_image_url, p.product_is_active, p.created_date,
            p.created_at, p.updated_at,
            b.brand_name,
            v.variant_id, v.variant_shopify_id, v.variant_price, v.variant_discounted_price,
            v.variant_quantity, v.variant_color, v.variant_image_url, v.variant_name, v.variant_inventory_id,
            v.variant_product_id, v.variant_option_key_one, v.variant_option_value_one,
            v.variant_option_key_two, v.variant_option_value_two, v.variant_option_key_third,
            v.variant_option_value_third, v.created_at AS variant_created_at, v.updated_at AS variant_updated_at
        FROM Products p
        LEFT JOIN Product_Variants v ON p.product_id = v.variant_product_id
        LEFT JOIN Brands b ON p.product_brand_id = b.brand_id
        WHERE p.product_is_active = 1
          AND (p.product_image_url IS NOT NULL OR v.variant_image_url IS NOT NULL)
    """
    with _connect_sql() as cn:
        cur = cn.cursor()
        cur.execute(sql)
        cols = [c[0] for c in cur.description]
        out: List[Dict[str, Any]] = []
        for row in cur.fetchall():
            d = dict(zip(cols, row))
            for k, v in d.items():
                if isinstance(v, datetime):
                    d[k] = v.isoformat()
            out.append(d)
    return out


def build_products_master(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    products: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        pid = str(r.get("product_id")) if r.get("product_id") is not None else None
        if not pid:
            continue
        if pid not in products:
            products[pid] = {
                "product_id": pid,
                "product_name": r.get("product_name"),
                "brand_name": r.get("brand_name"), # << UPDATED: Store the brand_name
                "product_shopify_category": r.get("product_shopify_category"),
                "product_custom_category_id": r.get("product_custom_category_id"),
                "product_custom_category": r.get("product_custom_category"),
                "product_metafields": r.get("product_metafields"),
                "product_shopify_id": r.get("product_shopify_id"),
                "product_shop_id": r.get("product_shop_id"),
                "product_description": r.get("product_description") or "",
                "product_image_url": r.get("product_image_url"),
                "product_is_active": bool(r.get("product_is_active")),
                "created_date": r.get("created_date"),
                "created_at": r.get("created_at"),
                "updated_at": r.get("updated_at"),
                "product_rating": None,
                "product_variant": [],
            }
        if r.get("variant_id") is not None:
            v: Dict[str, Any] = {
                "variant_id": str(r.get("variant_id")),
                "variant_shopify_id": r.get("variant_shopify_id"),
                "variant_price": float(r.get("variant_price")) if r.get("variant_price") is not None else None,
                "variant_discounted_price": float(r.get("variant_discounted_price")) if r.get("variant_discounted_price") is not None else None,
                "variant_quantity": int(r.get("variant_quantity")) if r.get("variant_quantity") is not None else None,
                "variant_color": r.get("variant_color"),
                "variant_image_url": r.get("variant_image_url"),
                "variant_name": r.get("variant_name"),
                "variant_inventory_id": r.get("variant_inventory_id"),
                "variant_product_id": pid,
                "variant_option_key_one": r.get("variant_option_key_one"),
                "variant_option_value_one": r.get("variant_option_value_one"),
                "variant_option_key_two": r.get("variant_option_key_two"),
                "variant_option_value_two": r.get("variant_option_value_two"),
                "variant_option_key_third": r.get("variant_option_key_third"),
                "variant_option_value_third": r.get("variant_option_value_third"),
                "created_at": r.get("variant_created_at"),
                "updated_at": r.get("variant_updated_at"),
            }
            products[pid]["product_variant"].append(v)
    return products

# ─────────────────────────────────────────────────────────────────────────────
# Image download cache (No changes here)
# ─────────────────────────────────────────────────────────────────────────────
async def _download(session: aiohttp.ClientSession, url: str, path: Path):
    if not url or path.exists():
        return
    timeout = ClientTimeout(total=IMG_DL_TIMEOUT_S, connect=IMG_DL_CONNECT_S)
    for attempt in range(1, IMG_DL_RETRIES + 1):
        try:
            async with session.get(url, headers=HEADERS, timeout=timeout) as r:
                if r.status == 200:
                    b = await r.read()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with open(path, "wb") as f:
                        f.write(b)
                    return
                else:
                    if attempt == IMG_DL_RETRIES:
                        log.warning(f"HTTP {r.status} for {url}")
        except Exception as e:
            if attempt == IMG_DL_RETRIES:
                log.warning(f"Download failed {url}: {e}")


async def download_all_images(products: Dict[str, Dict[str, Any]]):
    conn = aiohttp.TCPConnector(limit=IMG_DL_CONCURRENCY, limit_per_host=IMG_DL_PER_HOST, ttl_dns_cache=300, ssl=None)
    async with aiohttp.ClientSession(connector=conn, trust_env=True) as session:
        tasks = []
        for pid, prod in products.items():
            if prod.get("product_image_url"):
                ext = Path((prod["product_image_url"].split("?")[0].split("/")[-1]) or "x.jpg").suffix or ".jpg"
                tasks.append(_download(session, prod["product_image_url"], CACHE_DIR / f"{pid}_product{ext}"))
            for v in prod.get("product_variant", []):
                if v.get("variant_image_url") and v.get("variant_id"):
                    ext = Path((v["variant_image_url"].split("?")[0].split("/")[-1]) or "x.jpg").suffix or ".jpg"
                    tasks.append(_download(session, v["variant_image_url"], CACHE_DIR / f"{v['variant_id']}_variant{ext}"))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


def _list_cached_images_for_product(prod: Dict[str, Any]) -> List[Tuple[Optional[str], Path, Optional[str]]]:
    """Return list of (variant_id, image_path, image_url) for a product, including product+variants."""
    out: List[Tuple[Optional[str], Path, Optional[str]]] = []
    pid = prod.get("product_id")
    if pid and prod.get("product_image_url"):
        for p in CACHE_DIR.glob(f"{pid}_product.*"):
            out.append((None, p, prod.get("product_image_url")))
    for v in (prod.get("product_variant") or []):
        vid = v.get("variant_id")
        if vid and v.get("variant_image_url"):
            for p in CACHE_DIR.glob(f"{vid}_variant.*"):
                out.append((str(vid), p, v.get("variant_image_url")))
    return out

# ─────────────────────────────────────────────────────────────────────────────
# Embedding backbones with OOM-safe OpenCLIP + streamed loading (No changes here)
# ─────────────────────────────────────────────────────────────────────────────

def _l2n(x: np.ndarray) -> np.ndarray:
    x = x.astype("float32"); n = np.linalg.norm(x, axis=-1, keepdims=True); n[n == 0] = 1.0; return (x / n).astype("float32")

class ImageTextEmbedder:
    def __init__(self, image_backbone: str, keras_backbone: str, text_embedder: str):
        self.image_backbone = image_backbone
        self.keras_backbone = keras_backbone
        self.text_embedder = text_embedder
        self.device = self._env_device()
        self._tf = None
        self._keras_model = None
        self._keras_pre = None
        self._clip_model = None
        self._clip_pre = None
        self._clip_tok = None
        self._openclip_model = None
        self._openclip_pre = None
        self._st_model = None

    def _env_device(self) -> str:
        try:
            import torch
            override = os.getenv("TORCH_DEVICE", "auto").lower()
            if override == "cpu":
                return "cpu"
            if override == "cuda":
                return "cuda" if torch.cuda.is_available() else "cpu"
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    # Keras
    def _load_keras(self):
        if self._keras_model is not None:
            return
        import tensorflow as tf
        self._tf = tf
        if self.keras_backbone == "vgg16":
            from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
            base = VGG16(weights="imagenet", include_top=False, pooling="avg"); self._keras_pre = preprocess_input
        elif self.keras_backbone == "mobilenet_v2":
            from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
            base = MobileNetV2(weights="imagenet", include_top=False, pooling="avg"); self._keras_pre = preprocess_input
        else:
            from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
            base = ResNet50(weights="imagenet", include_top=False, pooling="avg"); self._keras_pre = preprocess_input
        inp = self._tf.keras.Input(shape=(224, 224, 3))
        out = base(inp, training=False)
        self._keras_model = self._tf.keras.Model(inp, out)

    def _ensure_openclip(self):
        try:
            import open_clip  # noqa: F401
            return True
        except MemoryError:
            log.warning("MemoryError importing open_clip; falling back to CLIP.")
            return False
        except Exception as e:
            log.warning(f"open_clip import failed: {e}; falling back to CLIP.")
            return False

    def _encode_openclip_paths(self, paths: List[Path]) -> np.ndarray:
        import gc, warnings
        if not self._ensure_openclip():
            return self._encode_clip_paths(paths)
        import open_clip, torch

        name = os.getenv("OPENCLIP_NAME", OPENCLIP_NAME)
        tag  = os.getenv("OPENCLIP_PRETRAINED", OPENCLIP_PRETRAINED)
        precision = os.getenv("OPENCLIP_PRECISION", "fp32")

        def _load_on(device: str, model_name: str, pretrained_tag: str, prec: str):
            mdl, _, tr = open_clip.create_model_and_transforms(model_name, pretrained=pretrained_tag, device=device, precision=prec)
            mdl.eval(); return mdl, tr

        try:
            if self._openclip_model is None:
                self._openclip_model, self._openclip_pre = _load_on(self.device, name, tag, precision)
        except torch.OutOfMemoryError:
            warnings.warn(f"CUDA OOM loading {name}/{tag}; falling back to CPU.")
            try: torch.cuda.empty_cache()
            except Exception: pass
            gc.collect(); self.device = "cpu"
            self._openclip_model, self._openclip_pre = _load_on("cpu", name, tag, "fp32")
        except RuntimeError as e:
            if "not a known tag" in str(e) or "QuickGELU mismatch" in str(e):
                warnings.warn(f"{name}/{tag} invalid/mismatched; switching to ViT-B-32/laion2b_s34b_b79k")
                name, tag = "ViT-B-32", "laion2b_s34b_b79k"
                self._openclip_model, self._openclip_pre = _load_on(self.device, name, tag, precision)
            else:
                raise

        vecs: List[np.ndarray] = []
        bs = max(1, IMG_EMBED_BATCH)
        for i in range(0, len(paths), bs):
            batch_paths = paths[i:i+bs]
            ims = []
            for p in batch_paths:
                try:
                    ims.append(Image.open(p).convert("RGB"))
                except Exception:
                    pass
            if not ims:
                continue
            try:
                tens = [self._openclip_pre(im) for im in ims]
                batch = torch.stack(tens).to(self.device, non_blocking=True)
                model_dtype = next(self._openclip_model.parameters()).dtype
                if model_dtype == torch.float16:
                    batch = batch.half()
                else:
                    batch = batch.float()
                with torch.no_grad():
                    feats = self._openclip_model.encode_image(batch)
                    out = feats.float().cpu().numpy()
                vecs.append(out)
            except torch.OutOfMemoryError:
                try: torch.cuda.empty_cache()
                except Exception: pass
                gc.collect(); self.device = "cpu"; self._openclip_model.to("cpu")
                tens = [self._openclip_pre(im) for im in ims]
                batch = torch.stack(tens).to("cpu", non_blocking=False).float()
                with torch.no_grad():
                    feats = self._openclip_model.encode_image(batch)
                    out = feats.float().cpu().numpy()
                vecs.append(out)
            finally:
                for im in ims:
                    try: im.close()
                    except Exception: pass
                del ims
        return _l2n(np.vstack(vecs)) if vecs else np.zeros((0, 1), dtype="float32")

    def _encode_clip_paths(self, paths: List[Path]) -> np.ndarray:
        import clip, torch
        if self._clip_model is None:
            self._clip_model, self._clip_pre = clip.load(CLIP_NAME, device=self.device)
            self._clip_model.eval(); self._clip_tok = clip.tokenize
        vecs: List[np.ndarray] = []
        bs = max(1, IMG_EMBED_BATCH)
        for i in range(0, len(paths), bs):
            batch_paths = paths[i:i+bs]
            ims = []
            for p in batch_paths:
                try:
                    ims.append(Image.open(p).convert("RGB"))
                except Exception:
                    pass
            if not ims:
                continue
            tens = [self._clip_pre(im) for im in ims]
            t = torch.stack(tens).to(self.device)
            with torch.no_grad(): out = self._clip_model.encode_image(t).float().cpu().numpy()
            vecs.append(out)
            for im in ims:
                try: im.close()
                except Exception: pass
        return _l2n(np.vstack(vecs)) if vecs else np.zeros((0, 1), dtype="float32")

    def _encode_keras_paths(self, paths: List[Path]) -> np.ndarray:
        self._load_keras()
        vecs: List[np.ndarray] = []
        bs = max(1, IMG_READ_BATCH)
        for i in range(0, len(paths), bs):
            batch_paths = paths[i:i+bs]
            ims = []
            for p in batch_paths:
                try:
                    ims.append(np.array(Image.open(p).convert("RGB").resize((224, 224)), dtype=np.float32))
                except Exception:
                    pass
            if not ims:
                continue
            x = np.stack(ims, axis=0)
            x = self._keras_pre(x)
            vec = self._keras_model.predict(x, batch_size=max(1, IMG_EMBED_BATCH), verbose=0)
            vecs.append(vec)
        return _l2n(np.vstack(vecs)) if vecs else np.zeros((0, 1), dtype="float32")

    def embed_image_paths(self, paths: List[Path]) -> np.ndarray:
        if not paths:
            return np.zeros((0, 1), dtype="float32")
        if self.image_backbone == "openclip":
            return self._encode_openclip_paths(paths)
        if self.image_backbone == "clip":
            return self._encode_clip_paths(paths)
        if self.image_backbone == "keras":
            return self._encode_keras_paths(paths)
        return self._encode_keras_paths(paths)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype="float32")
        if self.text_embedder == "clip":
            import clip, torch
            if self._clip_model is None:
                self._clip_model, self._clip_pre = clip.load(CLIP_NAME, device=self.device)
                self._clip_model.eval(); self._clip_tok = clip.tokenize
            toks = self._clip_tok(texts, truncate=True).to(self.device)
            with torch.no_grad(): vec = self._clip_model.encode_text(toks).float().cpu().numpy()
            return _l2n(vec)
        if self.text_embedder == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            if self._st_model is None:
                self._st_model = SentenceTransformer(os.getenv("ST_NAME", "sentence-transformers/all-MiniLM-L6-v2"))
            vec = self._st_model.encode(texts, batch_size=max(16, TXT_EMBED_BATCH), convert_to_numpy=True, normalize_embeddings=True)
            return vec.astype("float32")
        return np.zeros((len(texts), 1), dtype="float32")

EMBEDDER = ImageTextEmbedder(IMAGE_BACKBONE, KERAS_BACKBONE, TEXT_EMBEDDER)

# ─────────────────────────────────────────────────────────────────────────────
# FAISS (No changes here)
# ─────────────────────────────────────────────────────────────────────────────

def _faiss_write(index_path: Path, vecs: np.ndarray, kind: str):
    d = int(vecs.shape[1]); kind = (kind or "").lower()
    if kind == "hnsw":
        index = faiss.IndexHNSWFlat(d, HNSW_M); index.hnsw.efConstruction = HNSW_EFCONSTR
        faiss.normalize_L2(vecs); index.add(vecs.astype("float32"))
    elif kind == "ivfpq":
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFPQ(quantizer, d, IVF_LISTS, PQ_M, PQ_BITS)
        faiss.normalize_L2(vecs)
        train_n = min(200000, vecs.shape[0]); index.train(vecs[:train_n].astype("float32"))
        index.add(vecs.astype("float32"))
    else:
        index = faiss.IndexFlatIP(d)
        faiss.normalize_L2(vecs); index.add(vecs.astype("float32"))
    faiss.write_index(index, str(index_path))
    log.info(f"Saved FAISS {index_path.name} (kind={kind}, dim={d}, n={vecs.shape[0]})")

# ─────────────────────────────────────────────────────────────────────────────
# Brand lexicon + BM25 stats
# ─────────────────────────────────────────────────────────────────────────────

def build_brand_lexicon(products: Dict[str, Dict[str, Any]]) -> List[str]:
    # << UPDATED: This now uses the accurate `brand_name` field instead of guessing.
    brands = set()
    for prod in products.values():
        brand = (prod.get("brand_name") or "").strip().lower()
        if brand:
            brands.add(brand)
    return sorted(list(brands))


def build_bm25_stats(products: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Precompute BM25 stats over per-product documents.
    We'll score only a candidate set online, so we store tf per product.
    """
    docs: Dict[str, Counter[str]] = {}
    doc_len: Dict[str, int] = {}
    df: Counter[str] = Counter()
    for pid, prod in products.items():
        parts: List[str] = [
            prod.get("brand_name") or "", # << UPDATED: Include brand name in BM25 text
            prod.get("product_name") or "",
            prod.get("product_description") or "",
            prod.get("product_shopify_category") or "",
            prod.get("product_custom_category") or "",
        ]
        for v in (prod.get("product_variant") or []):
            parts += [
                v.get("variant_name") or "",
                v.get("variant_color") or "",
                v.get("variant_option_value_one") or "",
                v.get("variant_option_value_two") or "",
                v.get("variant_option_value_third") or "",
            ]
        text = " ".join([p for p in parts if p]).strip()
        toks = _tokenize(text)
        c = Counter(toks)
        docs[pid] = c
        doc_len[pid] = sum(c.values())
        for term in c.keys():
            df[term] += 1
    N = len(products) or 1
    avgdl = (sum(doc_len.values()) / N) if N else 0.0
    stats = {
        "N": N,
        "avgdl": float(avgdl),
        "df": dict(df),
        "doc_len": doc_len,
        "tf": {pid: dict(cnt) for pid, cnt in docs.items()},
    }
    return stats

# ─────────────────────────────────────────────────────────────────────────────
# Build process (per-image entries)
# ─────────────────────────────────────────────────────────────────────────────

def main():
    log.info("Starting build…")
    rows = query_catalog_with_variants()
    log.info(f"Rows fetched: {len(rows)}")

    products = build_products_master(rows)
    log.info(f"Products grouped: {len(products)})")

    # Download images (best‑effort cache)
    try:
        asyncio.run(download_all_images(products))
    except Exception as e:
        log.warning(f"Image download step failed/skipped: {e}")

    # Build per-image entries
    entries: List[Dict[str, Any]] = []  # each row → one image
    for pid, prod in products.items():
        for vid, path, url in _list_cached_images_for_product(prod):
            if path and path.exists():
                entries.append({
                    "product_id": pid,
                    "variant_id": vid,
                    "path": path,
                    "image_url": url,
                })

    if not entries:
        log.warning("No cached images found; indexes will be empty.")

    # Embed all image paths (per-image rows)
    img_paths = [e["path"] for e in entries]
    log.info(f"Embedding images from disk: {len(img_paths)}")
    img_vecs = EMBEDDER.embed_image_paths(img_paths) if img_paths else np.zeros((0, 1), dtype="float32")

    # Prepare per-product text blobs & embed once per product
    pids = list(products.keys())
    text_blobs: List[str] = []
    for pid in pids:
        prod = products[pid]
        # << UPDATED: Prepending the accurate brand name to the text blob for embedding.
        parts: List[str] = [
            prod.get("brand_name") or "",
            prod.get("product_name") or "",
            prod.get("product_description") or "",
            prod.get("product_shopify_category") or "",
            prod.get("product_custom_category") or "",
        ]
        for v in (prod.get("product_variant") or []):
            parts += [
                v.get("variant_name") or "",
                v.get("variant_color") or "",
                v.get("variant_option_value_one") or "",
                v.get("variant_option_value_two") or "",
                v.get("variant_option_value_third") or "",
            ]
        text_blobs.append(" ".join([p for p in parts if p]).strip())

    log.info(f"Embedding texts (per product): {len(text_blobs)}")
    txt_vecs_per_product = EMBEDDER.embed_texts(text_blobs) if text_blobs else np.zeros((0, 1), dtype="float32")

    # Map product_id -> row index in txt_vecs
    pid_to_txtrow = {pid: i for i, pid in enumerate(pids)}

    # Build aligned matrices per **image entry**
    n = len(entries)
    img_dim = int(img_vecs.shape[1]) if img_vecs.shape[0] else 512
    txt_dim = int(txt_vecs_per_product.shape[1]) if txt_vecs_per_product.shape[0] else 512

    img_mat = np.zeros((n, img_dim), dtype="float32")
    txt_mat = np.zeros((n, txt_dim), dtype="float32")

    for i, e in enumerate(entries):
        img_mat[i] = img_vecs[i]
        pid = e["product_id"]
        tr = pid_to_txtrow.get(pid)
        if tr is not None:
            txt_mat[i] = txt_vecs_per_product[tr]

    # Save metadata rows per image
    meta_rows: List[Dict[str, Any]] = []
    for e in entries:
        meta_rows.append({
            "row_type": "image",
            "product_id": e["product_id"],
            "variant_id": e["variant_id"],
            "image_url": e["image_url"],
            "image_path": str(e["path"]),
        })

    with open(META_PATH, "wb") as f:
        pickle.dump(meta_rows, f)
    with open(FULL_PATH, "wb") as f:
        pickle.dump(products, f)
    log.info(f"Wrote metadata: {META_PATH.name}, full dump: {FULL_PATH.name}")

    # Brand lexicon + BM25 stats persisted
    try:
        brands = build_brand_lexicon(products)
        with open(BRAND_PATH, "wb") as f:
            pickle.dump(brands, f)
        log.info(f"Saved brand lexicon: {len(brands)} entries → {BRAND_PATH.name}")
    except Exception as e:
        log.warning(f"Brand lexicon build failed: {e}")

    try:
        bm25 = build_bm25_stats(products)
        with open(BM25_PATH, "wb") as f:
            pickle.dump(bm25, f)
        log.info(f"Saved BM25 stats → {BM25_PATH.name}")
    except Exception as e:
        log.warning(f"BM25 build failed: {e}")

    # Write FAISS indexes (rows aligned to meta_rows)
    _faiss_write(INDEX_IMAGE, img_mat.copy(), FAISS_INDEX_KIND)
    _faiss_write(INDEX_TEXT,  txt_mat.copy(), FAISS_INDEX_KIND)

    # Combined = concat(L2(img), L2(text))
    def _norm(x: np.ndarray) -> np.ndarray:
        z = x.astype("float32"); n = np.linalg.norm(z, axis=1, keepdims=True); n[n == 0] = 1.0; return z / n
    combined = np.concatenate([_norm(img_mat), _norm(txt_mat)], axis=1).astype("float32")
    _faiss_write(INDEX_COMBINED, combined, FAISS_INDEX_KIND)

    log.info("✅ Done. FAISS artifacts ready in ./data")


if __name__ == "__main__":
    import sys, traceback
    print(">>> build_images.py: starting")
    try:
        main()
        print(">>> build_images.py: done")
    except Exception:
        print(">>> build_images.py: crashed")
        traceback.print_exc()
        sys.exit(1)
