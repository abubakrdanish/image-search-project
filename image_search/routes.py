# routes.py — Visual search with dynamic label bank + OCR + brand/category logic

import os, io, base64, re, logging, pickle, json, uuid, asyncio, functools
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set, Union
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import faiss
import numpy as np
import pyodbc
from fastapi import FastAPI, APIRouter, File, HTTPException, Query, UploadFile, BackgroundTasks, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image, ImageOps, ImageChops, ImageStat, ImageFilter
from dotenv import load_dotenv

from auth.deps import get_current_user
from auth.types import CurrentUser
from config import get_mssql_conn_str


import webcolors
import google.generativeai as genai

import torch
import clip  # OpenAI CLIP (text index side)
import open_clip  # OpenCLIP (image/query side)

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - api - %(levelname)s - %(message)s")
log = logging.getLogger("api")
# Limit decompression bombs
Image.MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", str(25_000_000)) or "25000000")

VISION_MAX_WORKERS = int(os.getenv("IMAGE_GEMINI_MAX_WORKERS", "4"))
VISION_EXECUTOR = ThreadPoolExecutor(max_workers=max(2, VISION_MAX_WORKERS))

# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI()
router = APIRouter()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "").split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# ── Paths / Artifacts ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
DATA_DIR = (ROOT.parent / "data").resolve()
INDEX_IMAGE    = DATA_DIR / os.getenv("FAISS_IMAGE_INDEX_PATH",   "product_image.index")
INDEX_TEXT     = DATA_DIR / os.getenv("FAISS_TEXT_INDEX_PATH",    "product_text.index")
INDEX_COMBINED = DATA_DIR / os.getenv("FAISS_INDEX_PATH",         "product_img_text.index")
META_PATH      = DATA_DIR / os.getenv("FAISS_METADATA_PATH",      "faiss_metadata_multimodal.pkl")
FULL_PATH      = DATA_DIR / os.getenv("FULL_PRODUCTS_DATA_PATH",  "full_products_data.pkl")
BRAND_PATH     = DATA_DIR / os.getenv("BRAND_LEXICON_PATH",       "brand_lexicon.pkl")
BM25_PATH      = DATA_DIR / os.getenv("BM25_STATS_PATH",          "bm25_stats.pkl")
LABEL_BANK_PATH= DATA_DIR / os.getenv("LABEL_BANK_PATH",          "label_bank.pkl")

# ── Config ───────────────────────────────────────────────────────────────────
RERANK_TOP_IMG = int(os.getenv("RERANK_TOP_IMG", "800"))
RERANK_TOP_TXT = int(os.getenv("RERANK_TOP_TXT", "300"))
RRF_K          = int(os.getenv("RRF_K", "60"))
TEXT_WEIGHT    = float(os.getenv("TEXT_WEIGHT", "0.25"))
LEXICAL_WEIGHT = float(os.getenv("LEXICAL_WEIGHT", "0.35"))
COMBINED_WEIGHT= float(os.getenv("COMBINED_WEIGHT", "0.60"))
BRAND_SUPPRESS = int(os.getenv("BRAND_SUPPRESS", "1")) == 1

# User upload storage config
USER_IMAGE_STORAGE_PATH = Path(os.getenv("USER_IMAGE_STORAGE_PATH", "/home/abubakar/Search_Images/")).resolve()
USER_IMAGE_BASE_URL = os.getenv("USER_IMAGE_BASE_URL", "/user-images/")
ALLOWED_IMAGE_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}

# Configure Google Gemini API
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)
GEMINI_VISION_MODEL = "gemini-2.5-flash-preview-09-2025"


# ── Schemas (unchanged) ─────────────────────────────────────────────────────
class ProductVariant(BaseModel):
    variant_id: Optional[str] = None
    variant_shopify_id: Optional[str] = None
    variant_price: Optional[float] = None
    variant_discounted_price: Optional[float] = None
    variant_quantity: Optional[int] = None
    variant_color: Optional[str] = None
    variant_image_url: Optional[str] = None
    variant_product_id: Optional[str] = None
    variant_name: Optional[str] = None
    variant_inventory_id: Optional[str] = None
    variant_option_key_one: Optional[str] = None
    variant_option_value_one: Optional[str] = None
    variant_option_key_two: Optional[str] = None
    variant_option_value_two: Optional[str] = None
    variant_option_key_third: Optional[str] = None
    variant_option_value_third: Optional[str] = None
    created_at: Optional[Union[str, Any]] = None
    updated_at: Optional[Union[str, Any]] = None

class Product(BaseModel):
    product_id: Optional[str] = None
    brand_name: Optional[str] = None
    product_name: Optional[str] = None
    product_shopify_category: Optional[str] = None
    product_custom_category_id: Optional[str] = None
    product_custom_category: Optional[str] = None
    product_metafields: Optional[Union[Dict, List, str]] = None
    product_shopify_id: Optional[str] = None
    product_shop_id: Optional[Union[str, int]] = None
    product_description: Optional[str] = ""
    product_image_url: Optional[str] = ""
    product_is_active: Optional[bool] = None
    created_date: Optional[Union[str, Any]] = None
    created_at: Optional[Union[str, Any]] = None
    updated_at: Optional[Union[str, Any]] = None
    product_rating: Optional[float] = None
    product_variant: List[ProductVariant] = Field(default_factory=list)

class AnalysisDetails(BaseModel):
    detected_colors: List[Tuple[str, Tuple[int,int,int]]] = Field(default_factory=list)
    detected_text: Optional[str] = None
    gpt_description: Optional[str] = None
    mode: Optional[str] = None

class YOLOCompat(BaseModel):
    largest_object_cropped_image_base64: Optional[str] = None
    detected_objects: Optional[List[Dict[str, Any]]] = None

class ImageSearchResponseData(BaseModel):
    products: List[Product] = Field(default_factory=list)
    total_products: int = 0
    total_pages: int = 0
    next_page: Optional[int] = None
    prev_page: Optional[int] = None
    page: int = 1
    page_size: int = 10
    analysis_details: Optional[AnalysisDetails] = None
    yolo_detection: Optional[YOLOCompat] = None

class ImageSearchResponse(BaseModel):
    status: int = 200
    data: ImageSearchResponseData

# ── Globals ──────────────────────────────────────────────────────────────────
FAISS_IMAGE = FAISS_TEXT = FAISS_COMBINED = None
FAISS_METADATA = FULL_PRODUCTS_DATA = None
BRAND_LEXICON: Set[str] = set()
BM25_STATS: Dict[str, Any] = {}

Q_OPENCLIP = None  # (model, pre, device)
ZS_LABELS: List[str] = []
ZS_LABEL_EMB: Optional[np.ndarray] = None
ZS_BRANDS: List[str] = []
ZS_BRAND_EMB: Optional[np.ndarray] = None
MODE_LABELS = ["brand logo", "product packaging", "standalone product object"]
MODE_TEXT_EMB: Optional[np.ndarray] = None

DYN_LABELS: List[str] = []  # loaded from label_bank.pkl if present

# --- DB Connection for saving images ---
CONN_STR = get_mssql_conn_str()

def _connect_sql() -> pyodbc.Connection:
    errs: List[str] = []
    for conn_str in (
        CONN_STR,
        CONN_STR.replace("ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server"),
    ):
        try:
            conn = pyodbc.connect(conn_str, timeout=10)
            return conn
        except Exception as e:
            errs.append(str(e))
    raise RuntimeError("Failed to connect to SQL Server for saving image. " + " | ".join(errs))

def save_search_image_to_db(image_data: bytes, analysis_data: Dict[str, Any]):
    """Saves the user's search image file and its analysis record to the database."""
    try:
        # Ensure the storage directory exists
        USER_IMAGE_STORAGE_PATH.mkdir(parents=True, exist_ok=True)
        
        # Generate a unique filename and construct paths
        image_filename = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex}.jpg"
        image_filepath = USER_IMAGE_STORAGE_PATH / image_filename
        image_url = f"{USER_IMAGE_BASE_URL.strip('/')}/{image_filename}"
        
        log.info(f"Attempting to save image to absolute path: {image_filepath}")

        # 1. Save the image file to the server's filesystem
        with open(image_filepath, "wb") as f:
            f.write(image_data)
    except Exception as e:
        log.error(f"Failed to save user image to filesystem at {image_filepath}: {e}")
        return # Do not proceed to DB if file save fails

    # 2. Save the URL and analysis to the Image_Search_Logs table
    sql = """
        INSERT INTO Image_Search_Logs 
        (img_search_log_image_url, img_search_log_gemini_desc, img_search_log_ocr_text, 
         img_search_log_brand_id, img_search_log_mode, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """
    try:
        with _connect_sql() as conn:
            cursor = conn.cursor()
            now = datetime.utcnow()
            
            # Temporary fix: Truncate OCR text to 10 chars to prevent DB error.
            # The real fix is to alter the table column to NVARCHAR(MAX).
            ocr_text = analysis_data.get("ocr_text") or ""
            truncated_ocr = ocr_text[:10]

            cursor.execute(sql, 
                image_url,
                analysis_data.get("description"),
                truncated_ocr,
                None, 
                analysis_data.get("mode"),
                now,
                now
            )
            conn.commit()
            log.info(f"Successfully saved user search log to DB with URL: {image_url}")
    except Exception as e:
        log.error(f"Failed to save user search log to DB: {e}")

# ── Utils ────────────────────────────────────────────────────────────────────
TOKEN_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-&']{1,}")
def _tokenize(s: str) -> List[str]:
    return [t.lower() for t in TOKEN_RX.findall(s or "")]

def _l2n2d(x: np.ndarray) -> np.ndarray:
    x = x.astype("float32")
    if x.size == 0: return x
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n==0]=1.0
    return x / n

def _coerce_dim(v: np.ndarray, d: int) -> np.ndarray:
    v=v.astype("float32"); cur=v.shape[1]
    if cur==d: return v
    if cur>d: return v[:, :d]
    pad = np.zeros((v.shape[0], d-cur), dtype="float32")
    return np.concatenate([v,pad],1)

# Colors
def _closest_css_name(rgb):
    try:
        names = getattr(webcolors, "CSS3_HEX_TO_NAMES")
        best, name = float("inf"), "unknown"
        for hx, nm in names.items():
            r,g,b = webcolors.hex_to_rgb(hx)
            d = (r-rgb[0])**2 + (g-rgb[1])**2 + (b-rgb[2])**2
            if d < best: best, name = d, nm
        return name
    except Exception:
        return "unknown"

def extract_colors(image: Image.Image, k: int = 5):
    try:
        pal = image.convert("RGB").convert("P", palette=Image.ADAPTIVE, colors=max(1,k))
        palette = pal.getpalette(); counts = pal.getcolors() or []
        counts.sort(key=lambda x: x[0], reverse=True)
        out = []
        for _, idx in counts[:k]:
            base = int(idx)*3
            rgb=(int(palette[base]), int(palette[base+1]), int(palette[base+2]))
            try: name = webcolors.rgb_to_name(rgb)
            except ValueError: name = _closest_css_name(rgb)
            if (name, rgb) not in out: out.append((name, rgb))
        return out
    except Exception:
        return []

# Foreground crop
from PIL import ImageFilter
def _median_color(img: Image.Image):
    m = ImageStat.Stat(img).median
    if isinstance(m, (list, tuple)) and len(m) >= 3:
        return int(m[0]), int(m[1]), int(m[2])
    return (240, 240, 240)

def foreground_crop(img: Image.Image) -> Image.Image:
    rgb = img.convert("RGB")
    bg = Image.new("RGB", rgb.size, _median_color(rgb))
    diff = ImageChops.difference(rgb, bg).convert("L")
    diff = ImageOps.autocontrast(diff.filter(ImageFilter.GaussianBlur(1)))
    mask = diff.point(lambda p: 255 if p > 12 else 0)
    bbox = mask.getbbox()
    if bbox:
        l,t,r,b = bbox
        pad = int(0.04 * max(rgb.size))
        l = max(0, l - pad); t = max(0, t - pad)
        r = min(rgb.size[0], r + pad); b = min(rgb.size[1], b + pad)
        return rgb.crop((l,t,r,b))
    return rgb

# BM25 on candidates
def _bm25_on_candidates(candidates, query_tokens, brand_terms, penalize_brands):
    if not BM25_STATS: return {}
    N = BM25_STATS.get("N", 1); avgdl = BM25_STATS.get("avgdl", 1.0) or 1.0
    df = BM25_STATS.get("df", {}); doc_len = BM25_STATS.get("doc_len", {})
    tf = BM25_STATS.get("tf", {})
    k1 = 1.5; b = 0.75
    qset = [t for t in query_tokens if t in df]
    if not qset: return {}
    scores = {}
    for row_idx in candidates:
        if row_idx < 0 or row_idx >= len(FAISS_METADATA): continue
        pid = str(FAISS_METADATA[row_idx].get("product_id"))
        tf_d = tf.get(pid, {})
        dl = max(1, doc_len.get(pid, 1))
        s = 0.0
        for term in qset:
            f = tf_d.get(term, 0)
            if f == 0: continue
            idf = max(0.0, np.log((N - df.get(term,0) + 0.5) / (df.get(term,0) + 0.5)))
            denom = f + k1 * (1 - b + b * dl/avgdl)
            s += idf * (f * (k1 + 1)) / denom
        if s>0 and penalize_brands and any(bt in tf_d for bt in brand_terms):
            s *= 0.8
        scores[row_idx] = s
    if not scores: return {}
    mx = max(scores.values()) or 1.0
    return {k: (v/mx) for k,v in scores.items()}

# RRF helpers
def _rank_map(indices): return {int(idx): r for r, idx in enumerate(indices)}
def _rrf(rank, k=RRF_K): return 0.0 if rank is None else (1.0 / (k + 1 + rank))
def _fuse_rrf4(img_r, txt_r, comb_r, txt_w, bm25_scores, bm25_w, comb_w):
    all_ids = set(img_r) | set(txt_r) | set(bm25_scores) | set(comb_r)
    out = []
    for idx in all_ids:
        s = _rrf(img_r.get(idx))
        s += _rrf(txt_r.get(idx)) * max(0.0, min(1.0, txt_w))
        s += _rrf(comb_r.get(idx)) * max(0.0, min(1.0, comb_w))
        s += max(0.0, min(1.0, bm25_scores.get(idx, 0.0))) * max(0.0, min(1.0, bm25_w))
        out.append((s, idx))
    out.sort(key=lambda x: x[0], reverse=True)
    return [idx for _, idx in out]

# OpenCLIP (dtype-safe) for query
def _load_openclip_for_query():
    global Q_OPENCLIP
    if Q_OPENCLIP is not None: return Q_OPENCLIP
    name = os.getenv("OPENCLIP_NAME", "ViT-L-14-336")
    pretrained_tag  = os.getenv("OPENCLIP_PRETRAINED", "openai")
    checkpoint_hint = os.getenv("OPENCLIP_CHECKPOINT_PATH")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prec = os.getenv("OPENCLIP_PRECISION", "fp32")
    ckpt_path: Optional[Path] = None

    if checkpoint_hint:
        ckpt_path = Path(checkpoint_hint).expanduser().resolve()
        if not ckpt_path.is_file():
            msg = f"OpenCLIP checkpoint not found at {ckpt_path}"
            log.error(msg)
            raise HTTPException(status_code=500, detail=msg)
    else:
        # Allow shipping weights inside repo under ./pretrained
        shipped_dir = ROOT.parent / "pretrained"
        candidates = sorted(list(shipped_dir.glob("*.pt")) + list(shipped_dir.glob("*.bin")))
        if candidates:
            ckpt_path = candidates[0].resolve()
            log.info(f"Using bundled OpenCLIP checkpoint: {ckpt_path}")

    try:
        log.info(f"Parsing model identifier. Schema: None, Identifier: {name}")
        log.info(f"Loaded built-in {name} model config.")
        if ckpt_path:
            model, _, pre = open_clip.create_model_and_transforms(
                name, pretrained=str(ckpt_path), device=device, precision=prec
            )
        else:
            model, _, pre = open_clip.create_model_and_transforms(
                name, pretrained=pretrained_tag, device=device, precision=prec
            )
        log.info("Instantiating model architecture: CLIP")
    except Exception as exc:
        detail = (
            f"Failed to load OpenCLIP model '{name}' "
            f"with checkpoint '{ckpt_path or pretrained_tag}': {exc}"
        )
        log.exception(detail)
        raise HTTPException(status_code=500, detail=detail) from exc

    if device == "cpu":
        model = model.float()
    model.eval()
    Q_OPENCLIP = (model, pre, device)
    return Q_OPENCLIP

# Multi-view image embedding
def _build_views(img: Image.Image):
    fg = foreground_crop(img)
    w, h = img.size
    m = min(w, h)
    l, t = (w - m) // 2, (h - m) // 2
    return [
        fg, img, img.crop((l, t, l + m, t + m)), ImageOps.fit(img, (512, 512)),
        img.crop((0, 0, int(w * 0.6), int(h * 0.6))),
        img.crop((w - int(w * 0.6), 0, w, int(h * 0.6))),
        img.crop((0, h - int(h * 0.6), int(w * 0.6), h)),
        img.crop((w - int(w * 0.6), h - int(h * 0.6), w, h)),
    ]

def _weighted_pool(feats: np.ndarray) -> np.ndarray:
    weights = np.array([0.38, 0.27, 0.22, 0.08, 0.015, 0.015, 0.015, 0.015], dtype="float32").reshape(-1, 1)
    pooled = (feats * weights).sum(axis=0, keepdims=True)
    return _l2n2d(pooled)

def _img_embed_views(views: List[Image.Image]) -> np.ndarray:
    model, pre, device = _load_openclip_for_query()
    with torch.no_grad():
        tensors = [pre(v) for v in views]
        batch = torch.stack(tensors).to(device, non_blocking=True)
        model_dtype = next(model.parameters()).dtype
        batch = batch.float() if (device == "cpu" or model_dtype != torch.float16) else batch.half()
        feats = model.encode_image(batch)
        vec = feats.float().cpu().numpy()
    return _weighted_pool(vec)

# Zero-shot text embedding helpers (multi-prompt for robustness)
PROMPT_TEMPLATES = [
    "a product photo of {}",
    "a retail product image of {}",
    "a studio shot of {}",
    "a close-up photo of {}",
]

def _encode_texts_openclip(texts: List[str]) -> np.ndarray:
    if not texts: return np.zeros((0,1), "float32")
    model, _pre, device = _load_openclip_for_query()
    toks = open_clip.tokenize(texts).to(device)
    outs = []
    bs = 96
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            chunk = toks[i:i+bs]
            txt = model.encode_text(chunk).float().cpu().numpy()
            outs.append(txt)
    emb = _l2n2d(np.vstack(outs))
    return emb

def _encode_texts_openclip_multi(labels: List[str]) -> np.ndarray:
    if not labels: return np.zeros((0,1), "float32")
    all_prompts, idx_ranges = [], []
    for lbl in labels:
        start = len(all_prompts)
        for t in PROMPT_TEMPLATES:
            all_prompts.append(t.format(lbl))
        idx_ranges.append((start, len(all_prompts)))
    all_emb = _encode_texts_openclip(all_prompts)
    out = []
    for s,e in idx_ranges:
        seg = all_emb[s:e]
        out.append(_l2n2d(seg.mean(axis=0, keepdims=True)))
    return _l2n2d(np.vstack(out))

# Mode + brands
MODE_LABELS = ["brand logo", "product packaging", "standalone product object"]

def _zs_classify(img_vec: np.ndarray, text_emb: np.ndarray, labels: List[str], topk: int, thr: float):
    if text_emb is None or text_emb.size == 0: return []
    sims = _l2n2d(img_vec) @ text_emb.T
    idx = np.argsort(-sims[0])[:topk]
    out = []
    for i in idx:
        score = float(sims[0, i])
        if score >= thr:
            out.append((labels[int(i)], score))
    return out

def _decide_mode(gpt_desc: str, ocr_text: str, img_vec: np.ndarray) -> str:
    zs_mode = _zs_classify(img_vec, MODE_TEXT_EMB, MODE_LABELS, topk=1, thr=0.18)
    if zs_mode and zs_mode[0][0] == "brand logo": return "logo"
    if zs_mode and zs_mode[0][0] == "product packaging": return "packaging"
    gd = (gpt_desc or "").lower()
    if any(w in gd for w in {"logo","brand logo","emblem","badge","trademark"}) and ocr_text:
        return "logo"
    if any(w in gd for w in {"box","packaging","packet","pack","carton","wrapper","sachet","bottle","jar","bag","container"}):
        return "packaging"
    return "object"

def _detect_brands(ocr_text: str, img_vec: np.ndarray):
    hits = []
    # Give priority to text found in the image
    toks = set(_tokenize(ocr_text))
    inter = sorted(toks & set(ZS_BRANDS))
    for b in inter:
        if (b, 1.0) not in hits: hits.append((b, 1.0))

    # Fall back to visual classification if no text matches
    if not hits:
        zs = _zs_classify(img_vec, ZS_BRAND_EMB, ZS_BRANDS, topk=3, thr=0.20)
        hits.extend(zs)
        
    return hits[:3]

# Gemini AI Helpers
def _analyze_with_gemini_sync(img: Image) -> Dict[str, Any]:
    default_response = {"description": "product", "ocr_text": "", "brand": None}
    if not GOOGLE_API_KEY:
        log.warning("GOOGLE_API_KEY not set. Skipping Gemini analysis.")
        return default_response
    
    # Convert PIL Image to bytes for API call
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_bytes = img_byte_arr.getvalue()
        
    prompt = (
        "Analyze the provided image for an e-commerce visual search engine. "
        "IMPORTANT: The user has already cropped the image to the main product of interest. Your analysis should focus only on this primary object.\n"
        "Your task is to:\n"
        "1.  **Identify and transcribe any visible text** on the product.\n"
        "2.  **Identify the brand name** if it's visible or commonly known.\n"
        "3.  **Provide a concise, keyword-rich description** of the product, including its type (e.g., 'wireless mouse', 'running shoe'), color, material, and any specific model details.\n\n"
        "Return the analysis as a JSON object with three keys: 'ocr_text' (string), 'brand' (string or null), and 'description' (string)."
    )
    
    try:
        model = genai.GenerativeModel(GEMINI_VISION_MODEL)
        image_part = {"mime_type": "image/jpeg", "data": img_bytes}
        
        generation_config = genai.types.GenerationConfig(
            response_mime_type="application/json"
        )
        
        response = model.generate_content([prompt, image_part], generation_config=generation_config)
        response_text = response.text.strip().replace("```json", "").replace("```", "")
        
        parsed_json = json.loads(response_text)
        return {
            "description": parsed_json.get("description", "product"),
            "ocr_text": parsed_json.get("ocr_text", ""),
            "brand": parsed_json.get("brand")
        }
    except Exception as e:
        log.error(f"Gemini JSON analysis failed: {e}. Falling back.")
        return default_response


async def analyze_with_gemini(img: Image) -> Dict[str, Any]:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(VISION_EXECUTOR, functools.partial(_analyze_with_gemini_sync, img))


def _rt_query_expansion(gpt_desc: str, ocr_text: str) -> List[str]:
    text = ((gpt_desc or "") + " " + (ocr_text or "")).strip()
    if len(text) < 6 or not GOOGLE_API_KEY: 
        return []
    try:
        model = genai.GenerativeModel(GEMINI_VISION_MODEL)
        prompt = (
            "Given this short product description and visible text, list 6 short product-type keywords or close synonyms "
            "(no brands, lowercase, comma-separated only).\n\n"
            f'"{text[:800]}"'
        )
        response = model.generate_content(prompt)
        raw = response.text.lower()
        terms = [t.strip() for t in raw.split(",") if 2 <= len(t.strip()) <= 40]
        return list(dict.fromkeys(terms))[:8]
    except Exception as e:
        log.warning(f"Gemini query expansion failed: {e}")
        return []

# Label bank loaders
def _load_label_bank_from_disk() -> List[str]:
    if LABEL_BANK_PATH.exists():
        try:
            with open(LABEL_BANK_PATH, "rb") as f:
                labels = pickle.load(f) or []
            labels = [re.sub(r"\s+", " ", (lbl or "")).strip().lower() for lbl in labels]
            labels = [lbl for lbl in labels if 2 <= len(lbl) <= 60]
            return sorted(set(labels))
        except Exception as e:
            log.error(f"Failed reading label_bank.pkl: {e}")
    return []

def _fallback_labels_from_catalog() -> List[str]:
    cat_counts: Dict[str,int] = {}
    for _pid, prod in FULL_PRODUCTS_DATA.items():
        for key in ("product_custom_category", "product_shopify_category"):
            cat = (prod.get(key) or "").strip().lower()
            cat = re.sub(r"[/_,]+", " ", cat)
            cat = re.sub(r"\s+", " ", cat).strip()
            if 2 <= len(cat) <= 40:
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
        title = (prod.get("product_name") or "")
        for w in re.findall(r"[a-z][a-z0-9\- ]{2,}", title.lower()):
            if w in {"with","and","for","the","a","an","of"}: continue
            if any(t in w for t in ("pack","pcs","ml","gm","kg")): continue
            if 2 <= len(w) <= 30:
                cat_counts[w] = cat_counts.get(w, 0) + 1
    top = [c for c,_ in sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)[:200]]
    seeds = [
        "mobile phone","smartphone","cell phone","android phone","iphone",
        "laptop","gaming laptop","notebook computer",
        "computer mouse","wireless mouse","gaming mouse",
        "microwave oven","convection oven","otg oven","electric oven","toaster oven",
        "sanitary pad","sanitary napkin","peanut","peanut butter"
    ]
    return sorted(set(top + seeds))

def _prepare_zeroshot_banks():
    global ZS_LABELS, ZS_LABEL_EMB, ZS_BRANDS, ZS_BRAND_EMB, MODE_TEXT_EMB, DYN_LABELS
    DYN_LABELS = _load_label_bank_from_disk()
    if not DYN_LABELS:
        DYN_LABELS = _fallback_labels_from_catalog()
    ZS_LABELS = DYN_LABELS
    ZS_LABEL_EMB = _encode_texts_openclip_multi(ZS_LABELS)
    ZS_BRANDS = sorted(BRAND_LEXICON) if BRAND_LEXICON else []
    ZS_BRAND_EMB = _encode_texts_openclip([f"brand logo of {b}" for b in ZS_BRANDS]) if ZS_BRANDS else np.zeros((0,1),"float32")
    MODE_TEXT_EMB = _encode_texts_openclip([f"{m}" for m in MODE_LABELS])

# Load artifacts once
def _load_all():
    global FAISS_IMAGE, FAISS_TEXT, FAISS_COMBINED, FAISS_METADATA, FULL_PRODUCTS_DATA, BRAND_LEXICON, BM25_STATS
    for p in [INDEX_IMAGE, INDEX_TEXT, INDEX_COMBINED, META_PATH, FULL_PATH]:
        if not p.exists():
            raise HTTPException(status_code=500, detail=f"Missing artifact: {p}")
    if FAISS_IMAGE is None:    FAISS_IMAGE = faiss.read_index(str(INDEX_IMAGE))
    if FAISS_TEXT is None:     FAISS_TEXT = faiss.read_index(str(INDEX_TEXT))
    if FAISS_COMBINED is None: FAISS_COMBINED = faiss.read_index(str(INDEX_COMBINED))
    if FAISS_METADATA is None:
        with open(META_PATH, "rb") as f: FAISS_METADATA = pickle.load(f)
    if FULL_PRODUCTS_DATA is None:
        with open(FULL_PATH, "rb") as f: FULL_PRODUCTS_DATA = pickle.load(f)
    if not BRAND_LEXICON and BRAND_PATH.exists():
        try:
            with open(BRAND_PATH, "rb") as f: BRAND_LEXICON = set(pickle.load(f) or [])
        except Exception: BRAND_LEXICON = set()
    if not BM25_STATS and BM25_PATH.exists():
        try:
            with open(BM25_PATH, "rb") as f: BM25_STATS = pickle.load(f) or {}
        except Exception: BM25_STATS = {}

    global ZS_LABEL_EMB, ZS_BRAND_EMB, MODE_TEXT_EMB
    if ZS_LABEL_EMB is None or MODE_TEXT_EMB is None or ZS_BRAND_EMB is None:
        _load_openclip_for_query()
        _prepare_zeroshot_banks()

# ── API endpoint ─────────────────────────────────────────────────────────────
@router.post("/image-search", response_model=ImageSearchResponse)
async def image_search(
    request: Request,
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=50),
    current_user: CurrentUser = Depends(get_current_user),
):
    _load_all()

    from security.rate_limit import rate_limit_key_for_request, rate_limit_or_429
    rate_limit_or_429(
        request,
        key=rate_limit_key_for_request(request, prefix="image_search", user_id=current_user.user_id),
        limit=int(os.getenv("IMAGE_SEARCH_RPM", "30") or "30"),
        window_seconds=60,
    )

    if file.content_type not in ALLOWED_IMAGE_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported image content type.")

    max_bytes = int(os.getenv("MAX_IMAGE_UPLOAD_BYTES", str(5 * 1024 * 1024)) or str(5 * 1024 * 1024))
    raw = await file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail="Image too large.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()  # quick structural check
        img_full = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    # --- Start of Analysis ---

    # 1. Crop to the main object first
    img_cropped = foreground_crop(img_full)

    # 2. Generate vector from the CROPPED image for focused visual search
    views = _build_views(img_cropped)
    q_img_vec = _img_embed_views(views)
    q_img_vec = _coerce_dim(_l2n2d(q_img_vec), int(FAISS_IMAGE.d))

    # 3. Analyze the CROPPED image with Gemini
    gemini_analysis = await analyze_with_gemini(img_cropped)
    gpt_desc = gemini_analysis.get("description") or "product"
    ocr_text = gemini_analysis.get("ocr_text") or ""
    gemini_brand = (gemini_analysis.get("brand") or "").lower()

    # 4. Other analyses (color from cropped, zero-shot cats from vector)
    colors = extract_colors(img_cropped, 5)
    zs_cats = _zs_classify(q_img_vec, ZS_LABEL_EMB, ZS_LABELS, topk=6, thr=0.16)
    zs_cat_labels = [z[0] for z in zs_cats]
    
    # 5. Mode and Brand Detection (using data from cropped image)
    mode = _decide_mode(gpt_desc, ocr_text, q_img_vec)
    brand_hits = _detect_brands(ocr_text, q_img_vec)
    
    if gemini_brand and (gemini_brand, 1.0) not in brand_hits:
         brand_hits.insert(0, (gemini_brand, 1.0))

    brand_terms = {b[0] for b in brand_hits}
    
    # --- End of Analysis ---
    
    if background_tasks:
        analysis_to_save = {
            "description": gpt_desc, "ocr_text": ocr_text,
            "brand": gemini_brand or (brand_hits[0][0] if brand_hits else None),
            "mode": mode
        }
        background_tasks.add_task(save_search_image_to_db, raw, analysis_to_save)

    def extract_cats(text: str) -> List[str]:
        low = (text or "").lower()
        hits = []
        for kw in ("mobile phone","smartphone","cell phone","android phone","iphone",
                   "laptop","notebook","computer mouse","wireless mouse","gaming mouse",
                   "microwave","microwave oven","convection oven","otg oven","toaster oven","electric oven",
                   "sanitary pad","sanitary napkin","peanut","peanut butter"):
            if kw in low: hits.append(kw)
        return list(dict.fromkeys(hits))

    cats = list(dict.fromkeys(extract_cats((gpt_desc or "") + " " + (ocr_text or "")) + zs_cat_labels))

    extra_terms = []
    if not zs_cat_labels or (zs_cats and zs_cats[0][1] < 0.20):
        extra_terms = _rt_query_expansion(gpt_desc, ocr_text)

    query_text = (gpt_desc + " " + ocr_text).strip()

    brand_critical = any(c in {
        "mobile phone","smartphone","cell phone","android phone","iphone",
        "laptop","gaming laptop","notebook computer",
        "computer mouse","wireless mouse","gaming mouse",
        "microwave oven","convection oven","otg oven","electric oven","toaster oven"
    } for c in cats)
    penalize_brands = not brand_critical and (mode == "object") and BRAND_SUPPRESS

    if penalize_brands and brand_terms:
        toks = _tokenize(query_text)
        toks = [t for t in toks if t not in brand_terms]
        query_text = " ".join(toks)

    tail_bits = []
    if cats: tail_bits.append("; ".join(cats))
    if extra_terms: tail_bits.append("; ".join(extra_terms))
    if tail_bits: query_text = (query_text + " ; " + " ; ".join(tail_bits)).strip()
    if (mode == "logo" or brand_critical) and brand_terms:
        query_text = (query_text + " ; " + "; ".join(sorted(brand_terms))).strip()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, _ = clip.load(os.getenv("CLIP_NAME", "ViT-B/32"), device=device)
    clip_model.eval()
    toks = clip.tokenize([query_text], truncate=True).to(device)
    with torch.no_grad():
        q_txt_vec = clip_model.encode_text(toks).float().cpu().numpy()
    q_txt_vec = _coerce_dim(_l2n2d(q_txt_vec), int(FAISS_TEXT.d))

    K_img = max(RERANK_TOP_IMG, page*page_size*8)
    K_txt = max(RERANK_TOP_TXT, page*page_size*4)
    _, I_img = FAISS_IMAGE.search(q_img_vec, K_img)
    img_indices = [int(i) for i in I_img[0] if i != -1]
    _, I_txt = FAISS_TEXT.search(q_txt_vec, K_txt)
    txt_indices = [int(i) for i in I_txt[0] if i != -1]
    img_r = _rank_map(img_indices)
    txt_r = _rank_map(txt_indices)

    cand_pool = img_indices + [i for i in txt_indices if i not in img_indices]
    qtoks = _tokenize(query_text)
    bm25_scores = _bm25_on_candidates(cand_pool, qtoks, brand_terms, penalize_brands=penalize_brands)

    q_comb = np.concatenate([_l2n2d(q_img_vec), _l2n2d(q_txt_vec)], axis=1)
    q_comb = _coerce_dim(_l2n2d(q_comb), int(FAISS_COMBINED.d))
    K_comb = max(len(cand_pool), page*page_size*6, 200)
    _, I_comb = FAISS_COMBINED.search(q_comb, K_comb)
    comb_indices = [int(i) for i in I_comb[0] if i != -1]
    comb_r = _rank_map(comb_indices)

    if mode == "logo":
        txt_w = max(TEXT_WEIGHT, 0.50); bm25_w = max(LEXICAL_WEIGHT, 0.50); comb_w = max(COMBINED_WEIGHT, 0.60)
    elif mode == "packaging":
        txt_w = max(TEXT_WEIGHT, 0.35); bm25_w = max(LEXICAL_WEIGHT, 0.35); comb_w = max(COMBINED_WEIGHT, 0.55)
    else:
        txt_w = min(TEXT_WEIGHT, 0.18 if brand_critical else 0.15)
        bm25_w = min(LEXICAL_WEIGHT, 0.18 if brand_critical else 0.12)
        comb_w = max(COMBINED_WEIGHT, 0.60)

    fused_indices = _fuse_rrf4(img_r, txt_r, comb_r, txt_w, bm25_scores, bm25_w, comb_w)

    if brand_hits:
        boost_factor = 5.0 if mode == "logo" else 2.0
        detected_brands = {b[0].lower() for b in brand_hits}
        reranked_with_scores = []
        num_results = len(fused_indices)
        
        for i, row_idx in enumerate(fused_indices):
            initial_score = float(num_results - i)
            boost = 1.0
            
            if 0 <= row_idx < len(FAISS_METADATA):
                pid = str(FAISS_METADATA[row_idx].get("product_id"))
                prod_data = FULL_PRODUCTS_DATA.get(pid)
                if prod_data:
                    product_brand = (prod_data.get("brand_name") or "").lower()
                    if product_brand in detected_brands:
                        boost = boost_factor
            
            final_score = initial_score * boost
            reranked_with_scores.append((final_score, row_idx))
            
        reranked_with_scores.sort(key=lambda x: x[0], reverse=True)
        fused_indices = [row_idx for score, row_idx in reranked_with_scores]

    seen, unique_rows = set(), []
    for row_idx in fused_indices:
        if 0 <= row_idx < len(FAISS_METADATA):
            pid = str(FAISS_METADATA[row_idx].get("product_id"))
            if pid not in seen:
                seen.add(pid); unique_rows.append(row_idx)

    total_unique = len(unique_rows)
    total_pages = max(1, (total_unique + page_size - 1) // page_size)
    start = (page - 1) * page_size
    end = min(start + page_size, total_unique)
    page_rows = unique_rows[start:end]

    products_out = []
    for row_idx in page_rows:
        pid = str(FAISS_METADATA[row_idx].get("product_id"))
        prod = FULL_PRODUCTS_DATA.get(pid)
        if prod:
            products_out.append(Product(**prod))

    buf = io.BytesIO(); img_cropped.save(buf, format="JPEG", quality=85)
    fg_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    recog_bits = []
    if brand_terms: recog_bits.append("brand: " + ", ".join(sorted(brand_terms)))
    if zs_cat_labels: recog_bits.append("categories: " + ", ".join(zs_cat_labels[:4]))
    gpt_out = gpt_desc if not recog_bits else (gpt_desc + " | " + " ; ".join(recog_bits)).strip()

    return ImageSearchResponse(
        status=200,
        data=ImageSearchResponseData(
            products=products_out,
            total_products=total_unique,
            total_pages=total_pages,
            next_page=page + 1 if page < total_pages else None,
            prev_page=page - 1 if page > 1 else None,
            page=page,
            page_size=page_size,
            analysis_details=AnalysisDetails(
                detected_colors=[(name, rgb) for name, rgb in colors],
                detected_text=ocr_text or "No text detected.",
                gpt_description=gpt_out,
                mode=mode,
            ),
            yolo_detection=YOLOCompat(
                largest_object_cropped_image_base64=fg_b64,
                detected_objects=None
            ),
        ),
    )

app.include_router(router)
