# build_label_bank.py — creates data/label_bank.pkl (auto label bank)
import os, re, json, pickle
from pathlib import Path
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

SCRIPT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_ROOT.parent
DATA_DIR = (PROJECT_ROOT / "data").resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR = (DATA_DIR / "images").resolve()

def _resolve_catalog_path() -> Path:
    """Keep parity with build_images.py location defaults."""
    name = os.getenv("FULL_PRODUCTS_DATA_PATH", "full_products_data.pkl")
    candidate = Path(name)
    if candidate.is_absolute():
        return candidate
    images_candidate = IMAGES_DIR / candidate
    if images_candidate.exists():
        return images_candidate
    data_candidate = DATA_DIR / candidate
    if data_candidate.exists():
        return data_candidate
    # fall back to images folder so we point users to the writer's default
    return images_candidate

FULL_PATH = _resolve_catalog_path()   # created by image_search/build_images.py
OUT_PATH  = DATA_DIR / "label_bank.pkl"

MODEL = os.getenv("OPENAI_LABEL_MODEL", "gpt-4.1-nano")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise SystemExit("OPENAI_API_KEY missing in environment.")
client = OpenAI(api_key=OPENAI_API_KEY)

def load_catalog():
    with open(FULL_PATH, "rb") as f:
        return pickle.load(f)

def mine_base_labels(data):
    cnt = Counter()
    for _, prod in data.items():
        # use your category fields
        for key in ("product_custom_category", "product_shopify_category"):
            cat = (prod.get(key) or "").strip().lower()
            cat = re.sub(r"[/_,]+", " ", cat)
            cat = re.sub(r"\s+", " ", cat).strip()
            if 2 <= len(cat) <= 40:
                cnt[cat] += 1

        # pick up frequent nouns-ish from titles/descriptions (cheap heuristic)
        title = (prod.get("product_name") or "")
        desc  = (prod.get("product_description") or "")
        for s in (title, desc):
            for w in re.findall(r"[a-z][a-z0-9\- ]{2,}", s.lower()):
                if w in {"with","and","for","the","a","an","of"}: continue
                if any(t in w for t in ("pack","pcs","ml","gm","kg")): continue
                if 2 <= len(w) <= 30:
                    cnt[w] += 1

    base = [w for w,_ in cnt.most_common(300)]
    # a few safety seeds so electronics etc. are covered even if counts are low
    seeds = [
        "mobile phone","smartphone","cell phone","android phone","iphone",
        "laptop","gaming laptop","notebook computer",
        "computer mouse","wireless mouse","gaming mouse",
        "microwave oven","convection oven","otg oven","electric oven","toaster oven",
        "sanitary pad","sanitary napkin","peanut","peanut butter"
    ]
    return sorted(set(base + seeds))

def expand_with_gpt(terms):
    label_set = set()
    batch = 40
    for i in range(0, len(terms), batch):
        chunk = terms[i:i+batch]
        prompt = (
          "Normalize each of the following retail product category/keywords to a clean generic label and add 3–6 close synonyms each. "
          "Return JSON only: [{\"label\":\"...\",\"synonyms\":[\"...\", ...]}, ...]. "
          "Lowercase, no brand names, keep short.\n\n" + "\n".join(f"- {t}" for t in chunk)
        )
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role":"user","content":prompt}],
            max_tokens=800,
            temperature=0.2,
        )
        txt = resp.choices[0].message.content or "[]"
        try:
            arr = json.loads(txt)
            for obj in arr:
                lab = (obj.get("label") or "").strip().lower()
                if lab: label_set.add(lab)
                for s in obj.get("synonyms") or []:
                    s = (s or "").strip().lower()
                    if 2 <= len(s) <= 60: label_set.add(s)
        except Exception:
            # fallback: split commas
            for t in ",".join(chunk).split(","):
                t = t.strip().lower()
                if 2 <= len(t) <= 60: label_set.add(t)

    labels = [re.sub(r"\s+", " ", l) for l in label_set]
    labels = [l for l in labels if not any(x in l for x in ("pack of","pcs","ml","gm","kg"))]
    labels = sorted(set(labels))[:1200]  # cap to keep memory reasonable
    return labels

def main():
    if not FULL_PATH.exists():
        raise SystemExit(f"Missing catalog dump: {FULL_PATH} (run image_search/build_images.py first)")
    data = load_catalog()
    base = mine_base_labels(data)
    labels = expand_with_gpt(base)
    with open(OUT_PATH, "wb") as f:
        pickle.dump(labels, f)
    print(f"Saved {len(labels)} labels → {OUT_PATH}")

if __name__ == "__main__":
    main()
