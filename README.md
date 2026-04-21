# Image Search API

Visual product search service for an e-commerce mobile application. Users upload a photo and the API returns the closest matching products from the catalog.

## Features

- Image-based product search using CLIP and OpenCLIP embeddings
- Dynamic label bank built from product catalog
- OCR on uploaded images to extract visible brand/text
- Gemini Vision for category and attribute extraction
- Dominant color detection
- FAISS index for fast nearest-neighbor lookup

## Project Structure

```
image-search-project/
├── main.py                 # FastAPI entry point
├── config.py               # Shared configuration
├── requirements.txt        # Python dependencies
├── image_search/           # Core image-search logic
│   ├── routes.py           # Upload + search endpoints
│   ├── build_images.py     # Image index builder
│   └── build_label_bank.py # Label bank builder
├── auth/                   # Auth middleware
└── security/               # Rate limiting, input validation
```

## Getting Started

### 1. Set up the environment

```bash
git clone <your-repo-url>
cd image-search-project

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

CLIP/OpenCLIP model weights are downloaded on first run; make sure you have at least a few GB of disk space.

### 2. Configure environment variables

```bash
cp .env.example .env
```

Set values for:

- `GEMINI_API_KEY` — for vision-based label extraction
- `MSSQL_*` — product database connection
- `SESSION_SECRET_KEY` — random string

### 3. Build the image index

Before running queries, build the FAISS index from your product images:

```bash
python image_search/build_images.py
python image_search/build_label_bank.py
```

### 4. Run the server

```bash
uvicorn main:app --reload --port 8001
```

Open [http://localhost:8001/docs](http://localhost:8001/docs) for the interactive API.

## How it works

1. Client uploads an image.
2. OCR extracts any visible text (brand, product name).
3. Gemini Vision classifies the item (category, color, style).
4. OpenCLIP encodes the image into a 512-d embedding.
5. FAISS returns the nearest neighbors in the product index.
6. Results are filtered and re-ranked using the extracted metadata.

## License

MIT
