# my_order_tracker/config.py

import os
import base64
import json

# --- App Environment ---
# Single source of truth for environment checks across the app.
# Examples: "development", "production", "staging", "test"
APP_ENV: str = (os.getenv("APP_ENV") or os.getenv("ENV") or os.getenv("FLASK_ENV") or "development").strip().lower()

# --- Feature Flags (declare early so helpers can read) ---
ENABLE_GOOGLE_FEATURES = os.environ.get("ENABLE_GOOGLE_FEATURES", "true").lower() == "true"

# --- Embeddings (single source of truth) ---
# Default aligns with Google Gemini `models/gemini-embedding-001` (3072-d).
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "models/gemini-embedding-001")
EMBED_DIM: int = int(os.getenv("EMBED_DIM", "3072"))

# --- Database Connection Helpers ---
def get_mssql_conn_str() -> str:
    """Build a consistent MSSQL pyodbc connection string from env."""
    host = os.getenv("MSSQL_HOST", "localhost")
    port = os.getenv("MSSQL_PORT", "1433")
    db   = os.getenv("MSSQL_DB", "")
    user = os.getenv("MSSQL_USER", "")
    pwd  = os.getenv("MSSQL_PASSWORD", "")

    # ODBC Driver 18 enables encryption by default and validates the server cert.
    # In local/dev environments, SQL Server is often configured with a self-signed cert,
    # so default to trusting the server certificate unless APP_ENV=production.
    encrypt_env = (os.getenv("MSSQL_ENCRYPT") or "").strip().lower()
    if encrypt_env in ("0", "false", "no"):
        encrypt = "no"
    else:
        encrypt = "yes"

    trust_env = (os.getenv("MSSQL_TRUST_SERVER_CERT") or "").strip().lower()
    if trust_env in ("1", "true", "yes"):
        trust_server_cert = "yes"
    elif trust_env in ("0", "false", "no"):
        trust_server_cert = "no"
    else:
        trust_server_cert = "no" if APP_ENV in ("production", "prod") else "yes"

    login_timeout = os.getenv("MSSQL_LOGIN_TIMEOUT", "10")
    return (
        f"DRIVER={{ODBC Driver 18 for SQL Server}};"
        f"SERVER={host},{port};"
        f"DATABASE={db};"
        f"UID={user};"
        f"PWD={pwd};"
        f"Encrypt={encrypt};TrustServerCertificate={trust_server_cert};Login Timeout={login_timeout};"
    )

# --- Default Artifact Paths (override via env) ---
# Preferred defaults under data/ with fallback to legacy root filenames for backward compatibility.
# Prefer organized subfolders under data/
PREFERRED_FAISS_SEARCH_INDEX = "data/search/vector.index"
PREFERRED_FAISS_SEARCH_META  = "data/search/vector_metadata.pkl"
PREFERRED_FAISS_CHAT_INDEX   = "data/chat/faiss_index.index"
PREFERRED_FAISS_CHAT_META    = "data/chat/product_metadata.pkl"

LEGACY_FAISS_SEARCH_INDEX = "vector.index"
LEGACY_FAISS_SEARCH_META  = "vector_metadata.pkl"
LEGACY_FAISS_CHAT_INDEX   = "faiss_index.index"
LEGACY_FAISS_CHAT_META    = "product_metadata.pkl"

# Configured output paths (writers should use these)
FAISS_SEARCH_INDEX_PATH = os.getenv("FAISS_SEARCH_INDEX_PATH", PREFERRED_FAISS_SEARCH_INDEX)
FAISS_SEARCH_METADATA_PATH = os.getenv("FAISS_SEARCH_METADATA_PATH", PREFERRED_FAISS_SEARCH_META)
FAISS_CHAT_INDEX_PATH = os.getenv("FAISS_CHAT_INDEX_PATH", PREFERRED_FAISS_CHAT_INDEX)
FAISS_CHAT_METADATA_PATH = os.getenv("FAISS_CHAT_METADATA_PATH", PREFERRED_FAISS_CHAT_META)

def _first_existing(*paths):
    for p in paths:
        try:
            if p and os.path.exists(p):
                return p
        except Exception:
            pass
    return paths[0] if paths else None

def get_chat_paths_for_read():
    """Return (index_path, meta_path) preferring data/ but falling back to legacy names if needed."""
    idx_cfg = os.getenv("FAISS_CHAT_INDEX_PATH", PREFERRED_FAISS_CHAT_INDEX)
    meta_cfg = os.getenv("FAISS_CHAT_METADATA_PATH", PREFERRED_FAISS_CHAT_META)
    idx = _first_existing(idx_cfg, LEGACY_FAISS_CHAT_INDEX)
    meta = _first_existing(meta_cfg, LEGACY_FAISS_CHAT_META)
    return idx, meta

def get_search_paths_for_read():
    """Return (index_path, meta_path) preferring data/ but falling back to legacy names if needed."""
    idx_cfg = os.getenv("FAISS_SEARCH_INDEX_PATH", PREFERRED_FAISS_SEARCH_INDEX)
    meta_cfg = os.getenv("FAISS_SEARCH_METADATA_PATH", PREFERRED_FAISS_SEARCH_META)
    idx = _first_existing(idx_cfg, LEGACY_FAISS_SEARCH_INDEX)
    meta = _first_existing(meta_cfg, LEGACY_FAISS_SEARCH_META)
    return idx, meta

# --- General Configuration ---
SESSION_SECRET_KEY = os.environ.get("SESSION_SECRET_KEY", base64.urlsafe_b64encode(os.urandom(32)).decode())

# --- Google OAuth Configuration ---
CLIENT_SECRETS_FILE = os.environ.get("GOOGLE_CLIENT_SECRETS_FILE", "credentials.json")

def _get_project_id_from_credentials():
    """Reads the project_id from the credentials.json file."""
    # Highest priority: explicit env override
    env_pid = os.environ.get("GOOGLE_PROJECT_ID")
    if env_pid:
        return env_pid
    try:
        with open(CLIENT_SECRETS_FILE, 'r') as f:
            credentials = json.load(f)
            # The project_id is located under the 'web' key in credentials.json
            return credentials.get('web', {}).get('project_id')
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
        # Only warn if features are enabled and no explicit GOOGLE_PROJECT_ID was provided
        if ENABLE_GOOGLE_FEATURES and not env_pid:
            print(
                f"WARNING: Could not automatically read project_id from {CLIENT_SECRETS_FILE}. "
                f"Please ensure the file exists and is valid. Error: {e}"
            )
        return None

# CORRECTED: Added 'openid' scope to prevent mismatch errors.
# This ensures consistency throughout the authentication flow.
SCOPES = [
    'openid',
    'https://www.googleapis.com/auth/userinfo.email',
    'https://www.googleapis.com/auth/userinfo.profile',
    'https://www.googleapis.com/auth/gmail.readonly'
]

# Redirect URI - MUST EXACTLY MATCH one of your "Authorized redirect URIs" in Google Cloud Console
REDIRECT_URI = os.environ.get("GOOGLE_REDIRECT_URI", "https://search.cercle.one/test/api/auth/google/callback")


# --- Google Pub/Sub Configuration for Webhooks ---
_project_id = _get_project_id_from_credentials()
# The name of the Pub/Sub topic you created.
_topic_name = os.environ.get("GMAIL_TOPIC_NAME", "gmail-push") 

if _project_id:
    GMAIL_PUB_SUB_TOPIC = f"projects/{_project_id}/topics/{_topic_name}"
else:
    # Fallback if project_id could not be determined
    GMAIL_PUB_SUB_TOPIC = f"projects/your-gcp-project-id/topics/{_topic_name}"
    if ENABLE_GOOGLE_FEATURES:
        print(
            "WARNING: GMAIL_PUB_SUB_TOPIC is using a placeholder project_id. Ensure credentials.json is correct."
        )

def google_features_enabled() -> bool:
    return ENABLE_GOOGLE_FEATURES
