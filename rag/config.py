import os
from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
RAPID_ROUTER_API_KEY = os.getenv("RAPID_ROUTER_API_KEY")
RAPID_ROUTER_BASE_URL = "https://rapidrouter.ai/api/v1"
LLM_MODEL = "openai/gpt-6-luna"
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_TEMPERATURE = 0.0


def _positive_int_env(name: str, default: int) -> int:
    """Read a tunable prompt budget without letting a bad env value break startup."""
    try:
        return max(1, int(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_PATH = os.getenv("PDF_PATH", os.path.join(_ROOT, "documents", "law_documents.pdf"))
if not os.path.isabs(PDF_PATH):
    PDF_PATH = os.path.join(_ROOT, PDF_PATH)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE_DIR = os.path.join(BASE_DIR,"store")
FAISS_DIR = os.path.join(STORE_DIR,"faiss_index")
BM25_DOCS_PATH = os.path.join(STORE_DIR,"bm25_docs.pkl")
INDEX_MANIFEST_PATH = os.path.join(STORE_DIR, "index_manifest.json")
INDEX_SIGNATURE = "uninitialized"
EMBED_CACHE_DIR = os.path.join(STORE_DIR,"embed_cache")

TOP_K_SEMANTIC = 5
TOP_K_BM25 = 5
ENSEMBLE_WEIGHTS = [0.5,0.5]
TOP_K_AFTER_RERANK = 4
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MULTI_QUERY_COUNT = 3


RERANK_CANDIDATES = 8          
RRF_K = 60
HYDE_ENABLED = os.getenv("HYDE_ENABLED", "true").lower() == "true"
HYDE_MAX_TOKENS = 110   
HYDE_TIMEOUT_SECONDS = 1.6  
MAX_ANSWER_TOKENS = 700
DRAFT_MAX_TOKENS = 2200
DRAFT_MODEL = os.getenv("DRAFT_MODEL", LLM_MODEL)
# Prompt budgets are deliberately expressed in characters, rather than a tokenizer
# specific to one provider.  Legal text averages close to four characters per token,
# so these defaults keep every request comfortably below a 16k-token context window
# while reserving space for the response.
HISTORY_TURNS = _positive_int_env("HISTORY_TURNS", 6)
CHAT_HISTORY_CHAR_BUDGET = _positive_int_env("CHAT_HISTORY_CHAR_BUDGET", 3600)
CHAT_HISTORY_MESSAGE_CHARS = _positive_int_env("CHAT_HISTORY_MESSAGE_CHARS", 900)
CHAT_CONTEXT_CHAR_BUDGET = _positive_int_env("CHAT_CONTEXT_CHAR_BUDGET", 5000)
CHAT_CONTEXT_DOCUMENT_CHARS = _positive_int_env("CHAT_CONTEXT_DOCUMENT_CHARS", 1400)
DRAFT_REFERENCE_CHAR_BUDGET = _positive_int_env("DRAFT_REFERENCE_CHAR_BUDGET", 4500)
DRAFT_DETAILS_CONTEXT_CHARS = _positive_int_env("DRAFT_DETAILS_CONTEXT_CHARS", 7500)
DRAFT_OCR_CONTEXT_CHARS = _positive_int_env("DRAFT_OCR_CONTEXT_CHARS", 3500)
DRAFT_WORKSPACE_CONTEXT_CHARS = _positive_int_env("DRAFT_WORKSPACE_CONTEXT_CHARS", 800)
REVIEW_REFERENCE_CHAR_BUDGET = _positive_int_env("REVIEW_REFERENCE_CHAR_BUDGET", 4500)
REVIEW_DOCUMENT_CONTEXT_CHARS = _positive_int_env("REVIEW_DOCUMENT_CONTEXT_CHARS", 11000)
REVIEW_WORKSPACE_CONTEXT_CHARS = _positive_int_env("REVIEW_WORKSPACE_CONTEXT_CHARS", 600)
ANSWER_CACHE_TTL_SECONDS = 60 * 60 * 24 * 3
HYDE_CACHE_TTL_SECONDS = 60 * 60 * 24 * 7
RETRIEVAL_CACHE_TTL_SECONDS = 60 * 60 * 6
PROMPT_VERSION = "v4"

MAX_CHAT_INPUT_CHARS = 4000
MAX_DRAFT_INPUT_CHARS = 12000


APP_DB_PATH = os.getenv("APP_DB_PATH", os.path.join(STORE_DIR, "app.db"))

LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", os.getenv("LANGSMITH_TRACING", "true"))
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", os.getenv("LANGSMITH_API_KEY", ""))
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "akash-project")


REDIS_URL = os.getenv("REDIS_URL","redis://localhost:6379/0")
REDIS_CACHE_TTL_SECONDS = 60 * 60 * 24

MONGODB_URL = os.getenv("MONGODB_URL","mongodb://localhost:27017/")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")

if not OPENAI_API_KEY:
    raise EnvironmentError(
        "OPENAI_API_KEY is not set sorry for interruption we will solve very soon"
    )
if not RAPID_ROUTER_API_KEY:
    raise EnvironmentError(
        "RAPID_ROUTER_API_KEY is not set sorry for interruption we will solve very soon"
    )
