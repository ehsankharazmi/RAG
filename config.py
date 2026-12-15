import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DB_PATH = str(BASE_DIR / "db" / "chroma_db")   # same DB no matter where you run from
COLLECTION_NAME = "engineering_docs"

API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL")

MODELS = {
    "executor":    "gpt-5-mini",
    "planner":     "gpt-5-mini",
    "synthesizer": "gpt-5-mini",
    "critic":      "gpt-5",        # e.g. a stronger model for review
    "vision":      "gpt-5-mini",
    "embedding":   "text-embedding-3-small",
    "chat":        "gpt-5-mini",
    "retriever":   "gpt-5-mini",
}


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
SEARCH_TYPE = "similarity" # or "mmr"
FETCH_K = 20                    # only used by mmr
## default: plain nearest neighbours
## MMR: fetch more candidates, then pick results that are relevant but not near-duplicates

DOCS_PATH = "docs"

MIN_SIZE = 150                  # px; smaller images are treated as icons/logos
MAX_REPEATS = 3                 # same image on more pages than this = header/logo

MAX_WEB_CHARS = 8000            # max characters kept from a fetched web page
MAX_WEB_SEARCH_RESULTS = 5
MAX_AGENT_STEPS = 5
MAX_PLAN_STEPS = 5

ALLOWED_TOOLS = {"search_documents"}      # add "fetch_url", "web_search" to enable them

SHOW_PLAN = True        # print the planner's plan to stderr for debugging
