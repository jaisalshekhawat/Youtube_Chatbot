# config.py
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Embedding Model
EMBEDDING_MODEL = "gemini-embedding-2"

# Gemini LLM
LLM_MODEL = "gemini-3.6-flash"

# Text Splitter
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retriever
SEARCH_TYPE = "mmr"
TOP_K = 2

# Generation
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7