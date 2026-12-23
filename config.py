from dotenv import load_dotenv

load_dotenv()

CHAT_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "models/gemini-embedding-001"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
INDEX_DIR = "data/indexes"
BACKGROUND_VIDEO = "assets/background.mp4"

CHUNK_CHARS = 1000
CHUNK_OVERLAP_CHARS = 150
EMBED_BATCH = 55            
EMBED_WAIT_SECONDS = 65

TOP_K = 6                   
RERANK_KEEP = 4             
COMPRESSION_THRESHOLD = -3.0  
CONTEXT_CHAR_BUDGET = 5000    

MAX_HISTORY_MESSAGES = 6