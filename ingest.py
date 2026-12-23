import json
import os
import re
import time
from dataclasses import dataclass
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled, YouTubeTranscriptApi
from config import (
    CHUNK_CHARS,
    CHUNK_OVERLAP_CHARS,
    EMBED_BATCH,
    EMBED_WAIT_SECONDS,
    INDEX_DIR,
    TOP_K,
)

@dataclass
class VideoIndex:
    video_id: str
    vector_store: FAISS
    bm25: BM25Retriever
    chunks: list

def extract_video_id(text: str) -> str:
    """Accepts a full YouTube link or a bare 11-character ID."""
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", text)
    if match:
        return match.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", text.strip()):
        return text.strip()
    raise ValueError("Could not find a YouTube video ID in that input.")

def fetch_snippets(video_id: str) -> list[dict]:
    try:
        api = YouTubeTranscriptApi()
        return api.fetch(video_id, languages=["en"]).to_raw_data()
    except (TranscriptsDisabled, NoTranscriptFound):
        raise RuntimeError("This video has no English captions.")

def clean(text: str) -> str:
    text = re.sub(r"\[[^\]]*\]", " ", text)   # removes [Music], [Applause]
    return re.sub(r"\s+", " ", text).strip()

def build_chunks(snippets: list[dict], video_id: str) -> list[Document]:
    """Groups transcript snippets into chunks, remembering each chunk's start time."""
    chunks, buffer, start = [], "", None
    for snip in snippets:
        if start is None:
            start = snip["start"]
        buffer = clean(f"{buffer} {snip['text']}")
        if len(buffer) >= CHUNK_CHARS:
            chunks.append(Document(
                page_content=buffer,
                metadata={"video_id": video_id, "start": int(start)},
            ))
            buffer = buffer[-CHUNK_OVERLAP_CHARS:]   
            start = snip["start"]                    
    if buffer.strip():
        chunks.append(Document(
            page_content=buffer,
            metadata={"video_id": video_id, "start": int(start or 0)},
        ))
    return chunks

def embed_in_batches(chunks: list[Document], embeddings) -> FAISS:
    vector_store = None
    for i in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[i : i + EMBED_BATCH]
        if vector_store is None:
            vector_store = FAISS.from_documents(batch, embeddings)
        else:
            vector_store.add_documents(batch)
        if i + EMBED_BATCH < len(chunks):
            time.sleep(EMBED_WAIT_SECONDS)   
    return vector_store


def load_or_build_index(video_id: str, embeddings) -> VideoIndex:
    folder = os.path.join(INDEX_DIR, video_id)
    chunks_file = os.path.join(folder, "chunks.json")
    faiss_file = os.path.join(folder, "index.faiss")

    if os.path.exists(faiss_file) and os.path.exists(chunks_file):
        vector_store = FAISS.load_local(
            folder, embeddings, allow_dangerous_deserialization=True
        )
        with open(chunks_file, encoding="utf-8") as f:
            chunks = [Document(**item) for item in json.load(f)]
    else:
        chunks = build_chunks(fetch_snippets(video_id), video_id)
        vector_store = embed_in_batches(chunks, embeddings)
        os.makedirs(folder, exist_ok=True)
        vector_store.save_local(folder)
        with open(chunks_file, "w", encoding="utf-8") as f:
            json.dump(
                [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks],
                f,
            )
    bm25 = BM25Retriever.from_documents(chunks, k=TOP_K)
    return VideoIndex(video_id, vector_store, bm25, chunks)