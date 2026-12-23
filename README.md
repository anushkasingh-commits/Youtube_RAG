# YouTube Chat

Chat with any YouTube video that has English captions. Paste a link, and ask questions. Answers come only from the video's transcript, with citations that link to the exact timestamp.

## Features

- Timestamped transcript indexing with FAISS
- Hybrid retrieval: semantic search (MMR) and keyword search (BM25), merged with Reciprocal Rank Fusion
- Cross-encoder reranking and sentence-level contextual compression
- Query rewriting, multi-query search, and off-topic routing
- Inline citations linking to the video timestamp
- Conversation memory
- Evaluation with Ragas and tracing with LangSmith

## Tech Stack

- **LLM and embeddings:** Google Gemini
- **Orchestration:** LangChain (LCEL)
- **Vector store:** FAISS
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L6-v2`
- **UI:** Streamlit
- **Evaluation:** Ragas
- **Observability:** LangSmith

## Setup

1. Clone the repository and enter the folder:

   ```bash
   git clone https://github.com/anushkasingh-commits/Youtube_RAG
   cd Youtube-Chatbot
   ```

2. Create and activate a virtual environment with Python 3.12:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   python -m pip install streamlit python-dotenv youtube-transcript-api \
     langchain-core "langchain-community<0.4" langchain-google-genai \
     faiss-cpu rank_bm25 sentence-transformers langsmith pandas
   python -m pip install "ragas==0.2.15"
   ```

4. Create a `.env` file in the project root:

   ```
   GOOGLE_API_KEY=your_gemini_key
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=your_langsmith_key
   LANGSMITH_PROJECT=youtube-rag
   ```

5. Add a background video (optional). Place an H.264 MP4 at `static/background.mp4`. Keep it under 3 MB so the page loads quickly.

## Run the App

```bash
streamlit run app.py
```

Open `http://localhost:8501`, paste a YouTube link in the sidebar, and click **Load video**. The first load downloads the transcript and builds the index, which takes a few minutes for long videos because the free Gemini tier limits how fast embeddings can be requested. Later loads reuse the saved index.

## Run the Evaluation

Edit the `TEST_SET` in `evaluate.py` with real questions and reference answers from your video, then run:

```bash
python evaluate.py
```

Scores are printed and saved to `data/eval_results.csv`.

## Project Structure

```
├── app.py          # Streamlit UI
├── chain.py        # Augmentation, generation, and memory
├── retrieval.py    # Query planning, hybrid search, reranking, compression
├── ingest.py       # Transcript fetching, chunking, and indexing
├── config.py       # All tunable settings
├── evaluate.py     # Ragas evaluation
├── assets/         # Source media (not served)
├── static/         # Files served to the browser
└── data/           # Generated indexes (ignored by Git)
```

## Notes

- Only videos with English captions are supported.
- The app answers only from the transcript. If the answer isn't there, it says so.
- `allow_dangerous_deserialization=True` is used to load the local FAISS index. Only load indexes you created yourself.
