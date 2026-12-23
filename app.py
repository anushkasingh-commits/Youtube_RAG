import base64
import textwrap
from pathlib import Path
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from chain import answer
from config import BACKGROUND_VIDEO, CHAT_MODEL, EMBEDDING_MODEL
from ingest import extract_video_id, load_or_build_index

st.set_page_config(page_title="YouTube Chat", page_icon="🎬", layout="centered")

CARD_STYLE = """
<style>
.title {
    font-size: 2.4rem;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(90deg, #a78bfa, #f472b6, #fbbf24);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}
.card {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 16px;
    padding: 14px 18px;
    margin-bottom: 12px;
    backdrop-filter: blur(14px);
}
[data-testid="stChatMessage"] {
    background: rgba(15, 15, 30, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    backdrop-filter: blur(10px);
}
section[data-testid="stSidebar"] > div {
    background: rgba(10, 10, 25, 0.72);
    backdrop-filter: blur(14px);
}
</style>
"""

@st.cache_data(show_spinner=False)
def background_html() -> str:
    """Full-screen looping video served from the static folder."""
    html = """
<style>
  html, body, .stApp, [data-testid="stAppViewContainer"],
  [data-testid="stMain"], [data-testid="stHeader"] {
      background: transparent !important;
  }
  [data-testid="stAppViewContainer"] {
      position: relative;
      z-index: 1;
  }
  .bg-video {
      position: fixed;
      top: 0;
      left: 0;
      width: 100vw;
      height: 100vh;
      object-fit: cover;
      z-index: -2;
      pointer-events: none;
  }
  .bg-overlay {
      position: fixed;
      inset: 0;
      z-index: -1;
      pointer-events: none;
      background: linear-gradient(160deg, rgba(8, 8, 20, 0.78), rgba(30, 10, 50, 0.65));
  }
</style>
<video class="bg-video" autoplay muted loop playsinline preload="auto">
  <source src="/app/static/background.mp4" type="video/mp4">
</video>
<div class="bg-overlay"></div>
"""
    return textwrap.dedent(html)

st.html(background_html())
st.markdown(CARD_STYLE, unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_models():
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL)
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    return llm, embeddings

@st.cache_resource(show_spinner="Reading the transcript and building the index…")
def get_index(video_id: str):
    _, embeddings = get_models()
    return load_or_build_index(video_id, embeddings)

def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            minutes, seconds = divmod(s["start"], 60)
            preview = s["text"][:220] + ("…" if len(s["text"]) > 220 else "")
            st.markdown(
                f"**[{s['n']}]** [{minutes:02d}:{seconds:02d}]({s['url']}) — {preview}"
            )

if "video_id" not in st.session_state:
    st.session_state.video_id = None
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Load a video")
    url = st.text_input("YouTube link or ID", placeholder="https://youtu.be/...")
    if st.button("Load video", use_container_width=True) and url:
        try:
            video_id = extract_video_id(url)
            get_index(video_id)
            st.session_state.video_id = video_id
            st.session_state.history = []
            st.success("Video ready")
        except (ValueError, RuntimeError) as err:
            st.error(str(err))

st.markdown('<h1 class="title">Chat with any YouTube video</h1>', unsafe_allow_html=True)

if not st.session_state.video_id:
    st.markdown(
        '<div class="card">Paste a YouTube link in the sidebar to start.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

st.markdown(
    f'<div class="card">Chatting with <b>{st.session_state.video_id}</b></div>',
    unsafe_allow_html=True,
)

llm, _ = get_models()
index = get_index(st.session_state.video_id)

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

if question := st.chat_input("Ask about this video…"):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the transcript…"):
            result = answer(question, st.session_state.history[:-1], llm, index)
        st.markdown(result["answer"])
        show_sources(result["sources"])

    st.session_state.history.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })