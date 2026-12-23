import re
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langsmith import traceable
from config import CONTEXT_CHAR_BUDGET, MAX_HISTORY_MESSAGES
from retrieval import retrieve_context

MAX_QUESTION_CHARS = 500

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about a YouTube video using ONLY the numbered transcript excerpts.\n"
     "Rules:\n"
     "- Put a citation like [1] or [2] right after each claim it supports.\n"
     "- If the excerpts do not contain the answer, say you don't know.\n"
     "- Never use outside knowledge.\n\n"
     "Excerpts:\n{context}"),
    MessagesPlaceholder("history"),        
    ("human", "{question}"),
])

OFF_TOPIC_REPLY = "That doesn't seem to be about this video. Try asking about something said in it."
NO_ANSWER_REPLY = "I couldn't find that in this video's transcript."

def format_context(docs) -> str:
    lines = []
    for i, doc in enumerate(docs, start=1):
        minutes, seconds = divmod(int(doc.metadata["start"]), 60)
        lines.append(f"[{i}] (at {minutes:02d}:{seconds:02d}) {doc.page_content}")
    return "\n\n".join(lines)

def to_messages(history: list[dict]):
    messages = []
    for msg in history[-MAX_HISTORY_MESSAGES:]:
        cls = HumanMessage if msg["role"] == "user" else AIMessage
        messages.append(cls(content=msg["content"]))
    return messages

def clean_citations(text: str, n_sources: int) -> str:
    """Guardrail: removes citation numbers that point to sources which don't exist."""
    return re.sub(
        r"\[(\d+)\]",
        lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_sources else "",
        text,
    )

@traceable(name="answer_question")
def answer(question: str, history: list[dict], llm, index) -> dict:
    empty = {"answer": "", "sources": [], "contexts": []}

    if len(question) > MAX_QUESTION_CHARS:       
        return {**empty, "answer": f"Please keep questions under {MAX_QUESTION_CHARS} characters."}

    route, docs = retrieve_context(question, llm, index)
    if route == "off_topic":
        return {**empty, "answer": OFF_TOPIC_REPLY}
    if not docs:
        return {**empty, "answer": NO_ANSWER_REPLY}

    chain = PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "context": format_context(docs),
        "history": to_messages(history),
        "question": question,
    })
    text = clean_citations(raw, len(docs))

    sources = []
    for i, doc in enumerate(docs, start=1):
        start = int(doc.metadata["start"])
        sources.append({
            "n": i,
            "start": start,
            "url": f"https://youtu.be/{index.video_id}?t={start}",
            "text": doc.page_content,
        })

    return {
        "answer": text,
        "sources": sources,
        "contexts": [doc.page_content for doc in docs],
    }