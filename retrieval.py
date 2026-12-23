import re
from functools import lru_cache
from typing import Literal
from langchain_core.documents import Document
from langsmith import traceable
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder
from config import (
    COMPRESSION_THRESHOLD,
    CONTEXT_CHAR_BUDGET,
    RERANK_KEEP,
    RERANKER_MODEL,
    TOP_K,
)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

class QueryPlan(BaseModel):
    route: Literal["video", "off_topic"] = Field(
        description="'video' if the question is likely about the video's content, else 'off_topic'"
    )
    rewrites: list[str] = Field(
        default_factory=list,
        description="Up to 3 rephrasings using plain words a speaker might say",
    )

@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL)

def plan_query(llm, question: str) -> QueryPlan:
    """One LLM call does domain routing AND query rewriting."""
    planner = llm.with_structured_output(QueryPlan)
    return planner.invoke(
        "You route questions for a YouTube video chatbot.\n"
        "Set route to 'video' if the question is likely about the video's content, "
        "otherwise 'off_topic'. If route is 'video', write up to 3 rewrites.\n\n"
        f"Question: {question}"
    )

def reciprocal_rank_fusion(result_lists: list[list[Document]], k: int = 60) -> list[Document]:
    """Merges ranked lists. A chunk ranked high in several lists rises to the top."""
    scores, keep = {}, {}
    for docs in result_lists:
        for rank, doc in enumerate(docs):
            key = doc.page_content
            keep[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [keep[key] for key in ordered]

def hybrid_search(queries: list[str], index) -> list[Document]:
    """For every query: semantic search with MMR (variety) and keyword search with BM25."""
    result_lists = []
    for query in queries:
        result_lists.append(
            index.vector_store.max_marginal_relevance_search(
                query, k=TOP_K, fetch_k=TOP_K * 4, lambda_mult=0.6
            )
        )
        result_lists.append(index.bm25.invoke(query))
    return reciprocal_rank_fusion(result_lists)[: TOP_K * 2]

def rerank(question: str, docs: list[Document], keep: int) -> list[tuple[float, Document]]:
    """A cross-encoder reads the question and each chunk together, which is more accurate than vectors alone."""
    model = get_reranker()
    scores = model.predict([(question, d.page_content) for d in docs])
    ranked = sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)
    return [(float(score), doc) for score, doc in ranked[:keep]]

def compress(question: str, scored: list[tuple[float, Document]]) -> list[Document]:
    """Keeps only the sentences relevant to the question, drops the rest."""
    model = get_reranker()
    compressed = []
    for _, doc in scored:
        sentences = [s for s in SENTENCE_SPLIT.split(doc.page_content) if s.strip()]
        if not sentences:
            continue
        sentence_scores = model.predict([(question, s) for s in sentences])
        kept = [s for s, sc in zip(sentences, sentence_scores) if sc >= COMPRESSION_THRESHOLD]
        if kept:
            compressed.append(Document(page_content=" ".join(kept), metadata=doc.metadata))
    if not compressed and scored:
        compressed = [scored[0][1]]   
    return compressed

def fit_budget(docs: list[Document], char_budget: int) -> list[Document]:
    """Context window optimization: stop adding chunks when the budget is full."""
    selected, used = [], 0
    for doc in docs:
        if used + len(doc.page_content) > char_budget:
            break
        selected.append(doc)
        used += len(doc.page_content)
    return selected

@traceable(name="retrieve")
def retrieve_context(question: str, llm, index) -> tuple[str, list[Document]]:
    plan = plan_query(llm, question)
    if plan.route == "off_topic":
        return "off_topic", []

    queries = [question] + plan.rewrites[:3]          
    candidates = hybrid_search(queries, index)
    scored = rerank(question, candidates, RERANK_KEEP)
    compressed = compress(question, scored)
    return "video", fit_budget(compressed, CONTEXT_CHAR_BUDGET)