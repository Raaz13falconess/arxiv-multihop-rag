from typing import TypedDict
from langgraph.graph import StateGraph, END
from loguru import logger
import os
from dotenv import load_dotenv
from openai import OpenAI
from groq import Groq

from src.retrieval.retriever import Retriever
from src.agent.decomposer import decompose_query
from src.agent.synthesizer import synthesize_answer

load_dotenv()

class HopState(TypedDict):
    original_query: str
    subquestions: list[str]
    current_hop: int
    hop_answers: list[dict]
    final_answer: str | None
    citations: list[dict]

retriever = Retriever()
_groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

HOP_ANSWER_PROMPT = """You are answering a focused research sub-question using retrieved passages only.
Be concise (2-4 sentences). If passages don't answer the question, say "Insufficient evidence." """

def _answer_from_context(question: str, passages: list) -> str:
    context = "\n\n".join(
        f"[{p.title}]: {p.text[:500]}" for p in passages  # dot notation
    )
    response = _groq.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=300,
        messages=[
            {"role": "system", "content": HOP_ANSWER_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nPassages:\n{context}"}
        ]
    )
    return response.choices[0].message.content.strip()

# ── Node functions ────────────────────────────────────────────────────────────

def decompose_node(state: HopState) -> HopState:
    result = decompose_query(state["original_query"])
    return {**state, "subquestions": result.subquestions, "current_hop": 0, "hop_answers": []}

def retrieve_node(state: HopState) -> HopState:
    hop = state["current_hop"]
    question = state["subquestions"][hop]
    logger.info(f"Hop {hop + 1}/{len(state['subquestions'])}: {question[:60]}...")

    passages = retriever.retrieve(question, top_k=5)
    answer = _answer_from_context(question, passages)

    # Convert RetrievedChunk dataclasses → dicts for the synthesizer
    sources = [
        {
            "title": p.title,
            "arxiv_id": p.arxiv_id,
            "text": p.text,
            "score": p.cross_encoder_score
        }
        for p in passages
    ]

    new_hop = {"question": question, "answer": answer, "sources": sources}
    return {
        **state,
        "hop_answers": state["hop_answers"] + [new_hop],
        "current_hop": hop + 1
    }

def synthesize_node(state: HopState) -> HopState:
    result = synthesize_answer(state["original_query"], state["hop_answers"])
    return {**state, "final_answer": result["answer"], "citations": result["citations"]}

# ── Conditional edge ──────────────────────────────────────────────────────────

def should_continue(state: HopState) -> str:
    if state["current_hop"] < len(state["subquestions"]):
        return "retrieve"
    return "synthesize"

# ── Build graph ───────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(HopState)
    g.add_node("decompose", decompose_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("synthesize", synthesize_node)

    g.set_entry_point("decompose")
    g.add_edge("decompose", "retrieve")
    g.add_conditional_edges("retrieve", should_continue, {
        "retrieve": "retrieve",
        "synthesize": "synthesize"
    })
    g.add_edge("synthesize", END)
    return g.compile()

graph = build_graph()
