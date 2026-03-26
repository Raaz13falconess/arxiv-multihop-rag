from openai import OpenAI
import os
from dotenv import load_dotenv
from loguru import logger
from groq import Groq

load_dotenv()

SYNTHESIZE_PROMPT = """You are a scientific research assistant synthesizing evidence from multiple retrieved passages.

You will receive:
- The original research question
- A series of sub-questions with their retrieved evidence and intermediate answers

Your task:
1. Write a comprehensive, accurate answer to the original question
2. Ground every claim in the provided evidence
3. Use inline citations like [1], [2] referring to the source papers
4. If evidence is insufficient or conflicting, say so explicitly

Be precise, concise, and academically rigorous."""

def synthesize_answer(original_question: str, hop_answers: list[dict]) -> dict:
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    context_parts = []
    citation_map = {}
    cite_idx = 1

    for hop in hop_answers:
        context_parts.append(f"Sub-question: {hop['question']}")
        context_parts.append(f"Intermediate answer: {hop['answer']}")
        context_parts.append("Supporting passages:")
        for src in hop.get("sources", []):
            aid = src["arxiv_id"]
            if aid not in citation_map:
                citation_map[aid] = {"idx": cite_idx, "title": src["title"], "arxiv_id": aid}
                cite_idx += 1
            idx = citation_map[aid]["idx"]
            context_parts.append(f"  [{idx}] {src['title']}: \"{src['text'][:300]}...\"")
        context_parts.append("")

    context = "\n".join(context_parts)
    user_msg = f"Original question: {original_question}\n\n---\n\n{context}"

    logger.info("Synthesizing final answer...")
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=1200,
        messages=[
            {"role": "system", "content": SYNTHESIZE_PROMPT},
            {"role": "user", "content": user_msg}
        ]
    )

    return {
        "answer": response.choices[0].message.content,
        "citations": list(citation_map.values())
    }
