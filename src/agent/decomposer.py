import json
from pydantic import BaseModel, field_validator
from openai import OpenAI
from groq import Groq
import os
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

class DecomposedQuery(BaseModel):
    subquestions: list[str]
    reasoning: str
    estimated_hops: int

    @field_validator("subquestions")
    @classmethod
    def at_least_one(cls, v):
        if not v:
            raise ValueError("Must have at least one sub-question")
        return v[:5]

DECOMPOSE_PROMPT = """You are a research query decomposer for a scientific literature assistant.

Given a complex research question, break it into 2-4 focused sub-questions.
Each sub-question must be:
- Answerable from a single paper or passage
- Self-contained (no pronouns referring to other sub-questions)
- Specific enough to retrieve a relevant passage

Respond with JSON only — no explanation outside the JSON:
{"subquestions": ["...", "..."], "reasoning": "why these sub-questions cover the original", "estimated_hops": 3}"""

def decompose_query(question: str) -> DecomposedQuery:
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    logger.info(f"Decomposing: {question[:80]}...")

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=600,
        messages=[
            {"role": "system", "content": DECOMPOSE_PROMPT},
            {"role": "user", "content": question}
        ],
        response_format={"type": "json_object"}  # forces valid JSON output
    )

    raw = response.choices[0].message.content.strip()
    result = DecomposedQuery.model_validate(json.loads(raw))
    logger.success(f"Decomposed into {len(result.subquestions)} sub-questions")
    return result
