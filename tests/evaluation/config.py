import hashlib
import os

from agent import MODEL_BY_ENGINE, RAG_TOP_K, SYSTEM_INSTRUCTION

EVALUATOR_MODEL = "gpt-4o-mini"

EVAL_ENGINE = os.getenv("EVAL_ENGINE", "gemini").lower()
if EVAL_ENGINE not in ("gemini", "groq"):
    raise ValueError("EVAL_ENGINE musi być 'gemini' albo 'groq' (tryb 'auto' jest tylko dla aplikacji)")

AGENT_MODEL = MODEL_BY_ENGINE[EVAL_ENGINE]
PROMPT_VERSION = hashlib.sha256(SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest()[:8]  # skrót promptu = wersja