import hashlib
import os

from agent import MODEL_BY_ENGINE, SYSTEM_INSTRUCTION

# The judge must be a different vendor than the agent. Override with EVAL_JUDGE (e.g. gpt-4o-mini for a cheap run).
EVALUATOR_MODEL = os.getenv("EVAL_JUDGE", "gpt-4o-mini")

EVAL_ENGINE = os.getenv("EVAL_ENGINE", "gemini").lower()
if EVAL_ENGINE not in MODEL_BY_ENGINE:
    raise ValueError("EVAL_ENGINE must be 'gemini' or 'groq' ('auto' is for the app only)")

AGENT_MODEL = MODEL_BY_ENGINE[EVAL_ENGINE]
PROMPT_VERSION = hashlib.sha256(SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest()[:8]  # prompt hash = version