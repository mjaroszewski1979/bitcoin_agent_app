# agent.py
import os
import json
import functools
import httpx
from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import dataclass, field
import requests
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Primary LLM: Google Gemini
from google import genai
from google.genai import types

# Fallback LLM: Groq (Llama 3.3)
from groq import Groq

from supabase import create_client
from tavily import TavilyClient

load_dotenv()

# Key configurations and constants
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

GEMINI_MODEL = "gemini-3.5-flash-lite"
GROQ_MODEL = "llama-3.3-70b-versatile"
MODEL_BY_ENGINE = {"gemini": GEMINI_MODEL, "groq": GROQ_MODEL}

FALLBACK_PREFIX = "[Fallback Engine: Llama-3.3 via Groq]\n\n"
MAX_TURNS = 10
RAG_TOP_K = 2
RAG_TOOL_NAME = "search_bitcoin_whitepaper"
NEWS_MAX_AGE_DAYS = 3
TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}

# Client initializations
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
supabase = create_client(SUPABASE_URL, SUPABASE_KEY) if (SUPABASE_URL and SUPABASE_KEY) else None
tavily_client = TavilyClient(api_key=TAVILY_API_KEY) if TAVILY_API_KEY else None
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

SYSTEM_INSTRUCTION = (
    "Jesteś profesjonalnym, rygorystycznym analitykiem sieci Bitcoin. "
    "Zasady odpowiedzi: "
    "1. Gdy użytkownik pyta o cenę lub kurs rynkowy - użyj get_bitcoin_price. "
    "2. Gdy pyta o publikację naukową, założenia Satoshi Nakamoto lub mechanizmy protokołu - użyj search_bitcoin_whitepaper. "
    "BARDZO WAŻNE: Odpowiadaj wyłącznie i bezpośrednio na zadane pytanie na podstawie faktów z dokumentu. "
    "Nie cytuj niepowiązanych szczegółów technicznych z kontekstu (np. o rozmiarach bloków czy SPV, jeśli pytanie dotyczy struktury danych). "
    "Nie wymyślaj własnych definicji – trzymaj się ściśle terminologii Satoshiego Nakamoto. "
    "3. Gdy pyta o najnowsze wiadomości - użyj get_latest_bitcoin_news, przedstaw zwięzłe streszczenie i linki."
)

# ==========================================
# TOOL TRACING & INSTRUMENTATION
# ==========================================

_tool_log: ContextVar[list | None] = ContextVar("tool_log", default=None)
_current_call: ContextVar[dict | None] = ContextVar("current_call", default=None)


def is_transient_error(exc: Exception) -> bool:
    """Identify temporary infrastructure faults (rate limits, timeouts) vs permanent code bugs."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and status in TRANSIENT_STATUS_CODES:
        return True
    return isinstance(exc, (TimeoutError, ConnectionError, httpx.TransportError))


def traced(func):
    """Decorator recording tool invocation metadata (name, args, output, meta) in execution context."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        log = _tool_log.get()
        if log is None:
            return func(*args, **kwargs)
        entry = {"name": func.__name__, "args": dict(kwargs), "output": None, "meta": {}}
        log.append(entry)
        token = _current_call.set(entry)
        try:
            entry["output"] = func(*args, **kwargs)
            return entry["output"]
        finally:
            _current_call.reset(token)
    return wrapper


def annotate_call(**meta) -> None:
    """Attach structured metadata (e.g. raw chunks, articles) to active tool execution log."""
    entry = _current_call.get()
    if entry is not None:
        entry["meta"].update(meta)


@contextmanager
def capture_tool_calls():
    """Context manager for capturing tool execution traces in isolated test scenarios."""
    log: list[dict] = []
    token = _tool_log.set(log)
    try:
        yield log
    finally:
        _tool_log.reset(token)


def _reset_tool_log() -> None:
    """Clear tool trace log before execution attempt to prevent duplicate logs on retry."""
    log = _tool_log.get()
    if log is not None:
        log.clear()


@dataclass
class AgentResult:
    text: str
    engine: str                              # "gemini" | "groq" | "error"
    tool_calls: list[dict] = field(default_factory=list)
    model: str = ""                          # exact model identifier e.g. "gemini-3.5-flash-lite"
    failover_reason: str | None = None       # failure details if failover to Groq occurred
    error: str | None = None                 # error message when engine == "error"
    error_transient: bool = False

    @property
    def metadata(self) -> dict:
        """Structured metadata for DeepEval LLMTestCase additional_metadata payload."""
        return {
            "engine": self.engine,
            "model": self.model,
            "failover": self.failover_reason is not None,
            "failover_reason": self.failover_reason
        }

    @property
    def rag_chunks(self) -> list[str]:
        """Deduplicated whitepaper text chunks returned to the agent across all RAG tool calls."""
        chunks = [
            chunk
            for call in self.tool_calls if call["name"] == RAG_TOOL_NAME
            for chunk in call["meta"].get("chunks", [])
        ]
        return list(dict.fromkeys(chunks))

    @property
    def rag_queries(self) -> list[str]:
        """Search queries generated by the agent during RAG tool invocations."""
        return [c["args"].get("query") for c in self.tool_calls if c["name"] == RAG_TOOL_NAME]

    def calls(self, tool_name: str) -> list[dict]:
        """Filter captured tool calls by function name."""
        return [c for c in self.tool_calls if c["name"] == tool_name]

    @property
    def news_articles(self) -> list[dict]:
        """Deduplicated raw news articles retrieved by Tavily tool calls."""
        articles = [
            a for call in self.calls("get_latest_bitcoin_news")
            for a in call["meta"].get("articles", [])
        ]
        return list({a["url"]: a for a in articles if "url" in a}.values())


# ==========================================
# TOOL IMPLEMENTATIONS
# ==========================================

@traced
def get_bitcoin_price(currency: str = "usd") -> str:
    """Fetch live market price of Bitcoin from CoinGecko API."""
    currency = currency.lower().strip()
    try:
        response = requests.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": "bitcoin", "vs_currencies": currency},
            headers={"accept": "application/json", "User-Agent": "CryptoAgentTest/1.0"},
            timeout=10,
        )
        response.raise_for_status()
        price = response.json().get("bitcoin", {}).get(currency)
        if price is None:
            annotate_call(error=f"unsupported currency: {currency}")
            return f"Brak kursu dla {currency.upper()}."
        annotate_call(price=price, currency=currency)
        return f"Aktualna cena Bitcoina: {price} {currency.upper()}"
    except Exception as e:
        annotate_call(error=str(e))
        return f"Błąd pobierania kursu: {e}"


def retrieve_whitepaper_chunks(query: str, k: int = RAG_TOP_K) -> list[str]:
    """Pure retrieval query against Supabase pgvector returning raw text chunks."""
    embed_res = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=768),
    )
    query_vector = embed_res.embeddings[0].values
    rpc_res = supabase.rpc(
        "match_documents", {"query_embedding": query_vector, "match_count": k}
    ).execute()
    return [doc["content"] for doc in (rpc_res.data or [])]


@traced
def search_bitcoin_whitepaper(query: str) -> str:
    """Search Bitcoin whitepaper vectors and format retrieved chunks for LLM ingestion."""
    try:
        chunks = retrieve_whitepaper_chunks(query)
        annotate_call(chunks=chunks)
        if not chunks:
            return "Nie znaleziono pasujących fragmentów w dokumencie."
        return "\n\n".join(f"[Fragment {i + 1}]: {chunk}" for i, chunk in enumerate(chunks))
    except Exception as e:
        annotate_call(chunks=[], error=str(e))
        return f"Błąd bazy wektorowej: {e}"


@traced
def get_latest_bitcoin_news(query: str = "Bitcoin najnowsze wiadomości") -> str:
    """Search recent Bitcoin news articles via Tavily API with freshness filters."""
    try:
        response = tavily_client.search(
            query=query, search_depth="basic", topic="news",
            max_results=3, days=NEWS_MAX_AGE_DAYS,
        )
        results = response.get("results", [])
        annotate_call(articles=[
            {
                "title": a.get("title"),
                "url": a.get("url"),
                "content": a.get("content"),
                "published_date": a.get("published_date"),
            }
            for a in results
        ])
        if not results:
            return "Brak aktualnych artykułów."
        return "\n\n---\n\n".join(
            f"Tytuł: {a.get('title')}\nLink: {a.get('url')}\nTreść: {a.get('content')}" for a in results
        )
    except Exception as e:
        annotate_call(articles=[], error=str(e))
        return f"Błąd Tavily: {e}"


AVAILABLE_TOOLS = {
    "get_bitcoin_price": get_bitcoin_price,
    "search_bitcoin_whitepaper": search_bitcoin_whitepaper,
    "get_latest_bitcoin_news": get_latest_bitcoin_news
}

GROQ_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_bitcoin_price",
            "description": "Pobiera cenę Bitcoina z CoinGecko",
            "parameters": {
                "type": "object",
                "properties": {"currency": {"type": "string", "description": "Waluta, np. usd, pln, eur"}},
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_bitcoin_whitepaper",
            "description": "Przeszukuje Bitcoin Whitepaper (Proof-of-work, protokół itp.)",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Szukana fraza"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_latest_bitcoin_news",
            "description": "Wyszukuje 3 najnowsze wiadomości o Bitcoinie",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    }
]

GEMINI_CONFIG = types.GenerateContentConfig(
    tools=[get_bitcoin_price, search_bitcoin_whitepaper, get_latest_bitcoin_news],
    temperature=0.1,
    system_instruction=SYSTEM_INSTRUCTION,
)


def _to_gemini_contents(history: list[dict]) -> list[types.Content]:
    """Transform internal history dicts into Gemini Content objects."""
    return [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in history
    ]


# ==========================================
# ENGINE CALLS
# ==========================================

@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=3),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def call_gemini(history: list[dict]) -> str:
    """Execute Gemini request with conversation history."""
    _reset_tool_log()
    if not gemini_client:
        raise RuntimeError("Missing GEMINI_API_KEY")

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=_to_gemini_contents(history),
        config=GEMINI_CONFIG,
    )
    if not response.text:
        raise RuntimeError("Empty response from Gemini")
    return response.text


def call_groq_fallback(history: list[dict]) -> str:
    """Execute Groq Llama-3 fallback with explicit tool resolution loop."""
    _reset_tool_log()
    if not groq_client:
        raise RuntimeError("Brak skonfigurowanego klucza GROQ_API_KEY.")

    messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}, *history]

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        tools=GROQ_TOOLS_SCHEMA,
        tool_choice="auto",
        temperature=0.1,
    )
    msg = response.choices[0].message

    if msg.tool_calls:
        tool_call = msg.tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = json.loads(tool_call.function.arguments)

        tool_func = AVAILABLE_TOOLS.get(tool_name)
        tool_result = tool_func(**tool_args) if tool_func else "Nieznane narzędzie"

        messages.append(msg)
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": tool_name,
            "content": str(tool_result)
        })

        second_response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages
        )
        return second_response.choices[0].message.content

    return msg.content


# ==========================================
# SESSION & PUBLIC INTERFACES
# ==========================================

class AgentSession:
    """Stateful agent session supporting multi-turn chat, engine selection, and tool tracing."""

    def __init__(self) -> None:
        self.history: list[dict] = []

    def run(self, prompt: str, engine: str = "auto") -> AgentResult:
        """Execute turn with engine failover support, returning structured AgentResult."""
        if engine not in ("auto", "gemini", "groq"):
            raise ValueError(f"Unknown engine: {engine!r} (allowed: auto, gemini, groq)")

        self.history.append({"role": "user", "content": prompt})
        log: list[dict] = []
        token = _tool_log.set(log)
        failover_reason = None

        try:
            # 1. Attempt Gemini if requested or auto
            if engine in ("auto", "gemini"):
                try:
                    return self._finish(call_gemini(self.history), "gemini", log)
                except Exception as e:
                    if engine == "gemini":
                        return self._fail(e, log, engine)
                    failover_reason = f"{type(e).__name__}: {e}"[:300]
                    print(f"[FAILOVER TRIGGERED] Gemini failed ({failover_reason}). Switching to Groq...")

            # 2. Attempt Groq fallback if auto or explicit groq
            if engine in ("auto", "groq"):
                try:
                    return self._finish(call_groq_fallback(self.history), "groq", log, failover_reason)
                except Exception as e:
                    return self._fail(e, log, engine, failover_reason)

        finally:
            _tool_log.reset(token)

    def _finish(self, text: str, engine: str, log: list, failover_reason: str | None = None) -> AgentResult:
        """Commit successful assistant turn to history and compile AgentResult."""
        self.history.append({"role": "assistant", "content": text})
        del self.history[:-2 * MAX_TURNS]
        return AgentResult(
            text=text,
            engine=engine,
            tool_calls=list(log),
            model=MODEL_BY_ENGINE[engine],
            failover_reason=failover_reason
        )

    def _fail(self, exc: Exception, log: list, engine: str, failover_reason: str | None = None) -> AgentResult:
        """Handle execution failure by removing failed user turn and returning error metadata."""
        self.history.pop()
        text = (
            f"Krytyczny błąd obu silników AI (Gemini i Groq): {exc}" if engine == "auto"
            else f"Krytyczny błąd silnika {engine}: {exc}"
        )
        return AgentResult(
            text=text,
            engine="error",
            tool_calls=list(log),
            failover_reason=failover_reason,
            error=f"{type(exc).__name__}: {exc}"[:300],
            error_transient=is_transient_error(exc)
        )

    def ask(self, prompt: str) -> str:
        """Simplified text-only interface for UI consumption."""
        return self.run(prompt).text


def run_agent(prompt: str, engine: str = "auto") -> AgentResult:
    """Stateless, instrumented agent call designed for automated test suites."""
    return AgentSession().run(prompt, engine=engine)


def create_agent_chat(prompt: str, session: AgentSession | None = None) -> str:
    """Convenience string interface maintaining backwards compatibility with UI and tests."""
    if session is None:
        session = AgentSession()
    return session.ask(prompt)