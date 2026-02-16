"""
Simple Agent – Ollama LLM with tools.

  1. Database query    2. Real-time info    3. Function execution    4. Multi-step (complex)

Run: python simple_agent.py
Requires: Ollama (ollama serve), model with tool support (e.g. qwen3, llama3.2).
"""

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List

import requests

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3"
MAX_ITERATIONS = 10
DB_PATH = Path(__file__).parent / "simple_agent.db"
FETCH_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SimpleAgent/1.0)"}


# -----------------------------------------------------------------------------
# Tools
# -----------------------------------------------------------------------------


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, name TEXT, role TEXT, score INTEGER)"
    )
    cur.execute("SELECT COUNT(*) FROM users")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO users (id, name, role, score) VALUES (?, ?, ?, ?)",
            [(1, "Alice", "admin", 95), (2, "Bob", "user", 72), (3, "Carol", "user", 88)],
        )
    conn.commit()
    conn.close()


def query_db(sql: str) -> str:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    try:
        cur.execute(sql)
        return json.dumps([dict(r) for r in cur.fetchall()], indent=2)
    except Exception as e:
        return f"Error: {e}"
    finally:
        conn.close()


def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_realtime_info(what: str) -> str:
    now = datetime.now()
    if what == "time":
        return now.strftime("%H:%M:%S")
    if what == "date":
        return now.strftime("%Y-%m-%d")
    if what == "datetime":
        return now.strftime("%Y-%m-%d %H:%M:%S")
    return f"Unknown: {what}. Use: time, date, datetime"


def web_fetch(url: str, max_chars: int = 12000) -> str:
    """Fetch URL and return page content as text. Uses regex to strip HTML (no BeautifulSoup)."""
    if not url.strip():
        return "Error: URL is empty."
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    try:
        r = requests.get(url, timeout=15, headers=FETCH_HEADERS)
        r.raise_for_status()
        r.encoding = r.encoding or "utf-8"
        html = r.text
    except requests.RequestException as e:
        return f"Fetch error: {e}"
    text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars] + ("..." if len(text) > max_chars else "")


def web_search(query: str, max_results: int = 5) -> str:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        return "Error: pip install duckduckgo-search"
    try:
        results = list(DDGS().text(query, max_results=max_results))
        if not results:
            return "No results found."
        return "\n\n".join(
            f"{i}. {r.get('title', '')}\n   {r.get('body', '')}\n   URL: {r.get('href', '')}"
            for i, r in enumerate(results, 1)
        )
    except Exception as e:
        return f"Search error: {e}"


def calculate(expression: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Error: Only numbers and + - * / ( ) allowed"
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"


def run_function(name: str, **kwargs: Any) -> str:
    if name == "greet":
        return f"Hello, {kwargs.get('who', 'User')}!"
    if name == "uppercase":
        return (kwargs.get("text") or "").upper()
    if name == "double":
        try:
            return str(float(kwargs.get("x", 0)) * 2)
        except (TypeError, ValueError):
            return "Error: x must be a number"
    return f"Unknown function: {name}. Available: greet, uppercase, double"


# -----------------------------------------------------------------------------
# Tool registry + Ollama schemas
# -----------------------------------------------------------------------------

TOOLS: Dict[str, Callable[..., str]] = {
    "query_db": query_db,
    "get_current_time": get_current_time,
    "get_realtime_info": get_realtime_info,
    "web_search": web_search,
    "web_fetch": web_fetch,
    "calculate": calculate,
    "run_function": run_function,
}


def _tool(name: str, description: str, required: List[str], properties: Dict[str, Any]) -> Dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "required": required, "properties": properties},
        },
    }


OLLAMA_TOOLS = [
    _tool(
        "query_db",
        "Run a read-only SQL query on the users database (e.g. SELECT * FROM users).",
        ["sql"],
        {"sql": {"type": "string", "description": "SQL query"}},
    ),
    _tool("get_current_time", "Get current date and time. No parameters.", [], {}),
    _tool(
        "get_realtime_info",
        "Get real-time info: time (HH:MM:SS), date (YYYY-MM-DD), or datetime.",
        ["what"],
        {"what": {"type": "string", "description": "One of: time, date, datetime"}},
    ),
    _tool(
        "web_search",
        "Search the web. Returns titles, snippets, URLs. Use web_fetch to read a URL.",
        ["query"],
        {
            "query": {"type": "string", "description": "Search query"},
            "max_results": {"type": "integer", "description": "Max results (default 5)"},
        },
    ),
    _tool(
        "web_fetch",
        "Fetch a webpage by URL and return its content as text.",
        ["url"],
        {
            "url": {"type": "string", "description": "URL to fetch"},
            "max_chars": {"type": "integer", "description": "Max chars (default 12000)"},
        },
    ),
    _tool(
        "calculate",
        "Evaluate a math expression (numbers and + - * / ( ) only).",
        ["expression"],
        {"expression": {"type": "string", "description": "Math expression"}},
    ),
    _tool(
        "run_function",
        "Helper: greet(who), uppercase(text), double(x). Pass name and args.",
        ["name"],
        {
            "name": {"type": "string", "description": "greet, uppercase, or double"},
            "who": {"type": "string"},
            "text": {"type": "string"},
            "x": {"type": "number"},
        },
    ),
]


# -----------------------------------------------------------------------------
# Agent
# -----------------------------------------------------------------------------


def _ollama_chat(messages: List[Dict], ollama_url: str, model: str) -> Dict:
    url = f"{ollama_url.rstrip('/')}/api/chat"
    try:
        r = requests.post(
            url,
            json={"model": model, "messages": messages, "stream": False, "tools": OLLAMA_TOOLS},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise RuntimeError(
            f"Ollama failed: {e}. Run: ollama serve && ollama run {model}"
        ) from e


def _run_tool(name: str, args: Dict[str, Any]) -> str:
    if name not in TOOLS:
        return f"Unknown tool: {name}"
    args = {k: v for k, v in args.items() if v is not None}
    try:
        return TOOLS[name](**args)
    except Exception as e:
        return f"Tool error: {e}"


def _parse_tool_call(tc: Dict) -> tuple:
    fn = tc.get("function") or {}
    name = fn.get("name", "")
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    return name, args


# Short progress labels for each tool (shown in terminal)
_TOOL_PROGRESS = {
    "web_search": "Searching the web",
    "web_fetch": "Browsing the web (fetching page)",
    "query_db": "Querying database",
    "get_current_time": "Getting current time",
    "get_realtime_info": "Getting real-time info",
    "calculate": "Calculating",
    "run_function": "Running function",
}


def run_agent(
    user_input: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    max_iterations: int = MAX_ITERATIONS,
) -> str:
    """LLM decides which tools to call; we run them and feed results back until a final answer."""
    print(f"\n📝 User: {user_input}")
    messages = [
        {"role": "system", "content": "If a tool returns an error, report it clearly. Do not invent data."},
        {"role": "user", "content": user_input},
    ]

    for step in range(max_iterations):
        # Progress: show what we're doing
        if step == 0:
            print("  Asking LLM... Selecting tools...")
        else:
            print("  Sending results to LLM... Analysing...")

        resp = _ollama_chat(messages, ollama_url, model)
        msg = resp.get("message", {})
        content = (msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls") or []

        messages.append({
            "role": "assistant",
            "content": content or "",
            **({"tool_calls": tool_calls} if tool_calls else {}),
        })

        if not tool_calls:
            print("  Done.")
            return content or "No response from the model."

        print("  Calling tools:")
        for tc in tool_calls:
            name, args = _parse_tool_call(tc)
            clean = {k: v for k, v in args.items() if v is not None}
            progress = _TOOL_PROGRESS.get(name, f"Running {name}")
            print(f"    → {progress}...")
            print(f"       🔧 {name}({clean})")
            result = _run_tool(name, args)
            print(f"       → {result[:80]}{'...' if len(result) > 80 else ''}")
            messages.append({"role": "tool", "tool_name": name, "content": result})

    return "Max iterations reached."


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    init_db()
    ollama_url = os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL)
    model = os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)

    print("=" * 60)
    print("Simple Agent – Ollama + tools (DB, time, web, calculate, run_function)")
    print(f"  {ollama_url}  Model: {model}")
    print("=" * 60)
    print("Ask a question. Type exit/quit to stop.\n")

    while True:
        try:
            q = input("You: ").strip()
        except EOFError:
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "q"):
            print("Bye.")
            break
        print(f"\n📌 Answer:\n{run_agent(q, ollama_url=ollama_url, model=model)}\n")
