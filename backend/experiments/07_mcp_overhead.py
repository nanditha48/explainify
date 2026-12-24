"""
Experiment 07: what the MCP layer costs, apart from the model.

Part 1, protocol overhead (no LLM time). A stub Ollama on a local port answers instantly with a
canned reply, so a tool call's time is Explainify's own work plus the MCP layer. Each tool is
timed four ways over the same stub:

    direct       tools.explain_topic(...) in this process: the baseline, no MCP at all
    in-memory    mcp.Client(server) in this process: the protocol, without a transport
    stdio        python -m app.mcp_server as a subprocess (what desktop clients do)
    http         the same subprocess over streamable HTTP on 127.0.0.1

    overhead = median(transport) - median(direct), per tool. Also reported: the server's own
    measured tool time (from its log), so client time - server time = protocol + transport.

Part 2, live (--live): the real Ollama model over stdio, with the two evaluation documents in the
evaluation database (the development set: not the locked test set). Reports end-to-end latency
per tool, the server's tool time vs client time, error results, timeouts, and the server
process's memory (RSS) before and after.

    PYTHONPATH=. .venv/bin/python experiments/07_mcp_overhead.py [--calls 50] [--live]

Uses the evaluation database (EXPLAINIFY_EVAL_DATABASE_URL, default explainify_test on :5433):
run it when no tests or evaluations are using that database.
"""

import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

EXPLANATION = {
    "title": "Machines That Learn",
    "summary": "Machine learning lets computers learn patterns from examples.",
    "explanation": ["First paragraph about learning from data.", "Second paragraph about models."],
    "analogy": "Like a child learning to recognise dogs.",
    "example": "Email spam filters.",
    "key_takeaways": ["Learns from data", "Improves with feedback", "Finds patterns"],
    "follow_up_questions": ["What is a neural network?", "What is training data?", "What is overfitting?"],
}
QUIZ = {"questions": [
    {"question": f"Question {n}?", "options": [f"right {n}", f"wrong {n}a", f"wrong {n}b", f"wrong {n}c"],
     "correct_index": 0, "rationale": "Because."}
    for n in range(5)
]}
# The server processes' stderr (their logs), saved next to --json at the end.
SERVER_LOGS: dict[str, Path] = {}
QUIZ_TEXT = "Machine learning lets computers learn patterns from examples instead of hand-written rules."


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))] if ordered else 0.0


def summary(values: list[float]) -> dict:
    return {"n": len(values), "p50": round(statistics.median(values), 2), "p95": round(pct(values, 0.95), 2)}


# --- A stub Ollama: canned replies, no model ---------------------------------------------------


class StubOllama(BaseHTTPRequestHandler):
    def do_GET(self):  # /api/tags
        self._send({"models": [{"name": "stub-model:latest"}]})

    def do_POST(self):  # /api/chat
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        wants_quiz = "questions" in body.get("format", {}).get("properties", {})
        content = QUIZ if wants_quiz else EXPLANATION
        self._send({"model": "stub-model", "message": {"role": "assistant", "content": json.dumps(content)},
                    "done": True, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 10,
                    "eval_duration": 1_000_000})

    def _send(self, payload: dict):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


def start_stub() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def server_env(ollama_url: str, model: str, database_url: str, **extra) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(BACKEND), "EXPLAINIFY_OLLAMA_URL": ollama_url,
            "EXPLAINIFY_MODEL": model, "EXPLAINIFY_DATABASE_URL": database_url, **extra}


CALLS = {
    "explain_topic": {"topic": "Machine learning", "style": "simple"},
    "generate_quiz": {"topic": "Machine learning", "explanation": QUIZ_TEXT},
}


async def time_calls(call, n: int) -> list[float]:
    await call()  # warm-up, not counted
    times = []
    for _ in range(n):
        start = time.perf_counter()
        await call()
        times.append((time.perf_counter() - start) * 1000)
    return times


async def protocol_overhead(n: int, database_url: str) -> dict:
    from mcp import Client, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from app.core.config import get_settings
    from app.mcp_server import tools
    from app.mcp_server.server import build_server
    from app.services.container import app_services

    stub = start_stub()
    env = server_env(stub, "stub-model", database_url, EXPLAINIFY_EMBEDDING_WARMUP="false",
                     EXPLAINIFY_RERANKER_WARMUP="false", EXPLAINIFY_VERIFIER_WARMUP="false")
    os.environ.update({k: env[k] for k in env if k.startswith("EXPLAINIFY_")})
    get_settings.cache_clear()
    results: dict[str, dict] = {}

    async with app_services(get_settings()) as services:
        direct = {
            "explain_topic": lambda: tools.explain_topic(services, "Machine learning", "simple"),
            "generate_quiz": lambda: tools.generate_quiz(services, "Machine learning", explanation=QUIZ_TEXT),
        }
        for tool, call in direct.items():
            results.setdefault(tool, {})["direct"] = summary(await time_calls(call, n))

    async with Client(build_server()) as client:
        for tool, args in CALLS.items():
            results[tool]["in_memory"] = summary(await time_calls(lambda: _ok(client, tool, args), n))

    log = SERVER_LOGS["stdio"] = Path(tempfile.mkdtemp()) / "stdio.log"
    with open(log, "w") as errlog:
        params = StdioServerParameters(command=sys.executable, args=["-m", "app.mcp_server"], env=env,
                                       cwd=str(BACKEND))
        async with Client(stdio_client(params, errlog=errlog), read_timeout_seconds=60) as client:
            for tool, args in CALLS.items():
                results[tool]["stdio"] = summary(await time_calls(lambda: _ok(client, tool, args), n))
    server_ms = _server_times(log.read_text())
    for tool in CALLS:
        results[tool]["stdio_server_tool_ms"] = summary(server_ms.get(tool, [0.0]))

    port = _free_port()
    process = subprocess.Popen([sys.executable, "-m", "app.mcp_server", "--transport", "streamable-http",
                                "--port", str(port)], cwd=BACKEND, env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        await _wait_for_port(port)
        async with Client(f"http://127.0.0.1:{port}/mcp", read_timeout_seconds=60) as client:
            for tool, args in CALLS.items():
                results[tool]["http"] = summary(await time_calls(lambda: _ok(client, tool, args), n))
    finally:
        process.terminate()
        _, stderr = process.communicate(timeout=10)
    server_ms = _server_times(stderr)
    for tool in CALLS:
        results[tool]["http_server_tool_ms"] = summary(server_ms.get(tool, [0.0]))
        base = results[tool]["direct"]["p50"]
        results[tool]["overhead_p50_ms"] = {
            k: round(results[tool][k]["p50"] - base, 2) for k in ("in_memory", "stdio", "http")
        }
    return results


async def _ok(client, tool: str, args: dict):
    result = await client.call_tool(tool, args)
    if result.is_error:
        raise RuntimeError(f"{tool} failed: {result.content[0].text}")
    return result


def _server_times(log: str) -> dict[str, list[float]]:
    times: dict[str, list[float]] = {}
    for tool, ms in re.findall(r"MCP tool=(\w+) outcome=\w+ ms=(\d+)", log):
        times.setdefault(tool, []).append(float(ms))
    return times


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _wait_for_port(port: int) -> None:
    import socket

    for _ in range(300):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            await asyncio.sleep(0.1)
    raise RuntimeError("server did not start")


# --- Part 2: the real model --------------------------------------------------------------------


def _upload_documents(database_url: str) -> dict[str, int]:
    """Ingest the evaluation documents with the real pipeline (as answer_eval does)."""
    import psycopg

    os.environ["EXPLAINIFY_DATABASE_URL"] = database_url
    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    from app.main import create_app
    from evaluation.corpus import build_pdf
    from evaluation.dataset import DOCUMENTS

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("TRUNCATE documents RESTART IDENTITY CASCADE")
    get_settings.cache_clear()
    ids = {}
    with TestClient(create_app()) as client:
        for d in DOCUMENTS:
            pdf = build_pdf(Path(tempfile.mkdtemp()) / d.filename, d.pages, d.title)
            r = client.post("/api/documents/upload", files={"file": (d.filename, pdf.read_bytes(), "application/pdf")})
            ids[d.key] = r.json()["id"]
    return ids


async def live(database_url: str, answerable: int, unanswerable: int) -> dict:
    from mcp import Client, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from evaluation.dataset import QUERIES, UNANSWERABLE

    import httpx

    ollama = os.environ.get("EXPLAINIFY_OLLAMA_URL", "http://localhost:11434")
    models = {m["name"] for m in httpx.get(f"{ollama}/api/tags", timeout=5).json()["models"]}
    if "stub-model:latest" in models:
        raise RuntimeError("part 2 is pointed at the stub model, not Ollama")
    docs = _upload_documents(database_url)
    env = server_env(os.environ.get("EXPLAINIFY_OLLAMA_URL", "http://localhost:11434"),
                     os.environ.get("EXPLAINIFY_MODEL", "llama3.1"), database_url)
    calls: list[tuple[str, dict]] = [
        ("explain_topic", {"topic": "Photosynthesis", "style": "simple"}),
        ("explain_topic", {"topic": "Black holes", "style": "eli5"}),
        ("generate_quiz", {"topic": "Photosynthesis", "number_of_questions": 3, "difficulty": "easy"}),
        ("generate_quiz", {"topic": "Black holes", "explanation": QUIZ_TEXT.replace("Machine learning", "It")}),
    ]
    for q in QUERIES[:answerable]:
        calls.append(("ask_document", {"question": q.query, "document_id": docs[q.document]}))
    for question, document in UNANSWERABLE[:unanswerable]:
        calls.append(("ask_document", {"question": question, "document_id": docs[document]}))

    log = SERVER_LOGS["live"] = Path(tempfile.mkdtemp()) / "live.log"
    rows = []
    with open(log, "w") as errlog:
        params = StdioServerParameters(command=sys.executable, args=["-m", "app.mcp_server"], env=env,
                                       cwd=str(BACKEND))
        async with Client(stdio_client(params, errlog=errlog), read_timeout_seconds=600) as client:
            await client.list_tools()
            server = next(p for p in psutil.Process().children(recursive=True)
                          if "app.mcp_server" in " ".join(p.cmdline()))
            rss_start = server.memory_info().rss
            await asyncio.sleep(20)  # let the background model loads finish
            rss_ready = server.memory_info().rss
            for tool, args in calls:
                start = time.perf_counter()
                result = await client.call_tool(tool, args)
                ms = (time.perf_counter() - start) * 1000
                data = result.structured_content or {}
                rows.append({
                    "tool": tool, "args": args, "client_ms": round(ms, 1), "is_error": bool(result.is_error),
                    "error": data.get("error"),
                    "status": ((data.get("answer") or {}).get("verification") or {}).get("status"),
                    "reason": ((data.get("answer") or {}).get("verification") or {}).get("reason"),
                    "questions": len((data.get("quiz") or {}).get("questions", [])) or None,
                })
            rss_end = server.memory_info().rss
    server_ms = _server_times(log.read_text())
    seen: dict[str, int] = {}
    for row in rows:
        i = seen.get(row["tool"], 0)
        seen[row["tool"]] = i + 1
        row["server_ms"] = server_ms[row["tool"]][i]
        row["protocol_ms"] = round(row["client_ms"] - row["server_ms"], 1)
    by_tool = {}
    for tool in ("explain_topic", "generate_quiz", "ask_document"):
        mine = [r for r in rows if r["tool"] == tool]
        by_tool[tool] = {
            "client_ms": summary([r["client_ms"] for r in mine]),
            "server_ms": summary([r["server_ms"] for r in mine]),
            "protocol_ms": summary([r["protocol_ms"] for r in mine]),
            "errors": sum(r["is_error"] for r in mine),
            "timeouts": sum((r["error"] or {}).get("code") == "tool_timeout" for r in mine),
        }
    return {
        "rows": rows, "by_tool": by_tool,
        "rss_mb": {"after_start": round(rss_start / 2**20), "models_loaded": round(rss_ready / 2**20),
                   "after_calls": round(rss_end / 2**20)},
        "llm_log_lines": len(re.findall(r"LLM reply:", log.read_text())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=50)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--answerable", type=int, default=8)
    parser.add_argument("--unanswerable", type=int, default=3)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    database_url = os.environ.get("EXPLAINIFY_EVAL_DATABASE_URL",
                                  "postgresql://explainify:explainify@localhost:5433/explainify_test")
    original_env = dict(os.environ)
    out = {"protocol": asyncio.run(protocol_overhead(args.calls, database_url))}
    # Part 1 pointed this process at the stub model: part 2 must start from the real settings.
    os.environ.clear()
    os.environ.update(original_env)
    from app.core.config import get_settings
    get_settings.cache_clear()
    if args.live:
        out["live"] = asyncio.run(live(database_url, args.answerable, args.unanswerable))
    text = json.dumps(out, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text)
        for name, log in SERVER_LOGS.items():  # tool names, outcomes, timings, question fingerprints
            args.json.with_name(f"{args.json.stem}-server-{name}.log").write_text(log.read_text())


if __name__ == "__main__":
    main()
