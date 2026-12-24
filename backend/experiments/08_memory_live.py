"""
Experiment 08 (live): memory end to end against a running backend and the real local model.

    PYTHONPATH=. .venv/bin/python -m experiments.08_memory_live --base http://127.0.0.1:8013

Walks through what a learner would do, over HTTP, and prints what came back:
  1. a session; memory on; three saved preferences
  2. an explanation conversation: a topic, "Make it simpler", "Give me another example",
     a second topic, "Can you compare the two?", "What about the previous concept?"
  3. a document conversation: a question, then a follow-up that needs the first one
  4. isolation: a second session can't read the first one's conversation or preferences
  5. clean-up: the document is deleted and both sessions are forgotten

Run the backend on the EVALUATION database (not your own), e.g.
    EXPLAINIFY_DATABASE_URL=postgresql://explainify:explainify@localhost:5433/explainify_test \
        .venv/bin/python -m uvicorn app.main:app --port 8013
Takes a few minutes: every explanation and answer is a real llama3.1 call.
"""

import argparse
import tempfile
import time
from pathlib import Path

import httpx

from evaluation.corpus import build_pdf

HEADER = "X-Explainify-Session"


def timed(client: httpx.Client, method: str, url: str, **kwargs) -> tuple[httpx.Response, float]:
    started = time.perf_counter()
    response = client.request(method, url, **kwargs)
    return response, time.perf_counter() - started


def main(base: str) -> None:
    client = httpx.Client(base_url=base, timeout=600)
    token = client.post("/api/memory/session").json()["sessionToken"]
    me = {HEADER: token}
    client.put("/api/memory/settings", json={"memoryEnabled": True}, headers=me)
    for kind, value in (("learning_preference", "examples from cooking"),
                        ("knowledge_gap", "photosynthesis and light"), ("studying", "fractions")):
        r = client.post("/api/memory/preferences", json={"kind": kind, "value": value}, headers=me)
        assert r.status_code == 201, r.text
    print("1. session, memory on, preferences:",
          [(p["kind"], p["value"]) for p in client.get("/api/memory", headers=me).json()["preferences"]])

    conversation = client.post("/api/conversations", json={"kind": "explain"}, headers=me).json()["id"]
    steps = [("Photosynthesis", "technical"), ("Make it simpler", None), ("Give me another example", None),
             ("Respiration", "simple"), ("Can you compare the two?", None),
             ("What about the previous concept?", None)]
    print("\n2. explanation conversation")
    for text, style in steps:
        body = {"topic": text, "conversationId": conversation} | ({"style": style} if style else {})
        r, seconds = timed(client, "POST", "/api/explain", json=body, headers=me)
        if r.status_code != 200:
            print(f"   {text!r}: HTTP {r.status_code} {r.json()['error']}")
            continue
        e = r.json()
        print(f"   {text!r:38} -> topic={e['topic']!r} style={e['style']} intent={e['followUp']['intent']} "
              f"personalised={e['personalised']} turns={e['conversation']['turns']} saved={e['conversation']['saved']} "
              f"({seconds:.1f}s)")
        print(f"      example: {e['example'][:110]!r}")

    print("\n3. document conversation")
    with tempfile.TemporaryDirectory() as tmp:
        data = build_pdf(Path(tmp) / "guide.pdf").read_bytes()
    doc = client.post("/api/documents/upload", files={"file": ("guide.pdf", data, "application/pdf")}).json()
    while client.get(f"/api/documents/{doc['id']}").json()["status"] == "processing":
        time.sleep(1)
    doc_conv = client.post("/api/conversations", json={"kind": "document", "documentId": doc["id"]},
                           headers=me).json()["id"]
    for question in ("Why do bacteria survive antibiotics?", "How quickly can that happen?"):
        r, seconds = timed(client, "POST", f"/api/documents/{doc['id']}/ask",
                           json={"question": question, "conversationId": doc_conv, "diagnostics": True}, headers=me)
        a = r.json()
        print(f"   {question!r:42} -> rewritten={a.get('rewrittenQuestion')!r} status={a['verification']['status']} "
              f"reason={a['verification'].get('reason')} memory={a['trace']['memory']} ({seconds:.1f}s)")
        print(f"      answer: {a['answer'][:140]!r}")

    print("\n4. isolation")
    other = {HEADER: client.post("/api/memory/session").json()["sessionToken"]}
    print("   other session reads the conversation:", client.get(f"/api/conversations/{conversation}",
                                                               headers=other).status_code)
    print("   other session continues it:", client.post("/api/explain", json={
        "topic": "Make it simpler", "conversationId": conversation}, headers=other).status_code)
    print("   other session's preferences:", client.get("/api/memory", headers=other).json()["preferences"])

    print("\n5. clean-up")
    print("   delete document:", client.delete(f"/api/documents/{doc['id']}").status_code,
          "| its conversation afterwards:", client.get(f"/api/conversations/{doc_conv}", headers=me).status_code)
    print("   forget both sessions:", client.delete("/api/memory", headers=me).status_code,
          client.delete("/api/memory", headers=other).status_code,
          "| explanation conversation afterwards:", client.get(f"/api/conversations/{conversation}",
                                                              headers=me).status_code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8013")
    main(parser.parse_args().base)
