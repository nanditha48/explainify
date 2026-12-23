"""
Near-miss questions: does the LLM refuse questions that retrieval can't filter out?

Some unanswerable questions share many words with the document ("Does the FR-200 support Wi-Fi 7
on the 6 GHz band?"), so they pass every retrieval threshold and reach the LLM. Only the grounding
rules can stop a made-up answer. This asks each question N times through the real /ask endpoint
(real retrieval, real Ollama) and counts correct `supported` verdicts. LLM output varies from run to
run, so single runs prove nothing: use N ≥ 6.

Run from backend/ (needs docker compose + Ollama):   python -m evaluation.near_miss_eval 6
Uses the TEST database (EXPLAINIFY_EVAL_DATABASE_URL) and deletes its documents afterwards.
"""

import collections
import os
import sys
import tempfile
from pathlib import Path

from evaluation import corpus, router_manual
from evaluation.corpus import build_pdf
from evaluation.retrieval_eval import DEFAULT_DB

QUESTIONS = [  # (document, question, should the answer be supported?)
    ("router", "Does the FR-200 support Wi-Fi 7 on the 6 GHz band?", False),
    ("router", "How do I reset my iPhone?", False),
    ("router", "What does error E-999 mean?", False),
    ("router", "What does error E-271 mean?", True),
    ("router", "Can I stop my kids going online late at night?", True),
    ("science", "How long until my money doubles?", True),
    ("science", "Why do some germs survive the medicine meant to kill them?", True),
]


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    os.environ["EXPLAINIFY_DATABASE_URL"] = os.environ.get("EXPLAINIFY_EVAL_DATABASE_URL", DEFAULT_DB)
    os.environ["EXPLAINIFY_UPLOAD_DIR"] = tempfile.mkdtemp()
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app()) as client:
        docs = {}
        for key, pages, title in [("router", router_manual.PAGES, router_manual.TITLE),
                                  ("science", corpus.PAGES, corpus.TITLE)]:
            pdf = build_pdf(Path(tempfile.mkdtemp()) / f"{key}.pdf", pages, title)
            r = client.post("/api/documents/upload", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
            docs[key] = r.json()["id"]
        try:
            total = 0
            for key, question, expected in QUESTIONS:
                verdicts = collections.Counter()
                for _ in range(n):
                    body = client.post(f"/api/documents/{docs[key]}/ask", json={"question": question}).json()
                    verdicts[body["supported"] == expected] += 1
                total += verdicts[True]
                print(f"{verdicts[True]}/{n} correct  (expected supported={expected})  {question}", flush=True)
            print(f"\n{total}/{n * len(QUESTIONS)} correct overall")
        finally:
            for doc_id in docs.values():
                client.delete(f"/api/documents/{doc_id}")


if __name__ == "__main__":
    main()
