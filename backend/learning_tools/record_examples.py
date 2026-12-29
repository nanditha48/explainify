"""
Recorded examples for the concept pages (Part 2, Milestone 6).

Each concept's "Experiment" level lets the visitor change an input and see an output. Those outputs
are never made up: this script runs Explainify's own functions, and its local models, on synthetic
inputs (learning_tools/handbook.py and the cases below) and writes what they returned to
frontend/src/app/features/learn/recorded/.

Two kinds of output:
  * deterministic: the same code always gives the same result (the tokenizer, chunking, RRF, the
    LangGraph routers, prompt building, intent detection, the MCP tool list, metrics). No date or
    commit is stored, so the committed files only change when the code does, and
    tests/test_recorded_examples.py re-runs them and fails if the committed files are stale.
    Files under recorded/goldens/ are test cases for the browser copies of small functions (the
    frontend tests check the TypeScript copies give exactly these results).
  * models: outputs of the embedding model, the cross-encoder, the NLI verifier and llama3.1. They
    carry the date, the commit and the model names, and are re-recorded by hand:
        python -m learning_tools.record_examples --models

Usage (from backend/):
    python -m learning_tools.record_examples            # deterministic files only
    python -m learning_tools.record_examples --models   # also the model recordings (slow; needs Ollama)
    python -m learning_tools.record_examples --check    # compare the deterministic files, write nothing
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import platform
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from learning_tools import handbook

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend/src/app/features/learn/recorded"
GENERATOR = "backend/learning_tools/record_examples.py"


def _json(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=False) + "\n"


def _round(x: float, n: int = 4) -> float:
    return round(float(x), n)


# --- Deterministic ---------------------------------------------------------------------------------

TOKENIZE_CASES = [
    "Error E-271: the DHCP leases were exhausted",
    "Explainify understands unbelievably tricky questions!",
    "Why do vaccines work? Vaccination trains the immune system.",
    "The bikes' batteries are charging at the docks.",
    "Café naïve résumé — Ünïcödé text",
    "E271, e-271 and E 271 all match",
    "Running runners ran; they run quickly",
    "It is what it is.",
    "studies studied studying student",
    "généralement les vélos sont rapides",
    "10:00 to 16:00 on weekdays",
    "ﬁnancial ﬂows (ligatures) and ２０２６ full-width digits",
    "x² + y² = z²",
    "connection connected connecting connections",
    "happiness, happily, happy",
    "The sky looks blue because sunlight scatters.",
    "under_scored snake_case words",
    "",
    "   ",
    "a an the",
]


def _stem_words() -> list[str]:
    """Words to check the browser copy of the Snowball stemmer against: every distinct word of the
    committed docs and of the handbook (unstemmed, as tokenize would pass them to the stemmer)."""
    from app.services.retrieval.tokenizer import tokenize

    words: set[str] = set()
    texts = [p[2] for p in handbook.PASSAGES] + handbook.SENTENCES + TOKENIZE_CASES
    for md in sorted((ROOT / "docs").glob("*.md")):
        texts.append(md.read_text(encoding="utf-8"))
    for t in texts:
        words.update(tokenize(t, stem=False))
    # Endings the Porter2 steps treat specially, so every branch is exercised.
    words.update("""
        caresses ponies ties cats feed agreed plastered bled motoring sing conflated troubled sized hopping
        tanned falling hissing fizzed failing filing happy sky relational conditional rational valenci hesitanci
        digitizer conformabli radicalli differentli vileli analogousli vietnamization predication operator
        feudalism decisiveness hopefulness callousness formaliti sensitiviti sensibiliti triplicate formative
        formalize electriciti electrical hopeful goodness revival allowance inference airliner gyroscopic
        adjustable defensible irritant replacement adjustment dependent adoption homologou communism activate
        angulariti homologous effective bowdlerize probate rate cease controll roll generously generous gently
        skies dying lying tying idly news howe atlas cosmos bias andes succeed proceed exceed canning inning
        earring herring outing commun communiti arsen arsenal general generic gener yell yelled bey beyond
        consign consigned consigning consignment consist consisted consistency consistent consistently
        knack knackeries knavish kneaded knee kneel knelt knife knight knights knit knitting knock knocking
        abandoned abandonment abatement abbreviated aboard abode abolished abominable abounded absolute
        absurdity academies accent accepted accident accommodation accomplished accordingly yes yesterday
        sly slyly ugly ugli emly early earli only onli singly singli ly y yy ay boy toy""".split())
    return sorted(w for w in words if w)


def tokens_records() -> dict[str, object]:
    import snowballstemmer

    from app.services.retrieval.tokenizer import STOPWORDS, tokenize

    stemmer = snowballstemmer.stemmer("english")
    words = _stem_words()
    return {
        "goldens/tokenize.json": {
            "about": "Explainify's tokenize() on these texts, with and without stemming.",
            "source": "backend/app/services/retrieval/tokenizer.py::tokenize",
            "stopwords": sorted(STOPWORDS),
            "cases": [{"text": t, "terms": tokenize(t), "unstemmed": tokenize(t, stem=False)} for t in TOKENIZE_CASES],
        },
        "goldens/stems.json": {
            "about": "snowballstemmer's English (Porter2) stems, as tokenize() uses them.",
            "source": "snowballstemmer.stemmer('english')",
            "pairs": [[w, s] for w, s in zip(words, stemmer.stemWords(words), strict=True)],
        },
    }


SPLIT_TEXT = (
    "Harbourline bikes live in docks. To unlock a bike, scan the code on the handlebar! Does the light "
    "stay red? Then the bike is reserved.\nError E-271 means the tag wasn't read. Push the bike back in "
    "and wait for three beeps. Averyveryverylongwordwithoutanyspacesatalltoforceahardcut ends here. "
    "Riders under fourteen can't hire a bike, and helmets are recommended for everyone."
)
SPLIT_CASES = [(SPLIT_TEXT, size, overlap) for size in (40, 60, 90, 120, 200, 400) for overlap in (0, 10, 25)]
SPLIT_CASES += [(" ".join(p[2] for p in handbook.PASSAGES), size, overlap)
                for size, overlap in ((800, 120), (400, 60), (300, 0), (250, 100), (160, 40))]
SPLIT_CASES += [("short", 50, 0), ("   padded   text   ", 6, 2), ("no-spaces-at-all-in-this-text", 7, 3)]


def chunking_records() -> dict[str, object]:
    from app.services.chunking import split_text

    return {
        "goldens/split-text.json": {
            "about": "Explainify's split_text() on these texts, sizes and overlaps.",
            "source": "backend/app/services/chunking.py::split_text",
            "cases": [{"text": t, "size": s, "overlap": o, "pieces": split_text(t, s, o)} for t, s, o in SPLIT_CASES],
        },
        "chunking.json": {
            "about": "The handbook as one page of text, as Explainify's chunk_pages() cuts it.",
            "source": "backend/app/services/chunking.py::chunk_pages",
            "text": " ".join(p[2] for p in handbook.PASSAGES[:4]),
        },
    }


RRF_CASES = [
    ({"bm25": ["A", "B", "C"], "dense": ["C", "A", "D"]}, 60.0, None),
    ({"bm25": ["A", "B", "C"], "dense": ["C", "A", "D"]}, 1.0, None),
    ({"bm25": ["A", "B", "C"], "dense": ["C", "A", "D"]}, 0.0, None),
    ({"bm25": ["A", "B"], "dense": ["B", "A"]}, 60.0, None),
    ({"bm25": ["A", "A", "B"], "dense": ["B"]}, 60.0, None),
    ({"bm25": [], "dense": ["X", "Y"]}, 60.0, None),
    ({"bm25": ["P3", "P1", "P4", "P7"], "dense": ["P4", "P1", "P3", "P2"]}, 60.0, {"bm25": 2.0}),
    ({"a": ["1", "2", "3", "4", "5"], "b": ["5", "4", "3", "2", "1"], "c": ["3"]}, 10.0, None),
    ({"bm25": ["A", "B", "C", "D"], "dense": ["D", "C", "B", "A"]}, 60.0, {"bm25": 0.5, "dense": 1.5}),
]


def rrf_records() -> dict[str, object]:
    from app.services.retrieval.rrf import reciprocal_rank_fusion

    return {"goldens/rrf.json": {
        "about": "Explainify's reciprocal_rank_fusion() on these rankings.",
        "source": "backend/app/services/retrieval/rrf.py::reciprocal_rank_fusion",
        "cases": [{"rankings": r, "k": k, "weights": w,
                   "fused": [[key, score] for key, score in reciprocal_rank_fusion(r, k=k, weights=w)]}
                  for r, k, w in RRF_CASES],
    }}


METRIC_CASES = [
    ([True, False, False, False, False], 5, 1), ([False, True, False, False, False], 5, 1),
    ([False, False, False, False, True], 5, 1), ([False] * 5, 5, 1), ([True, True, False, False, False], 5, 2),
    ([False, True, False, True, False], 5, 2), ([True, False, True, False, True], 5, 3),
    ([False, False, True, True, True], 5, 3), ([True] * 5, 5, 5), ([True, False, False], 5, 4),
    ([False, False, False, True, False, False, True], 5, 2), ([], 5, 1), ([True], 5, 0),
]


def metric_records() -> dict[str, object]:
    sys.path.insert(0, str(ROOT / "backend"))
    from evaluation.metrics import ndcg_at_k, reciprocal_rank

    results = json.loads((ROOT / "backend/evaluation/results/phase4-default.json").read_text(encoding="utf-8"))
    return {
        "goldens/metrics.json": {
            "about": "Explainify's evaluation metrics on these result lists (True = relevant).",
            "source": "backend/evaluation/metrics.py",
            "cases": [{"relevant": r, "k": k, "available": a, "rr": reciprocal_rank(r),
                       "ndcg": ndcg_at_k(r, k, a)} for r, k, a in METRIC_CASES],
        },
        "evaluation.json": {
            "about": "The committed retrieval evaluation (Phase 4): each method on the same 43 questions.",
            "source": "backend/evaluation/results/phase4-default.json",
            "queries": results["queries"],
            "settings": {k: results["settings"][k] for k in ("embedding_model", "reranker_model", "rrf_k")},
            "runs": [{k: run[k] for k in ("label", "P@1", "R@3", "MRR", "nDCG@5", "latency_ms_mean")}
                     | {"byKind": {kind: v["MRR"] for kind, v in run["by_kind"].items()}}
                     for run in results["runs"]],
        },
    }


INTENT_CASES = [
    "make it simpler", "Make it simpler please", "simpler", "even simpler", "explain it like I'm five", "eli5",
    "too complicated", "I don't get it", "go deeper", "deeper", "more detail", "more technical", "in depth",
    "explain that again", "again", "repeat that", "once more", "give me another example", "another example",
    "one more example please", "a different example", "compare the two", "compare them", "compare",
    "what's the difference between them", "how do they differ", "the previous one", "go back to the earlier topic",
    "the other one", "what about the first topic", "Why is it green?", "photosynthesis",
    "How do vaccines train the immune system?", "make it simpler but also explain why simpler organisms evolved first",
    "Simpler words", "less technical", "explain again", "compare these", "dig deeper", "more advanced",
]


def memory_records() -> dict[str, object]:
    from datetime import datetime, timezone

    from app.db.memory_repo import TurnRow
    from app.schemas.explanation import ExplanationStyle
    from app.services.memory.followups import detect_intent, resolve_follow_up
    from app.services.memory.personalise import profile_lines
    from app.services.memory.service import LearnerProfile
    from app.schemas.quiz import QuizDifficulty

    class _NoLlm:
        """resolve_follow_up only calls the model for a pronoun reference; these phrasings don't."""

        def __getattr__(self, name):  # pragma: no cover - would mean a case needs the model
            raise AssertionError(f"the model was asked ({name}); pick a fixed phrasing instead")

    at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    turns = [
        TurnRow(1, "photosynthesis", None, "simple", "(answer)", "A leaf on a sunny windowsill", at),
        TurnRow(2, "black holes", None, "technical", "(answer)", "Sagittarius A*", at),
    ]
    follow_ups = ["make it simpler", "go deeper", "explain that again", "give me another example",
                  "go back to the previous topic", "compare the two"]

    async def resolve_all():
        out = []
        for text in follow_ups:
            f = await resolve_follow_up(_NoLlm(), text, None, ExplanationStyle.SIMPLE, turns)
            out.append({"text": text, "intent": f.intent, "topic": f.topic, "style": f.style.value,
                        "instruction": f.instruction, "basedOn": f.based_on})
        return out

    profile = LearnerProfile(
        style=None, difficulty=QuizDifficulty.MEDIUM,
        studying=("photosynthesis in plants", "the French revolution"),
        knowledge_gaps=("chemical equations",), learning_preferences=("examples from cooking",),
    )
    topics = ["How do plants make food from light?", "Why did the French revolution start?", "What is a black hole?"]
    return {
        "goldens/intents.json": {
            "about": "Explainify's detect_intent() on these follow-ups (null: a new topic).",
            "source": "backend/app/services/memory/followups.py::detect_intent",
            "cases": [{"text": t, "intent": detect_intent(t)} for t in INTENT_CASES],
        },
        "memory.json": {
            "about": "A synthetic two-turn conversation, and how Explainify's resolve_follow_up() reads each follow-up.",
            "source": "backend/app/services/memory/followups.py::resolve_follow_up",
            "turns": [{"question": t.question, "style": t.style, "example": t.example} for t in turns],
            "followUps": asyncio.run(resolve_all()),
            "profile": {k: (list(v) if isinstance(v, tuple) else (v.value if v is not None else None))
                        for k, v in asdict(profile).items()},
            "profileLines": [{"topic": t, "lines": profile_lines(profile, t)} for t in topics],
        },
    }


def graph_records() -> dict[str, object]:
    from langgraph.graph import END

    from app.services.answering import common, graph

    statuses = ["supported", "partial", "unsupported", "contradicted", "unverified"]
    end = str(END)

    def name(x: str) -> str:
        return "END" if x == end else x

    compiled = graph.answer_graph().get_graph()
    rows = []
    for conversation in (False, True):
        rows.append({"router": "route_after_prepare", "state": {"conversation": conversation},
                     "next": name(graph.route_after_prepare({"conversation": object() if conversation else None}))})
        rows.append({"router": "route_after_answer", "state": {"conversation": conversation},
                     "next": name(graph.route_after_answer({"conversation": object() if conversation else None}))})
    for skipped in (False, True):
        rows.append({"router": "route_after_classify", "state": {"rewriteSkipped": skipped},
                     "next": graph.route_after_classify({"rewrite": object() if skipped else None})})
    for abstain, coverage in itertools.product((False, True), (False, True)):
        rows.append({"router": "route_after_context", "state": {"abstain": abstain, "coverageEnabled": coverage},
                     "next": graph.route_after_context({"abstain_reason": "x" if abstain else None,
                                                        "coverage_enabled": coverage})})
    for abstain in (False, True):
        rows.append({"router": "route_after_coverage", "state": {"abstain": abstain},
                     "next": graph.route_after_coverage({"abstain_reason": "x" if abstain else None})})
    for abstain, supported, verify in itertools.product((False, True), repeat=3):
        rows.append({"router": "route_after_generate",
                     "state": {"abstain": abstain, "draftSupported": supported, "verifyEnabled": verify},
                     "next": graph.route_after_generate({"abstain_reason": "x" if abstain else None,
                                                         "draft": SimpleNamespace(supported=supported),
                                                         "verify_enabled": verify})})
    for abstain, status, attempts in itertools.product((False, True), statuses, (1, 2)):
        rows.append({"router": "route_after_verify",
                     "state": {"abstain": abstain, "status": status, "attempts": attempts, "maxAttempts": 2},
                     "next": graph.route_after_verify({"abstain_reason": "x" if abstain else None,
                                                       "verification": SimpleNamespace(status=status),
                                                       "attempts": [None] * attempts, "max_attempts": 2})})
    return {"graph-routes.json": {
        "about": "Explainify's LangGraph routers (route_after_*), called on every combination of the state they read.",
        "source": "backend/app/services/answering/graph.py",
        "accepted": sorted(str(s) for s in common.ACCEPTED),
        # The compiled workflow, exactly as GET /api/workflows/answer-graph returns it.
        "nodes": list(compiled.nodes),
        "edges": [{"source": e.source, "target": e.target, "conditional": e.conditional} for e in compiled.edges],
        "rows": rows,
    }}


SCRIPTED_REPLIES = [
    ("valid", "A complete reply in the right shape.", {
        "title": "Why bikes have gears", "summary": "Gears let your legs work at a comfortable speed.",
        "explanation": ["Low gears make hills easier.", "High gears let you go fast on the flat."],
        "analogy": "Like choosing stairs or a ramp.", "example": "Shifting down before a steep bridge.",
        "key_takeaways": ["Low gear: easy pedalling.", "High gear: more speed."],
        "follow_up_questions": ["How many gears do I need?", "Why does the chain click?"]}),
    ("missing-field", "The analogy is missing.", {
        "title": "Why bikes have gears", "summary": "Gears let your legs work at a comfortable speed.",
        "explanation": ["Low gears make hills easier.", "High gears let you go fast on the flat."],
        "example": "Shifting down before a steep bridge.",
        "key_takeaways": ["Low gear: easy pedalling.", "High gear: more speed."],
        "follow_up_questions": ["How many gears do I need?", "Why does the chain click?"]}),
    ("too-short", "Only one paragraph and one takeaway.", {
        "title": "Why bikes have gears", "summary": "Gears help.", "explanation": ["Gears help on hills."],
        "analogy": "Like stairs.", "example": "A bridge.", "key_takeaways": ["Use gears."],
        "follow_up_questions": ["Why?", "How?"]}),
    ("wrong-type", "The summary is a list instead of text.", {
        "title": "Why bikes have gears", "summary": ["Gears", "help"],
        "explanation": ["Low gears make hills easier.", "High gears let you go fast."],
        "analogy": "Like stairs.", "example": "A bridge.", "key_takeaways": ["Low gear.", "High gear."],
        "follow_up_questions": ["Why?", "How?"]}),
    ("not-json", "Chatty prose around the data, instead of JSON alone.", None),
    ("empty-text", "Empty strings where text is required.", {
        "title": "  ", "summary": "", "explanation": ["Low gears.", "High gears."], "analogy": "Stairs.",
        "example": "A bridge.", "key_takeaways": ["Low.", "High."], "follow_up_questions": ["Why?", "How?"]}),
]


def prompt_records() -> dict[str, object]:
    from pydantic import ValidationError

    from app.prompts.explanation_prompts import build_explanation_prompt
    from app.schemas.explanation import ExplanationDraft, ExplanationStyle
    from app.services.llm_service import OllamaClient

    prompts = []
    for style in (ExplanationStyle.ELI5, ExplanationStyle.SIMPLE, ExplanationStyle.TECHNICAL):
        p = build_explanation_prompt("Why do bikes have gears?", style)
        prompts.append({"style": style.value, "system": p.system, "user": p.user,
                        "temperature": p.options.temperature, "topP": p.options.top_p})
    schema = ExplanationDraft.model_json_schema()
    replies = []
    for rid, what, body in SCRIPTED_REPLIES:
        raw = json.dumps(body, indent=1) if body is not None else (
            'Sure! Here is your explanation:\n{"title": "Why bikes have gears", "summary": "Gears help."}\nHope this helps!')
        try:
            OllamaClient._parse(raw, ExplanationDraft)
            result = {"ok": True, "errors": []}
        except ValidationError as exc:
            result = {"ok": False, "errors": [{"field": ".".join(str(x) for x in e["loc"]) or "(whole reply)",
                                               "type": e["type"], "message": e["msg"]}
                                              for e in exc.errors(include_url=False, include_input=False)]}
        replies.append({"id": rid, "what": what, "raw": raw, **result})
    return {"prompts.json": {
        "about": "Real prompts from build_explanation_prompt(), and scripted model replies run through "
                 "Explainify's real parser (OllamaClient._parse with the ExplanationDraft contract).",
        "source": "backend/app/prompts/explanation_prompts.py::build_explanation_prompt",
        "topic": "Why do bikes have gears?",
        "prompts": prompts,
        "schema": {"required": schema.get("required", []),
                   "fields": {k: {"type": v.get("type", "string"), "description": v.get("description", "")}
                              for k, v in schema["properties"].items()}},
        "replies": replies,
    }}


def mcp_records() -> dict[str, object]:
    from mcp import Client

    from app.core.config import get_settings
    from app.mcp_server.server import build_server

    @asynccontextmanager
    async def no_services():
        # Listing tools runs nothing: the server only needs settings to start.
        yield SimpleNamespace(settings=get_settings())

    async def listed():
        async with Client(build_server(no_services)) as client:
            return (await client.list_tools()).tools

    tools = []
    for t in asyncio.run(listed()):
        schema = t.input_schema or {}
        tools.append({
            "name": t.name, "title": t.title, "description": t.description,
            "readOnly": bool(t.annotations and t.annotations.read_only_hint),
            "required": schema.get("required", []),
            "params": [{"name": k, "type": v.get("type") or " | ".join(sorted({x.get("type", "?") for x in v.get("anyOf", [])})),
                        "description": v.get("description", "")}
                       for k, v in schema.get("properties", {}).items()],
        })
    return {"mcp.json": {
        "about": "The tools Explainify's MCP server lists, as a client sees them (build_server, list_tools).",
        "source": "backend/app/mcp_server/server.py::build_server",
        "tools": sorted(tools, key=lambda t: t["name"]),
    }}


def lora_records() -> dict[str, object]:
    import yaml

    exp = ROOT / "backend/training/experiments/lora-r16-bf16"
    config = yaml.safe_load((exp / "config.yaml").read_text(encoding="utf-8"))
    metrics = json.loads((exp / "metrics.json").read_text(encoding="utf-8"))
    # The base model's shape, as stated in the committed fine-tuning report (§2) and the model's config.
    dims = {"hidden": 2048, "intermediate": 8192, "heads": 32, "kvHeads": 8, "headDim": 64, "layers": 16}
    shapes = {
        "self_attn.q_proj": (dims["hidden"], dims["heads"] * dims["headDim"]),
        "self_attn.k_proj": (dims["hidden"], dims["kvHeads"] * dims["headDim"]),
        "self_attn.v_proj": (dims["hidden"], dims["kvHeads"] * dims["headDim"]),
        "self_attn.o_proj": (dims["heads"] * dims["headDim"], dims["hidden"]),
        "mlp.gate_proj": (dims["hidden"], dims["intermediate"]),
        "mlp.up_proj": (dims["hidden"], dims["intermediate"]),
        "mlp.down_proj": (dims["intermediate"], dims["hidden"]),
    }
    lp = config["lora_parameters"]
    rank, layers = lp["rank"], config["num_layers"]
    computed = layers * sum(rank * (i + o) for i, o in (shapes[k] for k in lp["keys"]))
    if computed != metrics["parameters"]["trainable"]:
        raise SystemExit(f"LoRA parameter count {computed} != committed {metrics['parameters']['trainable']}")
    return {"lora.json": {
        "about": "The committed Stage 6 LoRA run: its configuration and measured results.",
        "source": "backend/training/experiments/lora-r16-bf16/",
        "dims": dims,
        "modules": [{"key": k, "in": shapes[k][0], "out": shapes[k][1]} for k in lp["keys"]],
        "rank": rank, "scale": lp["scale"], "layers": layers, "dropout": lp["dropout"],
        "learningRate": config["learning_rate"], "iters": config["iters"],
        "examples": metrics["examples"],
        "parameters": metrics["parameters"],
        "valLossByTask": metrics["val_loss_by_task"],
        "valCurve": [{"iteration": int(v["iteration"]), "loss": _round(v["val_loss"])} for v in metrics["val_curve"]],
        "selected": {"iteration": metrics["selected_checkpoint"]["iteration"],
                     "loss": _round(metrics["selected_checkpoint"]["val_loss"])},
        "wallHours": _round(metrics["wall_seconds"] / 3600, 2), "peakMemoryGb": metrics["peak_memory_gb"],
        "adapterMb": _round(metrics["adapter_bytes"] / 1e6, 1),
    }}


DETERMINISTIC = [tokens_records, chunking_records, rrf_records, metric_records, memory_records, graph_records,
                 prompt_records, mcp_records, lora_records]


# --- Models ------------------------------------------------------------------------------------------

def _meta(models: dict[str, str]) -> dict[str, object]:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    return {"recordedOn": date.today().isoformat(), "commit": commit, "models": models,
            "machine": f"{platform.system()} {platform.machine()}, CPU", "generator": GENERATOR}


def model_records() -> dict[str, object]:
    import numpy as np

    from app.core.config import Settings
    from app.services.answering import common
    from app.services.answering.verifier import NliModel
    from app.services.container import build_llm, build_verifier
    from app.services.embedding_service import EmbeddingService
    from app.services.retrieval.bm25_retriever import BM25Index
    from app.db.documents_repo import ChunkRow
    from app.services.retrieval.reranker import CrossEncoderReranker
    from app.services.retrieval.rrf import reciprocal_rank_fusion
    from app.services.retrieval.tokenizer import tokenize
    from app.services.retrieval.types import Candidate

    settings = Settings(_env_file=None)  # production defaults, not a local .env
    embedder = EmbeddingService(settings.embedding_model, settings.embedding_dimension, device="cpu")
    reranker = CrossEncoderReranker(settings.reranker_model, device="cpu")
    out: dict[str, object] = {}

    # Word pieces of the embedding model's own tokenizer.
    embedder.load()
    tok = embedder._model.tokenizer  # noqa: SLF001 - the loaded SentenceTransformer's tokenizer
    out["wordpiece.json"] = {
        "about": "The embedding model's own tokenizer (WordPiece) on the same sentences tokenize() uses.",
        "meta": _meta({"embedding": settings.embedding_model}),
        "cases": [{"text": t, "pieces": tok.tokenize(t)} for t in TOKENIZE_CASES if t.strip()],
    }

    # Embeddings: real vectors, cosine similarities, a real 2-D PCA of them.
    vectors = embedder.embed_documents(handbook.SENTENCES)
    sims = vectors @ vectors.T  # normalised vectors: dot product = cosine
    centred = vectors - vectors.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    xy = centred @ vt[:2].T
    out["embeddings.json"] = {
        "about": "Real all-MiniLM-L6-v2 vectors for these sentences: cosine similarities, the first numbers of "
                 "each vector, and a 2-D PCA projection (a real projection, still a flattening of 384 dimensions).",
        "meta": _meta({"embedding": settings.embedding_model}),
        "dimension": int(vectors.shape[1]),
        "sentences": handbook.SENTENCES,
        "cosine": [[_round(x, 3) for x in row] for row in sims],
        "head": [[_round(x, 3) for x in v[:8]] for v in vectors],
        "pca": [[_round(x, 3) for x in p] for p in xy],
    }

    # Retrieval on the handbook: BM25 (the real index), dense (real cosine), RRF (real), reranker (real).
    chunks = [ChunkRow(i + 1, i, page, text) for i, (_, page, text) in enumerate(handbook.PASSAGES)]
    ids = [p[0] for p in handbook.PASSAGES]
    index = BM25Index.build(chunks)
    chunk_vectors = embedder.embed_documents([c.content for c in chunks])
    queries = []
    for qid, question, why in handbook.QUERIES:
        bm25 = [(ids[c.chunk_index], c.scores["bm25"]) for c in index.search(question, len(chunks))]
        qv = embedder.embed_query(question)
        cos = chunk_vectors @ qv
        dense = [(ids[i], float(cos[i])) for i in np.argsort(-cos, kind="stable")]
        # Dense first, then BM25: the order HybridRetriever passes them in, which decides exact ties.
        fused = reciprocal_rank_fusion({"dense": [i for i, _ in dense], "bm25": [i for i, _ in bm25]},
                                       k=settings.rrf_k)
        scores = reranker.score(question, [c.content for c in chunks])
        rerank = [(ids[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")]
        queries.append({
            "id": qid, "question": question, "why": why,
            "bm25Terms": tokenize(question),
            "bm25": [[i, _round(s, 3)] for i, s in bm25],
            "dense": [[i, _round(s, 3)] for i, s in dense],
            "fused": [[i, _round(s, 5)] for i, s in fused],
            "rerank": [[i, _round(s, 2)] for i, s in rerank],
        })
    out["retrieval.json"] = {
        "about": "Explainify's real BM25 index, embedding model, RRF and cross-encoder on the synthetic handbook.",
        "meta": _meta({"embedding": settings.embedding_model, "reranker": settings.reranker_model}),
        "title": handbook.TITLE,
        "passages": [{"id": i, "page": page, "text": text} for i, page, text in handbook.PASSAGES],
        "rrfK": settings.rrf_k,
        "queries": queries,
    }

    # Verification: scripted answers checked by the production verifier (real NLI model, real thresholds).
    verifier = build_verifier(NliModel(settings.verifier_model, device="cpu"), settings)
    p = {i: t for i, _, t in handbook.PASSAGES}
    cases = [
        ("supported", "How far can an electric bike go?",
         "Electric bikes have a range of about 40 kilometres on a full battery [1].", ["P7"]),
        ("invented-code", "What does E-271 mean?", "If E-271 appears twice, choose another dock [1]. "
         "If it appears a third time, the dock shows error E-305 [1].", ["P3"]),
        ("added-claim", "What happens if I report a crash?", "Riders are never charged for reporting damage [1]. "
         "Reporting a crash also earns you a free ride [1].", ["P6"]),
        ("contradiction", "Can I take a bike on the ferry?", "Bikes are never allowed on the Harbour Ferry [1].", ["P5"]),
        ("units", "How far can an electric bike go?", "Electric bikes have a range of about 40 miles [1].", ["P7"]),
        ("false-alarm", "What does E-271 mean?", "Error E-271 means the dock could not read the bike's tag [1].",
         ["P3"]),
    ]
    checks = []
    for cid, question, answer, sources in cases:
        v = verifier.verify(answer, [p[s] for s in sources], document_title=handbook.TITLE, question=question)
        checks.append({
            "id": cid, "question": question, "answer": answer, "sources": sources, "status": str(v.status),
            "claims": [{"text": c.claim.text, "verdict": str(c.verdict), "fabricated": c.fabricated,
                        "entailment": None if c.entailment is None else _round(c.entailment, 3),
                        "contradiction": None if c.contradiction is None else _round(c.contradiction, 3)}
                       for c in v.checks],
        })
    out["verification.json"] = {
        "about": "Scripted answers (written by hand, not by a model) checked by Explainify's real verifier.",
        "meta": _meta({"nli": settings.verifier_model}),
        "thresholds": {"entailment": settings.verify_entailment_threshold,
                       "contradiction": settings.verify_contradiction_threshold},
        "cases": checks,
    }

    # RAG: the real prompt builder, llama3.1 and the verifier, on the three passages the reranker put first,
    # with the app's bounded retry: a rejected draft is written again, told which statements failed.
    async def rag_runs():
        import httpx

        async def run(llm, question: str, top: list[str]) -> dict:
            passages = [Candidate(ids.index(i) + 1, ids.index(i), next(pg for j, pg, _ in handbook.PASSAGES if j == i),
                                  p[i]) for i in top]
            document = SimpleNamespace(filename="harbourline-handbook.pdf")
            attempts, rejected = [], []
            for _ in range(common.max_attempts(settings, has_verifier=True)):
                draft, gen_ms = await common.generate_draft(llm, document, question, passages, rejected,
                                                            prompt_version=settings.answer_prompt_version)
                attempt = {"answer": draft.answer, "citedSources": draft.cited_sources, "supported": draft.supported,
                           "rejectedBefore": rejected, "generationSeconds": _round(gen_ms / 1000, 1),
                           "verification": None, "claims": []}
                attempts.append(attempt)
                if not draft.supported:
                    break  # the model said the passages don't answer it: the app abstains, no retry
                verification = await common.verify_draft(verifier, draft, passages, handbook.TITLE, question)
                attempt["verification"] = str(verification.status)
                attempt["claims"] = [{"text": c.claim.text, "verdict": str(c.verdict)} for c in verification.checks]
                if verification.status in common.ACCEPTED:
                    break
                rejected = [c.claim.text for c in verification.problems]
            return {"question": question, "passages": top, "attempts": attempts}

        runs = []
        async with httpx.AsyncClient(base_url=settings.ollama_url) as http:
            llm = build_llm(http, settings)
            for qid in ("q-paraphrase", "q-ferry"):
                q = next(x for x in queries if x["id"] == qid)
                runs.append(await run(llm, q["question"], [x[0] for x in q["rerank"][:3]]))
            # A question the handbook can't answer, with the three passages the reranker put first for it.
            question = "Does Harbourline offer bike insurance?"
            scores = reranker.score(question, [c.content for c in chunks])
            runs.append(await run(llm, question, [ids[i] for i in np.argsort(-scores, kind="stable")[:3]]))
        return runs

    out["rag.json"] = {
        "about": "llama3.1 answering from handbook passages, through Explainify's real RAG prompt and verifier. "
                 "Run step by step, with the app's bounded retry: the passages are the three the reranker put first "
                 "(the app's relevance gate, context selection and final answer shaping are not part of this recording).",
        "meta": _meta({"llm": settings.model, "reranker": settings.reranker_model, "nli": settings.verifier_model}),
        "promptVersion": settings.answer_prompt_version,
        "maxAttempts": common.max_attempts(settings, has_verifier=True),
        "runs": asyncio.run(rag_runs()),
    }
    return out


# --- Main --------------------------------------------------------------------------------------------

def deterministic() -> dict[str, str]:
    files: dict[str, str] = {}
    for fn in DETERMINISTIC:
        for name, data in fn().items():
            files[name] = _json(data)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare the deterministic files; write nothing")
    parser.add_argument("--models", action="store_true", help="also re-record the model outputs")
    args = parser.parse_args(argv)
    files = deterministic()
    if args.check:
        stale = [n for n, text in files.items()
                 if not (OUT / n).exists() or (OUT / n).read_text(encoding="utf-8") != text]
        if stale:
            print("Stale recorded examples (run python -m learning_tools.record_examples):", *stale, sep="\n  ")
            return 1
        print(f"Recorded examples up to date ({len(files)} deterministic files).")
        return 0
    if args.models:
        for name, data in model_records().items():
            files[name] = _json(data)
    for name, text in files.items():
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(f"Wrote {len(files)} files to {OUT.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

