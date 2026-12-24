"""
Phase 5: making generated answers reliable.

    rewriter.py   follow-up question → standalone question (only from conversation facts)
    coverage.py   does the document mention the things the question names at all?
    claims.py     answer → sentences (claims) with their citations; numbers and codes in them
    verifier.py   each claim checked against its cited passages (NLI + deterministic checks)
    trace.py      everything that happened, for diagnostics

rag_service.answer_question puts them together with the Phase 4 retrieval.
"""
