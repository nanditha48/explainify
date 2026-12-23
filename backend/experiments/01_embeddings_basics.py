"""
Experiment 1: what is an embedding, and how do we compare two of them?

Run from backend/ (the venv must be active):
    python experiments/01_embeddings_basics.py

This file is for learning only. It is not imported by the application.

----------------------------------------------------------------------------------------------------
THE IDEA
An embedding model turns a piece of text into a fixed-length list of numbers (a vector). The model was
trained so that texts with similar MEANING end up with vectors that point in similar DIRECTIONS.
"A dog is playing in the garden" and "A puppy is running outside" share almost no words, but they
describe nearly the same scene, so their vectors should be close. That is what makes semantic search
possible: we compare meanings by comparing directions.

all-MiniLM-L6-v2 is a small (22M parameter, ~90 MB) open-source model. It maps any text to 384 numbers.
Each of the 384 dimensions is not a human concept like "animal-ness"; meaning is spread across all of
them. Only the overall direction of the vector is meaningful.
----------------------------------------------------------------------------------------------------
"""

import time

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SENTENCES = [
    "A dog is playing in the garden.",
    "A puppy is running outside.",
    "The stock market is falling.",
    "A cat is sleeping on a sofa.",
    "Share prices dropped sharply today.",
]


def dot(a: np.ndarray, b: np.ndarray) -> float:
    """A · B = a1*b1 + a2*b2 + ... + an*bn. Large when the vectors point the same way AND are long."""
    return float(sum(x * y for x, y in zip(a, b)))


def norm(a: np.ndarray) -> float:
    """||A|| = sqrt(a1² + a2² + ... + an²): the vector's length (magnitude)."""
    return float(np.sqrt(sum(x * x for x in a)))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    cos(θ) = (A · B) / (||A|| × ||B||)

    Dividing the dot product by both lengths removes the effect of length, leaving only the angle θ
    between the vectors:
       1.0  → same direction (same meaning)
       0.0  → perpendicular (unrelated)
      -1.0  → opposite direction (rare for sentence embeddings)
    """
    return dot(a, b) / (norm(a) * norm(b))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """||A − B|| = sqrt(Σ (ai − bi)²): straight-line distance. Smaller = closer. Sensitive to length."""
    return float(np.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))))


def main() -> None:
    print(f"Loading {MODEL_NAME} (downloads ~90 MB the first time, then runs offline)…")
    started = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    print(f"Loaded in {time.perf_counter() - started:.1f}s\n")

    # normalize_embeddings=False: ask for the model's own output and do the maths ourselves.
    vectors = model.encode(SENTENCES, normalize_embeddings=False)

    print("1) WHAT AN EMBEDDING LOOKS LIKE")
    print(f"   shape: {vectors.shape}  → {len(SENTENCES)} sentences × {vectors.shape[1]} dimensions")
    print(f"   '{SENTENCES[0]}'")
    print(f"   first 8 numbers: {np.round(vectors[0][:8], 3)}")
    print(f"   length ||A|| = {norm(vectors[0]):.4f}")
    print("   → exactly 1: this model ends with a Normalize layer, so every vector is a unit vector.")
    print("     The numbers are small because 384 of them must have squares that add up to 1.\n")

    print("2) COSINE SIMILARITY, computed by hand, step by step")
    a, b = vectors[0], vectors[1]
    print(f"   A = '{SENTENCES[0]}'")
    print(f"   B = '{SENTENCES[1]}'")
    print(f"   A · B         = {dot(a, b):.4f}")
    print(f"   ||A||         = {norm(a):.4f}")
    print(f"   ||B||         = {norm(b):.4f}")
    print(f"   cos(A, B)     = {dot(a, b):.4f} / ({norm(a):.4f} × {norm(b):.4f}) = {cosine_similarity(a, b):.4f}")
    # Cross-check our hand-written loop against NumPy's vectorised version of the same formula.
    numpy_cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"   NumPy check   = {numpy_cos:.4f}  (same formula, vectorised)\n")

    print("3) EVERY PAIR, ranked by cosine similarity")
    pairs = []
    for i in range(len(SENTENCES)):
        for j in range(i + 1, len(SENTENCES)):
            pairs.append((cosine_similarity(vectors[i], vectors[j]), i, j))
    for score, i, j in sorted(pairs, reverse=True):
        bar = "█" * max(0, int(score * 40))
        print(f"   {score:6.3f} {bar:<40} {SENTENCES[i]!r} ↔ {SENTENCES[j]!r}")
    print("   → the dog/puppy pair and the stock-market/share-price pair score highest, even though")
    print("     they share almost no words. Animals vs finance score near zero.\n")

    print("4) SEARCH: which sentence best matches a query that uses none of the same words?")
    query = "young canine outdoors"
    q = model.encode(query, normalize_embeddings=False)
    ranked = sorted(((cosine_similarity(q, v), s) for v, s in zip(vectors, SENTENCES)), reverse=True)
    print(f"   query: {query!r}")
    for score, sentence in ranked:
        print(f"   {score:6.3f}  {sentence}")
    print()

    print("5) COSINE vs EUCLIDEAN vs DOT PRODUCT")
    a, b = vectors[0], vectors[1]
    print(f"   model output      dot = {dot(a, b):7.4f}   euclidean = {euclidean_distance(a, b):.4f}   cosine = {cosine_similarity(a, b):.4f}")
    a2 = a * 3  # same direction, three times longer: same meaning, different length
    print(f"   A stretched ×3    dot = {dot(a2, b):7.4f}   euclidean = {euclidean_distance(a2, b):.4f}   cosine = {cosine_similarity(a2, b):.4f}")
    print("   → stretching A changes the dot product and the Euclidean distance, but not the cosine:")
    print("     cosine only measures direction, which is where the meaning lives.")
    an, bn = a2 / norm(a2), b / norm(b)  # re-normalise the stretched vector back to length 1
    print(f"   ×3 re-normalised  dot = {dot(an, bn):7.4f}   euclidean = {euclidean_distance(an, bn):.4f}   cosine = {cosine_similarity(an, bn):.4f}")
    print("   → after normalising to length 1, dot product == cosine, and euclidean² = 2 − 2·cosine,")
    print(f"     check: 2 − 2×{cosine_similarity(a, b):.4f} = {2 - 2 * cosine_similarity(a, b):.4f} ≈ {euclidean_distance(an, bn) ** 2:.4f}")
    print("     So on normalised vectors all three give the SAME ranking. That is why the app stores")
    print("     normalised embeddings and uses pgvector's cosine distance (<=>) = 1 − cosine similarity.")


if __name__ == "__main__":
    main()
