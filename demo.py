"""A simple Retrieval-Augmented Generation (RAG) system.

Pipeline:
  1. Load and chunk a text file (one non-empty line = one chunk).
  2. Embed every chunk with a local embedding model (via Ollama).
  3. Retrieve the chunks most similar to a query using cosine similarity.
  4. Place the retrieved chunks in a grounded prompt.
  5. Generate and stream an answer with a local language model (via Ollama).

Usage:
    python demo.py                          # uses cat-facts.txt, top_n=3
    python demo.py --file cat-db-fiction-confusing.txt --top-n 5
    python demo.py --selftest               # run cosine-similarity unit tests only
    python demo.py --query "..."            # answer a single query non-interactively
"""

import argparse
import math
import sys

import ollama

EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"

# The in-memory vector store: a list of (chunk_text, embedding) pairs.
VECTOR_DB = []


# ---------------------------------------------------------------------------
# Step 1: Load and chunk the knowledge base
# ---------------------------------------------------------------------------
def load_dataset(path):
    """Read `path` and return a list of non-empty, stripped lines (chunks)."""
    with open(path, "r", encoding="utf-8") as file:
        dataset = [line.strip() for line in file if line.strip()]
    return dataset


# ---------------------------------------------------------------------------
# Step 2: Build the in-memory vector store
# ---------------------------------------------------------------------------
def add_chunk_to_database(chunk):
    """Embed `chunk` and append (chunk, embedding) to VECTOR_DB."""
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)["embeddings"][0]
    VECTOR_DB.append((chunk, embedding))


def build_vector_db(dataset):
    """Clear VECTOR_DB and embed every chunk in `dataset`.

    Clearing first guarantees that switching knowledge-base files never leaves
    stale chunks from a previous file in the store.
    """
    VECTOR_DB.clear()
    for i, chunk in enumerate(dataset, start=1):
        add_chunk_to_database(chunk)
        print(f"  embedded chunk {i}/{len(dataset)}", end="\r", flush=True)
    print()  # newline after the progress counter


# ---------------------------------------------------------------------------
# Step 3: Cosine similarity
# ---------------------------------------------------------------------------
def cosine_similarity(a, b):
    """Return the cosine similarity between vectors a and b.

        cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))

    A zero-length vector has no direction, so similarity is undefined; we
    return 0.0 in that case rather than dividing by zero.
    """
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denominator = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denominator == 0.0:
        return 0.0
    return dot / denominator


def _run_selftests():
    """Small cosine-similarity tests with hand-calculated expected values."""
    tests = [
        # Identical direction -> 1.0
        ("identical vectors", [1, 2, 3], [1, 2, 3], 1.0),
        # Orthogonal vectors -> 0.0
        ("orthogonal vectors", [1, 0], [0, 1], 0.0),
        # Opposite direction -> -1.0
        ("opposite vectors", [1, 2], [-1, -2], -1.0),
        # Same direction, different magnitude -> 1.0
        ("scaled vector", [2, 0], [5, 0], 1.0),
        # Zero-length vector -> 0.0 by our convention
        ("zero vector", [0, 0], [1, 1], 0.0),
        # 45-degree angle: dot=1, norms=1 and sqrt(2) -> 1/sqrt(2) ~= 0.7071
        ("45 degrees", [1, 0], [1, 1], 1 / math.sqrt(2)),
    ]
    all_passed = True
    for name, a, b, expected in tests:
        got = cosine_similarity(a, b)
        ok = math.isclose(got, expected, abs_tol=1e-9)
        all_passed = all_passed and ok
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: got {got:.6f}, expected {expected:.6f}")
    print("All cosine-similarity tests passed." if all_passed
          else "Some cosine-similarity tests FAILED.")
    return all_passed


# ---------------------------------------------------------------------------
# Step 4: Retrieve relevant chunks
# ---------------------------------------------------------------------------
def retrieve(query, top_n=3):
    """Return the top_n (chunk, similarity) pairs most similar to `query`."""
    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)["embeddings"][0]

    similarities = []
    for chunk, embedding in VECTOR_DB:
        score = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, score))

    similarities.sort(key=lambda item: item[1], reverse=True)
    return similarities[:top_n]


# ---------------------------------------------------------------------------
# Step 5 & 6: Grounded prompt + streamed generation
# ---------------------------------------------------------------------------
def build_instruction_prompt(retrieved_knowledge):
    """Build the grounded system prompt from the retrieved chunks."""
    context = "\n".join(f"- {chunk}" for chunk, _similarity in retrieved_knowledge)
    return f"""You are a grounded question-answering assistant.
Use only the context below to answer the user's question.
If the context does not contain enough evidence, say that the answer is not in the knowledge base.
When records conflict, prefer a clearly dated newer record and explain the update briefly.
Do not treat an older record as current when a dated update is available.

Context:
{context}
"""


def answer_query(query, top_n=3):
    """Retrieve context for `query`, display it, and stream a grounded answer."""
    retrieved_knowledge = retrieve(query, top_n=top_n)

    print("\nRetrieved knowledge:")
    for chunk, similarity in retrieved_knowledge:
        print(f"- ({similarity:.3f}) {chunk}")

    instruction_prompt = build_instruction_prompt(retrieved_knowledge)

    stream = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[
            {"role": "system", "content": instruction_prompt},
            {"role": "user", "content": query},
        ],
        stream=True,
    )

    print("\nAnswer:")
    for response_chunk in stream:
        print(response_chunk["message"]["content"], end="", flush=True)
    print()


# ---------------------------------------------------------------------------
# Step 7: Integrate the full pipeline
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="A simple RAG system.")
    parser.add_argument("--file", default="cat-facts.txt",
                        help="Knowledge-base text file to load (default: cat-facts.txt).")
    parser.add_argument("--top-n", type=int, default=3,
                        help="Number of chunks to retrieve (default: 3).")
    parser.add_argument("--query",
                        help="Answer a single query and exit (skips the interactive prompt).")
    parser.add_argument("--selftest", action="store_true",
                        help="Run cosine-similarity unit tests and exit.")
    args = parser.parse_args()

    if args.selftest:
        print("Running cosine-similarity self-tests:")
        sys.exit(0 if _run_selftests() else 1)

    # 1. Load the knowledge base.
    dataset = load_dataset(args.file)
    print(f"Loaded {len(dataset)} chunks from {args.file}.")
    print("First two chunks:")
    for chunk in dataset[:2]:
        print(f"  - {chunk}")

    # 2. Build the in-memory vector store.
    print(f"\nEmbedding {len(dataset)} chunks with {EMBEDDING_MODEL} ...")
    build_vector_db(dataset)
    assert len(VECTOR_DB) == len(dataset), "Every chunk should have an embedding."
    print(f"Vector store ready: {len(VECTOR_DB)} chunks.")

    # 3-6. Answer queries.
    if args.query:
        answer_query(args.query, top_n=args.top_n)
        return

    while True:
        try:
            input_query = input("\nAsk a question (or press Enter to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not input_query:
            break
        answer_query(input_query, top_n=args.top_n)


if __name__ == "__main__":
    main()
