# Simple RAG System

A small Retrieval-Augmented Generation (RAG) pipeline in Python. It retrieves
relevant facts from a text knowledge base with cosine-similarity search (no
vector-database library) and uses a local language model served by
[Ollama](https://ollama.com) to answer questions grounded in those facts.

The pipeline:

1. Load and chunk a text file (one non-empty line = one chunk).
2. Create an embedding for every chunk.
3. Retrieve the chunks most similar to a query (cosine similarity).
4. Place the retrieved chunks in a grounded prompt.
5. Generate and stream an answer with Ollama.

## Files

| File | Purpose |
| ---- | ------- |
| `demo.py` | The complete RAG pipeline. |
| `cat-facts.txt` | Primary knowledge base (Part A). |
| `cat-db-fiction-confusing.txt` | Fictional challenge knowledge base (Part B). |
| `requirements.txt` | Python dependencies. |

## Setup

1. Install [Ollama](https://ollama.com) and make sure it is running.

2. Pull the two models used in this assignment:

   ```bash
   ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
   ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF
   ```

3. Install the Python dependency (a virtual environment is optional):

   ```bash
   pip install -r requirements.txt
   ```

- `EMBEDDING_MODEL`: `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf`
- `LANGUAGE_MODEL`: `hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF`

## Running `demo.py`

Interactive mode (loads a knowledge base, then prompts you for questions):

```bash
python demo.py                                        # cat-facts.txt, top_n=3
python demo.py --file cat-db-fiction-confusing.txt --top-n 5
```

The program loads the file, builds a fresh in-memory vector store (the store is
cleared on each run, so chunks from a previous file are never mixed in), prints
the retrieved chunks **with their similarity scores**, and then streams the
grounded answer. Showing the retrieved chunks before the answer makes it
possible to tell whether an error came from retrieval or from generation.

Other options:

```bash
python demo.py --selftest                             # cosine-similarity unit tests
python demo.py --file cat-facts.txt --top-n 3 --query "your question here"
```

`--query` answers a single question non-interactively, which is how the
evaluation runs below were produced.

## Cosine similarity

`cosine_similarity(a, b)` is implemented from scratch as
`dot(a, b) / (norm(a) * norm(b))`. A zero-length vector has no direction, so the
similarity is undefined; the function returns `0.0` in that case instead of
dividing by zero. Run the built-in tests (identical, orthogonal, opposite,
scaled, zero, and 45-degree vectors, all with hand-calculated expectations)
with:

```bash
python demo.py --selftest
```

## Evaluation (Section 8)

Each part was run against **only** the stated file, with the vector store rebuilt
from scratch so no chunks leaked between files. Questions were run exactly as
written.

| File used | Question no. | `top_n` | Generated answer | Correct? | If incorrect, how could it be fixed? |
| --------- | -----------: | ------: | ---------------- | -------- | ------------------------------------ |
| `cat-facts.txt` | 1 | 3 | The additional organ is the **Jacobson's organ**, located in the **upper surface of the mouth**. (The model also added "specifically in the nasal cavity," which is not in the context, but the organ and the correct location were both stated.) | Yes | — (Minor ungrounded aside could be trimmed by tightening the prompt to forbid adding detail beyond the context.) |
| `cat-facts.txt` | 2 | 3 | "If the cat is nine years old ... it has spent about **three years** of its life awake." | Yes | — |
| `cat-db-fiction-confusing.txt` | 3 | 5 | "**Luna at Riverside** must eat rabbit-based food because her record lists a chicken allergy. She wears a **yellow collar**." | Yes | — |
| `cat-db-fiction-confusing.txt` | 4 | 5 | The model concluded "the answer is not in the knowledge base" and conflated Juniper with her sister Jupiter. **Correct answer: No — Juniper cannot attend**, because a veterinary note dated 2026-05-01 says she must rest for seven days and cannot attend adoption events during that period. | **No** | Retrieval was fine — the deciding vet note **was** retrieved (rank 3, score 0.661), so increasing `top_n` would not help. The failure is in generation: the small Llama-3.2-1B model failed to combine the two dated records and got distracted by the Jupiter chunk. Fix by improving generation, e.g. use a larger/stronger language model, or strengthen the prompt to force step-by-step reasoning over the dated records for the named cat only. |

**Reading the results.** Q1–Q3 succeed: the needed evidence is retrieved and the
model answers from it. Q4 is a useful failure mode — **retrieval succeeds but
generation fails**. Because the retrieved chunks are printed before the answer,
we can see the vet note was present and correctly rank the fix at the generation
stage rather than the retrieval stage.

> Note: the language model is small and its wording is sampled, so exact phrasing
> can vary between runs. The retrieved chunks and their scores are
> deterministic for a given file and query.

## Completion checklist

- [x] Repo contains `demo.py`, `cat-facts.txt`, `cat-db-fiction-confusing.txt`, `README.md`.
- [x] The program runs from start to finish.
- [x] Empty lines are excluded from the dataset.
- [x] Every chunk has an embedding (`len(VECTOR_DB) == len(dataset)`, asserted).
- [x] Cosine similarity is implemented and tested.
- [x] Retrieval returns chunks in descending similarity-score order.
- [x] Retrieved chunks and similarity scores are printed before generation.
- [x] The prompt instructs the model to answer only from the retrieved context.
- [x] The model gives an explicit fallback answer when context is insufficient.
- [x] The README includes the required evaluation table.
