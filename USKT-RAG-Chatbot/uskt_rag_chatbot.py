
import json
from pathlib import Path

import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

# Project files
BASE_DIR = Path(__file__).resolve().parent
KB_FILE = BASE_DIR / "uskt_rag_knowledge_base.json"
QA_FILE = BASE_DIR / "uskt_rag_qa_pairs.json"

# Local AI models
LLM_MODEL = "qwen2.5:1.5b"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
TOP_K = 4


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path.name}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def split_text(text, chunk_size=900):
    chunks = []
    current = ""

    for paragraph in text.splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        if current and len(current) + len(paragraph) > chunk_size:
            chunks.append(current)
            current = paragraph
        else:
            current += ("\n" if current else "") + paragraph

    if current:
        chunks.append(current)

    return chunks


def load_knowledge():
    kb = load_json(KB_FILE)
    qa = load_json(QA_FILE)
    items = []

    content = kb.get("content", "")
    if isinstance(content, str):
        for i, chunk in enumerate(split_text(content)):
            items.append({
                "text": chunk,
                "source": KB_FILE.name,
                "id": f"KB-{i + 1}"
            })

    for pair in qa.get("data", []):
        question = str(pair.get("question", "")).strip()
        answer = str(pair.get("answer", "")).strip()

        if question and answer:
            items.append({
                "text": (
                    f"Question: {question}\n"
                    f"Answer: {answer}\n"
                    f"Category: {pair.get('category', 'General')}"
                ),
                "source": str(pair.get("source") or QA_FILE.name),
                "id": str(pair.get("id", "QA"))
            })

    if not items:
        raise ValueError("No content found in the JSON files.")

    return items


def main():
    print("\n=== USKT LOCAL RAG CHATBOT ===")

    print("Loading university knowledge...")
    items = load_knowledge()
    print(f"Loaded {len(items)} knowledge sections.")

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    print("Creating search index...")
    passages = ["passage: " + item["text"] for item in items]
    vectors = embedder.encode(
        passages,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    vectors = np.asarray(vectors, dtype=np.float32)

    print("\nChatbot ready! Type 'exit' to stop.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not question:
            continue

        query_vector = embedder.encode(
            ["query: " + question],
            normalize_embeddings=True
        )[0]

        scores = vectors @ query_vector
        indices = np.argsort(scores)[::-1][:TOP_K]
        results = [items[int(i)] for i in indices]

        context = "\n\n".join(
            item["text"] for item in results
        )

        prompt = f"""
You are a helpful assistant for the University of Sialkot (USKT).

Answer using the retrieved context. Do not invent facts.
If the context does not answer the question, say you could
not find the information in the available university data.
For Roman Urdu questions, answer in simple Roman Urdu.
For English questions, answer in English.

RETRIEVED CONTEXT:
{context}

QUESTION:
{question}
"""

        try:
            response = ollama.chat(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.2}
            )

            print("\nUSKT Chatbot:")
            print(response["message"]["content"])

            print("\nRetrieved sources:")
            for item in results:
                print(f"- {item['source']} (ID: {item['id']})")

        except Exception as error:
            print(f"\nCould not get an answer from Ollama: {error}")
            print("Check that Ollama is running and the model is installed.")


if __name__ == "__main__":
    main()
    