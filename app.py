"""
Browser interface for the Hybrid RAG with Re-ranking (Gradio).

Run:
  python app.py
Then open the link printed in the terminal (in Colab a public *.gradio.live link is created).
"""

import os

os.environ.setdefault("GROQ_MODEL", "openai/gpt-oss-120b")

import gradio as gr
from sentence_transformers import CrossEncoder, SentenceTransformer

import rag_hybrid as rh

# ------------------------------------------------------------ build the indexes once
embedder = SentenceTransformer(rh.EMBED_MODEL)
reranker = CrossEncoder(rh.RERANK_MODEL)
index = rh.HybridIndex(rh.chunk_documents(rh.load_documents()), embedder)


def ask(question, top_k):
    question = (question or "").strip()
    if not question:
        return "Please type a question.", ""

    bm25_ids = index.bm25_search(question, rh.CANDIDATES)
    dense_ids = index.dense_search(question, rh.CANDIDATES)
    candidates = rh.hybrid_retrieve(question, index)
    contexts = rh.rerank(question, candidates, reranker, int(top_k))
    answer = rh.generate(question, contexts)

    def ids(lst):
        return ", ".join(f"`{index.chunks[i]['id']}`" for i in lst[:3])

    steps = (
        "### Pipeline steps\n"
        f"1. **Loaded** {len({c['source'] for c in index.chunks})} documents from `data/`\n"
        f"2. **Chunked** into {len(index.chunks)} sentence-aware chunks (max {rh.MAX_CHUNK_WORDS} words)\n"
        "3. **Indexed** with BM25 (keywords) and dense embeddings (meaning)\n"
        f"4. **Hybrid retrieval**: BM25 top-3: {ids(bm25_ids)}  \n"
        f"   Dense top-3: {ids(dense_ids)}  \n"
        f"   Merged with Reciprocal Rank Fusion -> {len(candidates)} unique candidates\n"
        f"5. **Re-ranked** with cross-encoder `{rh.RERANK_MODEL}`\n"
        f"6. **Generated** the answer with `{rh.LLM_MODEL}`\n\n"
        "### Re-ranked chunks\n"
        "| Rank | Chunk | Re-rank score |\n|---|---|---|\n"
        + "\n".join(f"| {i + 1} | `{c['id']}` | {c['score']:.3f} |" for i, c in enumerate(contexts))
        + "\n\n"
        + "\n\n".join(f"**{c['id']}**\n> {c['text']}" for c in contexts)
    )
    return answer, steps


with gr.Blocks(title="Hybrid RAG with Re-ranking") as demo:
    gr.Markdown(
        "# Hybrid RAG with Re-ranking – Cybersecurity Knowledge Assistant\n"
        "Combines **BM25 keyword search** and **dense semantic search**, merges them with **RRF**, "
        "and re-ranks with a **cross-encoder** before the LLM answers from the documents."
    )
    with gr.Row():
        question = gr.Textbox(label="Your question", placeholder="e.g. What is the 3-2-1 backup rule?", scale=4)
        top_k = gr.Slider(1, 6, value=3, step=1, label="Chunks kept after re-ranking", scale=1)
    button = gr.Button("Ask", variant="primary")
    answer = gr.Markdown(label="Answer")
    with gr.Accordion("How the answer was found (retrieval details)", open=False):
        details = gr.Markdown()

    gr.Examples(
        examples=[
            ["What is the 3-2-1 backup rule?"],
            ["What is SQL injection?"],
            ["What is a botnet?"],
            ["How do you stop a brute force attack on RDP?"],
        ],
        inputs=question,
    )

    button.click(ask, inputs=[question, top_k], outputs=[answer, details])
    question.submit(ask, inputs=[question, top_k], outputs=[answer, details])


if __name__ == "__main__":
    demo.launch(share=True)
