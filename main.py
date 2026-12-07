from pathlib import Path
from textpreparer import TextPreparer
from e5_embedder import E5Embedder
from transformers import AutoTokenizer, AutoModel
from bm25_retriever import BM25Retriever
from hybrid_retriever import HybridRetriever
from semantic_retriever import InMemoryRetriever
from cross_encoder import CrossEncoderReranker
from sentence_transformers import CrossEncoder
import json
from pg_retriever import PgVectorRetriever

if __name__ == "__main__":
    questions = [
        # Уже проверенные
        "What is LayoutLM and how does it work?",
        "How are graph neural networks used in document understanding?",
        "Which datasets are used for document layout analysis?",
        "What is the difference between LayoutLM and LayoutLMv2?",
        "How is OCR used in document information extraction?",

        # Простые фактологические
        "What are the two main subtasks of document layout analysis?",
        "What is visual information extraction in Document AI?",
        "What is document image classification?",
        "What is document visual question answering?",
        "What is the PubLayNet dataset and how was it constructed?",
        "How was the DocBank dataset created?",
        "What is the purpose of the DocVQA dataset?",
        "What is the difference between visual and semantic layout analysis?",

        # Технические вопросы
        "How does LayoutLM incorporate two-dimensional positional information?",
        "What is masked visual-language modeling?",
        "How does spatial-aware self-attention work in LayoutLMv2?",
        "How are CNNs applied to document layout analysis?",
        "How are OCR text blocks converted into a graph?",
        "How do graph convolutional networks improve information extraction?",
        "What role do Transformer architectures play in Document AI?",
        "How is multimodal information incorporated into document pre-training?",
        "What pre-training objectives are used in LayoutLMv2?",

        # Сравнения и вопросы на понимание
        "How does document visual question answering differ from traditional VQA?",
        "Why is document layout information important in addition to text?",
        "What are the limitations of traditional document information extraction methods?",
        "How do task-specific models differ from general-purpose pre-trained models?",
        "What challenges arise when processing visually rich documents?",
        "How do visual features and textual features complement each other?",

        # Проверка устойчивости RAG
        "What are the main limitations and open challenges in Document AI?",
        "What exact GPU hardware was used to train every model discussed in the paper?"
    ]
    model = AutoModel.from_pretrained("intfloat/multilingual-e5-small", device_map="cuda", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small", local_files_only=True)
    semantic_retriever = PgVectorRetriever("postgresql://postgres:postgres@localhost:5433/rag")
    chunks = semantic_retriever.load_chunks()
    bm25_retriever = BM25Retriever(chunks=chunks)
    embed = E5Embedder(model=model, tokenizer=tokenizer, batch_size=16)
    chunk_embeddings = embed.embed_chunks(chunks)
    bm25_retriever = BM25Retriever(chunks=chunks)
    semantic_retriever = PgVectorRetriever("postgresql://postgres:postgres@localhost:5433/rag")
    semantic_retriever.index(chunks, chunk_embeddings)
    hybrid_retriever = HybridRetriever(semantic_retriever, bm25_retriever)

    model_rerank = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device="cuda",
        max_length=512,
        local_files_only=True
    )

    reranker = CrossEncoderReranker(model_rerank)
    
    test_results = []
    hybrid_results = []

    def snapshot(question, results):
        return {
            "question": question,
            "retrieved_ids": [r["chunk_id"] for r in results],
            "retrieved_chunks": [{"page": r["page"], "text": r["text"]} for r in results],
        }

    for question in questions:
        question_embedding = embed.embed_query(question)

        candidates = hybrid_retriever.search(
            question,
            question_embedding,
            k=20,
            candidate_k=20
        )

        reranked = reranker.rerank(
            question,
            candidates,
            k=5
        )

        hybrid_results.append(snapshot(question, candidates))
        test_results.append(snapshot(question, reranked))

    output = Path("evaluation_jsons")
    output.mkdir(exist_ok=True)
    for suffix, rows in [("", hybrid_results), ("_bge", test_results)]:
        path = output / f"evaluation_e5_hybrid_block_overlap50{suffix}.json"
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)