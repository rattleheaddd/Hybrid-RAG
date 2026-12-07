from transformers import AutoTokenizer, AutoModel
from sentence_transformers import CrossEncoder
from e5_embedder import E5Embedder
from pg_retriever import PgVectorRetriever
from bm25_retriever import BM25Retriever
from hybrid_retriever import HybridRetriever
from cross_encoder import CrossEncoderReranker
from context import build_context
from llm import LocalModel

name = "intfloat/multilingual-e5-small"
model = AutoModel.from_pretrained(name, device_map="cuda", local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
embed = E5Embedder(model, tokenizer)
semantic = PgVectorRetriever("postgresql://postgres:postgres@localhost:5433/rag")
bm25 = BM25Retriever(semantic.load_chunks())
hybrid = HybridRetriever(semantic, bm25)
reranker = CrossEncoderReranker(
    CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=512))
llm = LocalModel(model="qwen3:4b-instruct")

while question := input("\nВопрос (Enter для выхода): ").strip():
    candidates = hybrid.search(question, embed.embed_query(question), k=20, candidate_k=20)
    top = reranker.rerank(question, candidates, k=5)
    print(llm.generate_answer(build_context(top), question))