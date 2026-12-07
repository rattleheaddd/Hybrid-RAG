from transformers import AutoTokenizer, AutoModel
from textpreparer import TextPreparer
from e5_embedder import E5Embedder
from pg_retriever import PgVectorRetriever

name = "intfloat/multilingual-e5-small"
model = AutoModel.from_pretrained(name, device_map="cuda", local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)

chunks = TextPreparer(tokenizer, chunk_size=256, overlap_size=50).prepare("docs/document.pdf")
embeddings = E5Embedder(model, tokenizer).embed_chunks(chunks)
PgVectorRetriever("postgresql://postgres:postgres@localhost:5433/rag").index(chunks, embeddings)
print(f"Проиндексировано чанков: {len(chunks)}")