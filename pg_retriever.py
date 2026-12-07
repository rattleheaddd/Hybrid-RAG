import psycopg
from pgvector.psycopg import register_vector

class PgVectorRetriever:
    def __init__(self, dsn):
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS rag_chunks (
                chunk_id int PRIMARY KEY,
                page int,
                text text,
                embedding vector(384)
            )""")

    def index(self, chunks, embeddings):
        vectors = embeddings.cpu().numpy()
        rows = [(i, c["page"], c["text"], v)
                for i, (c, v) in enumerate(zip(chunks, vectors))]
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute("TRUNCATE rag_chunks")
            cur.executemany("INSERT INTO rag_chunks VALUES (%s, %s, %s, %s)", rows)

    def search(self, query_embedding, k=3):
        q = query_embedding.cpu().numpy()
        rows = self.conn.execute("""
            SELECT chunk_id, page, text, 1 - (embedding <=> %s)
            FROM rag_chunks
            ORDER BY embedding <=> %s
            LIMIT %s""", (q, q, k)).fetchall()
        
        return [{"chunk_id": i, "page": p, "text": t, "similarity": s}
                for i, p, t, s in rows]

    def load_chunks(self):
        rows = self.conn.execute(
            "SELECT page, text FROM rag_chunks ORDER BY chunk_id").fetchall()
        
        return [{"page": p, "text": t} for p, t in rows]