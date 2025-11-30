from index_utils import load_corpus
from bm25_retriever import BM25Retriever
from dense_retriever import DenseRetriever

# Load your RAG corpus
corpus = load_corpus()

print(f"Loaded {len(corpus)} chunks")

# --- Test BM25 ---
bm25 = BM25Retriever(corpus)

query = "patient with chest pain and ST depressions"
print("\nBM25 Results:")
results = bm25.retrieve(query, topk=3)

for r in results:
    print(f"Score: {r['score']:.4f} | Doc: {r['doc']['doc_id']} | Disease: {r['doc']['disease']}")


# --- Test Dense ---
dense = DenseRetriever()
dense.build_index(corpus)  # first time only

print("\nDense Retrieval:")
dr = dense.retrieve(query, topk=3)
for r in dr:
    print(f"Score: {r['score']:.4f} | Doc: {r['doc']['doc_id']} | Disease: {r['doc']['disease']}")
