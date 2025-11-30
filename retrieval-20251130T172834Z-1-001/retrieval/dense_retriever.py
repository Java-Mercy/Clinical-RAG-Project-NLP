import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from retrieval.query_utils import normalize_query

class DenseRetriever:
    def __init__(self, model_name="all-mpnet-base-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.corpus = None

    def build_index(self, corpus, save_dir="preprocessed_data"):
        texts = [doc["text"] for doc in corpus]
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

        # Normalize for cosine similarity search
        faiss.normalize_L2(embeddings)

        d = embeddings.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(embeddings)

        # Store
        faiss.write_index(index, f"{save_dir}/dense_faiss.bin")
        np.save(f"{save_dir}/dense_embeddings.npy", embeddings)
        pickle.dump(corpus, open(f"{save_dir}/dense_metadata.pkl", "wb"))

        self.index = index
        self.corpus = corpus

    def load_index(self, save_dir="preprocessed_data"):
        self.index = faiss.read_index(f"{save_dir}/dense_faiss.bin")
        self.embeddings = np.load(f"{save_dir}/dense_embeddings.npy")
        self.corpus = pickle.load(open(f"{save_dir}/dense_metadata.pkl", "rb"))

    def retrieve(self, query, topk=5):
        query = normalize_query(query)
        q_emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)

        scores, idxs = self.index.search(q_emb, topk)

        results = []
        for score, idx in zip(scores[0], idxs[0]):
            doc = self.corpus[int(idx)]
            results.append({
                "doc": doc,
                "score": float(score)
            })
        return results
