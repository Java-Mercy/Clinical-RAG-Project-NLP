import numpy as np
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi
from retrieval.query_utils import normalize_query

class BM25Retriever:
    def __init__(self, corpus, text_key="text"):
        self.corpus = corpus
        self.text_key = text_key

        # Tokenize corpus
        self.tokenized_docs = [
            word_tokenize(doc[text_key].lower()) for doc in corpus
        ]

        self.bm25 = BM25Okapi(self.tokenized_docs)

    def retrieve(self, query: str, topk: int = 5):
        query = normalize_query(query)
        tokens = word_tokenize(query)
        scores = self.bm25.get_scores(tokens)

        idxs = np.argsort(scores)[::-1][:topk]

        return [
            {
                "doc": self.corpus[i],
                "score": float(scores[i])
            }
            for i in idxs
        ]
