import json

def load_corpus(path="preprocessed_data/rag_corpus.json"):
    with open(path, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    return corpus
