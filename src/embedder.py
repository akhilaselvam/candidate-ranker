from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
import pickle

MODEL_NAME = 'all-MiniLM-L6-v2'
_model = None


def get_model():
    global _model
    if _model is None:
        print("  Loading embedding model (first time takes 1-2 mins)...")
        _model = SentenceTransformer(MODEL_NAME)
        print("  Model loaded!")
    return _model


def embed_texts(texts: list, cache_path: str = None) -> np.ndarray:
    if cache_path and os.path.exists(cache_path):
        print("  Loading cached embeddings...")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    model = get_model()
    print(f"  Embedding {len(texts)} texts...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,
        convert_to_numpy=True
    )

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(embeddings, f)
        print("  Embeddings cached.")

    return embeddings


def compute_similarity_scores(jd_embedding: np.ndarray,
                               candidate_embeddings: np.ndarray) -> np.ndarray:
    jd_vec = jd_embedding.reshape(1, -1)
    scores = cosine_similarity(jd_vec, candidate_embeddings)[0]
    return scores


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    min_s = scores.min()
    max_s = scores.max()
    if max_s == min_s:
        return np.ones(len(scores)) * 50.0
    return ((scores - min_s) / (max_s - min_s)) * 100