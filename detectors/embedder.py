"""Text -> vector. The official repo uses sentence-transformers/all-MiniLM-L6-v2 (384-d).
Note: that model truncates its input at 256 word pieces, so very long replies are cut (same as the repo)."""
import hashlib
import numpy as np


class SentenceTransformerEmbedder:
    def __init__(self, name="sentence-transformers/all-MiniLM-L6-v2", device=None, batch_size=64):
        from sentence_transformers import SentenceTransformer       # lazy: only needed for real runs
        self.model = SentenceTransformer(name, device=device)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()
        self.batch_size, self.cache = batch_size, {}

    def embed(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            vecs = self.model.encode(missing, batch_size=self.batch_size, show_progress_bar=False)
            for t, v in zip(missing, vecs):
                self.cache[t] = np.asarray(v, dtype=np.float32)
        return np.stack([self.cache[t] for t in texts])


class HashEmbedder:
    """Deterministic random vector per distinct string. For tests only (carries no meaning)."""
    def __init__(self, dim=384):
        self.dim = dim

    def embed(self, texts):
        out = []
        for t in texts:
            seed = int(hashlib.md5(t.encode()).hexdigest()[:8], 16)
            out.append(np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32))
        return np.stack(out)
