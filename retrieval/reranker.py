"""Reorder shortlisted passages with an optional local cross-encoder."""

from retrieval.fusion import RankedHit

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
BATCH_SIZE = 8


class PassageReranker:
    def __init__(self):
        from huggingface_hub import snapshot_download
        from sentence_transformers import CrossEncoder

        model_path = snapshot_download(
            MODEL_NAME,
            revision=MODEL_REVISION,
            allow_patterns=["*.json", "*.txt", "model.safetensors"],
        )
        self.model = CrossEncoder(model_path, device="cpu", max_length=512)

    def rank(self, question, candidates, text_by_id) -> list[RankedHit]:
        if not candidates:
            return []
        pairs = [(question, text_by_id[hit.chunk_id]) for hit in candidates]
        scores = self.model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)
        ranked = sorted(zip(candidates, scores), key=lambda pair: -float(pair[1]))
        return [
            RankedHit(hit.chunk_id, hit.doc_id, hit.page, float(score))
            for hit, score in ranked
        ]
