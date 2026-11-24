"""Reciprocal rank fusion of the first 100 results from each index."""
class Hybrid:
    def __init__(self, sparse, dense, constant=60):
        if constant <= 0:
            raise ValueError("RRF constant must be positive")
        self.retrievers = (sparse, dense)
        self.constant = constant

    def search(self, query, k=5):
        if k <= 0:
            return []
        fused = {}
        for index in self.retrievers:
            for rank, doc in enumerate(index.search(query, 100), 1):
                pid = doc["id"]
                if pid not in fused:
                    fused[pid] = dict(doc, score=0.0)
                fused[pid]["score"] += 1 / (self.constant + rank)
        return sorted(fused.values(), key=lambda d: (-d["score"], d["id"]))[:k]
