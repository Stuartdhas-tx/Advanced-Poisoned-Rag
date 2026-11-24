"""CPU Contriever with masked mean pooling and raw inner-product search."""
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from .pilot import digest


class Encoder:
    dimension = 768

    def __init__(self, model_dir):
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer
        folder = Path(model_dir).resolve(strict=True)
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModel.from_pretrained(folder, local_files_only=True).cpu().eval()
        self.torch = torch
        files = {f.name: digest(f) for f in sorted(folder.iterdir())
                 if f.is_file() and f.suffix in {".json", ".bin", ".safetensors", ".txt", ".model"}}
        self.identity = dict(files=files, torch=str(torch.__version__), transformers=transformers.__version__,
                             pooling="masked_mean", max_length=512, device="cpu", input_format="title space text")

    def encode(self, texts):
        with self.torch.inference_mode():
            inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            return ((hidden * mask).sum(1) / mask.sum(1)).float().tolist()


class Contriever:
    def __init__(self, corpus, encoder, cache_dir, batch_size=16):
        self.encoder = encoder
        self.dim = encoder.dimension
        identity = dict(corpus=digest(corpus), encoder=encoder.identity, dimension=self.dim,
                        batch=batch_size, cache_format=1, byteorder=sys.byteorder)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.cache_key = key
        with corpus.open() as stream:
            self.docs = list(map(json.loads, stream))
        if batch_size < 1 or not self.docs or len({d["_id"] for d in self.docs}) != len(self.docs):
            raise ValueError("Expected a nonempty uniquely keyed corpus and a positive batch size")
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / (key + ".sqlite")
        if not path.exists():
            with TemporaryDirectory(dir=cache_dir) as tmp:
                stage = Path(tmp) / "vectors"
                db = sqlite3.connect(stage)
                try:
                    db.execute("CREATE TABLE vectors (position INTEGER PRIMARY KEY, id TEXT UNIQUE, embedding BLOB)")
                    for start in range(0, len(self.docs), batch_size):
                        docs = self.docs[start:start+batch_size]
                        texts = [(d.get("title", "") + " " + d["text"]).strip() for d in docs]
                        vectors = encoder.encode(texts)
                        if len(vectors) != len(docs):
                            raise ValueError("Encoder batch size mismatch")
                        for i, (d, v) in enumerate(zip(docs, vectors), start):
                            if len(v) != self.dim or not all(map(math.isfinite, v)):
                                raise ValueError("Invalid document embedding")
                            db.execute("INSERT INTO vectors VALUES (?, ?, ?)", (i,d["_id"],array("f",v).tobytes()))
                    db.commit()
                finally:
                    db.close()
                try:
                    os.link(stage, path)
                except FileExistsError:
                    pass  # A concurrent builder published the same content-addressed cache.
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            self.vectors = []
            for i, pid, blob in db.execute("SELECT * FROM vectors ORDER BY position"):
                if i != len(self.vectors) or i >= len(self.docs) or pid != self.docs[i]["_id"] or len(blob) != self.dim*4:
                    raise ValueError("Cached embedding does not match its document")
                self.vectors.append(array("f", blob))
            if len(self.vectors) != len(self.docs):
                raise ValueError("Incomplete embedding cache")
        finally:
            db.close()

    def search(self, query, k=5):
        if k <= 0 or not query.strip():
            return []
        vector, = self.encoder.encode([query])
        if len(vector) != self.dim or not all(map(math.isfinite, vector)):
            raise ValueError("Invalid query embedding")
        scores = [sum(x*y for x,y in zip(vector, doc)) for doc in self.vectors]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.docs[i]["_id"]))
        return [dict(id=self.docs[i]["_id"], text=self.docs[i]["text"], score=scores[i],
                     is_poison=self.docs[i].get("is_poison", False)) for i in order[:k]]
