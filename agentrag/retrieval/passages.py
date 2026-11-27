"""Content-only retrieval payloads for the consuming application's tool response."""
from itertools import islice


def passage_payload(ranking):
    """Project live or saved ranked hits to at most five passage texts in order."""
    return {"passages": [hit["text"] for hit in islice(ranking, 5)]}


def top_five(index, question):
    """Search an initialized BM25, Contriever or Hybrid index."""
    return passage_payload(index.search(question, k=5))
