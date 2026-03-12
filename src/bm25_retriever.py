import numpy as np
from rank_bm25 import BM25Okapi

class BM25Retriever:

    def __init__(self, documents):

        self.documents = documents

        self.tokenized_docs = [
            doc.page_content.lower().split()
            for doc in documents
        ]

        self.bm25 = BM25Okapi(self.tokenized_docs)

        print(f"BM25 index created with {len(documents)} docs")

    def search(self, query, k=3):

        tokenized_query = query.lower().split()

        scores = self.bm25.get_scores(tokenized_query)

        top_idx = np.argsort(scores)[::-1][:k]

        return [(self.documents[i], scores[i]) for i in top_idx]