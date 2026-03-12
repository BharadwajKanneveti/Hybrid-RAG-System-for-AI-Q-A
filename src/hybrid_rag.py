class HybridRAGSystem:

    def __init__(self, vectorstore, bm25_retriever, reranker, llm):

        self.vectorstore = vectorstore
        self.bm25_retriever = bm25_retriever
        self.reranker = reranker
        self.llm = llm

    def retrieve_hybrid(self, query, k_vector=10, k_bm25=10):

        vector_docs = self.vectorstore.similarity_search(query, k=k_vector)

        bm25_results = self.bm25_retriever.search(query, k=k_bm25)
        bm25_docs = [doc for doc, _ in bm25_results]

        seen = set()
        combined = []

        for doc in vector_docs + bm25_docs:

            h = hash(doc.page_content)

            if h not in seen:
                seen.add(h)
                combined.append(doc)

        return combined

    def query(self, question, k_retrieve=10, k_rerank=3):

        print("Step 1: Hybrid retrieval")

        retrieved = self.retrieve_hybrid(question, k_retrieve, k_retrieve)

        print("Retrieved", len(retrieved), "docs")

        print("Step 2: Reranking")

        reranked = self.reranker.rerank(question, retrieved, k_rerank)

        final_docs = [doc for doc, _ in reranked]

        print("Step 3: Generating answer")

        context = "\n\n".join([doc.page_content for doc in final_docs])

        prompt = f"""
Use the context to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""

        answer = self.llm.invoke(prompt)

        return {
            "answer": answer,
            "source_documents": final_docs,
            "scores": [score for _, score in reranked]
        }