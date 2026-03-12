from src.data import load_documents
from src.chunking import create_chunks
from src.embeddings import load_embeddings
from src.vector_store import create_vectorstore
from src.bm25_retriever import BM25Retriever
from src.reranker import Reranker
from src.llm_pipeline import load_llm
from src.hybrid_rag import HybridRAGSystem

docs = load_documents()

chunks = create_chunks(docs)

embeddings = load_embeddings()

vectorstore = create_vectorstore(chunks, embeddings)

bm25 = BM25Retriever(chunks)

reranker = Reranker()

llm = load_llm()

rag = HybridRAGSystem(vectorstore, bm25, reranker, llm)

result = rag.query("What is RAG and why is it useful?")

print("\nANSWER:\n")
print(result["answer"])