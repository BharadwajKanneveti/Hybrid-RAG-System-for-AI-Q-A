from langchain_core.documents import Document

def load_documents():

    documents = [
        Document(
            page_content="""
Large Language Models (LLMs) are AI systems trained on massive amounts
of text data. They rely on transformer architectures using self-attention
mechanisms to understand relationships between words.

Models such as GPT-4, Claude, and LLaMA contain billions of parameters
and can perform tasks such as translation, summarization and question answering.
""",
            metadata={"source": "ai_intro", "topic": "llms"}
        ),
        Document(
            page_content="""
Retrieval Augmented Generation (RAG) combines information retrieval
with large language models. Instead of relying only on the model's
training data, the system retrieves relevant documents and feeds
them into the model as context.
""",
            metadata={"source": "rag_intro", "topic": "rag"}
        )
    ]

    return documents