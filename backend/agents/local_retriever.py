import os
from langchain_chroma import Chroma
from tools.pdf_loader import get_embeddings, DB_DIR

class LocalRetrieverAgent:
    def __init__(self):
        # Only initialize if the DB exists, otherwise it will be empty
        if os.path.exists(DB_DIR):
            self.vectorstore = Chroma(
                persist_directory=DB_DIR, 
                embedding_function=get_embeddings()
            )
            self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
        else:
            self.vectorstore = None
            self.retriever = None

    def retrieve(self, query: str) -> list[str]:
        if not query or not self.retriever:
            return []
        try:
            docs = self.retriever.invoke(query)
            return [f"[LOCAL: {doc.metadata.get('source', 'Unknown')} (pg {doc.metadata.get('page', '?')})] {doc.page_content}" for doc in docs]
        except Exception as e:
            print(f"Local Search Error: {e}")
            return []
