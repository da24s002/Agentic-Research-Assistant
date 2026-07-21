import os
import fitz  # PyMuPDF
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

DB_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "chroma_db")
PAPERS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "local_papers")

def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def load_pdfs():
    os.makedirs(PAPERS_DIR, exist_ok=True)
    documents = []
    
    # Iterate through all pdfs in the local_papers directory
    for filename in os.listdir(PAPERS_DIR):
        if filename.endswith(".pdf"):
            filepath = os.path.join(PAPERS_DIR, filename)
            try:
                doc = fitz.open(filepath)
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    text = page.get_text()
                    if text.strip():
                        documents.append(Document(
                            page_content=text,
                            metadata={"source": filename, "page": page_num + 1}
                        ))
                print(f"Loaded {filename}")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                
    if documents:
        print(f"Indexing {len(documents)} pages into Chroma...")
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=get_embeddings(),
            persist_directory=DB_DIR
        )
        print("Done.")
    else:
        print("No PDFs found to index.")

if __name__ == "__main__":
    load_pdfs()
