import os
import sys
import subprocess
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

DB_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "chroma_db")
PAPERS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "local_papers")
MARKER_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "marker_output")

def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def run_marker_on_pdf(pdf_filepath, output_dir):
    """Runs marker_single CLI to convert PDF to Markdown."""
    marker_bin = os.path.join(os.path.dirname(sys.executable), "marker_single")
    cmd = [
        marker_bin, 
        pdf_filepath, 
        "--output_dir", output_dir
    ]
    print(f"Running marker command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise Exception(f"Marker failed:\n{result.stderr}\n{result.stdout}")

def load_pdfs():
    os.makedirs(PAPERS_DIR, exist_ok=True)
    os.makedirs(MARKER_OUTPUT_DIR, exist_ok=True)
    
    print("Checking existing vector database...")
    db = Chroma(persist_directory=DB_DIR, embedding_function=get_embeddings())
    existing_data = db.get(include=["metadatas"])
    existing_sources = set(metadata.get("source") for metadata in existing_data["metadatas"] if metadata and "source" in metadata)
    
    # Headers to split on
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    
    documents = []
    
    for filename in os.listdir(PAPERS_DIR):
        if filename.endswith(".pdf"):
            if filename in existing_sources:
                print(f"Skipping {filename} (already indexed)")
                continue
                
            filepath = os.path.join(PAPERS_DIR, filename)
            basename = os.path.splitext(filename)[0]
            
            try:
                print(f"Converting {filename} to Markdown using Marker...")
                run_marker_on_pdf(filepath, MARKER_OUTPUT_DIR)
                
                # Check for output markdown file
                md_file_path = os.path.join(MARKER_OUTPUT_DIR, basename, f"{basename}.md")
                md_file_path_fallback = os.path.join(MARKER_OUTPUT_DIR, f"{basename}.md")
                
                if os.path.exists(md_file_path):
                    target_md = md_file_path
                elif os.path.exists(md_file_path_fallback):
                    target_md = md_file_path_fallback
                else:
                    raise FileNotFoundError(f"Markdown output not found for {filename}")
                
                with open(target_md, "r", encoding="utf-8") as f:
                    full_text = f.read()
                    
                # Split the markdown text by headers
                splits = markdown_splitter.split_text(full_text)
                
                # Add source metadata to each split
                for split in splits:
                    split.metadata["source"] = filename
                    documents.append(split)
                    
                print(f"Successfully chunked {filename} into {len(splits)} chunks.")
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                
    if documents:
        print(f"Indexing {len(documents)} new Markdown chunks into Chroma...")
        db.add_documents(documents)
        print("Done.")
    else:
        print("No new PDFs found to index.")

if __name__ == "__main__":
    load_pdfs()
