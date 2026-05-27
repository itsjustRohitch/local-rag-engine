import os
import json
import chromadb
import requests
from pypdf import PdfReader  

DB_PATH = "./chroma_persistent_db"
chroma_client = chromadb.PersistentClient(path=DB_PATH)
collection = chroma_client.get_or_create_collection(name="large_document_knowledge")

def advanced_paragraph_splitter(text, max_words=150, overlap_words=30):
    """Production-grade text splitter handling sliding window control."""
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = []
    current_word_count = 0
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        para_words = para.split()
        if current_word_count + len(para_words) > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            flat_words = " ".join(current_chunk).split()
            current_chunk = flat_words[-overlap_words:] if len(flat_words) > overlap_words else flat_words
            current_word_count = len(current_chunk)
            
        current_chunk.extend(para_words)
        current_word_count += len(para_words)
        
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    return chunks

def extract_and_clean_pdf(file_path):
    """
    Reads a PDF page-by-page, extracts raw text, fixes broken formatting 
    lines caused by margin boundaries, and structures it cleanly.
    """
    reader = PdfReader(file_path)
    full_text = ""
    
    print(f"Parsing {len(reader.pages)} pages from target asset...")
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            # Step 1: Replace hard text layout line wraps with clean spaces
            # But preserve double newlines if they are actual paragraph breaks
            lines = page_text.split("\n")
            cleaned_lines = []
            for line in lines:
                if line.strip() == "":
                    cleaned_lines.append("\n\n")  # Keep paragraph structural gaps
                else:
                    cleaned_lines.append(line.strip() + " ")
            
            full_text += "".join(cleaned_lines) + "\n\n"
            
    return full_text

def initialize_database():
    """Ingests, parses, chunks, and indexes a local PDF document asset into vectors."""
    file_path = "knowledge_source.pdf" 
    
    if not os.path.exists(file_path):
        print(f"Error: {file_path} missing from project directory. Drop your PDF here first.")
        return

    print("Executing native PDF page text layer mining...")
    raw_text = extract_and_clean_pdf(file_path)

    print("Executing dynamic sentence-boundary paragraph chunking...")
    chunks = advanced_paragraph_splitter(raw_text, max_words=120, overlap_words=25)
    
    if not chunks:
        print("No readable text tracks extracted from PDF format container.")
        return

    ids = [f"pdf_chunk_{i}" for i in range(len(chunks))]
    
    print(f"Syncing {len(chunks)} structural context vectors to ChromaDB...")
    try:
        chroma_client.delete_collection(name="large_document_knowledge")
        global collection
        collection = chroma_client.create_collection(name="large_document_knowledge")
    except Exception:
        pass

    collection.add(ids=ids, documents=chunks)
    print("🚀 Local PDF asset completely vector indexed and saved to disk!")

def query_local_llm(prompt, combined_context):
    """Streams data from local Gemma with high-performance tutoring instructions."""
    url = "http://localhost:11434/api/generate"
    
    # REFINED PROMPT: Command the model to act like a teacher, not a text index copier
    system_prompt = (
        "You are an interactive, brilliant AI learning assistant. Your task is to explain complex topics "
        "to a student. Use the provided book snippets as your foundational source of absolute truth.\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "1. DO NOT copy-paste long paragraphs from the context word-for-word.\n"
        "2. Break down the formulas and concepts in simple, easy-to-understand student language.\n"
        "3. Use bullet points and clean structure to make the explanation snappy.\n"
        "4. If the context does not contain the answer, tell the student cleanly.\n\n"
        f"Verified Reference Textbook Material:\n{combined_context}"
    )
    
    payload = {
        "model": "gemma3:4b", 
        "prompt": f"{system_prompt}\n\nStudent Question: {prompt}",
        "stream": True
    }
    try:
        # OPTIMIZATION: Bumped timeout to 120 seconds to completely bypass the ReadTimeout error
        response = requests.post(url, json=payload, stream=True, timeout=120)
        
        if response.status_code != 200:
            yield f"Ollama Server Error {response.status_code}"
            return
            
        for line in response.iter_lines():
            if line:
                try:
                    line_json = json.loads(line.decode('utf-8'))
                    token = line_json.get("response", "")
                    if token:
                        yield token
                except json.JSONDecodeError:
                    continue
    except requests.exceptions.Timeout:
        yield "⚠️ Local hardware processing limit reached. Try lowering chunk size parameters or freeing up RAM/GPU memory."
    except Exception as e:
        yield f"API Connection Error: {str(e)}"

def retrieve_and_generate(user_query):
    """Queries for the top 2 contextual pieces to give the LLM lightweight ingestion payloads."""
    # OPTIMIZATION: Change to n_results=2 to reduce the massive prompt ingestion size
    results = collection.query(query_texts=[user_query], n_results=2)
    
    if results['documents'] and results['documents'][0]:
        matched_docs_list = results['documents'][0]
        distances_list = results['distances'][0]
        
        if distances_list[0] > 1.45:
            def generic_msg(): yield "The context required to answer this query cannot be found in the loaded document database."
            return generic_msg(), [], []
            
        combined_context = ""
        for idx, doc in enumerate(matched_docs_list):
            combined_context += f"--- Textbook Snippet #{idx+1} ---\n{doc}\n\n"
            
        llm_stream = query_local_llm(user_query, combined_context)
        return llm_stream, matched_docs_list, distances_list
        
    def empty_msg(): yield "No matching index document structure found."
    return empty_msg(), [], []

if __name__ == "__main__":
    initialize_database()