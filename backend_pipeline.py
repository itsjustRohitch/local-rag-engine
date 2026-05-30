import os
import json
import time
import hashlib
import chromadb
import ollama
import re
from pypdf import PdfReader

DB_PATH = "./chroma_persistent_db"
chroma_client = chromadb.PersistentClient(path=DB_PATH)
collection_name_global = "large_document_knowledge"

def advanced_paragraph_splitter(text, max_words=128, overlap_words=30):
    """
    Sentence-boundary window chunker. Slices raw text by semantic boundaries 
    to preserve contextual cohesion across structural gaps.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_word_count = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        words = sentence.split()

        if current_word_count + len(words) > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = current_chunk[-overlap_words:] if len(current_chunk) > overlap_words else current_chunk
            current_word_count = sum(len(w.split()) for w in current_chunk)
            
        current_chunk.extend(words)
        current_word_count += len(words)
        
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

def extract_and_clean_pdf(uploaded_file, progress_bar):
    """Parses binary page objects from file stream and strips margin line wraps."""
    reader = PdfReader(uploaded_file)
    total_pages = len(reader.pages)
    full_text = ""
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            lines = page_text.split("\n")
            cleaned_lines = [line.strip() + " " if line.strip() != "" else "\n\n" for line in lines]
            full_text += "".join(cleaned_lines) + "\n\n"
        progress_bar.progress((page_num + 1) / total_pages, text=f"Mining page {page_num + 1} of {total_pages}...")
    return full_text

def process_and_index_uploaded_pdf(uploaded_file, progress_bar):
    """Generates unique collection hashes to cleanly isolate concurrent document sessions."""
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.md5(file_bytes).hexdigest()
    collection_name = f"pdf_session_{file_hash}"
    
    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}  # Optimizes high-dimensional angular matching
    )
    
    if collection.count() > 0:
        progress_bar.progress(1.0, text="🚀 Pre-existing file signature verified! Loaded instantly from cache.")
        return collection_name

    progress_bar.progress(0.1, text="Analyzing document binary tracking tracks...")
    raw_text = extract_and_clean_pdf(uploaded_file, progress_bar)
    
    progress_bar.progress(0.8, text="Running Sentence-Boundary Compression Splitter...")
    chunks = advanced_paragraph_splitter(raw_text)
    
    ids = [f"chunk_{file_hash}_{i}" for i in range(len(chunks))]
    
    progress_bar.progress(0.9, text="Syncing Cosine Vector matrices to disk...")
    collection.add(ids=ids, documents=chunks)
    
    progress_bar.progress(1.0, text="🚀 Ingestion complete!")
    return collection_name

def estimate_tokens(text: str) -> int:
    """Mathematical string-length token density heuristic estimator."""
    return max(1, int(len(text) / 4))

def compute_lexical_rerank_score(query: str, document_chunk: str) -> float:
    """
    Stage 2 Reranker: Analyzes vocabulary term intersection density.
    Prioritizes text blocks with concentrated keyphrase alignment matches.
    """
    query_words = set(re.sub(r'[^\w\s]', '', query.lower()).split())
    doc_words = set(re.sub(r'[^\w\s]', '', document_chunk.lower()).split())
    
    if not query_words:
        return 0.0
        
    intersection = query_words.intersection(doc_words)
    union = query_words.union(doc_words)
    return float(len(intersection) / len(union)) if union else 0.0

def rewrite_query_with_history(user_query, chat_history):
    """
    Passthrough configuration. Bypasses blocking LLM generation loops 
    to drastically slash processing latency and reduce hardware thermal load.
    """
    return user_query

def observable_retrieve_and_generate(user_query, target_collection_name, chat_history=None):
    """
    Low-Latency Single-Inference RAG Pipeline.
    Combines broad recall lookup, lexical text intersection re-ranking, 
    and strict memory constraints to achieve optimal local performance.
    """
    if chat_history is None:
        chat_history = []

    telemetry = {
        "timings": {"vector_search": 0.0, "reranking": 0.0, "llm_inference": 0.0, "total": 0.0},
        "tokens": {"context_tokens": 0.0, "prompt_tokens": 0.0, "output_tokens": 0.0},
        "query_details": {"raw_query": user_query, "optimized_query": user_query},
        "retrieved_nodes": []
    }
    
    start_total = time.perf_counter()
    
    # Direct query pass-through to eliminate latency overhead
    optimized_query = rewrite_query_with_history(user_query, chat_history)
    
    # === STAGE 1: HIGH-EFFICIENCY VECTOR RETRIEVAL ===
    start_search = time.perf_counter()
    collection = chroma_client.get_collection(name=target_collection_name)
    
    # Fetch top 5 chunks to maintain wide structural context coverage
    results = collection.query(query_texts=[optimized_query], n_results=5)
    telemetry["timings"]["vector_search"] = time.perf_counter() - start_search
    
    if not results['documents'] or not results['documents'][0]:
        telemetry["timings"]["total"] = time.perf_counter() - start_total
        return "No data found.", telemetry

    raw_docs = results['documents'][0]
    raw_distances = results['distances'][0]
    
    # === STAGE 2: IN-MEMORY LEXICAL RERANKING ===
    start_rerank = time.perf_counter()
    scored_nodes = []
    for idx, doc in enumerate(raw_docs):
        rerank_score = compute_lexical_rerank_score(optimized_query, doc)
        scored_nodes.append({
            "content": doc,
            "vector_distance": float(raw_distances[idx]),
            "rerank_score": rerank_score,
            "original_rank": idx + 1
        })
    
    # Sort nodes in descending order based on explicit word intersection density
    scored_nodes.sort(key=lambda x: x["rerank_score"], reverse=True)
    telemetry["timings"]["reranking"] = time.perf_counter() - start_rerank
    
    # === STAGE 3: CONTEXT SELECTION FILTER ===
    # Keep only the top 2 highest scoring text blocks, stripping away the remaining 3
    final_retained_nodes = scored_nodes[:2]
    
    combined_context = ""
    for rank_idx, node in enumerate(final_retained_nodes):
        # Relaxed Cosine metric cutoff constraint
        if node["vector_distance"] <= 1.15:
            combined_context += f"--- Context Snippet #{rank_idx+1} (Original Vector Rank: #{node['original_rank']}) ---\n{node['content']}\n\n"
        
        telemetry["retrieved_nodes"].append({
            "rank": rank_idx + 1,
            "content": node["content"],
            "score": node["vector_distance"],
            "rerank_score": node["rerank_score"],
            "estimated_tokens": estimate_tokens(node["content"])
        })

    # High-precision system instruction block
    system_prompt = (
        "You are an expert technical tutor explaining concepts from a statistical learning textbook.\n\n"
        "INSTRUCTIONS:\n"
        "1. Answer the user's question by thoroughly explaining the concepts found in the reference snippets below.\n"
        "2. Do not copy-paste raw text word-for-word, and do not provide lazy, single-sentence answers.\n"
        "3. Synthesize the provided facts into a clear, multi-sentence paragraph or a small bulleted breakdown.\n"
        "4. If the reference snippets do not contain enough information to fully address the query, answer using what is available and say: '[Note: Local context limits deeper elaboration].'\n\n"
        f"Verified Textbook Reference Snippets:\n{combined_context}"
    )
    full_prompt_payload = f"{system_prompt}\n\nUser Question: {optimized_query}"
    
    telemetry["tokens"]["context_tokens"] = estimate_tokens(combined_context)
    telemetry["tokens"]["prompt_tokens"] = estimate_tokens(full_prompt_payload)
    
    def generation_stream_wrapper():
        start_llm = time.perf_counter()
        generated_text_accumulator = ""
        
        try:
            # Native SDK Streaming loop utilizing the 1024 token memory limit
            response_stream = ollama.generate(
                model='gemma3:4b',
                prompt=full_prompt_payload,  
                stream=True,
                options={"num_ctx": 1024} 
            )
            for chunk in response_stream:
                token = chunk.get('response', '')
                if token:
                    generated_text_accumulator += token
                    yield token
        except Exception as e:
            yield f"⚠️ Local Engine Error: {str(e)}"
            
        telemetry["timings"]["llm_inference"] = time.perf_counter() - start_llm
        telemetry["tokens"]["output_tokens"] = estimate_tokens(generated_text_accumulator)
        telemetry["timings"]["total"] = time.perf_counter() - start_total
        
        import streamlit as st
        st.session_state["latest_telemetry"] = telemetry

    return generation_stream_wrapper(), telemetry