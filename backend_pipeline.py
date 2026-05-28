import json
import chromadb
import ollama  # <-- Native SDK interface
import hashlib
from pypdf import PdfReader

DB_PATH = "./chroma_persistent_db"
chroma_client = chromadb.PersistentClient(path=DB_PATH)

def advanced_paragraph_splitter(text, max_words=80, overlap_words=15):
    """Slices raw text into lighter, optimized semantic context windows."""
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

def extract_and_clean_pdf(uploaded_file, progress_bar):
    """Reads in-memory PDF stream and feeds real-time UI loading progress states."""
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
    """Generates collection hashes to dynamic session isolate uploaded document instances."""
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.md5(file_bytes).hexdigest()
    collection_name = f"pdf_session_{file_hash}"
    
    collection = chroma_client.get_or_create_collection(name=collection_name)
    
    if collection.count() > 0:
        progress_bar.progress(1.0, text="🚀 Pre-existing file signature verified! Loaded instantly from cache.")
        return collection_name

    progress_bar.progress(0.1, text="Analyzing document binary tracking tracks...")
    raw_text = extract_and_clean_pdf(uploaded_file, progress_bar)
    
    progress_bar.progress(0.8, text="Calculating sentence boundaries and paragraph distributions...")
    chunks = advanced_paragraph_splitter(raw_text)
    
    ids = [f"chunk_{file_hash}_{i}" for i in range(len(chunks))]
    
    progress_bar.progress(0.9, text="Generating embedding math matrices and saving vectors to disk...")
    collection.add(ids=ids, documents=chunks)
    
    progress_bar.progress(1.0, text="🚀 Ingestion complete! Knowledge collection successfully initialized.")
    return collection_name

def rewrite_query_with_history(user_query, chat_history):
    """Evaluates short-term chat context to resolve pronouns before vector database execution."""
    if not chat_history:
        return user_query

    history_str = ""
    for turn in chat_history[-3:]:
        history_str += f"User: {turn['question']}\nAssistant: {turn['answer']}\n"

    system_prompt = (
        "You are an AI query-refining assistant. Look at the conversation history and the new user question. "
        "Your sole job is to return a standalone search query that captures the user's intent, resolving any "
        "pronouns or shorthand (like 'it', 'this', 'that', 'why?').\n\n"
        "CRITICAL RULE: Respond ONLY with the rewritten search query string. Do not add introductions or explanations.\n\n"
        f"Conversation History:\n{history_str}"
    )
    
    try:
        # SDK non-streaming call for instantaneous query modification
        response = ollama.generate(
            model='gemma3:4b',
            prompt=f"{system_prompt}\n\nNew Question: {user_query}",
            stream=False
        )
        rewritten = response.get('response', user_query).strip()
        return rewritten.replace('"', '').replace("'", "")
    except Exception:
        return user_query

def query_local_llm(prompt, combined_context):
    """Streams structured evaluation frames natively, eliminating cross-context confusion errors."""
    system_prompt = (
        "You are an expert technical QA agent extracting exact definitions from a statistical learning textbook.\n\n"
        "CRITICAL EXECUTION RULES:\n"
        "1. Answer the question using ONLY the factual statements provided in the textbook snippets below.\n"
        "2. If the text compares two different concepts (e.g., supervised vs unsupervised), do not mix their properties or definitions together.\n"
        "3. Present your answer using clean Markdown headers (###), bold text, and bullet points for high readability.\n"
        "4. Avoid copy-pasting massive blocks word-for-word. Summarize the target fact directly.\n"
        "5. If the context snippets do not contain explicit data to address the user query, state: 'The provided document fragments do not contain this specific information.'\n\n"
        f"Textbook Reference Snippets:\n{combined_context}"
    )
    
    try:
        response_stream = ollama.generate(
            model='gemma3:4b',
            prompt=f"{system_prompt}\n\nUser Question: {prompt}",
            stream=True
        )
        for chunk in response_stream:
            token = chunk.get('response', '')
            if token:
                yield token
    except Exception as e:
        yield f"⚠️ Local Engine Error: {str(e)}"

def retrieve_and_generate(user_query, target_collection_name, chat_history=None):
    """Executes optimized retrieval mapping against conversational session tokens."""
    if chat_history is None:
        chat_history = []
        
    optimized_search_query = rewrite_query_with_history(user_query, chat_history)
    collection = chroma_client.get_collection(name=target_collection_name)
    results = collection.query(query_texts=[optimized_search_query], n_results=2)
    
    if results['documents'] and results['documents'][0]:
        matched_docs_list = results['documents'][0]
        distances_list = results['distances'][0]
        
        if distances_list[0] > 1.45:
            def generic_msg(): yield "The context required to answer this query cannot be found."
            return generic_msg(), [], [], optimized_search_query
            
        combined_context = ""
        for idx, doc in enumerate(matched_docs_list):
            combined_context += f"--- Textbook Snippet #{idx+1} ---\n{doc}\n\n"
            
        llm_stream = query_local_llm(user_query, combined_context)
        return llm_stream, matched_docs_list, distances_list, optimized_search_query
        
    def empty_msg(): yield "No matching index document structure found."
    return empty_msg(), [], [], optimized_search_query