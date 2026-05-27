# 📚 Local Book & Document Insight Engine

A production-ready, completely offline Retrieval-Augmented Generation (RAG) pipeline designed to extract, index, and synthesize information from large unstructured text documents using high-dimensional semantic search.

## 🛠️ System Architecture & Mechanics

- **Semantic Search Vector Layer:** Powered by `ChromaDB` (Persistent Storage) utilizing localized vector embeddings to execute high-dimensional distance math queries.
- **Dynamic Context Chunking:** Custom sliding-window paragraph text splitter preventing text boundaries from context loss.
- **Local Model Synchronization:** Communicates with an offline `Ollama` instance running `Gemma 3:4b` using explicit streaming payload chunks.
- **Frontend Dashboard:** Built via `Streamlit` utilizing stateful token generators (`st.write_stream`) to render response elements in real time.

## 🚀 Future Roadmap Commit Targets
- [x] Phase 1: Local In-Memory Vector Baseline Math Validation
- [x] Phase 2: Structural Backend & UI Architectural Separation 
- [x] Phase 3: Text Streaming Generator Integration
- [ ] Phase 4: Native Page-by-Page PDF Extractors & Text-cleaning Preprocessors
- [ ] Phase 5: Dynamic Drag-and-Drop Web File Uploader