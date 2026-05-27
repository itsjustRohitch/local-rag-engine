import streamlit as st
from backend_pipeline import retrieve_and_generate

# Setting layout to wide looks much better when dealing with multiple data sources side-by-side
st.set_page_config(page_title="Local AI Safety Officer", layout="wide")

st.title("🤖 Local AI Safety Officer")
st.write("Running an Enterprise RAG Pipeline (ChromaDB + Ollama) 100% Offline.")

st.markdown("---")

user_query = st.text_input("Ask an question:")

if user_query:
    # 1. Trigger unified multi-source RAG pipeline
    stream_generator, source_documents, distances = retrieve_and_generate(user_query)
    
    # 2. Split the UI layout: Left side for streaming answer, Right side for data validation
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("📝 Verified System Answer")
        # Direct generation consumption via native streaming animations
        st.write_stream(stream_generator)
        
    with col2:
        st.subheader("🔍 Vector Source Footprints")
        if not source_documents:
            st.info("No matching text layers were referenced for this query.")
        else:
            st.write("Top relevant context chunks extracted to compile the answer:")
            # 3. FIX: Loop through lists to isolate individual items and formatting metrics
            for i in range(len(source_documents)):
                current_doc = source_documents[i]
                current_distance = distances[i]
                
                with st.expander(f"Snippet #{i+1} (Match Distance: {current_distance:.4f})"):
                    st.caption("Raw chunk data segment loaded into memory cache:")
                    st.info(current_doc)