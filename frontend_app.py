import streamlit as st
from backend_pipeline import process_and_index_uploaded_pdf, retrieve_and_generate

st.set_page_config(page_title="Conversational Local AI Engine", layout="wide")

st.title("💬 Conversational Local Document Intelligence Agent")
st.write("Multi-Tenant Session Isolated Chat RAG Engine running completely offline.")

st.markdown("---")

# Initialize persistent tracking arrays within memory session containers
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

uploaded_file = st.file_uploader("Drag and drop your textbook or manual PDF here:", type=["pdf"])

if uploaded_file is not None:
    progress_status_container = st.empty()
    progress_bar = progress_status_container.progress(0.0, text="Checking document extraction tracks...")
    
    active_collection_id = process_and_index_uploaded_pdf(uploaded_file, progress_bar)
    
    st.success(f"📁 Conversational Workspace Active: **{uploaded_file.name}**")
    st.markdown("---")
    
    # Create side-by-side view layout split configurations
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("💬 Chat Interface Workspace")
        
        # Render historical chat logs out into native UI message boxes
        for interaction in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(interaction["question"])
            with st.chat_message("assistant"):
                st.write(interaction["answer"])
                
        # Handle live input parsing strings
        if user_query := st.chat_input("Ask a follow-up question regarding the document content:"):
            
            # Display user message instantly
            with st.chat_message("user"):
                st.write(user_query)
                
            # Trigger our upgraded multi-context retrieval pipeline step
            stream_generator, source_documents, distances, optimized_query = retrieve_and_generate(
                user_query, active_collection_id, st.session_state.chat_history
            )
            
            # Display assistant streaming box
            with st.chat_message("assistant"):
                # Engineering feature showcase: Print out what the query rewriter changed behind the scenes!
                if optimized_query != user_query:
                    st.caption(f"🔄 *Context Query Rewriter Optimized Search Keywords to:* `{optimized_query}`")
                
                # Consume token generators natively
                full_ai_response = st.write_stream(stream_generator)
                
            # Log exchange transaction metrics into history cache states
            st.session_state.chat_history.append({
                "question": user_query,
                "answer": full_ai_response
            })
            
            # Rerun page state vectors to update historical logging graphics smoothly
            st.rerun()
            
    with col2:
        st.subheader("🔍 Context Diagnostic Center")
        st.write("Active source nodes referenced to build the latest response vector tracking blocks:")
        
        # Keep diagnostic console pointing safely at last pulled document data metrics
        if "chat_history" in st.session_state and len(st.session_state.chat_history) > 0:
            st.info("💡 Review the left console screen panel interface to monitor real-time message stream tracking.")
        else:
            st.caption("Awaiting query baseline initialization sequences to monitor vector layouts.")
            
else:
    # Clear history states if file is cleared to prevent cross-contamination errors
    st.session_state.chat_history = []
    st.info("💡 Drop a PDF textbook inside the upload box container above to mount your context mapping memory framework.")