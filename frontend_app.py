import streamlit as st
from backend_pipeline import retrieve_and_generate 

st.set_page_config(page_title="Local AI Safety Officer", layout="centered")
st.title("🤖 Local AI Safety Officer")
st.write("Running a complete RAG Pipeline (ChromaDB + Ollama) 100% Offline.")

st.markdown("---")

user_query = st.text_input("Ask an operational hazard question:")

if user_query:
    with st.spinner("Retrieving facts and generating local response..."):
        stream_generator, source_context, distance = retrieve_and_generate(user_query)
        
    # Display the final AI response
    st.subheader("Verified System Answer")
    st.write_stream(stream_generator)
    
    # Expandable reference container for clean UI design and verification
    with st.expander("🔎 View Source Document & Distance Coordinates"):
        st.caption(f"Mathematical Database Vector Distance: {distance:.4f}")
        st.info(source_context)