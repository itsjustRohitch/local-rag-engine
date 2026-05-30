import streamlit as st
from backend_pipeline import process_and_index_uploaded_pdf, observable_retrieve_and_generate

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="RAG Systems Diagnostic Console",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- GLOBAL STYLING ----------------
st.markdown("""
<style>

/* ---------- MAIN APP ---------- */
.stApp {
    background: linear-gradient(135deg, #0b1020 0%, #111827 45%, #0f172a 100%);
    color: #f3f4f6;
}

/* ---------- REMOVE DEFAULT PADDING ---------- */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* ---------- HEADINGS ---------- */
.main-title {
    font-size: 2.6rem;
    font-weight: 800;
    color: white;
    letter-spacing: -1px;
    margin-bottom: 0.2rem;
}

.sub-title {
    color: #9ca3af;
    font-size: 1rem;
    margin-bottom: 1.5rem;
}

/* ---------- GLASS CARDS ---------- */
.glass-card {
    background: rgba(17, 24, 39, 0.72);
    border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(14px);
    border-radius: 18px;
    padding: 1.2rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
    margin-bottom: 1rem;
}

/* ---------- CHAT ---------- */
.stChatMessage {
    background: rgba(255,255,255,0.03);
    border-radius: 14px;
    padding: 0.6rem;
    border: 1px solid rgba(255,255,255,0.05);
}

/* ---------- INPUT ---------- */
.stChatInputContainer {
    background: rgba(17,24,39,0.9);
    border-top: 1px solid rgba(255,255,255,0.06);
}

/* ---------- METRICS ---------- */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.05);
    padding: 0.8rem;
    border-radius: 14px;
}

/* ---------- EXPANDERS ---------- */
.streamlit-expanderHeader {
    background: rgba(255,255,255,0.03);
    border-radius: 12px;
}

/* ---------- FILE UPLOADER ---------- */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.03);
    border-radius: 16px;
    padding: 1rem;
    border: 1px dashed rgba(255,255,255,0.12);
}

/* ---------- TEXT AREA ---------- */
textarea {
    background-color: #0f172a !important;
    color: #f9fafb !important;
    border-radius: 12px !important;
}

/* ---------- PROGRESS ---------- */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #3b82f6, #8b5cf6);
}

/* ---------- DIVIDERS ---------- */
hr {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.08);
    margin-top: 1rem;
    margin-bottom: 1rem;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown(
    """
    <div class="main-title">🛠️ Local RAG Retrieval Engineering Diagnostic Suite</div>
    <div class="sub-title">
    Observability Layer Baseline — Tracking system bottlenecks, token pressure,
    and mathematical node similarity metrics.
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------- SESSION STATE ----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "latest_telemetry" not in st.session_state:
    st.session_state.latest_telemetry = None

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "Upload Target Technical Asset (PDF):",
    type=["pdf"]
)

if uploaded_file is not None:

    progress_status_container = st.empty()

    progress_bar = progress_status_container.progress(
        0.0,
        text="Scanning local system mount footprints..."
    )

    active_collection_id = process_and_index_uploaded_pdf(
        uploaded_file,
        progress_bar
    )

    st.success(f"📂 Mounted Target Session: {uploaded_file.name}")

    st.markdown("---")

    # ---------------- LAYOUT ----------------
    col1, col2 = st.columns([3, 2], gap="large")

    # ==========================================================
    # LEFT PANEL
    # ==========================================================
    with col1:

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)

        st.subheader("💬 Executable System Workspace")

        for interaction in st.session_state.chat_history:

            with st.chat_message("user"):
                st.write(interaction["question"])

            with st.chat_message("assistant"):
                st.write(interaction["answer"])

        if user_query := st.chat_input(
            "Enter retrieval request target:"
        ):

            with st.chat_message("user"):
                st.write(user_query)

            stream_generator, telemetry_data = observable_retrieve_and_generate(
                user_query,
                active_collection_id
            )

            st.session_state.latest_telemetry = telemetry_data

            with st.chat_message("assistant"):
                full_ai_response = st.write_stream(stream_generator)

            st.session_state.chat_history.append({
                "question": user_query,
                "answer": full_ai_response
            })

            st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

    # ==========================================================
    # RIGHT PANEL
    # ==========================================================
    with col2:

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)

        st.subheader("🔎 Precision Retrieval Inspection Console")

        tel = st.session_state.get("latest_telemetry")

        if not tel:

            st.info(
                "Awaiting execution profile frames. Fire a search query "
                "inside the chat workspace to initialize observability logs."
            )

        else:

            # ---------------- LATENCY ----------------
            st.markdown("### ⏱️ Latency Analysis")

            t_search = tel["timings"]["vector_search"]
            t_llm = tel["timings"]["llm_inference"]
            t_total = tel["timings"]["total"]

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Vector Find",
                f"{t_search*1000:.1f} ms"
            )

            m2.metric(
                "LLM Process",
                f"{t_llm:.2f} s"
            )

            m3.metric(
                "Total Loop",
                f"{t_total:.2f} s"
            )

            st.markdown("---")

            # ---------------- TOKENS ----------------
            st.markdown("### 📊 Token Pressure Diagnostics")

            tok_ctx = tel["tokens"]["context_tokens"]
            tok_prmt = tel["tokens"]["prompt_tokens"]
            tok_out = tel["tokens"]["output_tokens"]

            st.caption(
                f"""
                Context Allocation: {tok_ctx} tokens |
                Total Input Payload: {tok_prmt} tokens |
                Generated Output: {tok_out} tokens
                """
            )

            efficiency_ratio = (
                (tok_out / max(1, tok_prmt)) * 100
            )

            st.progress(
                min(1.0, efficiency_ratio / 100),
                text=f"Context/Inference Efficiency Weight: {efficiency_ratio:.2f}%"
            )

            st.markdown("---")

            # ---------------- RETRIEVED NODES ----------------
            st.markdown("### 🧬 Retrieved Node Footprints")

            st.write(
                "Inspecting raw database rankings and distance "
                "measurements directly from memory space:"
            )

            for node in tel["retrieved_nodes"]:

                rank = node["rank"]
                score = node["score"]
                tokens = node["estimated_tokens"]
                content = node["content"]

                if score > 1.45:
                    alert_tag = "🔴 REJECTED — Over Distance Boundary"

                elif score > 1.20:
                    alert_tag = "🟡 MARGINAL CONTEXT"

                else:
                    alert_tag = "🟢 HIGH SIMILARITY MATCH"

                with st.expander(
                    f"Rank #{rank} | Vector Distance: {score:.4f} | {alert_tag}"
                ):

                    st.caption(
                        f"Chunk Word Footprint Space: ~{tokens} estimated tokens"
                    )

                    st.text_area(
                        "Vector Chunk Segment Payload:",
                        value=content,
                        height=150,
                        disabled=True,
                        key=f"node_{rank}"
                    )

        st.markdown('</div>', unsafe_allow_html=True)

# ---------------- EMPTY STATE ----------------
else:

    st.session_state.chat_history = []
    st.session_state.latest_telemetry = None

    st.markdown(
        """
        <div class="glass-card">
            <h3 style="margin-top:0;">💡 Pipeline Initialization Pending</h3>
            <p style="color:#9ca3af;">
            Upload a technical PDF asset to initialize retrieval diagnostics,
            vector observability, and telemetry tracking.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )