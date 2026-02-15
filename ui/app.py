import streamlit as st
import requests
import time

# Page settings
st.set_page_config(
    page_title="BFSI AI Assistant",
    page_icon="🏦",
    layout="wide"
)


#CSS

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #020617, #0f172a);
    color: white;
}

.title {
    font-size: 42px;
    font-weight: bold;
    margin-bottom: 10px;
}

.subtitle {
    color: #94a3b8;
    margin-bottom: 30px;
}

.chat-user {
    background: linear-gradient(90deg,#2563eb,#1d4ed8);
    padding: 15px;
    border-radius: 12px;
    margin: 10px 0;
    color: white;
}

.chat-ai {
    background: rgba(0,255,255,0.05);
    padding: 15px;
    border-radius: 12px;
    margin: 10px 0;
    border-left: 4px solid cyan;
}

.badge-db {
    background: #064e3b;
    padding: 8px 15px;
    border-radius: 8px;
    color: #10b981;
    display: inline-block;
}

.badge-slm {
    background: #78350f;
    padding: 8px 15px;
    border-radius: 8px;
    color: #f59e0b;
    display: inline-block;
}

.badge-rag {
    background: #581c87;
    padding: 8px 15px;
    border-radius: 8px;
    color: #c084fc;
    display: inline-block;
}

.badge-guard {
    background: #7f1d1d;
    padding: 8px 15px;
    border-radius: 8px;
    color: #f87171;
    display: inline-block;
}

.sidebar-title {
    font-size: 20px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# SIDEBAR

st.sidebar.markdown("## 🏦 BFSI AI System")

st.sidebar.markdown("### System Components")

st.sidebar.success("✅ Dataset Similarity (FAISS)")
st.sidebar.success("✅ Local SLM (TinyLlama)")
st.sidebar.success("✅ RAG Knowledge Base")
st.sidebar.success("✅ Guardrails")


# Query history
if "history" not in st.session_state:
    st.session_state.history = []


st.sidebar.markdown("### Query History")

for item in reversed(st.session_state.history[-5:]):
    st.sidebar.write("•", item)


# MAIN TITLE

st.markdown('<div class="title">🏦 BFSI AI Assistant Dashboard</div>', unsafe_allow_html=True)

st.markdown('<div class="subtitle">Local AI System using Dataset + SLM + RAG</div>', unsafe_allow_html=True)


# INPUT

query = st.text_input("Ask Banking Question")



# SEND BUTTON

if st.button("Ask"):

    if query:

        st.session_state.history.append(query)

        # Show user message
        st.markdown(f'<div class="chat-user">👤 {query}</div>', unsafe_allow_html=True)

        # Call backend
        with st.spinner("AI Processing..."):

            response = requests.get(
                "http://127.0.0.1:8000/ask",
                params={"query": query}
            )

            data = response.json()

            answer = data["answer"]
            source = data["source"]

            time.sleep(0.5)

        # Show AI response
        st.markdown(f'<div class="chat-ai">🤖 {answer}</div>', unsafe_allow_html=True)


        # Show source badge
        st.write("")

        st.write("Response Source:")

        if source == "Database":

            st.markdown('<div class="badge-db">Dataset (FAISS Vector DB)</div>', unsafe_allow_html=True)

        elif source == "SLM":

            st.markdown('<div class="badge-slm">Local Fine-Tuned TinyLlama SLM</div>', unsafe_allow_html=True)

        elif source == "RAG":

            st.markdown('<div class="badge-rag">RAG Knowledge Base</div>', unsafe_allow_html=True)

        else:

            st.markdown('<div class="badge-guard">Guardrail Protection</div>', unsafe_allow_html=True)


# SYSTEM STATUS

st.write("")
st.write("")
st.markdown("### System Status")

col1, col2, col3 = st.columns(3)

col1.success("FAISS Vector DB Active")
col2.success("TinyLlama SLM Active")
col3.success("RAG Knowledge Active")
