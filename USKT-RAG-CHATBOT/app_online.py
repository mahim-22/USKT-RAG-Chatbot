import base64
from pathlib import Path

import numpy as np
import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer

from uskt_rag_chatbot import EMBEDDING_MODEL, TOP_K, load_knowledge

st.set_page_config(page_title="USKT Assistant", page_icon="🎓")
st.markdown("""<style>
.hero{background:#12355b;color:#fff;padding:1.6rem;border-radius:14px;
border-bottom:6px solid #e0a82e;margin-bottom:1.2rem}
.hero h1{color:#fff;font-size:1.8rem;margin:0;padding:0}
.hero p{margin:.4rem 0 0}
[data-testid="stChatMessage"]{border:1px solid #8884;border-radius:12px;padding:1rem}
.stButton button{width:100%;border-radius:10px;border-color:#e0a82e}
</style>
<div class="hero"><h1>🎓 USKT Assistant</h1>
<p>University of Sialkot ke baare mein English ya Roman Urdu mein poochein</p></div>""",
            unsafe_allow_html=True)

# Background picture: folder mein "background.jpg" rakhein
photo = Path(__file__).resolve().parent / "background.jpg"
if photo.exists():
    data = base64.b64encode(photo.read_bytes()).decode()
    st.markdown(f"""<style>
    .stApp{{background:url(data:image/jpeg;base64,{data}) center/cover fixed}}
    [data-testid="stMainBlockContainer"]{{background:rgba(255,255,255,.88);
    border-radius:16px;color:#1f2937}}
    [data-testid="stHeader"]{{background:transparent}}
    </style>""", unsafe_allow_html=True)

clicked = None
with st.sidebar:
    st.header("Aam sawalat")
    for text in ["How can I apply for admission?",
                 "Does USKT offer scholarships?",
                 "Where can I check the fee structure?",
                 "Is hostel facility available?"]:
        if st.button(text):
            clicked = text
    st.divider()
    if st.button("🗑️ Chat saaf karein"):
        st.session_state.messages = []
    st.caption("Zaroori maloomat uskt.edu.pk par confirm karein.")


@st.cache_resource(show_spinner="Loading university data...")
def load_index():
    items = load_knowledge()
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    vectors = embedder.encode(
        ["passage: " + item["text"] for item in items],
        normalize_embeddings=True,
    )
    return items, embedder, np.asarray(vectors, dtype=np.float32)


items, embedder, vectors = load_index()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Apna sawal likhein...") or clicked

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    query = embedder.encode(["query: " + question], normalize_embeddings=True)[0]
    results = [items[int(i)] for i in np.argsort(vectors @ query)[::-1][:TOP_K]]
    context = "\n\n".join(item["text"] for item in results)

    prompt = f"""You are a helpful assistant for the University of Sialkot (USKT).

Answer using the retrieved context. Do not invent facts.
If the context does not answer the question, say you could
not find the information in the available university data.
For Roman Urdu questions, answer in simple Roman Urdu.
For English questions, answer in English.

RETRIEVED CONTEXT:
{context}

QUESTION:
{question}
"""

    with st.chat_message("assistant"):
        try:
            with st.spinner("Writing answer..."):
                client = Groq(api_key=st.secrets["GROQ_API_KEY"])
                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
            answer = response.choices[0].message.content
            st.markdown(answer)
            with st.expander("Sources"):
                for item in results:
                    st.write(f"{item['source']} (ID: {item['id']})")
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
        except Exception as error:
            st.error(f"Could not get an answer: {error}")
