import numpy as np
import ollama
import streamlit as st
from sentence_transformers import SentenceTransformer

from uskt_rag_chatbot import EMBEDDING_MODEL, LLM_MODEL, TOP_K, load_knowledge

st.set_page_config(page_title="USKT Chatbot", page_icon="🎓")
st.title("University of Sialkot Chatbot")
st.caption("Ask about admissions, fees, programs and facilities. "
           "Confirm important details on uskt.edu.pk.")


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

question = st.chat_input("Type your question (English or Roman Urdu)")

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
                response = ollama.chat(
                    model=LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0.2},
                )
            answer = response["message"]["content"]
            st.markdown(answer)
            with st.expander("Sources"):
                for item in results:
                    st.write(f"{item['source']} (ID: {item['id']})")
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
        except Exception as error:
            st.error(f"No answer from Ollama: {error}. "
                     "Check that Ollama is running and the model is installed.")
