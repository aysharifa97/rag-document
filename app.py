import streamlit as st
import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb
from pypdf import PdfReader
from chunk_test import chunk_text
load_dotenv()

st.set_page_config(page_title="Document Q&A", page_icon="📄")
st.title("Ask your document")
@st.cache_resource
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_llm_client():
    return Groq(api_key=os.environ.get("GROQ_API_KEY"))

embed_model = load_embed_model()
llm_client = load_llm_client()




st.sidebar.header("Upload a document")
uploaded_file = st.sidebar.file_uploader("Choose a PDF", type="pdf")

if uploaded_file is not None:
    if "processed_file" not in st.session_state or st.session_state.processed_file != uploaded_file.name:
        with st.spinner("Processing document..."):
            reader = PdfReader(uploaded_file)
            text = ""
            for page in reader.pages:
                text += page.extract_text()

            chunks = chunk_text(text)

            client_db = chromadb.Client()  
            collection = client_db.get_or_create_collection(name="doc")

            embeddings = embed_model.encode(chunks).tolist()
            ids = [f"chunk_{i}" for i in range(len(chunks))]
            collection.add(ids=ids, embeddings=embeddings, documents=chunks)

            st.session_state.collection = collection
            st.session_state.processed_file = uploaded_file.name

        st.sidebar.success(f"Processed {len(chunks)} chunks")

if "collection" in st.session_state:
    question = st.text_input("Ask a question about your document:")

    if question:
        with st.spinner("Thinking..."):
            query_embedding = embed_model.encode(question).tolist()
            results = st.session_state.collection.query(
                query_embeddings=[query_embedding],
                n_results=3
            )
            retrieved_chunks = results["documents"][0]

            context = "\n\n".join(retrieved_chunks)
            prompt = f"""Answer the question using ONLY the context below. If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {question}

Answer:"""

            response = llm_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}]
            )
            answer = response.choices[0].message.content

        st.subheader("Answer")
        st.write(answer)

        with st.expander("View source chunks"):
            for i, chunk in enumerate(retrieved_chunks):
                st.markdown(f"**Source {i+1}:**")
                st.text(chunk)
else:
    st.info("Upload a PDF in the sidebar to get started.")        