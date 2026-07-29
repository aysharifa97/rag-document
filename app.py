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
uploaded_files = st.sidebar.file_uploader("Choose PDF(s)", type="pdf", accept_multiple_files=True)

if uploaded_files:
    file_names = [f.name for f in uploaded_files]
    if "processed_files" not in st.session_state or st.session_state.processed_files != file_names:
        with st.spinner("Processing documents..."):
            all_chunks = []
            all_metadatas = []

            for uploaded_file in uploaded_files:
                reader = PdfReader(uploaded_file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text()

                if not text.strip():
                    st.sidebar.warning(f"Skipped {uploaded_file.name} — no extractable text.")
                    continue

                chunks = chunk_text(text)
                chunks = [c for c in chunks if len(c.strip()) > 150]  # skip very short/sparse chunks

                all_chunks.extend(chunks)
                all_metadatas.extend([{"source": uploaded_file.name} for _ in chunks])

            if not all_chunks:
                st.sidebar.error("No content could be processed from any uploaded file.")
                st.stop()

            client_db = chromadb.Client()
            collection = client_db.get_or_create_collection(name="docs")

            embeddings = embed_model.encode(all_chunks).tolist()
            ids = [f"chunk_{i}" for i in range(len(all_chunks))]
            collection.add(ids=ids, embeddings=embeddings, documents=all_chunks, metadatas=all_metadatas)

            st.session_state.collection = collection
            st.session_state.processed_files = file_names

        st.sidebar.success(f"Processed {len(all_chunks)} chunks from {len(uploaded_files)} file(s)")


if "collection" in st.session_state:
    question = st.text_input("Ask a question about your document:")
    show_comparison = st.checkbox("Compare with non-RAG answer (no document context)")
    if question and question.strip():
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
                source_name = results["metadatas"][0][i].get("source", "unknown")
                st.markdown(f"**Source {i+1}** (from *{source_name}*):")
                st.text(chunk)
        # with st.expander("View source chunks"):
        #     for i, chunk in enumerate(retrieved_chunks):
        #         st.markdown(f"**Source {i+1}:**")
        #         st.text(chunk)
        if show_comparison:
            plain_response = llm_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": question}]
            )
            st.subheader("Without RAG (model's general knowledge only)")
            st.write(plain_response.choices[0].message.content)    
    else:
        if question == "":
            pass  # don't show anything, just waiting for input                
else:
    st.info("Upload a PDF in the sidebar to get started.")        
