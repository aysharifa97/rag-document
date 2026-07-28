import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()


embed_model = SentenceTransformer("all-MiniLM-L6-v2")
client_db = chromadb.PersistentClient(path="./chroma_db")
collection = client_db.get_or_create_collection(name="my_documents")
llm_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def ask(question, n_chunks=3):

    query_embedding = embed_model.encode(question).tolist()

  
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_chunks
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

    return response.choices[0].message.content, retrieved_chunks


if __name__ == "__main__":
    question = "role of linear algebra in AI"
    answer, sources = ask(question)
    print("ANSWER:", answer)
    print("\n--- Based on these chunks ---")
    for i, s in enumerate(sources):
        print(f"[{i+1}] {s[:150]}...")