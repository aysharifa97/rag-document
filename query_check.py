from sentence_transformers import SentenceTransformer
import chromadb


client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="my_documents")
model = SentenceTransformer("all-MiniLM-L6-v2")
def ask_me(query):
    
    query_embedding = model.encode(query).tolist()

    results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
    )

    for i, doc in enumerate(results["documents"][0]):
        print(f"\n--- Result {i+1} ---")
        print(doc[:300])