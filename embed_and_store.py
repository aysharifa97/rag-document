from sentence_transformers import SentenceTransformer
from chunk_test import chunk_text
import chromadb
from pypdf import PdfReader

model = SentenceTransformer("all-MiniLM-L6-v2")

# test_embedding = model.encode("Hello world")
# print(f"Embedding length: {len(test_embedding)}")
# print(test_embedding[:10])  




client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="my_documents")
reader = PdfReader("maths_in_ai.pdf") 
text = ""
for page in reader.pages:
    text += page.extract_text()
chunks=chunk_text(text)
embeddings = model.encode(chunks).tolist()



ids = [f"chunk_{i}" for i in range(len(chunks))]
collection.upsert(
    ids=ids,
    embeddings=embeddings,
    documents=chunks
)

print(f"Stored {collection.count()} chunks in the database")