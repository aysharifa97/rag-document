from pypdf import PdfReader

reader = PdfReader("maths_in_ai.pdf") 
text = ""
for page in reader.pages:
    text += page.extract_text()

print(f"Total characters: {len(text)}")
print(text[:500])  

def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

chunks = chunk_text(text)
print(f"Number of chunks: {len(chunks)}")
print(chunks[0])
print("---")
print(chunks[1])