# Document Q&A with RAG

A retrieval-augmented generation (RAG) app that lets you upload PDFs and ask 
questions about them, with answers grounded in the actual document content.

## Demo
https://rag-document-aysha.streamlit.app/

## How it works
- User uploads one or more PDFs
- Text is extracted and split into chunks
- Each chunk is converted into a vector embedding (sentence-transformers)
- Embeddings are stored in a vector database (ChromaDB)
- When a question is asked, it's embedded the same way and matched 
   against stored chunks via similarity search
- The most relevant chunks are passed to an LLM (Groq/Llama) along with 
   the question, which generates a grounded answer

## Tech stack
- Python
- Streamlit (UI)
- sentence-transformers (embeddings)
- ChromaDB (vector storage)
- Groq API (LLM generation)
- pypdf (PDF text extraction)

## Running locally
- Clone this repo
- `pip install -r requirements.txt`
- Create a `.env` file with `GROQ_API_KEY=your_key`
- `streamlit run app.py`

## Limitations
- Handles only text based pdfs
- Naive chunking strategy
- Single embedded model used(Didn't compared with any alternatives)
- No history

## Future Works
- Sentence/semantic-aware chunking
- Layout-aware PDF extraction to strip headers/footers/TOCs before chunking
- A small evaluation set to measure retrieval quality quantitatively
- Support for additional file types (docx, txt, scanned PDFs via OCR)
- Persistent vector storage across sessions
- Multi-turn conversational memory
- Source citation with page numbers, not just filenames

