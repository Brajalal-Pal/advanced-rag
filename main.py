import streamlit as st
import openai, numpy as np, faiss, pandas as pd, os
from pathlib import Path
from io import BytesIO

from pypdf import PdfReader
from docx import Document
from pandas import DataFrame
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from google import genai
from google.genai import types

from modal import auth_modal
import datetime

load_dotenv(override=True)

year = datetime.datetime.now().year
MODEL_TYPE_TO_USE = os.getenv("MODEL_TYPE_TO_USE", "gemini").lower()
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_CHAT_MODEL = "gpt-3.5-turbo"

GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
GEMINI_CHAT_MODEL = "gemini-2.0-flash"

if MODEL_TYPE_TO_USE == "openai":
    client = openai.OpenAI()
elif MODEL_TYPE_TO_USE == "gemini":
    client = genai.Client()

# Supported file types
SUPPORTED_FILE_TYPES = {
    "pdf": "PDF Document",
    "docx": "Word Document",
    "txt": "Text File",
    "csv": "CSV File",
    "html": "HTML File"
}

# Document reader functions
def read_txt(file) -> str:
    """Read plain text or markdown files."""
    return file.read().decode("utf-8")


def read_pdf(file) -> str:
    """Read text from PDF files using PyPDF."""
    reader = PdfReader(file)
    text_parts = []

    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text_parts.append(f"[Page {i+1}\n{page_text.strip()}]")
    return "\n\n".join(text_parts)


def read_docx(file) -> str:
    """Extract text from Word document."""
    doc = Document(file)
    paragraphs = []

    for para in doc.paragraphs:
        if para.text.strip():
            paragraphs.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip():
                paragraphs.append(row_text)
    
    return "\n\n".join(paragraphs)


def read_csv(file) -> str:
    """Convert CSV to readable text."""
    df = pd.read_csv(file)
    text_parts = [f"CSV Data with {len(df)} rows and {len(df.columns)} columns:"]
    text_parts.append(f"Columns: {", ".join(df.columns.tolist())}")
    text_parts.append("\nData:\n")
    text_parts.append(df.to_markdown(index= False))

    return "\n".join(text_parts)

def read_excel(file) -> str:
    """Convert Excel file to readable text."""
    xlsx = pd.ExcelFile(file)
    text_parts = [f"Excel Data with {len(xlsx.sheet_names)} sheets:"]

    for sheet_name in xlsx.sheet_names:
        df = pd.read_excel(xlsx, sheet_name=sheet_name)
        text_parts.append(f"\n### Sheet: {sheet_name}")
        text_parts.append(f"Rows: {len(df)}, Columns: {len(df.columns)}")
        text_parts.append(df.to_markdown(index=False))
    
    return "\n\n".join(text_parts)


def read_html(file) -> str:
    """Extract text from HTML file"""
    content = file.read()
    soup = BeautifulSoup(content, "html.parser")

    # Remove script and style elements
    for element in soup(["script", "style", "nav", "footer", "header"]):
        element.decompose()

    # Get text with some structure preserved
    text = soup.get_text(separator="\n")

    # Clean up excessive whitespace
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def read_file(file) -> tuple[str, str]:
    """
    Read file based on extension.
    Returns (content, file_type)
    """

    filename = file.name.lower()

    if filename.endswith(".pdf"):
        return read_pdf(file), "PDF"
    elif filename.endswith(".docx"):
        return read_docx(file), "Word"
    elif filename.endswith(".csv"):
        return read_csv(file), "CSV"
    elif filename.endswith(".xlsx"):
        return read_excel(file), "Excel"
    elif filename.endswith(".html") or filename.endswith(".htm"):
        return read_html(file), "HTML"
    else: # txt, md, or unknown text
        return read_txt(file), "Text"



# Core RAG functions
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    return chunks


def get_embeddings(texts: list[str]) -> np.ndarray:
    """Get embeddings from Gemini API."""
    
    # Process in batches of 100 (API limit)
    all_embeddings = []
    batch_size = 100
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]

        if MODEL_TYPE_TO_USE == "gemini":
            response = client.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents= batch,
                config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
            )            
            embeddings = [e.values for e in response.embeddings]

        elif MODEL_TYPE_TO_USE == "openai":
            response = client.embeddings.create(
                model=OPENAI_EMBEDDING_MODEL,
                input=batch
            )
            embeddings = [e.embedding for e in response.data]

        all_embeddings.extend(embeddings)

    return np.array(all_embeddings, dtype="float32")


def create_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    """Create a FAISS index from embeddings."""
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def search_similar(query: str, index: faiss.IndexFlatL2, chunks: list[str], top_k: int =3) -> list[str]:
    """Find most similar chunks to the query."""    
    query_embedding = get_embeddings([query])
    distances, indices = index.search(query_embedding, top_k)

    results = [chunks[i] for i in indices[0] if i < len(chunks)]
    return results


def generate_answer(query: str, context_chunks: list[str]) -> str:
    """Generate answer using Gemini chat completion with retrieved context."""

    context = "\n\n--\n\n".join(context_chunks)
    system_propmpt = """You are a helpful assistant that answers questions based on the provided context.

    Rules:
    - Answer ONLY based on the context provided
    - If the context doesn't contain relevant information, say "I couldn't find relevant information in the documents."
    - Be concise and direct
    - Quote relevant parts when appropriate
    - If the question asks for data from tables/spreadsheets, present it clearly    
    """

    user_prompt = f"""Context: 
    {context}

    ---

    Question: {query}

    Answer:"""

    if MODEL_TYPE_TO_USE == "openai":
        response = client.chat.completions.create(
            model=OPENAI_CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_propmpt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=1000,
        )
        return response.choices[0].message.content.strip()
    
    elif MODEL_TYPE_TO_USE == "gemini":
        response = client.models.generate_content(
            model=GEMINI_CHAT_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_propmpt,
                temperature=0.3,
                max_output_tokens=1000,
            )        
        )

        return response.text
    


# Streamlit UI
def main():
    st.set_page_config(page_title="RAG Q&A System", page_icon="📚", layout="wide")

    st.title("📚 RAG Document Q&A System")
    st.markdown("*Upload a document, ask questions, get AI-powered answers*")


    # Initialize session state
    if "chunks" not in st.session_state:
        st.session_state.chunks = []
    if "index" not in st.session_state:
        st.session_state.index = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "document_loaded" not in st.session_state:
        st.session_state.document_loaded = False
    if "doc_stats" not in st.session_state:
        st.session_state.doc_stats = []
    if "doc_uploaded" not in st.session_state:
        st.session_state.doc_uploaded = False
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False


    with st.sidebar:
        st.header("Configuration")

        if st.session_state.logged_in:
            st.success(f"Welcome, {st.session_state.username}!")

            if st.button("Logout"):
                st.session_state.logged_in = False
                st.session_state.username = None
                st.rerun()

            # Your protected content here
            st.write("🚀 This is protected content")

        else:
            st.warning("You are not logged in")

            if st.button("Login / Sign Up"):
                auth_modal()

        st.divider()

        
        st.header("Add Documents")

        with st.expander("Supported File Types"):
            st.markdown(
                """
                - PDF (.pdf)
                - Word (.docx)
                - Text (.txt, .md)
                - CSV (.csv)
                - Excel (.xlsx)
                - HTML (.html, .htm)
                """
            )
        uploaded_files = st.file_uploader("Upload files", type=list(SUPPORTED_FILE_TYPES.keys()), accept_multiple_files=True, help="Upload one or more files.", disabled=not st.session_state.logged_in)

        pasted_text = st.text_area("Or paste text directly", placeholder="Paste your text here...", height=150)   

        with st.expander("Document Settings"):
            chunk_size = st.slider("Chunk Size (words)", min_value=100, max_value=2000, value=CHUNK_SIZE, step=50)
            chunk_overlap = st.slider("Chunk Overlap (words)", min_value=0, max_value=500, value=CHUNK_OVERLAP, step=10)
            top_k = st.slider("Results to retrieve", min_value=1, max_value=10, value=3, step=1)
        

        # Process button
        if st.button("Process Document(s)", type="primary", disabled=not st.session_state.logged_in):
            all_text = ""
            doc_stats = []

            # Process uploaded files
            if uploaded_files:
                progress = st.progress(0, "Processing files...")

                for i, file in enumerate(uploaded_files):
                    try:
                        content, file_type = read_file(file)
                        word_count = len(content.split())
                        all_text += f"\n\n--- Document: {file.name} ---\n\n{content}"
                        doc_stats.append({
                            "name": file.name,
                            "type": file_type,
                            "words": word_count
                        })

                        progress.progress((i + 1) / len(uploaded_files), f"Processed {file.name}")
                    except Exception as e:
                        st.error(f"Error processing {file.name}: {str(e)}")
                progress.empty()

            # Add pasted text as a "document"
            if pasted_text.strip():
                all_text += f"\n\n--- Pasted Text ---\n\n{pasted_text.strip()}"
                doc_stats.append({
                    "name": "Pasted Text",
                    "type": "Text",
                    "words": len(pasted_text.split())
                })

            if all_text.strip():
                with st.spinner("Creating embeddings and index..."):
                    try:
                        # Chunk text
                        chunks = chunk_text(all_text, chunk_size, chunk_overlap)
                        st.session_state.chunks = chunks

                        # Create embeddings and index
                        embeddings = get_embeddings(chunks)
                        st.session_state.index = create_faiss_index(embeddings)
                        st.session_state.documents_loaded = True
                        st.session_state.doc_stats = doc_stats
                        st.session_state.top_k = top_k
                        st.success(f"Processed {len(chunks)} chunks!")
                        st.session_state.doc_uploaded = True
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
            else:
                st.warning("Please upload files or paste text to process.")
        
        if st.session_state.document_loaded:
            st.divider()
            st.subheader("Document Statistics")
            
            for doc in st.session_state.doc_stats:
                st.markdown(f"- **{doc['name']}** \n({doc['type']}): {doc['words']} words")
            
            st.markdown(f"**Total Chunks Created:** {len(st.session_state.chunks)}")
        
        # Clear button
        if st.session_state.document_loaded:
            st.divider()
            if st.button("Clear All"):
                st.session_state.chunks = []
                st.session_state.index = None
                st.session_state.chat_history = []
                st.session_state.document_loaded = False
                st.session_state.doc_stats = []
                st.rerun()

        st.markdown(f"""
            <style>
            .footer {{
                position: fixed;
                bottom: 20px;
                width: 100%;
                text-align: left;
                color: gray;
                font-size: 16px;
            }}
            </style>

            <div class="footer">
                © {year} Created by Brajalal Pal
            </div>
        """, unsafe_allow_html=True)


    # Main Q&A interface 
    if not st.session_state.document_loaded:
        st.info("Upload documents in the sidebar, then click 'Process Documents'")

        # Show example questions
        with st.expander("How it workds"):
            st.markdown(
                """
                **RAG (Retrieval-Augmented Generation) Process:**

                1. **Upload** - Add your documents (PDF, Word, CSV, Excel, HTML, or plain text)
                2. **Process** - Documents are split it into chunks, and converted to embeddings
                3. **Index** - Embeddings are stored in a FAISS vector index
                4. **Query** -Your questions are matched against the document chunks
                5. **Generate** - Relevant chunks are sent to GPT to generate accurate answers

                **Supported document types:**
                - PDF
                - Word (DOC, DOCX)
                - CSV
                - Excel (XLS, XLSX)
                - HTML
                - Text and Markdown files
                """
            )

    # Display chat history 
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("Sources"):
                    for i, source in enumerate(msg["sources"], 1):
                        st.markdown(f"**chunk {i}:**")
                        display_text = source[:500] + "..."  if len(source) > 500 else source
                        st.markdown(f"> {display_text}")
    
    if query := st.chat_input("Ask a question about your documents...", disabled=not (st.session_state.logged_in and st.session_state.doc_uploaded)):
        st.session_state.chat_history.append({"role": "user", "content": query})

        with st.chat_message("user"):
            st.markdown(query)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Searching and generating answer..."):
                try:
                    # Get top_k from session or default
                    top_k = st.session_state.get("top_k",3)

                    # Search for the relevant chunks
                    relevant_chunks = search_similar(
                        query, 
                        st.session_state.index,
                        st.session_state.chunks,                        
                        top_k
                    )

                    # Generate answer
                    answer = generate_answer(query, relevant_chunks)
                    st.markdown(answer)

                    # Show sources
                    with st.expander("Sources"):
                        for i, source in enumerate(relevant_chunks, 1):
                            st.markdown(f"**Chunk {i}:**")
                            display_text = source[:500] + "..." if len(source) > 500 else source
                            st.markdown(f"> {display_text}")

                    # Save to history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": relevant_chunks
                    })

                except Exception as e:
                    st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
    