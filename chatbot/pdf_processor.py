import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from chatbot.logger import get_logger

logger = get_logger("PDFProcessor")

def process_pdf(pdf_path):
    """
    Processes an uploaded PDF: splits it semantically, assigns metadata
    (source name, page number, unique chunk id), and merges the chunks
    into the existing FAISS vector store to support multiple documents.
    Validates files and reuse the cached embedding model for performance.
    """
    # 7. Security: Validate file path and extension
    if not os.path.exists(pdf_path):
        logger.error(f"File not found: {pdf_path}")
        raise FileNotFoundError(f"The file '{pdf_path}' does not exist.")
        
    if not pdf_path.lower().endswith(".pdf"):
        logger.error(f"Invalid file type: {pdf_path}")
        raise ValueError("Only PDF documents are supported.")

    # Prevent path traversal by extracting the clean basename
    filename = os.path.basename(pdf_path)
    if not filename or filename in ("..", "."):
        raise ValueError("Invalid filename.")

    logger.info(f"Loading PDF document: {filename}")
    try:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
    except Exception as e:
        logger.error(f"Error loading PDF file: {e}", exc_info=True)
        raise ValueError(f"Failed to parse PDF document: {str(e)}")

    if not docs:
        logger.warning(f"Uploaded PDF contains no pages: {filename}")
        raise ValueError("The uploaded PDF is empty or could not be read.")

    # 4. Error Handling: Check if any text was extracted
    total_text_len = sum(len(doc.page_content.strip()) for doc in docs)
    if total_text_len == 0:
        logger.warning(f"No text extracted from PDF: {filename} (might be image-only or scanned).")
        raise ValueError("No extractable text was found in the PDF. Scanned or image-only PDFs are not supported.")

    # 9. Better Chunking: Semantic-friendly splitter settings
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    
    if not chunks:
        raise ValueError("PDF content could not be split into text segments.")

    # Metadata Support: Assign source filename, page, and unique chunk IDs
    for idx, chunk in enumerate(chunks):
        chunk.metadata["source"] = filename
        chunk.metadata["chunk_id"] = f"{filename}_chunk_{idx}"
        if "page" not in chunk.metadata:
            chunk.metadata["page"] = 0

    # 5. Performance & 8. Caching: Reuse cached local embedding model
    try:
        from chatbot.rag import get_embedding_model
        embeddings = get_embedding_model()
    except Exception as e:
        logger.error(f"Failed to load embedding model: {e}", exc_info=True)
        raise RuntimeError("Embedding model is unavailable. Unable to index document.")

    vector_store_dir = "vector_store"

    # Multiple PDF support and error handling:
    # If the index already exists, load it, delete duplicate historical entries of this file,
    # and merge the new chunks.
    if os.path.exists(vector_store_dir) and os.path.isdir(vector_store_dir):
        try:
            db = FAISS.load_local(
                vector_store_dir,
                embeddings,
                allow_dangerous_deserialization=True
            )
            
            # Remove any existing chunks with the same source filename (graceful duplicate handling)
            ids_to_delete = []
            for doc_id, doc in db.docstore._dict.items():
                if doc.metadata.get("source") == filename:
                    ids_to_delete.append(doc_id)
            if ids_to_delete:
                logger.info(f"Replacing existing database index references for document: {filename}")
                db.delete(ids_to_delete)
                
            # Add new chunks to the database
            db.add_documents(chunks)
        except Exception as e:
            logger.warning(f"Failed to load or merge with existing FAISS index. Creating new store: {e}")
            db = FAISS.from_documents(chunks, embeddings)
    else:
        db = FAISS.from_documents(chunks, embeddings)

    # Save database index changes back to disk
    try:
        db.save_local(vector_store_dir)
        logger.info(f"Document successfully indexed and saved: {filename}")
    except Exception as e:
        logger.error(f"Failed to save FAISS index: {e}", exc_info=True)
        raise RuntimeError(f"Failed to save vector database: {str(e)}")