import os
import re
import json
import time
import streamlit as st
from openai import OpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from config import OPENROUTER_API_KEY, MODEL_NAME, SIMILARITY_THRESHOLD
from chatbot.logger import get_logger

logger = get_logger("RAGEngine")

# Initialize OpenAI client for query classification and rewriting tasks
try:
    client = OpenAI(
        api_key=OPENROUTER_API_KEY or "missing_key",
        base_url="https://openrouter.ai/api/v1"
    )
except Exception as e:
    logger.error(f"Failed to initialize OpenAI client in RAGEngine: {e}", exc_info=True)
    client = None

# ==========================================
# 5 & 8. PRODUCTION CACHING (STREAMLIT CACHE)
# ==========================================

@st.cache_resource
def get_embedding_model():
    """
    Cache the HuggingFace embedding model resource in Streamlit.
    Ensures the model is loaded only once in memory across all sessions.
    """
    logger.info("Initializing HuggingFace Embedding Model...")
    try:
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    except Exception as e:
        logger.error(f"Failed to initialize HuggingFace embeddings: {e}", exc_info=True)
        raise RuntimeError(f"Embedding model initialization failed: {str(e)}")


@st.cache_resource
def load_faiss_store(vector_store_dir, latest_mod_time):
    """
    Cache the FAISS index database in Streamlit.
    Re-runs only if the latest_mod_time changes (meaning vector files were updated).
    """
    logger.info(f"Loading FAISS Vector Database Index (Modification Epoch: {latest_mod_time})...")
    try:
        embedding_model = get_embedding_model()
        return FAISS.load_local(
            vector_store_dir,
            embedding_model,
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        logger.error(f"Failed to load FAISS index from '{vector_store_dir}': {e}", exc_info=True)
        raise RuntimeError(f"Vector database load failed: {str(e)}")


def get_vector_store():
    """
    Retrieves the cached vector store, validating modification timestamps.
    """
    vector_store_dir = "vector_store"
    if not os.path.exists(vector_store_dir) or not os.path.isdir(vector_store_dir):
        return None

    try:
        files = os.listdir(vector_store_dir)
        if not files:
            return None
        # Track modification time to invalidate cache if new PDFs are processed
        latest_mod_time = max(
            os.path.getmtime(os.path.join(vector_store_dir, f))
            for f in files
            if os.path.isfile(os.path.join(vector_store_dir, f))
        )
    except Exception:
        latest_mod_time = 0.0

    try:
        return load_faiss_store(vector_store_dir, latest_mod_time)
    except Exception as e:
        logger.error(f"Error loading FAISS store: {e}", exc_info=True)
        return None


def is_conversational_query(question: str) -> bool:
    """
    Checks if a query is a general greeting or conversational prompt
    using quick local heuristics to bypass vector search and classification.
    """
    q = question.strip().lower().rstrip("?.!")
    
    # Common greetings and pleasantries
    greetings = {
        "hi", "hello", "hey", "greetings", "good morning", "good afternoon", "good evening",
        "thanks", "thank you", "thank you so much", "bye", "goodbye", "see you", "see ya",
        "how are you", "how's it going", "how are you doing", "what's up", "whats up",
        "who are you", "what are you", "your name", "what is your name", "who created you",
        "tell me about yourself", "how do you work", "help", "what can you do", "what is this app",
        "good morning!", "good afternoon!", "good evening!"
    }
    if q in greetings:
        return True
        
    # Memory prompts or introductory statements
    conversational_prefixes = (
        "my name is", "i am ", "i'm ", "call me ", "remember that ", "remember this ", 
        "save this ", "i live in ", "my favorite ", "i work as ", "my job is "
    )
    if q.startswith(conversational_prefixes):
        return True
        
    # Short one or two word questions that are likely greetings/pleasantries
    words = q.split()
    if len(words) <= 2:
        conversational_words = {
            "hi", "hello", "hey", "thanks", "thank", "you", "bye", "goodbye", "please", 
            "yes", "no", "ok", "okay", "cool", "awesome", "great", "sure", "yep"
        }
        if all(w in conversational_words for w in words):
            return True
            
    return False


def get_latest_mod_time():
    vector_store_dir = "vector_store"
    if not os.path.exists(vector_store_dir) or not os.path.isdir(vector_store_dir):
        return 0.0
    try:
        files = os.listdir(vector_store_dir)
        if not files:
            return 0.0
        return max(
            os.path.getmtime(os.path.join(vector_store_dir, f))
            for f in files
            if os.path.isfile(os.path.join(vector_store_dir, f))
        )
    except Exception:
        return 0.0


@st.cache_data
def get_uploaded_files_from_db(latest_mod_time):
    """
    Cache the list of unique uploaded files stored in the FAISS vector database.
    """
    logger.info("Scanning FAISS index to list uploaded files...")
    db = get_vector_store()
    if db is None:
        return []
    try:
        return list(set(
            doc.metadata.get("source", "") 
            for doc in db.docstore._dict.values() 
            if doc.metadata.get("source")
        ))
    except Exception as e:
        logger.warning(f"Failed to scan FAISS docstore for unique sources: {e}")
        return []


def classify_and_rewrite(question, chat_history):
    """
    Classifies user query intent and normalizes questions into search strings.
    """
    if not OPENROUTER_API_KEY or not client:
        return {
            "intent": "general",
            "rewritten_query": question,
            "target_document": None,
            "complexity": "simple"
        }

    latest_mod_time = get_latest_mod_time()
    uploaded_files = get_uploaded_files_from_db(latest_mod_time)

    if not uploaded_files:
        return {
            "intent": "general",
            "rewritten_query": question,
            "target_document": None,
            "complexity": "simple"
        }

    try:
        prompt = f"""You are an advanced RAG routing and query rewriting agent.
Analyze the User Question and Conversation History to classify the user's intent and rewrite the question into a self-contained search query.

Available Uploaded Documents: {json.dumps(uploaded_files)}

Classifications:
- "general": Casual greetings, pleasantries, or general knowledge questions not referring to uploaded documents.
- "document_query": Specific questions about content inside the documents.
- "document_summary": Requests to summarize or explain large parts of the documents.

Instructions:
1. If the user refers to a specific document in the Available list (e.g. by name or description), identify it under "target_document".
2. If the user query is vague or uses follow-up pronouns ("it", "that", "there", "the project"), rewrite it to be a clear search query.
3. Classify query "complexity" as "complex" if it requires multiple facts, summaries, or comparisons, otherwise "simple".

Return ONLY the raw JSON object. Do not include markdown code block formatting.

User Question: "{question}"
Conversation History:
{chat_history}

JSON Analysis:"""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            timeout=15.0
        )
        resp_text = response.choices[0].message.content.strip()
        
        if resp_text.startswith("```"):
            resp_text = re.sub(r"^```json\s*", "", resp_text)
            resp_text = re.sub(r"^```\s*", "", resp_text)
            resp_text = re.sub(r"\s*```$", "", resp_text)

        analysis = json.loads(resp_text)
        return {
            "intent": analysis.get("intent", "document_query"),
            "rewritten_query": analysis.get("rewritten_query", question),
            "target_document": analysis.get("target_document", None),
            "complexity": analysis.get("complexity", "simple")
        }
    except Exception as e:
        logger.error(f"Error in classify_and_rewrite query: {e}", exc_info=True)
        return {
            "intent": "document_query",
            "rewritten_query": question,
            "target_document": None,
            "complexity": "simple"
        }


def detect_targeted_page(question):
    """
    Detects if the query targets a specific page.
    """
    match = re.search(r"\b(?:page|pg|p\.?)\s*(\d+)\b", question.lower())
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            pass
    return None


def mmr_diversity_filter(docs_with_scores, limit=6, overlap_threshold=0.75):
    """
    Filters retrieved documents to ensure diversity (MMR-like)
    by penalizing chunks with high word overlap.
    """
    selected = []
    for doc, score in docs_with_scores:
        if len(selected) >= limit:
            break
            
        words_new = set(doc.page_content.lower().split())
        is_duplicate = False
        
        for sel_doc, _ in selected:
            words_sel = set(sel_doc.page_content.lower().split())
            if words_new and words_sel:
                intersection = words_new.intersection(words_sel)
                union = words_new.union(words_sel)
                similarity = len(intersection) / len(union)
                if similarity > overlap_threshold:
                    is_duplicate = True
                    break
                    
        if not is_duplicate:
            selected.append((doc, score))
            
    return selected


def compress_text_content(text, query):
    """
    Compresses long chunks by retaining sentences with high lexical overlap
    to the query words, removing blank formatting.
    """
    if not text:
        return ""
    text = " ".join(text.split())
    text = re.sub(r"\.{4,}", "...", text)
    
    if len(text) > 800:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        query_words = set(query.lower().split())
        important_sentences = []
        for idx, sent in enumerate(sentences):
            sent_words = set(sent.lower().split())
            if idx == 0 or idx == len(sentences) - 1 or sent_words.intersection(query_words):
                important_sentences.append(sent)
                
        if important_sentences:
            return " ".join(important_sentences)
            
    return text


def order_chunks_by_reading_flow(docs_with_scores):
    """
    Orders chunks by relevance, grouping adjacent pages in chronological order.
    """
    sorted_by_relevance = sorted(docs_with_scores, key=lambda x: x[1])
    
    groups = []
    for doc, score in sorted_by_relevance:
        page = doc.metadata.get("page", 0)
        source = doc.metadata.get("source", "")
        
        target_group = None
        for group in groups:
            is_adjacent = any(
                g_doc.metadata.get("source", "") == source and 
                abs(g_doc.metadata.get("page", 0) - page) <= 1
                for g_doc, g_score in group
            )
            if is_adjacent:
                target_group = group
                break
                
        if target_group is not None:
            target_group.append((doc, score))
        else:
            groups.append([(doc, score)])
            
    groups.sort(key=lambda group: min(item[1] for item in group))
    
    final_ordered = []
    for group in groups:
        group.sort(key=lambda x: x[0].metadata.get("page", 0))
        final_ordered.extend(group)
        
    return final_ordered


def retrieve_docs(question, classify=True):
    """
    Enterprise RAG retrieval pipeline with query validation and structured logging.
    """
    start_time = time.time()
    
    if is_conversational_query(question):
        logger.info(f"Bypassing RAG retrieval: query is conversational ('{question}')")
        return []

    try:
        from chatbot.memory import ChatMemory
        memory = ChatMemory()
        chat_history = memory.get_context()
    except Exception as e:
        logger.warning(f"Could not load chat memory in RAGEngine: {e}")
        chat_history = ""

    db = get_vector_store()
    if db is None:
        return []

    # 1. Query classification and context resolution (if enabled)
    if classify:
        classification = classify_and_rewrite(question, chat_history)
        intent = classification.get("intent", "document_query")
        rewritten_query = classification.get("rewritten_query", question)
        target_doc = classification.get("target_document", None)
        complexity = classification.get("complexity", "simple")
    else:
        intent = "document_query"
        rewritten_query = question
        target_doc = None
        complexity = "simple"

    if intent == "general":
        return []

    k_to_retrieve = 3 if complexity == "complex" or intent == "document_summary" else 2
    target_page = detect_targeted_page(rewritten_query)

    try:
        search_filter = {}
        if target_doc:
            search_filter["source"] = target_doc
        if target_page is not None:
            search_filter["page"] = target_page - 1

        # 4. Execute FAISS similarity search with metadata filter
        raw_results = db.similarity_search_with_score(
            rewritten_query,
            k=k_to_retrieve + 2,
            filter=search_filter if search_filter else None,
            fetch_k=max(12, k_to_retrieve * 3)
        )
        
        if not raw_results:
            return []

        # 5. Filter search results against similarity threshold
        filtered_results = []
        for doc, score in raw_results:
            is_explicit = (target_page is not None) or (target_doc is not None)
            if is_explicit or score < SIMILARITY_THRESHOLD:
                filtered_results.append((doc, score))

        if not filtered_results:
            return []

        # 6. Apply MMR diversity filtering
        diverse_results = mmr_diversity_filter(filtered_results, limit=k_to_retrieve)

        # 7. Reorder chunks chronologically for reading flow
        ordered_results = order_chunks_by_reading_flow(diverse_results)

        # 8. Compress context chunks
        compressed_docs = []
        for doc, score in ordered_results:
            compressed_text = compress_text_content(doc.page_content, rewritten_query)
            compressed_docs.append(
                Document(
                    page_content=compressed_text,
                    metadata=doc.metadata
                )
            )

        latency = time.time() - start_time
        logger.info(f"RAG Retrieval Complete | Chunks Found: {len(compressed_docs)} | Latency: {latency:.3f}s | Query: {rewritten_query}")
        return compressed_docs
    except Exception as e:
        logger.error(f"Error during RAG retrieve_docs execution: {e}", exc_info=True)
        return []