import os
import time
import json
import re
import random
from openai import OpenAI

from chatbot.rag import retrieve_docs
from chatbot.memory import ChatMemory, resolve_query_context
from config import OPENROUTER_API_KEY, MODEL_NAME
from chatbot.logger import get_logger
from database import load_messages, rename_session, save_token_usage, save_message

logger = get_logger("LLMEngine")

try:
    client = OpenAI(
        api_key=OPENROUTER_API_KEY or "missing_key",
        base_url="https://openrouter.ai/api/v1"
    )
except Exception as e:
    logger.error(f"Failed to initialize OpenAI client: {e}", exc_info=True)
    client = None

# ==========================================
# MODULE-LEVEL SINGLETONS (avoid per-request init)
# ==========================================
from chatbot.tools import ToolManager
_tool_manager = ToolManager()

# Greeting response pool for natural variety
_GREETING_RESPONSES = [
    "Hello! 👋 How can I help you today?",
    "Hey there! 👋 What can I do for you?",
    "Hi! 😊 How can I assist you today?",
    "Hello! Ready to help — what's on your mind?",
    "Hey! 👋 What would you like to know?",
]

_FAREWELL_RESPONSES = [
    "Goodbye! 👋 Have a great day!",
    "See you later! 😊 Take care!",
    "Bye! Feel free to come back anytime.",
    "Goodbye! 👋 It was great chatting with you.",
]

_THANKS_RESPONSES = [
    "You're welcome! 😊 Let me know if you need anything else.",
    "Happy to help! 👍 Anything else?",
    "Glad I could help! Feel free to ask anytime.",
    "You're welcome! 😊",
]


def estimate_cost(prompt_tokens, completion_tokens, model_name):
    """
    Calculates estimated cost of the LLM request based on tokens and model type.
    """
    if "free" in model_name:
        return 0.0
    prompt_rate = 0.075 / 1_000_000
    completion_rate = 0.30 / 1_000_000
    return (prompt_tokens * prompt_rate) + (completion_tokens * completion_rate)


def generate_chat_title(first_question):
    """
    Generates a short title for a new chat session with a fast timeout.
    """
    if not OPENROUTER_API_KEY or not client:
        return "New Conversation"
    try:
        prompt = f"Generate a short, concise, 3-5 word title summarizing the user question: '{first_question}'. Do not include quotation marks or code formatting. Return ONLY the title text."
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            timeout=4.0
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Error generating chat title: {e}")
        return "New Conversation"


# ==========================================
# LOCAL INTELLIGENT ROUTER (zero API calls)
# ==========================================
def _classify_greeting(query: str) -> str | None:
    """Returns a greeting category or None. Pure Python, no API calls."""
    q = re.sub(r'[^\w\s]', '', query.lower().strip())
    
    greetings = {
        "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
        "greetings", "howdy", "sup", "whats up", "hiya", "yo"
    }
    farewells = {
        "bye", "goodbye", "good bye", "see you", "see ya", "later", "take care"
    }
    thanks = {
        "thanks", "thank you", "thank you so much", "thx", "ty", "thanks a lot",
        "much appreciated", "appreciate it"
    }
    
    if q in greetings or (len(q.split()) <= 2 and any(w in greetings for w in q.split())):
        return "greeting"
    if q in farewells or (len(q.split()) <= 3 and any(w in farewells for w in q.split())):
        return "farewell"
    if q in thanks or (len(q.split()) <= 4 and any(w in thanks for w in q.split())):
        return "thanks"
    return None


def _is_math_query(query: str) -> bool:
    q = query.strip()
    if not q:
        return False
    if re.match(r'^[\d\s+\-*/().%]+$', q):
        if any(op in q for op in ['+', '-', '*', '/', '%']) and any(c.isdigit() for c in q):
            return True
    return False


def _is_memory_query(query: str) -> bool:
    q = query.lower().strip()
    memory_keywords = [
        "my name", "who am i", "do you know me", "my job", "my work", "where do i work",
        "what is my name", "what did i tell you", "remember this", "what do you know about me",
        "my preference", "my favorite"
    ]
    return any(kw in q for kw in memory_keywords)


def get_response_stream(question, session_id="default", user_preferences=None):
    """
    Generates a conversational response stream with intelligent routing.
    
    PERFORMANCE ARCHITECTURE:
    - Greeting/Math: Zero API calls, zero FAISS, zero memory load (<1s)
    - Memory queries: Single API call with facts injection
    - General knowledge: Single API call, no RAG
    - Document queries: FAISS search + single API call
    
    Title generation and fact extraction are DEFERRED to post-response.
    """
    start_time = time.time()

    # ==========================================
    # FAST PATH 1: GREETINGS (Target: <1s, zero API calls)
    # ==========================================
    greeting_type = _classify_greeting(question)
    if greeting_type is not None:
        logger.info(f"FAST PATH: greeting ({greeting_type}) for: '{question}'")
        
        if greeting_type == "farewell":
            answer = random.choice(_FAREWELL_RESPONSES)
        elif greeting_type == "thanks":
            answer = random.choice(_THANKS_RESPONSES)
        else:
            answer = random.choice(_GREETING_RESPONSES)
        
        yield {"type": "sources", "value": []}
        yield {"type": "chunk", "value": answer}
        
        # Save messages to DB (no API calls)
        try:
            save_message("User", question, session_id)
            save_message("Bot", answer, session_id)
        except Exception as e:
            logger.error(f"Failed to save greeting messages: {e}")
        
        # Deferred title for new sessions
        try:
            db_msgs = load_messages(session_id)
            if len(db_msgs) <= 2:
                rename_session(session_id, "Greeting")
        except Exception:
            pass
        
        latency = time.time() - start_time
        save_token_usage(session_id, 0, 0, 0.0, latency)
        logger.info(f"FAST PATH complete | Latency: {latency:.3f}s")
        return

    # ==========================================
    # FAST PATH 2: MATH (Target: <1s, zero API calls)
    # ==========================================
    if _is_math_query(question):
        logger.info(f"FAST PATH: math for: '{question}'")
        
        yield {"type": "status", "value": "Calculating..."}
        clean_expr = re.sub(r'[^0-9+\-*/().%]', '', question).strip()
        try:
            result = eval(clean_expr, {"__builtins__": None}, {})
            answer = f"**Calculator Result:** `{clean_expr}` = **{result}**"
        except Exception as e:
            answer = f"Error evaluating expression: {str(e)}"
        
        yield {"type": "sources", "value": []}
        yield {"type": "chunk", "value": answer}
        
        try:
            save_message("User", question, session_id)
            save_message("Bot", answer, session_id)
        except Exception as e:
            logger.error(f"Failed to save math messages: {e}")
        
        try:
            db_msgs = load_messages(session_id)
            if len(db_msgs) <= 2:
                rename_session(session_id, "Math Calculation")
        except Exception:
            pass
        
        latency = time.time() - start_time
        save_token_usage(session_id, 0, 0, 0.0, latency)
        logger.info(f"FAST PATH complete | Latency: {latency:.3f}s")
        return

    # ==========================================
    # STANDARD PATH: Requires OpenRouter API
    # ==========================================
    if not OPENROUTER_API_KEY or not client:
        logger.error("API call aborted: OPENROUTER_API_KEY is missing.")
        yield {"type": "chunk", "value": "Error: OpenRouter API key is missing. Please set it in your environment or .env file."}
        return

    memory = ChatMemory(session_id)
    
    # Save user message to DB immediately (NO fact extraction — deferred to post-response)
    try:
        memory.save_message_only("User", question)
    except Exception as e:
        logger.error(f"Failed to save user message: {e}")

    try:
        # ==========================================
        # ROUTE CLASSIFICATION (local Python, no API calls)
        # ==========================================
        route = "general_knowledge"  # default
        
        if _is_memory_query(question):
            route = "memory"
        else:
            query_lower = question.lower().strip()
            doc_keywords = {
                "document", "pdf", "page", "chapter", "file", "uploaded", "paper",
                "summarize", "summary", "resume", "cv", "contract"
            }
            has_doc_kw = any(kw in query_lower for kw in doc_keywords)
            
            if has_doc_kw:
                route = "document"
            else:
                gk_indicators = [
                    "who is", "who was", "what is", "what are", "where is", "where was",
                    "explain", "who won", "how does", "tell me about", "define", "describe"
                ]
                if any(query_lower.startswith(gk) for gk in gk_indicators):
                    route = "general_knowledge"
                else:
                    # Check if vector store exists — only NOW, not at the top
                    from chatbot.rag import get_vector_store
                    db = get_vector_store()
                    if db is not None:
                        route = "document"
                    else:
                        route = "general_knowledge"

        logger.info(f"Route: '{route}' | Query: '{question}'")

        # ==========================================
        # MEMORY & PRONOUN RESOLUTION (single pass)
        # ==========================================
        yield {"type": "status", "value": "Retrieving memory..."}
        chat_history = memory.get_context(exclude_last=True)
        
        resolved_question = question
        pronouns = {"it", "that", "this", "same", "again", "continue", "them", "they", "there", "here"}
        words = set(re.findall(r"\b\w+\b", question.lower()))
        if words.intersection(pronouns) and chat_history:
            resolved_question = resolve_query_context(question, chat_history)

        # ==========================================
        # RAG DOCUMENT RETRIEVAL (only for document route)
        # ==========================================
        docs = []
        sources = []
        if route == "document":
            yield {"type": "status", "value": "Searching documents..."}
            docs = retrieve_docs(resolved_question, classify=False)
            if docs:
                docs = docs[:3]  # Strictly Top-3
                sources = sorted(list(set(
                    doc.metadata.get("page", 0) + 1 
                    for doc in docs if "page" in doc.metadata
                )))
            
            if not docs:
                logger.info("RAG returned zero chunks. Falling back to general knowledge.")
                route = "general_knowledge"

        yield {"type": "sources", "value": sources}

        # ==========================================
        # BUILD OPTIMIZED PROMPT (minimal token usage)
        # ==========================================
        system_content = "You are AI Friend, a professional, helpful, and concise AI assistant. Answer accurately. If you don't know, say so honestly — never fabricate information."
        
        if user_preferences:
            system_content += f" Preferences: Language={user_preferences.get('language', 'English')}, Tone={user_preferences.get('tone', 'Professional')}, Detail={user_preferences.get('length', 'Medium')}."

        # Add tool instruction ONLY for routes that may need it
        if route in ["general_knowledge", "document"]:
            tool_descriptions = _tool_manager.get_tool_descriptions()
            system_content += f"\nIf you need real-time data, output exactly: [TOOL_CALL: web_search, query]\nNEVER say 'I searched the web' unless you actually output a TOOL_CALL.\nTools:\n{tool_descriptions}"

        messages = [{"role": "system", "content": system_content}]

        # Inject user profile facts for identity queries
        facts = memory._load_cache().get("facts", [])
        if facts:
            facts_str = "USER PROFILE FACTS:\n" + "\n".join(f"- {f}" for f in facts)
            messages.append({"role": "system", "content": facts_str})

        # Inject recent chat history (from memory context, NO second load_messages call)
        try:
            db_messages = load_messages(session_id)
            if db_messages and db_messages[-1][0].lower() == "user":
                db_messages = db_messages[:-1]
            recent_history = db_messages[-4:]  # Reduced from 6 to 4
            for role, msg in recent_history:
                messages.append({"role": "user" if role.lower() == "user" else "assistant", "content": msg})
        except Exception:
            pass

        # Inject RAG document context
        if route == "document" and docs:
            context = "DOCUMENT CONTEXT:\n"
            for i, doc in enumerate(docs):
                source = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", 0) + 1
                context += f"[Source: {source}, Page: {page}]\n{doc.page_content}\n\n"
            messages.append({
                "role": "system",
                "content": f"Answer using the document context below. Cite source filename and page number. If the context is irrelevant to the question, IGNORE it completely and answer from your own knowledge.\n\n{context}"
            })

        # Final user message
        messages.append({"role": "user", "content": question})

        yield {"type": "status", "value": "Generating answer..."}

        # ==========================================
        # OPENROUTER STREAMING CALL
        # ==========================================
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            timeout=30.0,
            stream=True
        )

        buffer = ""
        is_tool_call_possible = True
        full_answer = ""

        for chunk in response:
            content = chunk.choices[0].delta.content or ""
            if not content:
                continue

            if is_tool_call_possible:
                buffer += content
                if not buffer.startswith("["):
                    is_tool_call_possible = False
                    full_answer += buffer
                    yield {"type": "chunk", "value": buffer}
                    buffer = ""
                elif "]" in buffer:
                    tool_call_match = re.search(r'\[TOOL_CALL:\s*([a-zA-Z0-9_]+)\s*,\s*(.+)\]', buffer)
                    if tool_call_match:
                        tool_key = tool_call_match.group(1).strip()
                        tool_arg = tool_call_match.group(2).strip()
                        logger.info(f"Tool triggered: {tool_key} with arg: {tool_arg}")
                        
                        yield {"type": "status", "value": f"Executing {tool_key}..."}
                        tool_result = _tool_manager.execute_tool(tool_key, tool_arg)
                        
                        # Build follow-up prompt — STRICT: only claim search if web_search
                        search_disclaimer = ""
                        if tool_key == "web_search":
                            search_disclaimer = "You searched the web. Present the results naturally."
                        else:
                            search_disclaimer = f"You used the {tool_key} tool. NEVER claim you searched the web."
                        
                        tool_prompt = f"""You are AI Friend. {search_disclaimer}
Use the tool result below to answer the user's question conversationally and accurately.

Tool: {tool_key}
Result: {tool_result}

User Question: {question}

Answer:"""

                        yield {"type": "status", "value": "Generating answer..."}
                        second_stream = client.chat.completions.create(
                            model=MODEL_NAME,
                            messages=[{"role": "user", "content": tool_prompt}],
                            timeout=30.0,
                            stream=True
                        )
                        full_answer = ""
                        for sec_chunk in second_stream:
                            sec_content = sec_chunk.choices[0].delta.content or ""
                            if sec_content:
                                full_answer += sec_content
                                yield {"type": "chunk", "value": sec_content}

                        latency = time.time() - start_time
                        prompt_tokens = (len(str(messages)) + len(tool_prompt)) // 4
                        completion_tokens = len(full_answer) // 4
                        cost = estimate_cost(prompt_tokens, completion_tokens, MODEL_NAME)

                        try:
                            save_token_usage(session_id, prompt_tokens, completion_tokens, cost, latency)
                        except Exception as e:
                            logger.error(f"Failed to log token usage: {e}")

                        memory.save_message_only("Bot", full_answer)
                        
                        # Deferred operations (post-response)
                        _run_deferred_operations(memory, question, session_id)
                        return
                    else:
                        is_tool_call_possible = False
                        full_answer += buffer
                        yield {"type": "chunk", "value": buffer}
                        buffer = ""
                elif len(buffer) > 40:
                    is_tool_call_possible = False
                    full_answer += buffer
                    yield {"type": "chunk", "value": buffer}
                    buffer = ""
            else:
                full_answer += content
                yield {"type": "chunk", "value": content}

        if buffer:
            full_answer += buffer
            yield {"type": "chunk", "value": buffer}

        # Save metrics and bot message
        latency = time.time() - start_time
        prompt_tokens = len(str(messages)) // 4
        completion_tokens = len(full_answer) // 4
        cost = estimate_cost(prompt_tokens, completion_tokens, MODEL_NAME)

        try:
            save_token_usage(session_id, prompt_tokens, completion_tokens, cost, latency)
        except Exception as e:
            logger.error(f"Failed to log token usage: {e}")

        logger.info(f"Session: {session_id} | Route: {route} | Latency: {latency:.2f}s | Cost: ${cost:.6f}")
        memory.save_message_only("Bot", full_answer)
        
        # ==========================================
        # DEFERRED POST-RESPONSE OPERATIONS
        # ==========================================
        _run_deferred_operations(memory, question, session_id)

    except Exception as e:
        logger.error(f"Error in LLM response generation: {e}", exc_info=True)
        yield {"type": "chunk", "value": f"⚠️ AI Friend encountered a connection error. Please try again. ({str(e)})"}


def _run_deferred_operations(memory, question, session_id):
    """
    Runs expensive operations AFTER the response has been fully streamed.
    This includes: fact extraction, title generation, and summary updates.
    These never block the user from seeing the response.
    """
    # 1. Deferred fact extraction from user message
    try:
        memory.extract_facts_if_needed(question)
    except Exception as e:
        logger.error(f"Deferred fact extraction failed: {e}")

    # 2. Deferred title generation for new sessions
    try:
        db_msgs = load_messages(session_id)
        if len(db_msgs) <= 2:
            title = generate_chat_title(question)
            rename_session(session_id, title)
    except Exception as e:
        logger.error(f"Deferred title generation failed: {e}")

    # 3. Deferred summary generation if needed
    try:
        memory.run_deferred_summary()
    except Exception as e:
        logger.error(f"Deferred summary failed: {e}")


def get_response(question, session_id="default", user_preferences=None):
    """
    Generates a conversational response. Supports isolated chat session memory,
    pronoun resolution, dynamic document retrieval, tool calling, user preferences,
    and token cost metrics tracking.
    """
    stream = get_response_stream(question, session_id, user_preferences)
    text = ""
    for event in stream:
        if event["type"] == "chunk":
            text += event["value"]
    return text