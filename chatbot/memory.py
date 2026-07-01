import os
import re
import json
import time
from openai import OpenAI
from database import load_messages, save_message
from config import OPENROUTER_API_KEY, MODEL_NAME
from chatbot.logger import get_logger

logger = get_logger("MemoryEngine")

# Initialize OpenAI client safely for summary and fact extraction tasks
try:
    client = OpenAI(
        api_key=OPENROUTER_API_KEY or "missing_key",
        base_url="https://openrouter.ai/api/v1"
    )
except Exception as e:
    logger.error(f"Failed to initialize OpenAI client in MemoryEngine: {e}", exc_info=True)
    client = None


def resolve_query_context(question, chat_history):
    """
    Resolves follow-up pronouns and reference terms in the query based on the chat history.
    Rewrites the question into a self-contained search query.
    """
    if not chat_history or len(question.strip().split()) <= 2:
        return question

    # Detect presence of common reference pronouns or follow-up terms
    pronouns = {"it", "that", "this", "same", "again", "continue", "them", "they", "there", "here", "former", "latter"}
    words = set(re.findall(r"\b\w+\b", question.lower()))
    if not words.intersection(pronouns):
        return question

    if not OPENROUTER_API_KEY or not client:
        logger.warning("Skipping query context resolution: OpenRouter API key is missing.")
        return question

    try:
        prompt = f"""You are a conversational query rewriting assistant.
Given a Conversation History and a User Follow-up Question, rewrite the question to be a self-contained search query that incorporates all necessary context from the history.
Do NOT answer the question. Just return the rewritten question text.

Conversation History:
{chat_history}

User Follow-up Question:
{question}

Self-Contained Query:"""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            timeout=15.0
        )
        rewritten = response.choices[0].message.content.strip()
        if rewritten:
            logger.info(f"Query resolved from '{question}' to '{rewritten}'")
            return rewritten
    except Exception as e:
        logger.error(f"Failed to resolve query context due to API error: {e}")
    return question


class ChatMemory:
    def __init__(self, session_id="default"):
        """
        1. Multi Chat Sessions: Initialize ChatMemory with a distinct session_id
        so that each chat has isolated memory lists and cache files.
        """
        self.session_id = session_id
        safe_id = "".join(c for c in session_id if c.isalnum() or c in ("-", "_")).strip()
        self.cache_file = f"data/memory_cache_{safe_id}.json"
        self._ensure_cache_exists()

    def _ensure_cache_exists(self):
        os.makedirs("data", exist_ok=True)
        if not os.path.exists(self.cache_file):
            self._save_cache({"summary": "", "facts": [], "last_summarized_idx": 0})

    def _load_cache(self):
        try:
            with open(self.cache_file, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read memory cache for session {self.session_id}: {e}")
            return {"summary": "", "facts": [], "last_summarized_idx": 0}

    def _save_cache(self, data):
        try:
            with open(self.cache_file, "w") as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to save memory cache file for session {self.session_id}: {e}")

    # ==========================================
    # SPLIT OPERATION 1: Instant DB save (no API calls)
    # ==========================================
    def save_message_only(self, role, message):
        """
        Saves a message to the database WITHOUT triggering fact extraction.
        This is the fast path — zero API calls, zero blocking.
        """
        try:
            save_message(role, message, self.session_id)
        except Exception as e:
            logger.error(f"Failed to write message to database: {e}", exc_info=True)

    # ==========================================
    # SPLIT OPERATION 2: Deferred fact extraction (OpenRouter API call)
    # ==========================================
    def extract_facts_if_needed(self, message):
        """
        Checks if the message contains personal detail keywords and extracts facts.
        This should be called AFTER the response has been streamed to avoid blocking.
        """
        lower_msg = message.lower()
        personal_keywords = {
            "my name", "i am", "i'm", "my favorite", "i work as", "i prefer", "my job", "my profession",
            "i like", "call me", "remember that", "remember this", "save this", "i live in", "i was born",
            "my hobby", "my hobbies", "my age", "i study", "my email", "my phone", "i work at", "i am a",
            "i'm a", "my surname", "my last name", "my nickname", "i love to", "i hate", "i dislike",
            "my interest", "my goal", "my dream"
        }
        if any(k in lower_msg for k in personal_keywords):
            self._update_facts(message)

    # ==========================================
    # BACKWARD COMPATIBLE: Original add_message
    # ==========================================
    def add_message(self, role, message):
        """
        Saves user and bot messages under the active session_id.
        For user messages with personal keywords, also extracts facts.
        NOTE: For performance-critical paths, use save_message_only() + extract_facts_if_needed() separately.
        """
        self.save_message_only(role, message)

        # Trigger fact extraction only for user messages containing personal details keywords
        if role.lower() == "user":
            self.extract_facts_if_needed(message)

    def _update_facts(self, new_message):
        """
        Extracts user details from the new message and integrates them with the profile facts list.
        """
        if not OPENROUTER_API_KEY or not client:
            return

        cache = self._load_cache()
        facts = cache.get("facts", [])

        try:
            prompt = f"""You are an AI profile manager.
Given the existing facts about the user and a new message, extract any new user facts (e.g. name, goals, preferences, job).
Integrate them with the existing facts. Remove duplicates or outdated/superseded facts.
CRITICAL: Do NOT delete, omit, or overwrite any existing facts unless they are explicitly contradicted or updated by the new message. Keep all other unrelated facts exactly as they are. Do not hallucinate or assume facts.
Return the updated facts as a JSON array of strings. Do not include markdown code block formatting in your response, just return the raw JSON array.

Existing Facts:
{json.dumps(facts)}

New User Message:
"{new_message}"

Updated Facts (JSON Array):"""

            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                timeout=15.0
            )
            resp_content = response.choices[0].message.content.strip()
            
            # Clean potential JSON wrappers
            if resp_content.startswith("```"):
                resp_content = re.sub(r"^```json\s*", "", resp_content)
                resp_content = re.sub(r"^```\s*", "", resp_content)
                resp_content = re.sub(r"\s*```$", "", resp_content)

            updated_facts = json.loads(resp_content)
            if isinstance(updated_facts, list):
                cache["facts"] = updated_facts
                self._save_cache(cache)
                logger.info(f"Updated user profile facts for session {self.session_id}")
        except Exception as e:
            logger.error(f"Failed to update profile facts: {e}")

    def _cleanup_messages(self, messages):
        """
        Filters out empty, corrupted, or duplicated dialogue lines from history.
        """
        cleaned = []
        seen = set()
        for role, msg in messages:
            if not msg or not msg.strip():
                continue
            msg_normalized = " ".join(msg.strip().lower().split())
            if msg_normalized in seen:
                continue
            seen.add(msg_normalized)
            cleaned.append((role, msg.strip()))
        return cleaned

    def _generate_summary(self, messages_to_summarize):
        """
        Runs a summarization request on older dialogue turns.
        """
        if not OPENROUTER_API_KEY or not client:
            return ""

        history_str = ""
        for role, msg in messages_to_summarize:
            history_str += f"{role}: {msg}\n"

        try:
            prompt = f"""You are a conversation summarization assistant.
Summarize the following chat history in a concise paragraph.
Focus on key questions asked, decisions made, and topics discussed (e.g. specific programming languages, PDF documents discussed, user preferences).
Avoid listing conversational pleasantries.

Chat History:
{history_str}

Concise Summary:"""

            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                timeout=20.0
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Failed to generate conversation summary: {e}")
            return ""

    def run_deferred_summary(self):
        """
        Generates a summary of older messages if needed. 
        Call this AFTER the response has been streamed — never during.
        """
        try:
            messages = load_messages(self.session_id)
            messages = self._cleanup_messages(messages)
            cache = self._load_cache()
            last_summarized_idx = cache.get("last_summarized_idx", 0)
            
            recent_count = 4
            total_msgs = len(messages)
            
            if total_msgs > recent_count:
                to_summarize_limit = total_msgs - recent_count
                if to_summarize_limit > last_summarized_idx:
                    new_summary = self._generate_summary(messages[:to_summarize_limit])
                    if new_summary:
                        cache["summary"] = new_summary
                        cache["last_summarized_idx"] = to_summarize_limit
                        self._save_cache(cache)
                        logger.info(f"Deferred summary generated for session {self.session_id}")
        except Exception as e:
            logger.error(f"Error in deferred summary generation: {e}")

    def get_context(self, exclude_last=False):
        """
        Compiles the persistent conversation memory including user facts,
        older dialogue summaries, and raw recent messages for this session_id.
        
        IMPORTANT: This method NO LONGER triggers summary generation.
        Summary generation is deferred to run_deferred_summary().
        """
        try:
            messages = load_messages(self.session_id)
        except Exception as e:
            logger.error(f"Error loading chat messages for memory context: {e}")
            return ""

        messages = self._cleanup_messages(messages)
        if exclude_last and messages:
            messages = messages[:-1]

        cache = self._load_cache()
        summary = cache.get("summary", "")
        facts = cache.get("facts", [])

        # Build context template
        context_str = ""
        if facts:
            context_str += "### USER PROFILE & KNOWN FACTS:\n"
            for fact in facts:
                context_str += f"- {fact}\n"
            context_str += "\n"

        if not messages:
            if summary:
                context_str += f"### SUMMARY OF PAST CONVERSATION:\n{summary}\n\n"
            return context_str

        # Retain the last 4 messages as exact raw recent history (reduced from 6)
        recent_count = 4
        total_msgs = len(messages)

        if total_msgs > recent_count:
            recent_messages = messages[-recent_count:]
        else:
            recent_messages = messages

        if summary:
            context_str += f"### SUMMARY OF PAST CONVERSATION:\n{summary}\n\n"

        context_str += "### RECENT CONVERSATION HISTORY:\n"
        for role, msg in recent_messages:
            context_str += f"{role}: {msg}\n"

        return context_str