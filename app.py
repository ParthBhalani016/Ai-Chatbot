import os
import re
import time
import streamlit as st

from chatbot.logger import get_logger
logger = get_logger("App")

from chatbot.pdf_processor import process_pdf
from database import (
    create_table,
    save_message,
    clear_chat_history,
    load_messages,
    create_session,
    list_sessions,
    rename_session,
    delete_session,
    search_sessions_by_keyword
)
from dashboard import show_dashboard

# -----------------------------
# TRY IMPORTING GEMINI / LLM ENGINE
# -----------------------------
try:
    from chatbot.llm import get_response
    AI_READY = True
except Exception as e:
    AI_READY = False
    AI_ERROR = str(e)

# Initialize DB Tables & Migrations
create_table()

# Run Startup Health Checks
from chatbot.health import run_health_checks
health_report = run_health_checks()
if health_report["status"] == "unhealthy":
    st.error("⚠️ System Startup Health Check Failed:")
    for err in health_report["errors"]:
        st.write(f"- {err}")
    st.info("Please resolve the directory permissions or configuration errors listed above before using the application.")
    st.stop()
elif health_report["status"] == "degraded":
    st.warning("⚠️ Degraded System Performance:")
    for warn in health_report["warnings"]:
        st.write(f"- {warn}")

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AI Friend - Premium Assistant",
    page_icon="🤖",
    layout="wide"
)

# Load Custom Premium Stylesheet
if os.path.exists("style.css"):
    with open("style.css", "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# Helper: Client Copy Component
def client_copy_button(text, unique_id):
    """
    Injects a modern HTML/JS button to copy text directly to the client's clipboard.
    """
    import html
    escaped_text = html.escape(text).replace("`", "\\`").replace("$", "\\$")
    js_code = f"""
    <button id="copy-btn-{unique_id}" style="
        background-color: #27272a;
        color: #a1a1aa;
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 4px 10px;
        border-radius: 6px;
        cursor: pointer;
        font-family: inherit;
        font-size: 11px;
        transition: all 0.2s;
        display: inline-flex;
        align-items: center;
        gap: 4px;
    ">📋 Copy Response</button>
    <script>
        document.getElementById('copy-btn-{unique_id}').addEventListener('click', function() {{
            const textToCopy = `{escaped_text}`;
            navigator.clipboard.writeText(textToCopy).then(function() {{
                const btn = document.getElementById('copy-btn-{unique_id}');
                btn.innerText = '✅ Copied!';
                btn.style.borderColor = '#22c55e';
                btn.style.color = '#22c55e';
                setTimeout(() => {{
                    btn.innerText = '📋 Copy Response';
                    btn.style.borderColor = 'rgba(255, 255, 255, 0.08)';
                    btn.style.color = '#a1a1aa';
                }}, 2000);
            }}).catch(function(err) {{
                console.error('Could not copy text: ', err);
            }});
        }});
    </script>
    """
    st.components.v1.html(js_code, height=30)


# Helper: Delete last user/bot exchange when regenerating
def delete_last_exchange(session_id):
    try:
        from database import get_db_connection
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            DELETE FROM chat_history 
            WHERE id IN (SELECT id FROM chat_history WHERE session_id = ? ORDER BY id DESC LIMIT 2)
        """, (session_id,))
        conn.commit()
        conn.close()
    except Exception as e:
        print("Error resetting database for regeneration:", e)


# Helper: Format conversation history for export
def format_chat_for_export(messages, fmt):
    output = ""
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        output += f"### {role}\n{msg['content']}\n\n"
    return output


# -----------------------------
# INITIALIZE SESSION STATES
# -----------------------------
if "current_session" not in st.session_state:
    st.session_state.current_session = "default"

if "user_preferences" not in st.session_state:
    st.session_state.user_preferences = {
        "language": "English",
        "tone": "Professional",
        "length": "Medium",
        "format": "Markdown"
    }

# -----------------------------
# SIDEBAR UI
# -----------------------------
with st.sidebar:
    # Premium Project Logo
    st.markdown("""
        <div class="logo-container">
            <span style="font-size: 32px;">🤖</span>
            <span class="logo-text">AI Friend</span>
        </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["Chat", "Dashboard"]
    )

    st.markdown("---")

    # 1. Multi Chat Sessions UI
    st.subheader("💬 Conversations")
    
    # 5. Search Chat keyword input
    search_keyword = st.text_input("🔍 Search Conversations", placeholder="Search keyword...")
    
    # List session choices based on search
    if search_keyword:
        found_sessions = search_sessions_by_keyword(search_keyword)
        session_choices = {title: sid for sid, title in found_sessions}
        if not session_choices:
            st.caption("No matching conversations found.")
    else:
        active_sessions = list_sessions()
        session_choices = {title: sid for sid, title, _ in active_sessions}

    # Render session switch dropdown
    if session_choices:
        # Resolve index in list
        keys_list = list(session_choices.keys())
        values_list = list(session_choices.values())
        
        try:
            curr_idx = values_list.index(st.session_state.current_session)
        except ValueError:
            curr_idx = 0
            st.session_state.current_session = values_list[0] if values_list else "default"

        selected_title = st.selectbox(
            "Select Session", 
            keys_list, 
            index=curr_idx,
            label_visibility="collapsed",
            key="session_switch_selectbox"
        )
        new_session_id = session_choices[selected_title]
        if new_session_id != st.session_state.current_session:
            st.session_state.current_session = new_session_id
            if "current_session_loaded" in st.session_state:
                del st.session_state.current_session_loaded
            st.rerun()

    # Create Session button
    if st.button("➕ New Chat Session", use_container_width=True):
        new_sid = f"chat_{int(time.time())}"
        create_session(new_sid, "New Chat")
        st.session_state.current_session = new_sid
        st.toast("Created new conversation!")
        st.rerun()

    # Rename & Delete chat options
    with st.expander("⚙️ Manage Active Session"):
        new_name = st.text_input("Rename Chat Title", placeholder="Enter new title...")
        if st.button("Rename Title", use_container_width=True):
            if new_name.strip():
                rename_session(st.session_state.current_session, new_name.strip())
                st.toast("Chat renamed successfully!")
                st.rerun()
                
        if st.button("🗑️ Delete Current Chat", use_container_width=True, type="primary"):
            if st.session_state.current_session == "default":
                st.error("Cannot delete default conversation.")
            else:
                delete_session(st.session_state.current_session)
                st.session_state.current_session = "default"
                if "current_session_loaded" in st.session_state:
                    del st.session_state.current_session_loaded
                st.toast("Conversation deleted successfully!")
                st.rerun()

    # 13. User Preferences UI
    with st.expander("🛠️ Personalization Preferences"):
        st.session_state.user_preferences["language"] = st.selectbox(
            "Language", 
            ["English", "Spanish", "French", "German", "Hindi", "Chinese"], 
            index=["English", "Spanish", "French", "German", "Hindi", "Chinese"].index(st.session_state.user_preferences["language"])
        )
        st.session_state.user_preferences["tone"] = st.selectbox(
            "Response Tone", 
            ["Professional", "Casual", "Creative", "Academic"],
            index=["Professional", "Casual", "Creative", "Academic"].index(st.session_state.user_preferences["tone"])
        )
        st.session_state.user_preferences["length"] = st.selectbox(
            "Response Detail", 
            ["Short/Concise", "Medium", "Detailed/Long"],
            index=["Short/Concise", "Medium", "Detailed/Long"].index(st.session_state.user_preferences["length"])
        )
        st.session_state.user_preferences["format"] = st.selectbox(
            "Primary Structure", 
            ["Markdown", "Bullet lists", "Paragraphs", "Tables when useful"],
            index=["Markdown", "Bullet lists", "Paragraphs", "Tables when useful"].index(st.session_state.user_preferences["format"])
        )

    # 12. Conversation Export UI
    with st.expander("📤 Export Conversation"):
        export_fmt = st.selectbox("Format", ["Markdown (.md)", "Plain Text (.txt)"])
        history_msgs = load_messages(st.session_state.current_session)
        
        # Format helper dict to clean output role keys for Streamlit
        cleaned_msgs = []
        for role, msg in history_msgs:
            cleaned_msgs.append({"role": "user" if role.lower() == "user" else "assistant", "content": msg})
            
        export_text = format_chat_for_export(cleaned_msgs, export_fmt)
        
        mime_type = "text/markdown" if "md" in export_fmt else "text/plain"
        file_ext = "md" if "md" in export_fmt else "txt"
        
        st.download_button(
            label="Download Conversation",
            data=export_text,
            file_name=f"chat_export_{st.session_state.current_session}.{file_ext}",
            mime=mime_type,
            use_container_width=True
        )

    st.markdown("---")

    # PDF Uploader Section
    st.subheader("📁 Upload Documents")
    uploaded_file = st.file_uploader(
        "Upload a PDF to query",
        type=["pdf"],
        label_visibility="collapsed"
    )

    # PDF Card Display
    if "pdf_processed" in st.session_state and st.session_state.pdf_processed:
        filename = st.session_state.get("pdf_filename", "uploaded.pdf")
        filesize = st.session_state.get("pdf_filesize", "Unknown size")
        
        # Get chunks count
        try:
            from chatbot.rag import get_vector_store
            db = get_vector_store()
            num_chunks = db.index.ntotal if db is not None else 0
        except Exception:
            num_chunks = 0
            
        pdf_card_html = f"""
        <div class="pdf-card">
            <div class="pdf-header">
                <div class="pdf-icon">📄</div>
                <div class="pdf-details">
                    <div class="pdf-name" title="{filename}">{filename}</div>
                    <div class="pdf-size">{filesize}</div>
                </div>
            </div>
            <div class="pdf-status">
                <span style="color: #22c55e;">●</span> <span>Status: Fully Indexed</span>
            </div>
            <div class="pdf-status" style="margin-top: 2px;">
                <span style="color: #2563eb;">●</span> <span>Chunks: {num_chunks} segments</span>
            </div>
        </div>
        """
        st.markdown(pdf_card_html, unsafe_allow_html=True)
    elif uploaded_file:
        # Show uploaded but not indexed status if processing hasn't run
        size_bytes = len(uploaded_file.getbuffer())
        filesize = f"{size_bytes / 1024:.1f} KB" if size_bytes < 1024 * 1024 else f"{size_bytes / (1024 * 1024):.1f} MB"
        pdf_card_html = f"""
        <div class="pdf-card">
            <div class="pdf-header">
                <div class="pdf-icon">📄</div>
                <div class="pdf-details">
                    <div class="pdf-name" title="{uploaded_file.name}">{uploaded_file.name}</div>
                    <div class="pdf-size">{filesize}</div>
                </div>
            </div>
            <div class="pdf-status">
                <span style="color: #f59e0b;">●</span> <span>Status: Uploaded</span>
            </div>
        </div>
        """
        st.markdown(pdf_card_html, unsafe_allow_html=True)

    st.markdown("---")

    # Clear Chat Button styled in CSS
    if st.button("🧹 Clear Chat History", use_container_width=True):
        clear_chat_history(st.session_state.current_session)
        if "current_session_loaded" in st.session_state:
            del st.session_state.current_session_loaded
        st.toast("Chat history cleared successfully!")
        st.rerun()

# -----------------------------
# DASHBOARD PAGE
# -----------------------------
if page == "Dashboard":
    show_dashboard()
    st.stop()

# -----------------------------
# CHAT PAGE
# -----------------------------
# -----------------------------
# CHAT PAGE WELCOME OR HEADER
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Load historical database messages once per session switch
if "current_session_loaded" not in st.session_state or st.session_state.current_session_loaded != st.session_state.current_session:
    st.session_state.messages = []
    try:
        db_messages = load_messages(st.session_state.current_session)
        for role, msg in db_messages:
            st_role = "user" if role.lower() == "user" else "assistant"
            st.session_state.messages.append({
                "role": st_role,
                "content": msg,
                "sources": []
            })
    except Exception as e:
        st.error("Unable to connect to database.")
    st.session_state.current_session_loaded = st.session_state.current_session

if not st.session_state.messages:
    # Render Welcome Screen
    st.markdown("""
        <div class="welcome-container">
            <div class="welcome-title">AI Friend</div>
            <div class="welcome-subtitle">Your intelligent AI assistant with long-term memory, document understanding, and general knowledge.</div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div style='max-width: 700px; margin: 0 auto 1.5rem auto; text-align: center; font-weight: 600; color: var(--text-secondary); font-size: 15px;'>Suggested Prompts</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📄 Summarize my PDF\n\nExtract key insights from your documents", key="s_pdf", use_container_width=True):
            st.session_state.suggested_prompt = "Summarize my PDF"
            st.rerun()
        if st.button("🧠 Explain Machine Learning\n\nLearn core concepts in simple terms", key="s_ml", use_container_width=True):
            st.session_state.suggested_prompt = "Explain Machine Learning"
            st.rerun()
    with col2:
        if st.button("👤 Remember my name\n\nTest my long-term memory capabilities", key="s_name", use_container_width=True):
            st.session_state.suggested_prompt = "Remember my name"
            st.rerun()
        if st.button("💼 Help me prepare for interviews\n\nPractice common interview questions", key="s_interview", use_container_width=True):
            st.session_state.suggested_prompt = "Help me prepare for interviews"
            st.rerun()
else:
    st.markdown("<h1 style='text-align: center; margin-bottom: 2rem;'>🤖 AI Friend</h1>", unsafe_allow_html=True)

if not AI_READY:
    st.error("LLM Import Failed")
    st.code(AI_ERROR)
    st.stop()

# -----------------------------
# PDF PROCESSING AND STEPPED PROGRESS
# -----------------------------
if uploaded_file and "pdf_processed" not in st.session_state:
    from config import UPLOAD_FOLDER
    
    # Security: Validate file size (Max 15MB)
    MAX_FILE_SIZE_MB = 15
    size_bytes = len(uploaded_file.getbuffer())
    if size_bytes > MAX_FILE_SIZE_MB * 1024 * 1024:
        st.error(f"❌ Upload rejected: File size exceeds the {MAX_FILE_SIZE_MB}MB limit.")
        st.stop()

    st.session_state.pdf_filename = uploaded_file.name
    if size_bytes < 1024 * 1024:
        st.session_state.pdf_filesize = f"{size_bytes / 1024:.1f} KB"
    else:
        st.session_state.pdf_filesize = f"{size_bytes / (1024 * 1024):.1f} MB"

    # Sanitize filename to prevent path traversal
    safe_name = re.sub(r'[^a-zA-Z0-9_.-]', '_', uploaded_file.name)
    pdf_path = os.path.join(UPLOAD_FOLDER, safe_name)

    try:
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
    except Exception as e:
        st.error(f"❌ Failed to save uploaded file: {e}")
        st.stop()

    # Premium Stepped Process Status
    with st.status("📁 Processing PDF document...", expanded=True) as status:
        st.write("📤 Uploading PDF to system...")
        time.sleep(0.4)
        st.write("⚙️ Parsing text layout & structure...")
        time.sleep(0.4)
        st.write("🧠 Generating sentence embeddings...")
        
        try:
            process_pdf(pdf_path)
            st.write("💾 Indexing database chunks...")
            time.sleep(0.4)
            status.update(label="✅ Document successfully processed and indexed!", state="complete", expanded=False)
            st.session_state.pdf_processed = True
            st.toast("Document Indexed Successfully!")
        except Exception as e:
            status.update(label="❌ Document processing failed!", state="error", expanded=True)
            st.error(f"Indexing Error: {str(e)}")
            # Cleanup temporary file if indexing failed
            if os.path.exists(pdf_path):
                try:
                    os.remove(pdf_path)
                except:
                    pass
            st.stop()

    st.rerun()

# Loaded messages list now parsed, rendering history next

# -----------------------------
# DISPLAY CHAT HISTORY
# -----------------------------
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # If assistant message, render sources + feedback + copy buttons
        if message["role"] == "assistant":
            # Show sources under bubble
            sources = message.get("sources", [])
            if sources:
                st.markdown(
                    "<div class='sources-container'><b>Sources:</b> " + 
                    "".join(f"<span class='source-tag'>Page {p}</span>" for p in sources) + 
                    "</div>", 
                    unsafe_allow_html=True
                )
            
            # Action row
            col_fb1, col_fb2, col_copy, col_regen, col_space = st.columns([1, 1, 3, 3, 10])
            with col_fb1:
                if st.button("👍", key=f"up_{idx}"):
                    st.toast("Thank you for your feedback! 👍")
            with col_fb2:
                if st.button("👎", key=f"down_{idx}"):
                    st.toast("Feedback registered! 👎")
            with col_copy:
                client_copy_button(message["content"], f"copy_{idx}")
                
            # Only show regenerate button for the last message
            is_last_message = (idx == len(st.session_state.messages) - 1)
            if is_last_message and len(st.session_state.messages) >= 2:
                with col_regen:
                    if st.button("🔄 Regenerate", key=f"regen_{idx}"):
                        delete_last_exchange(st.session_state.current_session)
                        last_user_content = st.session_state.messages[-2]["content"]
                        st.session_state.messages = st.session_state.messages[:-2]
                        st.session_state.regenerate_query = last_user_content
                        st.rerun()

# -----------------------------
# CHAT INPUT & BOT GENERATION
# -----------------------------
# Helper: update thinking animation text
def update_thinking_state(placeholder, text):
    placeholder.markdown(f"""
        <div class="thinking-container">
            <span class="thinking-text">{text}</span>
            <div class="thinking-dots">
                <div class="thinking-dot"></div>
                <div class="thinking-dot"></div>
                <div class="thinking-dot"></div>
            </div>
        </div>
    """, unsafe_allow_html=True)

# -----------------------------
# CHAT INPUT & BOT GENERATION
# -----------------------------
if "suggested_prompt" in st.session_state:
    query_text = st.session_state.suggested_prompt
    del st.session_state.suggested_prompt
    prompt = query_text
elif st.session_state.get("regenerate_query"):
    query_text = st.session_state.regenerate_query
    del st.session_state["regenerate_query"]
    prompt = query_text
else:
    prompt = st.chat_input("Ask anything about your documents or general knowledge...")
    query_text = prompt

if prompt:
    # Append user question to session state and database history
    st.session_state.messages.append({"role": "user", "content": query_text})
    
    # Draw user message immediately
    with st.chat_message("user"):
        st.markdown(query_text)

    # Bot response block
    with st.chat_message("assistant"):
        # 1. Custom CSS Thinking animation
        thinking_placeholder = st.empty()
        update_thinking_state(thinking_placeholder, "Retrieving memory...")

        # 2. Call backend LLM with session ID and user preferences
        sources = []
        full_response = ""
        placeholder = st.empty()
        
        try:
            from chatbot.llm import get_response_stream
            response_stream = get_response_stream(
                query_text, 
                session_id=st.session_state.current_session, 
                user_preferences=st.session_state.user_preferences
            )
            
            for event in response_stream:
                if event["type"] == "status":
                    update_thinking_state(thinking_placeholder, event["value"])
                elif event["type"] == "sources":
                    sources = event["value"]
                elif event["type"] == "chunk":
                    thinking_placeholder.empty()
                    full_response += event["value"]
                    placeholder.markdown(full_response + "▌")
        except Exception as e:
            thinking_placeholder.empty()
            logger.error(f"Error streaming response: {e}", exc_info=True)
            full_response = f"⚠️ Unable to connect. OpenRouter might be unavailable or rate-limited. Retrying..."
            placeholder.markdown(full_response)

        placeholder.markdown(full_response)

        # 6. Save assistant response including sources
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources
        })

        st.rerun()