import streamlit as st
import pandas as pd
from database import get_db_connection, get_token_usage_stats
from chatbot.logger import get_logger

logger = get_logger("Dashboard")

def get_chat_data():
    """
    Retrieves full chat history for reporting.
    Uses optimized shared DB connections.
    """
    conn = None
    try:
        conn = get_db_connection()
        query = """
        SELECT *
        FROM chat_history
        ORDER BY id DESC
        """
        df = pd.read_sql_query(query, conn)
        return df
    except Exception as e:
        logger.error(f"Error fetching dashboard chat data: {e}", exc_info=True)
        # Return empty dataframe with correct schema if it fails
        return pd.DataFrame(columns=["id", "role", "message", "timestamp", "session_id"])
    finally:
        if conn:
            conn.close()


def show_dashboard():
    st.title("📊 Analytics & Performance Dashboard")

    df = get_chat_data()

    if df.empty:
        st.warning("No chat history found. Start chatting to populate analytics!")
        return

    # --------------------------
    # CHAT METRICS
    # --------------------------
    total_messages = len(df)
    user_messages = len(df[df["role"].str.lower() == "user"])
    assistant_messages = len(df[df["role"].str.lower() == "bot"])

    st.subheader("💬 Chat Engagement")
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Messages", total_messages)
    col2.metric("User Messages", user_messages)
    col3.metric("Bot Responses", assistant_messages)

    st.divider()

    # --------------------------
    # TOKEN USAGE & COST AUDITING
    # --------------------------
    st.subheader("🧠 API Performance & Token Auditing")
    
    try:
        stats = get_token_usage_stats()
    except Exception as e:
        logger.error(f"Failed to fetch token usage statistics: {e}")
        stats = {
            "total_requests": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_cost": 0.0,
            "average_latency": 0.0
        }
        
    col_t1, col_t2, col_t3, col_t4 = st.columns(4)
    col_t1.metric("API Requests", stats["total_requests"])
    col_t2.metric("Prompt Tokens", f"{stats['total_prompt_tokens']:,}")
    col_t3.metric("Completion Tokens", f"{stats['total_completion_tokens']:,}")
    col_t4.metric("Estimated Cost", f"${stats['total_cost']:.5f}")

    st.metric("Average Latency per Query", f"{stats['average_latency']:.2f} seconds")

    st.divider()

    # --------------------------
    # RAG & MEMORY METRICS
    # --------------------------
    st.subheader("📚 Knowledge Base & Memory")
    col_r1, col_r2 = st.columns(2)
    
    # FAISS chunk count
    try:
        from chatbot.rag import get_vector_store
        db = get_vector_store()
        num_chunks = db.index.ntotal if db is not None else 0
    except Exception:
        num_chunks = 0
    col_r1.metric("📄 Indexed Document Chunks", num_chunks)
    
    # Memory facts count (across all sessions)
    try:
        import glob
        import json as _json
        facts_count = 0
        for cache_file in glob.glob("data/memory_cache_*.json"):
            try:
                with open(cache_file, "r") as f:
                    cache_data = _json.load(f)
                    facts_count += len(cache_data.get("facts", []))
            except Exception:
                pass
        col_r2.metric("🧠 Learned User Facts", facts_count)
    except Exception:
        col_r2.metric("🧠 Learned User Facts", 0)

    st.divider()

    # --------------------------
    # MESSAGE DISTRIBUTION
    # --------------------------
    st.subheader("📊 Message Volume")
    try:
        role_counts = df["role"].value_counts()
        st.bar_chart(role_counts)
    except Exception as e:
        logger.error(f"Failed to render message volume chart: {e}")
        st.caption("Unable to load volume chart.")

    st.divider()

    # --------------------------
    # RECENT CHAT LOGS
    # --------------------------
    st.subheader("📋 Recent Message Logs")
    st.dataframe(
        df[["role", "message", "timestamp", "session_id"]],
        use_container_width=True
    )

    st.divider()

    # --------------------------
    # DOWNLOAD HISTORY
    # --------------------------
    try:
        csv = df.to_csv(index=False)
        st.download_button(
            label="⬇️ Download Full Chat History (CSV)",
            data=csv,
            file_name="chat_history.csv",
            mime="text/csv"
        )
    except Exception as e:
        logger.error(f"Failed to create download button for CSV history: {e}")
        st.error("Failed to generate CSV export file.")