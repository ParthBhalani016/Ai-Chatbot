import os
import unittest
import sqlite3
import pandas as pd
from unittest.mock import patch, MagicMock

# Set testing database path before imports
TEST_DB_NAME = "test_chatbot.db"
import database
database.DATABASE_PATH = TEST_DB_NAME
database.DB_NAME = TEST_DB_NAME

from database import (
    create_table,
    save_message,
    load_messages,
    create_session,
    list_sessions,
    rename_session,
    delete_session,
    save_token_usage,
    get_token_usage_stats,
    get_db_connection
)

from chatbot.llm import estimate_cost
from chatbot.rag import mmr_diversity_filter, order_chunks_by_reading_flow, detect_targeted_page
from chatbot.memory import ChatMemory
from langchain_core.documents import Document

def setUpModule():
    # Ensure any residual test db is removed before starting the module tests
    if os.path.exists(TEST_DB_NAME):
        try:
            os.remove(TEST_DB_NAME)
        except:
            pass

def tearDownModule():
    # Cleanup database files
    for suffix in ["", "-journal", "-wal", "-shm"]:
        file_path = f"{TEST_DB_NAME}{suffix}"
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except:
                pass


class TestDatabaseOperations(unittest.TestCase):
    def setUp(self):
        create_table()

    def tearDown(self):
        # Clear tables after each test to keep isolated tests
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM chat_history;")
        cursor.execute("DELETE FROM chat_sessions WHERE session_id != 'default';")
        cursor.execute("DELETE FROM token_usage;")
        conn.commit()
        conn.close()

    def test_table_creation_and_index(self):
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Check tables existence
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]
        self.assertIn("chat_history", tables)
        self.assertIn("chat_sessions", tables)
        self.assertIn("token_usage", tables)
        
        # Check indices
        cursor.execute("SELECT name FROM sqlite_master WHERE type='index';")
        indices = [row[0] for row in cursor.fetchall()]
        self.assertIn("idx_chat_history_session", indices)
        self.assertIn("idx_token_usage_session", indices)
        conn.close()

    def test_save_and_load_messages(self):
        session_id = "test_session_1"
        create_session(session_id, "Test Session")
        
        save_message("user", "Hello World", session_id)
        save_message("bot", "Hi user", session_id)
        
        messages = load_messages(session_id)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0], ("user", "Hello World"))
        self.assertEqual(messages[1], ("bot", "Hi user"))

    def test_session_management(self):
        sid = "temp_sid"
        create_session(sid, "Temporary Session")
        
        sessions = list_sessions()
        session_ids = [s[0] for s in sessions]
        self.assertIn(sid, session_ids)
        
        rename_session(sid, "Renamed Session")
        sessions_after = list_sessions()
        matching = [s[1] for s in sessions_after if s[0] == sid]
        self.assertEqual(matching[0], "Renamed Session")
        
        delete_session(sid)
        sessions_final = list_sessions()
        final_ids = [s[0] for s in sessions_final]
        self.assertNotIn(sid, final_ids)

    def test_token_usage_metrics(self):
        session_id = "metrics_session"
        save_token_usage(session_id, 100, 50, 0.00012, 1.2)
        save_token_usage(session_id, 200, 80, 0.00024, 0.8)
        
        stats = get_token_usage_stats()
        self.assertEqual(stats["total_requests"], 2)
        self.assertEqual(stats["total_prompt_tokens"], 300)
        self.assertEqual(stats["total_completion_tokens"], 130)
        self.assertAlmostEqual(stats["total_cost"], 0.00036)
        self.assertAlmostEqual(stats["average_latency"], 1.0)


class TestLLMOperations(unittest.TestCase):
    def test_cost_estimator(self):
        # Free router cost should be 0.0
        self.assertEqual(estimate_cost(1000, 500, "openrouter/free"), 0.0)
        
        # Non-free models should calculate cost correctly
        cost = estimate_cost(100, 200, "google/gemini-2.5-flash")
        expected_prompt_cost = 100 * (0.075 / 1_000_000)
        expected_completion_cost = 200 * (0.30 / 1_000_000)
        self.assertAlmostEqual(cost, expected_prompt_cost + expected_completion_cost)


class TestRAGRetrieval(unittest.TestCase):
    def test_detect_targeted_page(self):
        self.assertEqual(detect_targeted_page("show me page 12"), 12)
        self.assertEqual(detect_targeted_page("what is on p.4?"), 4)
        self.assertEqual(detect_targeted_page("tell me about normal queries"), None)

    def test_mmr_diversity_filter(self):
        doc1 = Document(page_content="Python is an interpreted programming language", metadata={"source": "doc.pdf"})
        doc2 = Document(page_content="Python is an interpreted language for backend coding", metadata={"source": "doc.pdf"})
        doc3 = Document(page_content="Machine learning involves neural networks", metadata={"source": "doc.pdf"})
        
        docs_with_scores = [(doc1, 0.1), (doc2, 0.15), (doc3, 0.4)]
        
        # Jaccard overlap of doc1 & doc2 is ~0.55. Threshold 0.5 will filter doc2 out.
        filtered = mmr_diversity_filter(docs_with_scores, limit=3, overlap_threshold=0.5)
        self.assertEqual(len(filtered), 2)
        selected_contents = [item[0].page_content for item in filtered]
        self.assertIn("Python is an interpreted programming language", selected_contents)
        self.assertIn("Machine learning involves neural networks", selected_contents)
        self.assertNotIn("Python is an interpreted language for backend coding", selected_contents)

    def test_order_chunks_by_reading_flow(self):
        doc_page1 = Document(page_content="Chapter 1 content", metadata={"page": 0, "source": "book.pdf"})
        doc_page2 = Document(page_content="Chapter 2 content", metadata={"page": 1, "source": "book.pdf"})
        doc_page5 = Document(page_content="Chapter 5 content", metadata={"page": 4, "source": "book.pdf"})
        
        # Group page1 & page2 has best minimum score of 0.05, Group page5 has score of 0.1.
        # So Group page1 & page2 is sorted first, then ordered chronologically.
        docs_with_scores = [
            (doc_page5, 0.1),
            (doc_page2, 0.3),
            (doc_page1, 0.05)
        ]
        
        ordered = order_chunks_by_reading_flow(docs_with_scores)
        
        # Verify page 1 and page 2 are grouped together chronologically and output first
        self.assertEqual(ordered[0][0].metadata["page"], 0)
        self.assertEqual(ordered[1][0].metadata["page"], 1)
        self.assertEqual(ordered[2][0].metadata["page"], 4)


class TestChatMemory(unittest.TestCase):
    def setUp(self):
        self.session_id = "test_memory_session"
        self.memory = ChatMemory(self.session_id)

    def tearDown(self):
        # Cleanup memory cache files created during testing
        if os.path.exists(self.memory.cache_file):
            try:
                os.remove(self.memory.cache_file)
            except:
                pass

    def test_cache_initialization(self):
        self.assertTrue(os.path.exists(self.memory.cache_file))
        cache_data = self.memory._load_cache()
        self.assertEqual(cache_data.get("summary"), "")
        self.assertEqual(cache_data.get("facts"), [])
        self.assertEqual(cache_data.get("last_summarized_idx"), 0)

    def test_cleanup_messages(self):
        msgs = [
            ("user", "  "),  # Empty message
            ("user", "Hello"),
            ("bot", "Hello user"),
            ("user", "hello"),  # Duplicate case-insensitive/spacing normalized
        ]
        cleaned = self.memory._cleanup_messages(msgs)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[0], ("user", "Hello"))
        self.assertEqual(cleaned[1], ("bot", "Hello user"))


if __name__ == "__main__":
    unittest.main()
