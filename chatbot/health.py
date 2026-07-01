import os
import sqlite3
from config import (
    OPENROUTER_API_KEY,
    DATABASE_PATH,
    DATA_FOLDER,
    LOGS_FOLDER,
    UPLOAD_FOLDER,
    VECTOR_STORE_PATH,
    EMBEDDING_MODEL
)
from chatbot.logger import get_logger

logger = get_logger("HealthCheck")

def run_health_checks():
    """
    Executes startup validation checks on the system folders,
    database connection, API keys, and models.
    """
    logger.info("Running startup health checks...")
    report = {
        "status": "healthy",
        "errors": [],
        "warnings": []
    }

    # 1. Directories Check
    folders = {
        "Data Folder": DATA_FOLDER,
        "Logs Folder": LOGS_FOLDER,
        "Upload Folder": UPLOAD_FOLDER,
        "Vector Store Folder": VECTOR_STORE_PATH
    }
    for name, path in folders.items():
        try:
            os.makedirs(path, exist_ok=True)
            # Test write access
            test_file = os.path.join(path, ".health_test")
            with open(test_file, "w") as f:
                f.write("health_ok")
            os.remove(test_file)
        except Exception as e:
            err_msg = f"{name} is not writable or cannot be created at '{path}': {str(e)}"
            logger.error(err_msg)
            report["errors"].append(err_msg)

    # 2. Database Connection Check
    conn = None
    try:
        conn = sqlite3.connect(DATABASE_PATH, timeout=5.0)
        cursor = conn.cursor()
        cursor.execute("SELECT 1;")
        cursor.fetchone()
    except Exception as e:
        err_msg = f"Database connectivity check failed at '{DATABASE_PATH}': {str(e)}"
        logger.error(err_msg)
        report["errors"].append(err_msg)
    finally:
        if conn:
            conn.close()

    # 3. API Key Check
    if not OPENROUTER_API_KEY:
        warn_msg = "OPENROUTER_API_KEY environment variable is not defined. Bot responses will fail."
        logger.warning(warn_msg)
        report["warnings"].append(warn_msg)

    # 4. Model Loading Check (Lazy Check)
    try:
        from chatbot.rag import get_embedding_model
        # This will verify if we can fetch/load the HuggingFace embeddings
        get_embedding_model()
    except Exception as e:
        err_msg = f"Failed to verify embedding model '{EMBEDDING_MODEL}': {str(e)}"
        logger.error(err_msg)
        report["errors"].append(err_msg)

    # Evaluate overall status
    if report["errors"]:
        report["status"] = "unhealthy"
    elif report["warnings"]:
        report["status"] = "degraded"

    logger.info(f"Health check execution complete. Status: {report['status']}")
    return report
