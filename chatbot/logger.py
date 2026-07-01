import os
import logging
from config import LOGS_FOLDER

# Ensure logs directory exists
os.makedirs(LOGS_FOLDER, exist_ok=True)

# Define standard format
LOG_FORMAT = "%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
LOG_FILE_PATH = os.path.join(LOGS_FOLDER, "app.log")

# Configure root logger
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)

# Clear existing handlers to avoid duplicates under Streamlit's hot-reloading
if root_logger.hasHandlers():
    root_logger.handlers.clear()

# File Handler
file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
file_handler.setLevel(logging.INFO)
root_logger.addHandler(file_handler)

# Console / Stream Handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter(LOG_FORMAT))
console_handler.setLevel(logging.WARNING)  # Limit console noise, store full logs in file
root_logger.addHandler(console_handler)

def get_logger(name: str) -> logging.Logger:
    """
    Returns a configured logger instance with the specified name.
    """
    return logging.getLogger(name)
