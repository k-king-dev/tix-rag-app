"""Configuration settings for the RAG application."""

import os
from pathlib import Path

# Model settings
QUERY_MODEL = "prajjwal1/bert-tiny"
DOCUMENT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Supported file extensions
SUPPORTED_EXTENSIONS = {'.txt', '.md', '.py', '.js', '.json', '.csv', '.pdf'}

# Search settings
TOP_K_RESULTS = 5

# Temp folder settings
TEMP_FOLDER_NAME = "rag_retrieved_files"
TEMP_FOLDER_PATH = Path(os.path.expanduser("~")) / TEMP_FOLDER_NAME

# Index persistence
INDEX_CACHE_DIR = Path(os.path.expanduser("~")) / ".rag_cache"

# UI Colors (Apple-inspired cream/white)
UI_COLORS = {
    'background': '#FAFAFA',
    'card': '#FFFFFF',
    'border': '#E0E0E0',
    'text': '#333333',
    'text_secondary': '#666666',
    'accent': '#007AFF',
    'accent_hover': '#0056CC',
    'success': '#34C759',
    'error': '#FF3B30',
}

# UI Fonts
UI_FONTS = {
    'heading': ('Helvetica', 16, 'bold'),
    'body': ('Helvetica', 12),
    'small': ('Helvetica', 10),
}
