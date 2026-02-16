# TIX - Smart Document Finder

A powerful local document search application with AI-powered semantic search and an intelligent assistant.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![AI](https://img.shields.io/badge/AI-TinyBERT%20%2B%20MiniLM-orange.svg)

## Overview

TIX (The Interactive eXplainer) is a Retrieval-Augmented Generation (RAG) application that enables intelligent document search. Unlike traditional keyword search, TIX understands the **meaning** behind your queries and finds semantically relevant documents using transformer models.

### Key Features

- **Semantic Search**: Find documents by meaning, not just keywords
- **AI Assistant (TIX)**: Built-in helper that explains features and guides users
- **Multiple File Support**: PDF, TXT, MD, Python, JavaScript, JSON, CSV
- **Batch Processing**: Efficiently handles up to 5,000 documents
- **Vector Search**: FAISS-powered similarity search for fast results
- **Local Processing**: All data stays on your machine - no cloud uploads
- **Intuitive GUI**: Clean, Apple-inspired interface with tkinter

## Tech Stack

- **Query Processing**: TinyBERT (prajjwal1/bert-tiny)
- **Document Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Vector Store**: FAISS (Facebook AI Similarity Search)
- **PDF Parsing**: PyPDF2
- **UI Framework**: Tkinter
- **ML Framework**: PyTorch, Transformers

## Installation

```bash
# Clone the repository
git clone https://github.com/k-king-dev/tix-rag-app.git
cd tix-rag-app

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download models (first run will download automatically)
python main.py
```

### Requirements

- Python 3.8 or higher
- 4GB+ RAM (8GB recommended for large document collections)
- GPU optional (runs on CPU)

## Usage

```bash
# Run the application
python main.py
```

### Quick Start

1. **Select Folder**: Click "Browse..." and choose a folder containing your documents
2. **Index Documents**: Click "Index" to process and embed all files (this may take a few minutes)
3. **Search**: Type your query in natural language and press Enter
4. **View Results**: Double-click any result to preview the file
5. **Export**: Click "Open Results in Temp Folder" to copy matches to a temporary folder

### Example Searches

- "quarterly sales report"
- "meeting notes from last month"
- "car maintenance instructions" (will also find "vehicle repair" and "auto service")
- "API documentation for authentication"

## Architecture

```
tix-rag-app/
├── main.py                 # Application entry point and controller
├── config.py              # Configuration settings
├── requirements.txt       # Python dependencies
├── models/
│   ├── query_processor.py      # TinyBERT query encoding
│   ├── document_retriever.py   # MiniLM document embeddings
│   └── tix_assistant.py        # AI assistant with knowledge base
├── indexer/
│   ├── file_indexer.py         # File scanning and content extraction
│   └── content_extractors.py   # File type handlers
├── storage/
│   └── vector_store.py         # FAISS vector database
├── ui/
│   └── app.py                  # Tkinter GUI
└── utils/
    └── temp_manager.py         # File management utilities
```

## How It Works

1. **Indexing Phase**:
   - Scans all supported files in selected folder
   - Extracts text content (handles PDFs, code files, etc.)
   - Creates semantic embeddings using MiniLM
   - Stores vectors in FAISS index for fast retrieval

2. **Search Phase**:
   - Encodes user query using TinyBERT
   - Performs similarity search in FAISS vector store
   - Returns top-k most relevant documents with confidence scores

3. **TIX Assistant**:
   - Uses same TinyBERT model to match user questions
   - Knowledge base with 20+ predefined responses
   - Provides help on app features, file types, and troubleshooting

## Performance

- **Indexing Speed**: ~100-200 files/minute (depends on file size)
- **Search Speed**: <100ms for queries
- **Memory Usage**: ~2GB for 1000 documents
- **Max Documents**: 5,000 (configurable)

## Supported File Types

- `.txt` - Text files
- `.md` - Markdown documents
- `.pdf` - PDF documents
- `.py` - Python source files
- `.js` - JavaScript files
- `.json` - JSON files
- `.csv` - CSV data files

## Configuration

Edit `config.py` to customize:

- `QUERY_MODEL` - Query encoder model
- `DOCUMENT_MODEL` - Document embedding model
- `TOP_K_RESULTS` - Number of results to return (default: 5)
- `SUPPORTED_EXTENSIONS` - File types to index
- `UI_COLORS` - Interface color scheme

## Future Enhancements

- [ ] OCR support for scanned PDFs
- [ ] Multi-language support
- [ ] Persistent index caching
- [ ] Export search results to various formats
- [ ] Plugin system for custom extractors

## License

MIT License - feel free to use, modify, and distribute!

## Author

**Kaleb King** - Self-taught developer and Army veteran transitioning into tech

- GitHub: [@k-king-dev](https://github.com/k-king-dev)
- LinkedIn: [Kaleb King](https://linkedin.com/in/kaleb-king)

Built with determination, curiosity, and a lot of late nights. From military service to code - proving that with grit, you can learn anything.

## Acknowledgments

- Hugging Face for transformer models
- Facebook Research for FAISS
- Sentence Transformers library
- The open-source community

---

**Note**: This application was built as a learning project to demonstrate practical AI/ML implementation, data processing, and full-stack Python development skills.
