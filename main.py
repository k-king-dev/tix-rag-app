#!/usr/bin/env python3
"""
RAG Document Search Application

Entry point that launches the GUI and wires together all components:
- Query Processor (TinyBERT) for query encoding
- Document Retriever (MiniLM) for document embeddings
- FAISS Vector Store for similarity search
- File Indexer for scanning documents
- Temp Manager for result file handling
"""

import sys
import tkinter as tk
from pathlib import Path
from typing import List

from models.query_processor import QueryProcessor
from models.document_retriever import DocumentRetriever
from indexer.file_indexer import FileIndexer
from storage.vector_store import VectorStore, SearchResult
from utils.temp_manager import TempManager
from ui.app import RAGApp
from config import TOP_K_RESULTS


# Maximum recommended files before warning
MAX_FILES_WARNING = 1000
MAX_FILES_LIMIT = 5000
BATCH_SIZE = 100  # Process documents in batches to manage memory


class RAGApplication:
    """Main application controller that coordinates all components."""

    def __init__(self):
        """Initialize all RAG components."""
        # Initialize components (lazy loading for models)
        self.query_processor = QueryProcessor()
        self.document_retriever = DocumentRetriever()
        self.file_indexer = FileIndexer()
        self.vector_store = VectorStore()
        self.temp_manager = TempManager()

        # Track indexing state
        self.indexed_folder: Path = None
        self.is_indexed = False

    def count_files(self, folder_path: Path) -> int:
        """Count the number of indexable files in a folder."""
        stats = self.file_indexer.get_file_stats(folder_path)
        return sum(stats.values())

    def index_folder(self, folder_path: Path, progress_callback=None) -> int:
        """
        Index all documents in a folder.

        Args:
            folder_path: Path to the folder to index
            progress_callback: Optional callback(current, total, message)

        Returns:
            Number of documents indexed
        """
        import gc
        import numpy as np

        print(f"Indexing folder: {folder_path}")

        # Scan and index files
        documents = self.file_indexer.scan_folder(folder_path)

        if not documents:
            print("No documents found to index")
            return 0

        total_docs = len(documents)
        print(f"Found {total_docs} documents")

        # Limit to prevent memory issues
        if total_docs > MAX_FILES_LIMIT:
            print(f"Warning: Limiting to {MAX_FILES_LIMIT} files to prevent memory issues")
            documents = documents[:MAX_FILES_LIMIT]
            total_docs = len(documents)

        # Clear previous index
        self.vector_store.clear()

        # Process in batches to manage memory
        print("Creating document embeddings in batches...")
        all_embeddings = []
        all_paths = []
        all_contents = []

        for i in range(0, total_docs, BATCH_SIZE):
            batch_end = min(i + BATCH_SIZE, total_docs)
            batch_docs = documents[i:batch_end]

            if progress_callback:
                progress_callback(batch_end, total_docs, f"Processing {batch_end}/{total_docs} files...")

            print(f"Processing batch {i//BATCH_SIZE + 1}: files {i+1}-{batch_end}")

            # Extract batch data
            batch_texts = [doc.content for doc in batch_docs]
            batch_paths = [doc.file_path for doc in batch_docs]

            # Create embeddings for batch
            batch_embeddings = self.document_retriever.encode_documents(
                batch_texts, show_progress=False
            )

            all_embeddings.append(batch_embeddings)
            all_paths.extend(batch_paths)
            all_contents.extend(batch_texts)

            # Force garbage collection between batches
            gc.collect()

        # Combine all embeddings
        embeddings = np.vstack(all_embeddings)

        # Store in vector store
        self.vector_store.add_documents(embeddings, all_paths, all_contents)

        self.indexed_folder = folder_path
        self.is_indexed = True

        print(f"Indexed {total_docs} documents successfully")
        return total_docs

    def search(self, query: str) -> List[SearchResult]:
        """
        Search for documents matching the query.

        Args:
            query: User search query

        Returns:
            List of search results
        """
        if not self.is_indexed:
            print("No documents indexed yet")
            return []

        print(f"Searching for: {query}")

        # Encode query using Document Retriever (same model for consistency)
        query_embedding = self.document_retriever.encode_query(query)

        # Search vector store
        results = self.vector_store.search(query_embedding, top_k=TOP_K_RESULTS)

        print(f"Found {len(results)} results")
        return results

    def open_results(self, file_paths: List[Path]) -> None:
        """
        Copy result files to temp folder and open in explorer.

        Args:
            file_paths: List of file paths to copy
        """
        copied = self.temp_manager.copy_files(file_paths)
        print(f"Copied {len(copied)} files to temp folder")
        self.temp_manager.open_in_explorer()


def main():
    """Main entry point."""
    print("Starting RAG Document Search Application...")
    print("=" * 50)

    # Create the application controller
    app_controller = RAGApplication()

    # Create GUI
    root = tk.Tk()
    gui = RAGApp(root)

    # Wire up callbacks
    gui.set_callbacks(
        on_index=app_controller.index_folder,
        on_search=app_controller.search,
        on_open_results=app_controller.open_results,
        on_count_files=app_controller.count_files
    )

    print("Application ready!")
    print("=" * 50)

    # Run the GUI
    gui.run()


if __name__ == "__main__":
    main()
