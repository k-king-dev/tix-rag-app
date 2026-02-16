"""FAISS-based vector storage for efficient similarity search."""

import pickle
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

import faiss

from config import INDEX_CACHE_DIR, TOP_K_RESULTS


@dataclass
class SearchResult:
    """Represents a search result."""
    file_path: Path
    score: float
    file_name: str
    content_preview: str


class VectorStore:
    """
    FAISS-based vector storage for document embeddings.

    Provides efficient similarity search capabilities.
    """

    def __init__(self, dimension: int = 384):
        """
        Initialize the vector store.

        Args:
            dimension: Embedding dimension (384 for MiniLM)
        """
        self.dimension = dimension
        self.index = None
        self.metadata: List[Dict[str, Any]] = []
        self._initialized = False

    def initialize(self) -> None:
        """Initialize the FAISS index."""
        # Use L2 distance (we normalize embeddings, so this works well)
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for normalized vectors
        self._initialized = True

    def add_documents(
        self,
        embeddings: np.ndarray,
        file_paths: List[Path],
        contents: List[str]
    ) -> None:
        """
        Add documents to the vector store.

        Args:
            embeddings: Document embedding vectors
            file_paths: Corresponding file paths
            contents: Document contents (for preview)
        """
        if not self._initialized:
            self.initialize()

        # Ensure embeddings are float32 and contiguous
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))

        # Add to FAISS index
        self.index.add(embeddings)

        # Store metadata
        for path, content in zip(file_paths, contents):
            self.metadata.append({
                'file_path': path,
                'content': content[:500]  # Store preview
            })

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = TOP_K_RESULTS
    ) -> List[SearchResult]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return

        Returns:
            List of SearchResult objects
        """
        if not self._initialized or self.index.ntotal == 0:
            return []

        # Ensure query is float32 and 2D
        query = np.ascontiguousarray(
            query_embedding.reshape(1, -1).astype(np.float32)
        )

        # Search
        scores, indices = self.index.search(query, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:  # FAISS returns -1 for invalid results
                continue

            meta = self.metadata[idx]
            results.append(SearchResult(
                file_path=meta['file_path'],
                score=float(score),
                file_name=meta['file_path'].name,
                content_preview=meta['content'][:200]
            ))

        return results

    def clear(self) -> None:
        """Clear all documents from the store."""
        self.index = None
        self.metadata = []
        self._initialized = False
        self.initialize()

    def save(self, cache_name: str = "default") -> Path:
        """
        Save the index to disk.

        Args:
            cache_name: Name for the cache file

        Returns:
            Path to the saved cache
        """
        INDEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)

        index_path = INDEX_CACHE_DIR / f"{cache_name}.faiss"
        meta_path = INDEX_CACHE_DIR / f"{cache_name}.meta"

        # Save FAISS index
        faiss.write_index(self.index, str(index_path))

        # Save metadata
        with open(meta_path, 'wb') as f:
            pickle.dump({
                'metadata': self.metadata,
                'dimension': self.dimension
            }, f)

        return index_path

    def load(self, cache_name: str = "default") -> bool:
        """
        Load the index from disk.

        Args:
            cache_name: Name of the cache file

        Returns:
            True if loaded successfully, False otherwise
        """
        index_path = INDEX_CACHE_DIR / f"{cache_name}.faiss"
        meta_path = INDEX_CACHE_DIR / f"{cache_name}.meta"

        if not index_path.exists() or not meta_path.exists():
            return False

        try:
            # Load FAISS index
            self.index = faiss.read_index(str(index_path))

            # Load metadata
            with open(meta_path, 'rb') as f:
                data = pickle.load(f)
                self.metadata = data['metadata']
                self.dimension = data['dimension']

            self._initialized = True
            return True
        except Exception as e:
            print(f"Error loading index: {e}")
            return False

    @property
    def document_count(self) -> int:
        """Get the number of indexed documents."""
        if self.index is None:
            return 0
        return self.index.ntotal

    @property
    def is_initialized(self) -> bool:
        """Check if the store is initialized."""
        return self._initialized
