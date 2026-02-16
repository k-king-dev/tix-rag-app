"""File indexer for scanning and indexing documents."""

from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

from .content_extractors import ContentExtractor
from config import SUPPORTED_EXTENSIONS


@dataclass
class IndexedDocument:
    """Represents an indexed document."""
    file_path: Path
    content: str
    file_name: str
    extension: str


class FileIndexer:
    """Scans and indexes files from a database folder."""

    def __init__(self, supported_extensions: Optional[set] = None):
        """
        Initialize the file indexer.

        Args:
            supported_extensions: Set of file extensions to index
        """
        self.supported_extensions = supported_extensions or SUPPORTED_EXTENSIONS
        self.extractor = ContentExtractor()

    def scan_folder(self, folder_path: Path) -> List[IndexedDocument]:
        """
        Scan a folder and index all supported files.

        Args:
            folder_path: Path to the folder to scan

        Returns:
            List of IndexedDocument objects
        """
        folder_path = Path(folder_path)
        if not folder_path.exists():
            raise ValueError(f"Folder does not exist: {folder_path}")

        if not folder_path.is_dir():
            raise ValueError(f"Path is not a directory: {folder_path}")

        documents = []
        files = self._get_supported_files(folder_path)

        for file_path in files:
            doc = self._index_file(file_path)
            if doc:
                documents.append(doc)

        return documents

    def _get_supported_files(self, folder_path: Path) -> List[Path]:
        """
        Recursively find all supported files in a folder.

        Args:
            folder_path: Path to search

        Returns:
            List of file paths
        """
        files = []
        for ext in self.supported_extensions:
            # Use glob to find files with each extension
            files.extend(folder_path.rglob(f"*{ext}"))

        # Sort by name for consistent ordering
        return sorted(files, key=lambda p: p.name.lower())

    def _index_file(self, file_path: Path) -> Optional[IndexedDocument]:
        """
        Index a single file.

        Args:
            file_path: Path to the file

        Returns:
            IndexedDocument or None if indexing fails
        """
        content = ContentExtractor.extract(file_path)

        if content is None or not content.strip():
            return None

        return IndexedDocument(
            file_path=file_path,
            content=content,
            file_name=file_path.name,
            extension=file_path.suffix.lower()
        )

    def get_file_stats(self, folder_path: Path) -> Dict[str, int]:
        """
        Get statistics about files in a folder.

        Args:
            folder_path: Path to the folder

        Returns:
            Dictionary with file counts by extension
        """
        folder_path = Path(folder_path)
        stats = {}

        for ext in self.supported_extensions:
            files = list(folder_path.rglob(f"*{ext}"))
            if files:
                stats[ext] = len(files)

        return stats
