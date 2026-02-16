"""Content extractors for various file types."""

import json
import csv
from pathlib import Path
from typing import Optional


class ContentExtractor:
    """Extract text content from various file types."""

    @staticmethod
    def extract(file_path: Path) -> Optional[str]:
        """
        Extract text content from a file based on its extension.

        Args:
            file_path: Path to the file

        Returns:
            Extracted text content or None if extraction fails
        """
        suffix = file_path.suffix.lower()

        extractors = {
            '.txt': ContentExtractor._extract_text,
            '.md': ContentExtractor._extract_text,
            '.py': ContentExtractor._extract_code,
            '.js': ContentExtractor._extract_code,
            '.json': ContentExtractor._extract_json,
            '.csv': ContentExtractor._extract_csv,
            '.pdf': ContentExtractor._extract_pdf,
        }

        extractor = extractors.get(suffix)
        if extractor:
            try:
                return extractor(file_path)
            except Exception as e:
                print(f"Error extracting content from {file_path}: {e}")
                return None
        return None

    @staticmethod
    def _extract_text(file_path: Path) -> str:
        """Extract content from plain text files."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()

    @staticmethod
    def _extract_code(file_path: Path) -> str:
        """Extract content from code files with metadata."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

        # Add file name context for better semantic understanding
        return f"File: {file_path.name}\n\n{content}"

    @staticmethod
    def _extract_json(file_path: Path) -> str:
        """Extract content from JSON files."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

        # Try to parse as JSON, but if it fails (comments, etc), just use raw text
        try:
            data = json.loads(content)
            return f"JSON File: {file_path.name}\n\n{json.dumps(data, indent=2)}"
        except json.JSONDecodeError:
            # Many JSON files have comments or are malformed - just treat as text
            return f"JSON File: {file_path.name}\n\n{content}"

    @staticmethod
    def _extract_csv(file_path: Path) -> str:
        """Extract content from CSV files."""
        lines = []
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if i == 0:
                    lines.append(f"CSV File: {file_path.name}")
                    lines.append(f"Headers: {', '.join(row)}")
                    lines.append("")
                else:
                    lines.append(', '.join(row))
                # Limit rows for very large files
                if i > 100:
                    lines.append(f"... (truncated, {i}+ rows)")
                    break

        return '\n'.join(lines)

    @staticmethod
    def _extract_pdf(file_path: Path) -> str:
        """Extract content from PDF files using PyPDF2."""
        try:
            from PyPDF2 import PdfReader

            reader = PdfReader(str(file_path))
            text_parts = [f"PDF File: {file_path.name}\n"]

            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(f"\n--- Page {page_num + 1} ---\n")
                    text_parts.append(page_text)

            return ''.join(text_parts)
        except ImportError:
            print("PyPDF2 not installed. Cannot extract PDF content.")
            return f"PDF File: {file_path.name} (content not extracted - PyPDF2 required)"
        except Exception as e:
            print(f"Error reading PDF {file_path}: {e}")
            return f"PDF File: {file_path.name} (error reading content)"
