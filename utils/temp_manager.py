"""Temp folder manager for retrieved files."""

import os
import shutil
import platform
import subprocess
from pathlib import Path
from typing import List
from datetime import datetime, timedelta

from config import TEMP_FOLDER_PATH


class TempManager:
    """
    Manages temporary folder for retrieved files.

    - Creates temp folder for retrieved files
    - Copies matching files to temp location
    - Cleans up old temp files
    - Opens temp folder in file explorer
    """

    def __init__(self, temp_path: Path = None):
        """
        Initialize the temp manager.

        Args:
            temp_path: Path for temp folder (defaults to config setting)
        """
        self.temp_path = temp_path or TEMP_FOLDER_PATH
        self._ensure_temp_folder()

    def _ensure_temp_folder(self) -> None:
        """Ensure the temp folder exists."""
        self.temp_path.mkdir(parents=True, exist_ok=True)

    def clear_temp_folder(self) -> None:
        """Clear all files from the temp folder."""
        if self.temp_path.exists():
            for item in self.temp_path.iterdir():
                try:
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)
                except Exception as e:
                    print(f"Error removing {item}: {e}")

    def copy_files(self, file_paths: List[Path]) -> List[Path]:
        """
        Copy files to the temp folder.

        Args:
            file_paths: List of file paths to copy

        Returns:
            List of paths to copied files in temp folder
        """
        self.clear_temp_folder()
        copied = []

        for source_path in file_paths:
            if not source_path.exists():
                print(f"Source file not found: {source_path}")
                continue

            # Create unique name to avoid conflicts
            dest_name = source_path.name
            dest_path = self.temp_path / dest_name

            # Handle name conflicts
            counter = 1
            while dest_path.exists():
                stem = source_path.stem
                suffix = source_path.suffix
                dest_name = f"{stem}_{counter}{suffix}"
                dest_path = self.temp_path / dest_name
                counter += 1

            try:
                shutil.copy2(source_path, dest_path)
                copied.append(dest_path)
            except Exception as e:
                print(f"Error copying {source_path}: {e}")

        return copied

    def open_in_explorer(self) -> bool:
        """
        Open the temp folder in the system file explorer.

        Returns:
            True if successful, False otherwise
        """
        try:
            system = platform.system()

            if system == 'Darwin':  # macOS
                subprocess.run(['open', str(self.temp_path)], check=True)
            elif system == 'Windows':
                subprocess.run(['explorer', str(self.temp_path)], check=True)
            else:  # Linux and others
                subprocess.run(['xdg-open', str(self.temp_path)], check=True)

            return True
        except Exception as e:
            print(f"Error opening file explorer: {e}")
            return False

    def get_temp_files(self) -> List[Path]:
        """
        Get list of files currently in temp folder.

        Returns:
            List of file paths
        """
        if not self.temp_path.exists():
            return []

        return [f for f in self.temp_path.iterdir() if f.is_file()]

    def cleanup_old_files(self, max_age_hours: int = 24) -> int:
        """
        Remove files older than specified age.

        Args:
            max_age_hours: Maximum age in hours

        Returns:
            Number of files removed
        """
        if not self.temp_path.exists():
            return 0

        cutoff = datetime.now() - timedelta(hours=max_age_hours)
        removed = 0

        for item in self.temp_path.iterdir():
            try:
                mtime = datetime.fromtimestamp(item.stat().st_mtime)
                if mtime < cutoff:
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)
                    removed += 1
            except Exception as e:
                print(f"Error checking/removing {item}: {e}")

        return removed

    @property
    def folder_path(self) -> Path:
        """Get the temp folder path."""
        return self.temp_path

    @property
    def file_count(self) -> int:
        """Get the number of files in temp folder."""
        return len(self.get_temp_files())
