from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional


class DataLoader:
    def __init__(self, input_path: Path, results_dir: Path, dataset_name: str):
        self.input_path = input_path
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.working_path = self.results_dir / f"{dataset_name}_working.jsonl"
        self.completed_path = self.results_dir / f"{dataset_name}_completed.jsonl"
        self.error_path = self.results_dir / f"{dataset_name}_error.jsonl"
        self.unknown_path = self.results_dir / f"{dataset_name}_unknown.jsonl"

    def init_working_file(self):
        if self.working_path.exists():
            return
        if not self.input_path.exists():
            raise FileNotFoundError(f"Input file not found: {self.input_path}")
        shutil.copy(self.input_path, self.working_path)

    def get_total_pending(self) -> int:
        if not self.working_path.exists():
            return 0
        with open(self.working_path, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def read_entry(self, index: int = 0) -> Optional[dict]:
        if not self.working_path.exists():
            return None
        entries = self._read_all_lines(self.working_path)
        if index < 0 or index >= len(entries):
            return None
        return entries[index]

    def move_to_completed(self, entry: dict):
        self._append_line(self.completed_path, entry)
        self._remove_line(self.working_path, 0)

    def move_to_error(self, entry: dict):
        self._append_line(self.error_path, entry)
        self._remove_line(self.working_path, 0)

    def move_to_unknown(self, entry: dict):
        """Move entry to unknown file (persistent unrecognized attributes)."""
        self._append_line(self.unknown_path, entry)
        self._remove_line(self.working_path, 0)

    def move_back_to_working(self, index: int):
        """Move entry from completed back to working (for rollback)."""
        entries = self._read_all_lines(self.completed_path)
        if index < 0 or index >= len(entries):
            raise IndexError(f"Completed index {index} out of range")
        entry = entries.pop(index)
        self._write_all_lines(self.completed_path, entries)
        self._prepend_line(self.working_path, entry)

    def get_completed_count(self) -> int:
        if not self.completed_path.exists():
            return 0
        with open(self.completed_path, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    @staticmethod
    def _read_all_lines(path: Path) -> list[dict]:
        if not path.exists():
            return []
        entries = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        return entries

    @staticmethod
    def _append_line(path: Path, entry: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @staticmethod
    def _prepend_line(path: Path, entry: dict):
        entries = DataLoader._read_all_lines(path)
        entries.insert(0, entry)
        DataLoader._write_all_lines(path, entries)

    @staticmethod
    def _write_all_lines(path: Path, entries: list[dict]):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for entry in entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @staticmethod
    def _remove_line(path: Path, index: int):
        entries = DataLoader._read_all_lines(path)
        if 0 <= index < len(entries):
            entries.pop(index)
        DataLoader._write_all_lines(path, entries)
