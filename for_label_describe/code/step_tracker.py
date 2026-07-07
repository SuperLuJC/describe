from __future__ import annotations

import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional


class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


class ProcessingStep(str, Enum):
    SUBJECT_POSITION = "subject_position"
    SUBJECT_DESCRIPTION = "subject_description"
    OBJECT_DESCRIPTIONS = "object_descriptions"
    SPATIAL_RELATIONS = "spatial_relations"
    FINAL_SENTENCE = "final_sentence"

    @classmethod
    def ordered_steps(cls) -> list["ProcessingStep"]:
        return [
            cls.SUBJECT_POSITION,
            cls.SUBJECT_DESCRIPTION,
            cls.OBJECT_DESCRIPTIONS,
            cls.SPATIAL_RELATIONS,
            cls.FINAL_SENTENCE,
        ]

    @classmethod
    def get_dependencies(cls, step: "ProcessingStep") -> list["ProcessingStep"]:
        ordered = cls.ordered_steps()
        idx = ordered.index(step)
        return ordered[:idx]


def _make_step_state():
    return {
        "status": StepStatus.PENDING.value,
        "result": None,
        "timestamp": None,
        "object_index_states": {},
    }


class StepTracker:
    def __init__(self, state_file_path: Path):
        self._state_file = Path(state_file_path)
        self._states: dict[str, dict] = {}
        self._load()

    def _load(self):
        if not self._state_file.exists():
            return
        self._states = {}
        with open(self._state_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                filename = entry.get("filename", "")
                if filename:
                    self._states[filename] = entry

    def _save(self):
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self._state_file, "w", encoding="utf-8") as f:
            for state in self._states.values():
                f.write(json.dumps(state, ensure_ascii=False) + "\n")

    def init_entry(self, filename: str):
        if filename not in self._states:
            self._states[filename] = {
                "filename": filename,
                "step_states": {s.value: _make_step_state()
                                for s in ProcessingStep.ordered_steps()},
                "last_updated": datetime.now().isoformat(),
            }
            self._save()

    def get_state(self, filename: str) -> Optional[dict]:
        return self._states.get(filename)

    def set_step_status(self, filename: str, step: ProcessingStep,
                        status: StepStatus, result=None):
        if filename not in self._states:
            self.init_entry(filename)
        state = self._states[filename]
        state["step_states"][step.value]["status"] = status.value
        if result is not None:
            state["step_states"][step.value]["result"] = result
        state["step_states"][step.value]["timestamp"] = datetime.now().isoformat()
        state["last_updated"] = datetime.now().isoformat()
        self._save()

    def set_object_step_status(self, filename: str, obj_index: int,
                               status: StepStatus, result=None):
        if filename not in self._states:
            self.init_entry(filename)
        step_key = ProcessingStep.OBJECT_DESCRIPTIONS.value
        state = self._states[filename]
        obj_states = state["step_states"][step_key]["object_index_states"]
        idx_key = str(obj_index)
        obj_states[idx_key] = {
            "status": status.value,
            "result": result,
            "timestamp": datetime.now().isoformat(),
        }
        state["last_updated"] = datetime.now().isoformat()
        self._save()

    def get_pending_steps(self, filename: str) -> list[ProcessingStep]:
        state = self._states.get(filename)
        if state is None:
            return ProcessingStep.ordered_steps()
        pending = []
        for step in ProcessingStep.ordered_steps():
            s = state["step_states"][step.value]
            if s["status"] in (StepStatus.PENDING.value,
                               StepStatus.ROLLED_BACK.value,
                               StepStatus.FAILED.value):
                pending.append(step)
        return pending

    def is_step_completed(self, filename: str, step: ProcessingStep) -> bool:
        state = self._states.get(filename)
        if state is None:
            return False
        return state["step_states"][step.value]["status"] == StepStatus.COMPLETED.value

    def is_entry_complete(self, filename: str) -> bool:
        state = self._states.get(filename)
        if state is None:
            return False
        return all(
            s["status"] == StepStatus.COMPLETED.value
            for s in state["step_states"].values()
        )

    def rollback_to_step(self, filename: str, step: ProcessingStep):
        state = self._states.get(filename)
        if state is None:
            return
        ordered = ProcessingStep.ordered_steps()
        reset_from = ordered.index(step)
        for s in ordered[reset_from:]:
            state["step_states"][s.value] = _make_step_state()
        state["last_updated"] = datetime.now().isoformat()
        self._save()

    def rollback_object(self, filename: str, obj_index: int):
        """Rollback a single object description, plus dependent steps."""
        self.set_object_step_status(
            filename, obj_index, StepStatus.ROLLED_BACK)
        for step in (ProcessingStep.SPATIAL_RELATIONS,
                     ProcessingStep.FINAL_SENTENCE):
            self.set_step_status(filename, step, StepStatus.ROLLED_BACK)

    def get_step_result(self, filename: str, step: ProcessingStep):
        state = self._states.get(filename)
        if state is None:
            return None
        return state["step_states"][step.value].get("result")

    def remove_entry(self, filename: str):
        self._states.pop(filename, None)
        self._save()
