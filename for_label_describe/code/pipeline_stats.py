"""Pipeline statistics collector — tracks every event during processing.

Produces a structured JSON report at the end of the run, saved to the
log directory configured in config.yml.

Usage:
    stats = PipelineStats(config)
    stats.mark_start()
    ...
    stats.record_step("subject_description", "success", model="primary")
    ...
    stats.mark_end()
    stats.write_report()
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional


class PipelineStats:
    """Collects and reports statistics for a single pipeline run."""

    def __init__(self, config: dict):
        self._config = config
        paths = config.get("paths", {})
        log_dir = Path(paths.get("log_dir", "./logs"))
        log_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._report_path = log_dir / f"pipeline_stats_{ts}.json"

        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None

        # ── Counters ──
        self.total_entries = 0
        self.completed = 0
        self.unknown = 0
        self.errors = 0

        # Model calls
        self.primary_model_calls = 0
        self.advanced_model_calls = 0
        self.advanced_model_successes = 0

        # Spatial relation specifics
        self.spatial_rule_certain = 0
        self.spatial_rule_uncertain = 0
        self.spatial_lvlm_calls = 0
        self.spatial_lvlm_success = 0
        self.spatial_lvlm_fallback = 0
        self.spatial_conflict_detected = 0
        self.spatial_conflict_resolved = 0

        # JSON parse failures
        self.json_parse_failures = 0

        # Per-step
        self.step_success: dict[str, int] = {}
        self.step_failure: dict[str, int] = {}

        # Details
        self.error_details: list[dict] = []
        self.unknown_details: list[dict] = []
        self.per_entry_times: list[dict] = []

    # ── Lifecycle ─────────────────────────────────────────────────

    def mark_start(self):
        self._start_time = time.time()

    def mark_end(self):
        self._end_time = time.time()

    @property
    def elapsed_seconds(self) -> float:
        if self._start_time and self._end_time:
            return self._end_time - self._start_time
        return 0.0

    # ── Recording ─────────────────────────────────────────────────

    def record_entry_start(self, filename: str):
        self.total_entries += 1
        self._current_entry = filename
        self._entry_start = time.time()

    def record_entry_end(self, outcome: str, filename: str = "",
                         reason: str = ""):
        """outcome: 'completed' | 'unknown' | 'error'"""
        elapsed = time.time() - self._entry_start if self._entry_start else 0
        self.per_entry_times.append({
            "filename": filename or self._current_entry,
            "outcome": outcome,
            "elapsed_sec": round(elapsed, 2),
            "reason": reason,
        })
        if outcome == "completed":
            self.completed += 1
        elif outcome == "unknown":
            self.unknown += 1
            self.unknown_details.append({
                "filename": filename or self._current_entry,
                "reason": reason,
            })
        elif outcome == "error":
            self.errors += 1
            self.error_details.append({
                "filename": filename or self._current_entry,
                "reason": reason,
            })

    def record_step(self, step: str, status: str, **meta):
        """status: 'success' | 'failed' | 'skipped'"""
        key = f"step_{step}"
        if status == "success":
            self.step_success[key] = self.step_success.get(key, 0) + 1
        elif status == "failed":
            self.step_failure[key] = self.step_failure.get(key, 0) + 1

    def record_model_call(self, model: str = "primary"):
        if model == "primary":
            self.primary_model_calls += 1
        elif model == "advanced":
            self.advanced_model_calls += 1

    def record_advanced_result(self, success: bool):
        if success:
            self.advanced_model_successes += 1

    def record_spatial_decision(self, certain: bool):
        if certain:
            self.spatial_rule_certain += 1
        else:
            self.spatial_rule_uncertain += 1

    def record_spatial_lvlm(self, success: bool):
        self.spatial_lvlm_calls += 1
        if success:
            self.spatial_lvlm_success += 1
        else:
            self.spatial_lvlm_fallback += 1

    def record_spatial_conflict(self, count: int, resolved: bool = True):
        self.spatial_conflict_detected += count
        if resolved:
            self.spatial_conflict_resolved += count

    def record_json_failure(self):
        self.json_parse_failures += 1

    # ── Report ────────────────────────────────────────────────────

    def write_report(self) -> Path:
        """Write the JSON stats report and return its path."""
        report = self._build_report()
        with open(self._report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        return self._report_path

    def _build_report(self) -> dict:
        total = self.total_entries
        elapsed = self.elapsed_seconds

        spatial_total = self.spatial_rule_certain + self.spatial_rule_uncertain
        lvlm_total = self.spatial_lvlm_calls

        return {
            "run_info": {
                "started_at": datetime.fromtimestamp(
                    self._start_time).isoformat() if self._start_time else "",
                "finished_at": datetime.fromtimestamp(
                    self._end_time).isoformat() if self._end_time else "",
                "elapsed_sec": round(elapsed, 1),
                "elapsed_min": round(elapsed / 60, 1),
                "avg_sec_per_entry": round(elapsed / total, 1) if total else 0,
            },
            "pipeline_config": {
                "model": self._config.get("model", {}).get("model_name", ""),
                "advanced_model": (
                    self._config.get("model", {}).get("advanced", {})
                    .get("model_name", "")
                ),
                "enabled_steps": (
                    self._config.get("pipeline", {}).get("enabled_steps", [])
                ),
                "rate_limit_rpm": (
                    self._config.get("pipeline", {}).get("rate_limit", {})
                    .get("requests_per_minute", 30)
                ),
            },
            "entry_summary": {
                "total": total,
                "completed": self.completed,
                "unknown": self.unknown,
                "errors": self.errors,
                "success_rate": round(self.completed / total * 100, 1) if total else 0,
            },
            "model_calls": {
                "primary_model": self.primary_model_calls,
                "advanced_model": self.advanced_model_calls,
                "advanced_model_successes": self.advanced_model_successes,
                "advanced_success_rate": (
                    round(self.advanced_model_successes
                          / self.advanced_model_calls * 100, 1)
                    if self.advanced_model_calls else 0
                ),
            },
            "spatial_relations": {
                "total_decisions": spatial_total,
                "rule_certain": self.spatial_rule_certain,
                "rule_uncertain": self.spatial_rule_uncertain,
                "lvlm_calls": lvlm_total,
                "lvlm_success": self.spatial_lvlm_success,
                "lvlm_fallback": self.spatial_lvlm_fallback,
                "lvlm_success_rate": (
                    round(self.spatial_lvlm_success / lvlm_total * 100, 1)
                    if lvlm_total else 0
                ),
                "direction_conflicts_detected": self.spatial_conflict_detected,
                "direction_conflicts_resolved": self.spatial_conflict_resolved,
            },
            "json_parsing": {
                "parse_failures": self.json_parse_failures,
            },
            "steps": {
                "success": self.step_success,
                "failure": self.step_failure,
            },
            "error_details": self.error_details[:50],
            "unknown_details": self.unknown_details[:50],
            "per_entry_times": self.per_entry_times[:100],
        }

    def print_summary(self):
        """Print a human-readable summary to stdout."""
        r = self._build_report()
        ri = r["run_info"]
        es = r["entry_summary"]
        mc = r["model_calls"]
        sr = r["spatial_relations"]

        print(
            f"\n{'='*60}\n"
            f"  PIPELINE STATISTICS\n"
            f"{'='*60}\n"
            f"  Runtime:       {ri['elapsed_min']} min ({ri['elapsed_sec']} sec)\n"
            f"  Avg/entry:     {ri['avg_sec_per_entry']} sec\n"
            f"{'─'*60}\n"
            f"  Entries:       {es['total']} total\n"
            f"    Completed:   {es['completed']} ({es['success_rate']}%)\n"
            f"    Unknown:     {es['unknown']}\n"
            f"    Errors:      {es['errors']}\n"
            f"{'─'*60}\n"
            f"  Model Calls:\n"
            f"    Primary:     {mc['primary_model']}\n"
            f"    Advanced:    {mc['advanced_model']}\n"
            f"      (success:  {mc['advanced_model_successes']}, "
            f"rate: {mc['advanced_success_rate']}%)\n"
            f"{'─'*60}\n"
            f"  Spatial Relations:\n"
            f"    Rule-certain:  {sr['rule_certain']}\n"
            f"    Rule-uncertain:{sr['rule_uncertain']}\n"
            f"    LVLM calls:    {sr['lvlm_calls']}\n"
            f"      (success:    {sr['lvlm_success']}, "
            f"fallback: {sr['lvlm_fallback']})\n"
            f"    Conflicts:     {sr['direction_conflicts_detected']}\n"
            f"{'─'*60}\n"
            f"  JSON parse failures: {r['json_parsing']['parse_failures']}\n"
            f"{'─'*60}\n"
            f"  Report saved to: {self._report_path}\n"
            f"{'='*60}\n"
        )
