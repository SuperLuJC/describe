from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from .data_loader import DataLoader
from .step_tracker import StepTracker, ProcessingStep, StepStatus
from .image_processor import (draw_subject_bbox, draw_object_bbox,
                               cleanup_annotated_images,
                               bbox_area_ratio, crop_around_bbox)
from .spatial_analyzer import (compute_grid_position,
                                compute_relation_phrase,
                                classify_relation)
from .prompt_manager import PromptManager
from .models.model_factory import create_model_client
from .json_parser import extract_json, JSONExtractionError
from .pipeline_stats import PipelineStats


def _extract_phrase(result: Any, default: str) -> str:
    """Extract a phrase string from a step result dict or fallback string."""
    if isinstance(result, dict):
        return result.get("phrase", default)
    if isinstance(result, str):
        return result
    return default


DEFAULT_ATTRIBUTES = {
    "color": "unknown",
    "size": "unknown",
    "type": "unknown",
    "category": "unknown",
}


def _find_direction_conflicts(relations: list[dict]) -> list[int]:
    """Find indices of relations that share the same direction.

    Only flag conflicts among cardinal+diagonal directions (excludes "near").
    Returns a flat list of all indices involved in any conflict group.
    """
    # Group indices by direction
    by_dir: dict[str, list[int]] = {}
    for i, rel in enumerate(relations):
        d = rel.get("relation", "")
        if d == "near":
            continue
        by_dir.setdefault(d, []).append(i)

    # Collect indices from groups with >1 entry
    conflict = []
    for indices in by_dir.values():
        if len(indices) > 1:
            conflict.extend(indices)
    return sorted(conflict)


class Pipeline:
    def __init__(self, config: dict, logger, detail_logger=None):
        self.config = config
        self.logger = logger
        self.detail = detail_logger or logger
        paths = config["paths"]

        self.image_dir = Path(paths["image_dir"])
        self.annotated_dir = Path(paths["annotated_images_dir"])
        self.annotated_dir.mkdir(parents=True, exist_ok=True)
        self.prompts_dir = Path(paths.get("prompts_dir", "./prompts"))
        if not self.prompts_dir.is_absolute():
            self.prompts_dir = (Path(paths["jsonl_file"]).parent.parent
                                / self.prompts_dir).resolve()

        self.dataset_name = Path(paths["jsonl_file"]).stem

        self.data_loader = DataLoader(
            Path(paths["jsonl_file"]),
            Path(paths["results_dir"]),
            self.dataset_name,
        )

        pipeline_cfg = config.get("pipeline", {})
        step_cfg = pipeline_cfg.get("step_tracking", {})
        state_filename = step_cfg.get("state_file",
                                      f"{self.dataset_name}_step_states.jsonl")
        self.step_tracker = StepTracker(
            Path(paths["results_dir"]) / state_filename)

        self.model = create_model_client(config)

        # Advanced fallback model for re-identifying "unknown" attributes
        adv_cfg = config.get("model", {}).get("advanced", {})
        if adv_cfg and adv_cfg.get("enabled", True):
            adv_config = dict(config)
            adv_config["model"] = {**config.get("model", {}), **adv_cfg}
            adv_config["model"].pop("advanced", None)
            self.advanced_model = create_model_client(adv_config)
            self.logger.info("Advanced fallback model: %s",
                             adv_cfg.get("model_name", ""))
        else:
            self.advanced_model = None
            if adv_cfg:
                self.logger.info("Advanced fallback model disabled by config.")

        self.prompt_manager = PromptManager(self.prompts_dir, config)

        self.enabled_steps = [
            ProcessingStep(s) for s in
            pipeline_cfg.get("enabled_steps",
                             [s.value for s in ProcessingStep.ordered_steps()])
        ]

        self.spatial_cfg = pipeline_cfg.get("spatial", {})
        self.iou_threshold = self.spatial_cfg.get("iou_threshold", 0.1)
        self.boundary_tolerance = self.spatial_cfg.get("boundary_tolerance", 5.0)
        self.proximity_ratio = self.spatial_cfg.get("proximity_ratio", 0.3)

        rate_limit = pipeline_cfg.get("rate_limit", {})
        self.min_interval = 60.0 / rate_limit.get("requests_per_minute", 30)
        self.delay_between_entries = rate_limit.get("delay_between_entries", 1.0)
        self._last_request_time = 0.0

        self.cleanup_images = pipeline_cfg.get("cleanup_annotated_images", True)

        display_cfg = pipeline_cfg.get("display", {})
        self.small_obj_threshold = display_cfg.get(
            "small_object_zoom_threshold", 0.02)

        self.lang = "en"
        self.stats = PipelineStats(config)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _parse_lvlm_json(self, raw: str, filename: str,
                          step_name: str, default_phrase: str = "unknown") -> dict:
        """Parse JSON from an LVLM response, with fallback on failure."""
        try:
            result = extract_json(raw)
            if not isinstance(result, dict):
                raise JSONExtractionError(
                    f"Expected dict but got {type(result).__name__}")
            if "phrase" not in result:
                result["phrase"] = default_phrase
            if "attributes" not in result:
                result["attributes"] = dict(DEFAULT_ATTRIBUTES)
            return result
        except (JSONExtractionError, json.JSONDecodeError) as e:
            self.logger.warning(
                "[%s] %s: JSON parse failed, using raw text as phrase. "
                "Error: %s", filename, step_name, e)
            self.stats.record_json_failure()
            return {
                "phrase": raw.strip().strip('"').strip("'").strip() or default_phrase,
                "attributes": dict(DEFAULT_ATTRIBUTES),
            }

    @staticmethod
    def _has_unknowns(desc: dict) -> bool:
        """Check if a description result has unresolved unknown attributes."""
        if not isinstance(desc, dict):
            return True
        attrs = desc.get("attributes", {})
        if not isinstance(attrs, dict):
            return True
        if attrs.get("category", "") == "other":
            return True
        for key in ("color", "size", "type", "category"):
            if attrs.get(key, "") == "unknown":
                return True
        return False

    def _retry_description_with_advanced(self, image_path: str,
                                          bbox: list[float],
                                          filename: str,
                                          is_subject: bool = True) -> dict:
        """Re-run a description step using the advanced model."""
        if self.advanced_model is None:
            return {}

        if is_subject:
            out_path = (self.annotated_dir /
                        f"{Path(filename).stem}_subject_adv.jpg")
            draw_subject_bbox(Path(image_path), bbox, out_path, self.config)
            prompt = self.prompt_manager.render("subject_description.txt")
        else:
            out_path = (self.annotated_dir /
                        f"{Path(filename).stem}_obj_adv.jpg")
            draw_object_bbox(Path(image_path), bbox, out_path, self.config)
            prompt = self.prompt_manager.render("object_description.txt")

        self.logger.info(
            "[%s] Retrying %s description with advanced model (%s)...",
            filename,
            "subject" if is_subject else "object",
            self.config["model"].get("advanced", {}).get("model_name", ""))

        self._rate_limit()
        self.stats.record_model_call("advanced")
        try:
            raw = self.advanced_model.describe(str(out_path), prompt)
            result = self._parse_lvlm_json(raw, filename, "advanced_retry")
            self.logger.debug("[%s] Advanced model result: %s", filename, result)
            self.stats.record_advanced_result(
                success=not self._has_unknowns(result))
            return result
        except Exception as e:
            self.stats.record_advanced_result(success=False)
            self.logger.warning(
                "[%s] Advanced model retry failed: %s", filename, e)
            return {}

    def run(self):
        self.data_loader.init_working_file()
        self.stats.mark_start()
        total = self.data_loader.get_total_pending()
        self.logger.info("Pipeline started. %d entries pending.", total)

        completed_count = 0
        unknown_count = 0
        error_count = 0

        while True:
            entry = self.data_loader.read_entry(0)
            if entry is None:
                break

            filename = entry.get("filename", "unknown")
            self.stats.record_entry_start(filename)
            self.logger.info("[%s] Processing entry (%d remaining)",
                             filename, self.data_loader.get_total_pending() - 1)

            try:
                result, has_persistent_unknowns = self._process_entry(entry)
                if has_persistent_unknowns:
                    self.data_loader.move_to_unknown(result)
                    unknown_count += 1
                    self.stats.record_entry_end(
                        "unknown", filename,
                        reason="persistent unknown attributes after advanced retry")
                    self.logger.info(
                        "[%s] Entry has persistent unknowns -> unknown file.",
                        filename)
                else:
                    self.data_loader.move_to_completed(result)
                    completed_count += 1
                    self.stats.record_entry_end("completed", filename)
                    self.logger.info("[%s] Entry completed.", filename)
            except Exception as e:
                self.logger.error("[%s] Entry failed: %s", filename, e)
                import traceback
                self.detail.info("[%s] Traceback: %s", filename,
                                 traceback.format_exc())
                self.data_loader.move_to_error(entry)
                self.step_tracker.remove_entry(filename)
                error_count += 1
                self.stats.record_entry_end("error", filename, reason=str(e))

            if self.delay_between_entries > 0:
                time.sleep(self.delay_between_entries)

        self.stats.mark_end()
        self.logger.info(
            "Pipeline finished. %d completed, %d unknown, %d errors.",
            completed_count, unknown_count, error_count)
        report_path = self.stats.write_report()
        self.logger.info("Stats report saved to: %s", report_path)
        self.stats.print_summary()

    def _process_entry(self, entry: dict) -> tuple[dict, bool]:
        """Process one entry. Returns (result, has_persistent_unknowns)."""
        filename = entry.get("filename", "unknown")
        self.step_tracker.init_entry(filename)
        has_persistent_unknowns = False

        image_path = self._find_image(filename)
        if image_path is None:
            raise FileNotFoundError(f"Image not found: {filename}")

        width = entry.get("width", 0)
        height = entry.get("height", 0)
        subject_bbox = entry["subject"]["regions"]["bbox"]
        subject_phrase = entry["subject"]["regions"].get("phrase", "")

        object_bboxes = []
        if entry.get("subject", {}).get("requires_reference", False):
            obj_regions = entry.get("object", {}).get("regions", [])
            object_bboxes = [r["bbox"] for r in obj_regions]

        has_objects = len(object_bboxes) > 0

        augmented: dict[str, any] = {}

        for step in self.enabled_steps:
            if step not in ProcessingStep.ordered_steps():
                continue
            if self.step_tracker.is_step_completed(filename, step):
                result = self.step_tracker.get_step_result(filename, step)
                if result is not None:
                    augmented[step.value] = result
                self.logger.debug("[%s] Step %s already completed, skipping.",
                                  filename, step.value)
                continue

            self.step_tracker.set_step_status(
                filename, step, StepStatus.IN_PROGRESS)
            self.logger.info("[%s] Running step: %s", filename, step.value)

            try:
                if step == ProcessingStep.SUBJECT_POSITION:
                    result = compute_grid_position(subject_bbox, width, height)
                    augmented[step.value] = result
                    self.step_tracker.set_step_status(
                        filename, step, StepStatus.COMPLETED, result)
                    self.stats.record_step("subject_position", "success")
                    self.logger.info("[%s] subject_position=%s", filename, result)

                elif step == ProcessingStep.SUBJECT_DESCRIPTION:
                    result = self._run_subject_description(
                        image_path, subject_bbox, filename)
                    self.stats.record_model_call("primary")
                    # Retry with advanced model if unknowns detected
                    if self._has_unknowns(result) and self.advanced_model:
                        adv_result = self._retry_description_with_advanced(
                            str(image_path), subject_bbox, filename,
                            is_subject=True)
                        if adv_result and not self._has_unknowns(adv_result):
                            result = adv_result
                    augmented[step.value] = result
                    self.stats.record_step("subject_description", "success")
                    self.step_tracker.set_step_status(
                        filename, step, StepStatus.COMPLETED, result)

                elif step == ProcessingStep.OBJECT_DESCRIPTIONS:
                    if not has_objects:
                        augmented[step.value] = []
                        self.step_tracker.set_step_status(
                            filename, step, StepStatus.COMPLETED, [])
                        self.stats.record_step("object_descriptions", "skipped")
                        self.logger.info(
                            "[%s] No objects, skipping object_descriptions.",
                            filename)
                    else:
                        results = self._run_object_descriptions(
                            image_path, object_bboxes, filename)
                        self.stats.record_model_call("primary")
                        # Retry unknowns with advanced model
                        for i, desc in enumerate(results):
                            if (self._has_unknowns(desc)
                                    and self.advanced_model
                                    and i < len(object_bboxes)):
                                adv_result = (
                                    self._retry_description_with_advanced(
                                        str(image_path), object_bboxes[i],
                                        filename, is_subject=False))
                                if adv_result and not self._has_unknowns(
                                        adv_result):
                                    results[i] = adv_result
                                    self.step_tracker.set_object_step_status(
                                        filename, i, StepStatus.COMPLETED,
                                        adv_result)
                        augmented[step.value] = results
                        self.stats.record_step("object_descriptions", "success")
                        self.step_tracker.set_step_status(
                            filename, step, StepStatus.COMPLETED, results)

                elif step == ProcessingStep.SPATIAL_RELATIONS:
                    if not has_objects:
                        augmented[step.value] = []
                        self.step_tracker.set_step_status(
                            filename, step, StepStatus.COMPLETED, [])
                        self.stats.record_step("spatial_relations", "skipped")
                        self.logger.info(
                            "[%s] No objects, skipping spatial_relations.",
                            filename)
                    else:
                        results = self._run_spatial_relations(
                            image_path, subject_bbox, object_bboxes,
                            augmented.get("subject_description",
                                          subject_phrase),
                            augmented.get("object_descriptions", []),
                            filename)
                        augmented[step.value] = results
                        self.stats.record_step("spatial_relations", "success")
                        self.step_tracker.set_step_status(
                            filename, step, StepStatus.COMPLETED, results)

                elif step == ProcessingStep.FINAL_SENTENCE:
                    result = self._run_final_sentence(
                        image_path, augmented, filename)
                    self.stats.record_model_call("primary")
                    augmented[step.value] = result
                    self.stats.record_step("final_sentence", "success")
                    self.step_tracker.set_step_status(
                        filename, step, StepStatus.COMPLETED, result)

            except Exception as e:
                self.logger.error(
                    "[%s] Step %s failed: %s", filename, step.value, e)
                self.stats.record_step(step.value, "failed")
                self.step_tracker.set_step_status(
                    filename, step, StepStatus.FAILED)
                # Continue to next step instead of crashing
                augmented[step.value] = (
                    [] if step in (ProcessingStep.OBJECT_DESCRIPTIONS,
                                   ProcessingStep.SPATIAL_RELATIONS)
                    else "" if step == ProcessingStep.FINAL_SENTENCE
                    else {}
                )

        # Remove old input keys first (they collide with ODVG keys)
        for old_key in ("filename", "height", "width", "subject", "object"):
            entry.pop(old_key, None)

        # --- assemble ODVG output ---
        subject_desc = augmented.get("subject_description", {})
        if not isinstance(subject_desc, dict):
            subject_desc = {"phrase": str(subject_desc),
                            "attributes": dict(DEFAULT_ATTRIBUTES)}

        obj_descs = augmented.get("object_descriptions", [])
        relations = augmented.get("spatial_relations", [])

        entry["caption"] = augmented.get("final_sentence", "")
        entry["image"] = {
            "filename": filename,
            "width": width,
            "height": height,
        }
        entry["subject"] = {
            "bbox": subject_bbox,
            "phrase": subject_desc.get("phrase", ""),
            "attributes": subject_desc.get("attributes",
                                           dict(DEFAULT_ATTRIBUTES)),
            "global_position": augmented.get("subject_position", ""),
        }
        entry["objects"] = []
        for i, obj_desc in enumerate(obj_descs):
            if not isinstance(obj_desc, dict):
                obj_desc = {"phrase": str(obj_desc),
                            "attributes": dict(DEFAULT_ATTRIBUTES)}
            obj_entry = {
                "bbox": object_bboxes[i],
                "phrase": obj_desc.get("phrase", ""),
                "attributes": obj_desc.get("attributes",
                                           dict(DEFAULT_ATTRIBUTES)),
            }
            if i < len(relations):
                rel = relations[i]
                if not isinstance(rel, dict):
                    rel = {"relation": "unknown", "method": "unknown",
                           "phrase": str(rel)}
                obj_entry["spatial_relation"] = {
                    "relation": rel.get("relation", "unknown"),
                    "method": rel.get("method", "unknown"),
                }
            entry["objects"].append(obj_entry)

        entry["pipeline_metadata"] = {
            "pipeline_version": "2.0.0",
            "output_format": "odvg",
            "model": self.config["model"].get("model_name", ""),
            "completed_at": datetime.now().isoformat(),
            "steps_completed": [s.value for s in self.enabled_steps],
        }

        if self.cleanup_images:
            cleanup_annotated_images(self.annotated_dir, filename)

        # Check for persistent unknowns after all retries
        has_persistent_unknowns = self._has_unknowns(
            augmented.get("subject_description", {}))
        for obj_desc in augmented.get("object_descriptions", []):
            if self._has_unknowns(obj_desc):
                has_persistent_unknowns = True
                break

        return entry, has_persistent_unknowns

    def _prepare_annotated_image(self, image_path: Path, bbox: list[float],
                                   filename: str, suffix: str,
                                   width: int, height: int,
                                   is_subject: bool = True) -> Path:
        """Draw bbox on image, using zoom-crop for small objects."""
        out_path = self.annotated_dir / f"{Path(filename).stem}_{suffix}.jpg"
        ratio = bbox_area_ratio(bbox, width, height)

        if ratio < self.small_obj_threshold:
            # Small object: crop around it for better LVLM visibility
            crop_meta = crop_around_bbox(image_path, bbox, out_path)
            # Adjust bbox to crop-relative coordinates
            rel_bbox = [
                bbox[0] - crop_meta["offset_x"],
                bbox[1] - crop_meta["offset_y"],
                bbox[2] - crop_meta["offset_x"],
                bbox[3] - crop_meta["offset_y"],
            ]
            if is_subject:
                draw_subject_bbox(out_path, rel_bbox, out_path, self.config)
            else:
                draw_object_bbox(out_path, rel_bbox, out_path, self.config)
            self.logger.debug(
                "[%s] Small object (%.1f%%), zoom-cropped: %s",
                filename, ratio * 100, out_path)
        else:
            if is_subject:
                draw_subject_bbox(image_path, bbox, out_path, self.config)
            else:
                draw_object_bbox(image_path, bbox, out_path, self.config)

        return out_path

    def _run_subject_description(self, image_path: Path, bbox: list[float],
                                  filename: str) -> dict:
        img = Image.open(image_path)
        width, height = img.size
        img.close()

        out_path = self._prepare_annotated_image(
            image_path, bbox, filename, "subject", width, height,
            is_subject=True)
        self.logger.debug("[%s] Subject annotated image: %s", filename, out_path)

        prompt = self.prompt_manager.render("subject_description.txt")
        self._rate_limit()
        raw = self.model.describe(str(out_path), prompt)
        result = self._parse_lvlm_json(raw, filename, "subject_description",
                                       default_phrase="unknown")
        self.logger.debug("[%s] Subject description: %s", filename, result)
        return result

    def _run_object_descriptions(self, image_path: Path,
                                  object_bboxes: list[list[float]],
                                  filename: str) -> list[dict]:
        img = Image.open(image_path)
        width, height = img.size
        img.close()

        results = []
        for i, bbox in enumerate(object_bboxes):
            out_path = self._prepare_annotated_image(
                image_path, bbox, filename, f"obj{i}", width, height,
                is_subject=False)
            self.logger.debug("[%s] Object %d annotated image: %s",
                              filename, i, out_path)

            prompt = self.prompt_manager.render("object_description.txt")
            self._rate_limit()
            raw = self.model.describe(str(out_path), prompt)
            desc = self._parse_lvlm_json(
                raw, filename, f"object_description[{i}]",
                default_phrase=f"object {i}")
            self.logger.debug("[%s] Object %d description: %s", filename, i, desc)
            results.append(desc)

            self.step_tracker.set_object_step_status(
                filename, i, StepStatus.COMPLETED, desc)

        return results

    def _run_spatial_relations(self, image_path: Path,
                                subject_bbox: list[float],
                                object_bboxes: list[list[float]],
                                subject_desc: dict,
                                object_descs: list[dict],
                                filename: str) -> list[dict]:
        # Extract phrase strings from dict results (with backward compat for str)
        subject_phrase = _extract_phrase(subject_desc, "subject")
        results = []
        for i, obj_bbox in enumerate(object_bboxes):
            obj_desc = object_descs[i] if i < len(object_descs) else {}
            obj_phrase = _extract_phrase(obj_desc, f"object {i}")

            self.detail.info(
                "[%s] | spatial_relations[%d] | === starting object %d ===",
                filename, i, i)
            self.detail.info(
                "[%s] | spatial_relations[%d] | subject=%s  object=%s",
                filename, i, subject_phrase, obj_phrase)

            # Step 1: rule-based classification with certainty assessment
            cr = classify_relation(
                subject_bbox, obj_bbox,
                iou_threshold=self.iou_threshold,
                boundary_tolerance=self.boundary_tolerance,
                proximity_ratio=self.proximity_ratio,
            )

            self.detail.info(
                "[%s] | spatial_relations[%d] | rule: direction=%s certain=%s",
                filename, i, cr["direction"], cr["certain"])
            self.detail.info(
                "[%s] | spatial_relations[%d] | rule: %s (angle=%.1f°, IoU=%.3f, dist=%.1f, diag=%.1f)",
                filename, i, cr["reason"],
                cr["angle_deg"], cr["iou"],
                cr["center_dist"], cr["subject_diag"])

            self.stats.record_spatial_decision(cr["certain"])

            if cr["certain"]:
                # Step 2a: rule is confident — use directly
                relation_phrase = compute_relation_phrase(
                    subject_bbox, obj_bbox, subject_phrase, obj_phrase,
                    self.iou_threshold, self.boundary_tolerance,
                    self.proximity_ratio, lang=self.lang)
                relation = {
                    "relation": cr["direction"],
                    "method": "rule",
                    "phrase": relation_phrase,
                }
                self.detail.info(
                    "[%s] | spatial_relations[%d] | >>> CERTAIN: using rule-based result directly",
                    filename, i)
                self.logger.info(
                    "[%s] Relation %d (certain): %s", filename, i, relation["phrase"])
            else:
                # Step 2b: rule is uncertain — invoke LVLM refinement
                self.detail.info(
                    "[%s] | spatial_relations[%d] | >>> UNCERTAIN: invoking LVLM refinement",
                    filename, i)
                self.logger.info(
                    "[%s] Relation %d (uncertain, invoking LVLM): %s",
                    filename, i, cr["reason"])

                out_path = self.annotated_dir / f"{Path(filename).stem}_rel{i}.jpg"
                draw_subject_bbox(image_path, subject_bbox, out_path, self.config)
                draw_object_bbox(out_path, obj_bbox, out_path, self.config)
                self.detail.info(
                    "[%s] | spatial_relations[%d] | annotated image saved: %s",
                    filename, i, out_path)

                prompt = self.prompt_manager.render(
                    "spatial_relation.txt",
                    subject_desc=subject_phrase,
                    object_desc=obj_phrase,
                    uncertainty_reason=cr["reason"],
                )
                self.detail.info(
                    "[%s] | spatial_relations[%d] | sending to LVLM (model=%s)...",
                    filename, i, self.config["model"].get("model_name", ""))

                self._rate_limit()
                self.stats.record_model_call("primary")
                raw = self.model.describe(str(out_path), prompt)
                self.detail.info(
                    "[%s] | spatial_relations[%d] | LVLM response: %s",
                    filename, i, raw)

                # Parse JSON response for relation
                try:
                    parsed = extract_json(raw)
                    relation = {
                        "relation": parsed.get("relation", cr["direction"]),
                        "method": "lvlm",
                        "phrase": parsed.get("phrase", raw.strip()),
                    }
                    self.stats.record_spatial_lvlm(success=True)
                except (JSONExtractionError, json.JSONDecodeError) as e:
                    self.logger.warning(
                        "[%s] Failed to parse spatial relation JSON, "
                        "falling back to rule-based: %s", filename, e)
                    self.stats.record_spatial_lvlm(success=False)
                    self.stats.record_json_failure()
                    relation_phrase = compute_relation_phrase(
                        subject_bbox, obj_bbox, subject_phrase, obj_phrase,
                        self.iou_threshold, self.boundary_tolerance,
                        self.proximity_ratio, lang=self.lang)
                    relation = {
                        "relation": cr["direction"],
                        "method": "lvlm_fallback_rule",
                        "phrase": relation_phrase,
                    }

                self.logger.info(
                    "[%s] Relation %d (LVLM refined): %s",
                    filename, i, relation["phrase"])

            self.detail.info(
                "[%s] | spatial_relations[%d] | final result: %s",
                filename, i, relation["phrase"])
            results.append(relation)

        # --- Post-processing: detect direction conflicts ---
        # If multiple objects share the same cardinal direction, the rule-based
        # classification is likely wrong. Re-evaluate conflicting objects via LVLM.
        conflict_indices = _find_direction_conflicts(results)
        if conflict_indices:
            self.stats.record_spatial_conflict(
                len(conflict_indices), resolved=True)
            self.logger.info(
                "[%s] Direction conflict detected among objects: %s, "
                "re-evaluating via LVLM...",
                filename, conflict_indices)
            self._resolve_direction_conflicts(
                image_path, subject_bbox, object_bboxes,
                subject_phrase, object_descs, results,
                conflict_indices, filename)

        return results

    def _resolve_direction_conflicts(self, image_path: Path,
                                      subject_bbox: list[float],
                                      object_bboxes: list[list[float]],
                                      subject_phrase: str,
                                      object_descs: list[dict],
                                      results: list[dict],
                                      conflict_indices: list[int],
                                      filename: str):
        """Re-evaluate conflicting spatial relations via LVLM.

        For each conflicting object, makes an individual LVLM call with
        ALL conflicting bboxes visible, so the model can assign distinct
        directions to each.
        """
        # Build context listing all conflicting objects
        all_obj_info = []
        for idx in conflict_indices:
            obj_desc = object_descs[idx] if idx < len(object_descs) else {}
            obj_phrase = _extract_phrase(obj_desc, f"object {idx}")
            all_obj_info.append(f"Object {idx + 1}: {obj_phrase}")

        for idx in conflict_indices:
            obj_desc = object_descs[idx] if idx < len(object_descs) else {}
            obj_phrase = _extract_phrase(obj_desc, f"object {idx}")

            conflict_reason = (
                f"Direction conflict: multiple objects ({', '.join(all_obj_info)}) "
                f"have similar directional labels. "
                f"Focus on Object {idx + 1} ({obj_phrase}). "
                f"Determine its UNIQUE spatial relation to the subject, "
                f"distinct from the other objects.")

            # Draw subject (red) + ALL conflicting objects (blue) on one image
            out_path = (self.annotated_dir /
                        f"{Path(filename).stem}_rel_conflict_{idx}.jpg")
            draw_subject_bbox(image_path, subject_bbox, out_path, self.config)
            for ci in conflict_indices:
                if ci < len(object_bboxes):
                    draw_object_bbox(out_path, object_bboxes[ci], out_path,
                                     self.config)

            prompt = self.prompt_manager.render(
                "spatial_relation.txt",
                subject_desc=subject_phrase,
                object_desc=obj_phrase,
                uncertainty_reason=conflict_reason,
            )

            self._rate_limit()
            raw = self.model.describe(str(out_path), prompt)
            self.detail.info(
                "[%s] | conflict[%d] LVLM response: %s", filename, idx, raw)

            try:
                parsed = extract_json(raw)
                results[idx] = {
                    "relation": parsed.get("relation",
                                           results[idx]["relation"]),
                    "method": "lvlm_conflict",
                    "phrase": parsed.get("phrase", raw.strip()),
                }
            except (JSONExtractionError, json.JSONDecodeError) as e:
                self.logger.warning(
                    "[%s] Conflict resolution JSON parse failed for "
                    "object %d: %s", filename, idx, e)
                results[idx] = {
                    "relation": results[idx]["relation"],
                    "method": "lvlm_conflict",
                    "phrase": results[idx]["phrase"],
                }

            self.logger.info(
                "[%s] Relation %d (conflict resolved): %s",
                filename, idx, results[idx]["phrase"])

    def _run_final_sentence(self, image_path: Path, augmented: dict,
                            filename: str) -> str:
        subject_position = augmented.get("subject_position", "")
        subject_description = augmented.get("subject_description", {})
        object_descriptions = augmented.get("object_descriptions", [])
        relations = augmented.get("spatial_relations", [])

        # Extract phrase strings from dict results
        subject_desc_str = _extract_phrase(subject_description, "")
        obj_descs_strs = [_extract_phrase(d, "") for d in object_descriptions]
        rel_strs = [_extract_phrase(r, "") for r in relations]

        if obj_descs_strs and any(obj_descs_strs):
            obj_desc_str = "; ".join(obj_descs_strs)
            rel_str = "; ".join(rel_strs) if rel_strs else ""
            prompt = self.prompt_manager.render(
                "final_sentence.txt",
                subject_position=subject_position,
                subject_description=subject_desc_str,
                object_descriptions=obj_desc_str,
                subject_object_relations=rel_str,
            )
        else:
            prompt = self.prompt_manager.render(
                "final_sentence_no_obj.txt",
                subject_position=subject_position,
                subject_description=subject_desc_str,
            )
        self._rate_limit()
        result = self.model.describe(str(image_path), prompt)
        # Strip common LVLM artifacts: wrapping quotes, trailing whitespace
        result = result.strip().strip('"').strip("'").strip()
        self.logger.debug("[%s] Final sentence: %s", filename, result)
        return result

    def rollback_entry(self, completed_index: int, step: ProcessingStep):
        self.data_loader.move_back_to_working(completed_index)
        entries = self.data_loader._read_all_lines(
            self.data_loader.working_path)
        entry = entries[0] if entries else None
        if entry is None:
            return
        filename = entry.get("filename", "")
        self.step_tracker.rollback_to_step(filename, step)
        self.logger.info("Rolled back [%s] to step %s", filename, step.value)

    def _find_image(self, filename: str) -> Optional[Path]:
        candidate = self.image_dir / filename
        if candidate.exists():
            return candidate
        for p in self.image_dir.rglob(filename):
            return p
        return None

    def _rate_limit(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request_time = time.time()
