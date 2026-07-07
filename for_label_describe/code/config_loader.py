from __future__ import annotations

from pathlib import Path
import os
import yaml


def _resolve_env_vars(value):
    if isinstance(value, str) and "${" in value:
        return os.path.expandvars(value.replace("${", "${"))
    if isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env_vars(v) for v in value]
    return value


def load_config(config_path: str | Path) -> dict:
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    config = _resolve_env_vars(config)

    base_dir = config_path.parent
    for key in ["jsonl_file", "image_dir", "output_dir", "results_dir",
                "annotated_images_dir", "log_dir"]:
        if key in config.get("paths", {}):
            p = Path(config["paths"][key])
            if not p.is_absolute():
                config["paths"][key] = str((base_dir / p).resolve())

    return config


def validate_config(config: dict):
    paths = config.get("paths", {})
    required_paths = ["jsonl_file", "image_dir"]
    for key in required_paths:
        if key not in paths:
            raise ValueError(f"Missing required path config: paths.{key}")

    model = config.get("model", {})
    required_model = ["provider", "model_name", "api_key", "endpoint"]
    for key in required_model:
        if key not in model:
            raise ValueError(f"Missing required model config: model.{key}")

    provider = model["provider"]
    if provider not in ("qwen", "openai"):
        raise ValueError(f"Unknown model provider: {provider}")
