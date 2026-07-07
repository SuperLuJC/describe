import logging
import sys
from datetime import datetime
from pathlib import Path

_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


def setup_logging(config: dict) -> logging.Logger:
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    fmt = log_cfg.get("format",
                      "%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    date_fmt = log_cfg.get("date_format", "%Y-%m-%d %H:%M:%S")

    logger = logging.getLogger("lvlm_pipeline")
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(fmt, datefmt=date_fmt)

    if log_cfg.get("console_enabled", True):
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    if log_cfg.get("file_enabled", True):
        log_dir = Path(config["paths"].get("log_dir", "./logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(
            log_dir / f"pipeline_{_TIMESTAMP}.log", encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def setup_detail_logging(config: dict) -> logging.Logger:
    """Create a detail logger that records step-by-step decisions and actions."""
    log_dir = Path(config["paths"].get("log_dir", "./logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("lvlm_pipeline.detail")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    fmt = ("%(asctime)s | %(message)s")
    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(
        log_dir / f"pipeline_detail_{_TIMESTAMP}.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    logger.propagate = False
    return logger
