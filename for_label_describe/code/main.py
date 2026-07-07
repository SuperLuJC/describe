import argparse
import sys
from pathlib import Path

from .config_loader import load_config, validate_config
from .logger_setup import setup_logging, setup_detail_logging
from .pipeline import Pipeline
from .step_tracker import ProcessingStep


def main():
    parser = argparse.ArgumentParser(
        description="LVLM Data Augmentation Pipeline for Drone Visual Grounding")
    parser.add_argument("--config", "-c", default="config.yml",
                        help="Path to config.yml")
    parser.add_argument("--rollback", action="store_true",
                        help="Rollback mode")
    parser.add_argument("--entry-index", type=int, default=0,
                        help="Entry index in completed file to rollback")
    parser.add_argument("--step", type=str, default="subject_description",
                        help="Step to rollback to")
    parser.add_argument("--validate", action="store_true",
                        help="Validate config and model connection only")
    args = parser.parse_args()

    config = load_config(args.config)
    validate_config(config)
    logger = setup_logging(config)
    detail_logger = setup_detail_logging(config)

    if args.validate:
        from .models.model_factory import create_model_client
        model = create_model_client(config)
        ok = model.validate_connection()
        logger.info("Model connection valid: %s", ok)
        return 0 if ok else 1

    pipeline = Pipeline(config, logger, detail_logger)

    if args.rollback:
        step = ProcessingStep(args.step)
        pipeline.rollback_entry(args.entry_index, step)
        logger.info("Rollback done. Re-run without --rollback to process.")

    pipeline.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
