import logging
import logging.handlers
import os

from config import results_dir

FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def setup_logging(level=logging.INFO):
    """Configure the root logger with a console handler (level) and a rotating
    debug-level file handler under this run's results/<run_id>/logs/ folder.
    Call once from the entrypoint's __main__ guard; every other module should
    just do logging.getLogger(__name__)."""
    log_file = os.path.join(results_dir("logs"), "run.log")
    formatter = logging.Formatter(FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=5_000_000, backupCount=3
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
