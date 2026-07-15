"""
Centralized logging setup for the project.
"""

import logging
import sys
from pathlib import Path


def get_logger(name: str, log_file: str | Path | None = None, level: str = "INFO") -> logging.Logger:
    """
    Create (or retrieve) a configured logger that writes to stdout and,
    optionally, to a log file.

    Args:
        name (str): Logger name (typically __name__ of the calling module).
        log_file (str | Path, optional): If provided, also log to this file.
        level (str): Logging level name (e.g. "INFO", "DEBUG").

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
