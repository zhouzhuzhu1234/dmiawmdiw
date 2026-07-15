import os
import logging
from datetime import datetime


_LOGGER_NAME = "vision_system"


def setup_logger(log_dir: str, file_name: str, level: str = "INFO"):
    logging.addLevelName(logging.DEBUG, "调试")
    logging.addLevelName(logging.INFO, "信息")
    logging.addLevelName(logging.WARNING, "警告")
    logging.addLevelName(logging.ERROR, "错误")
    logging.addLevelName(logging.CRITICAL, "严重")

    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    date_str = datetime.now().strftime("%Y-%m-%d")
    name, ext = os.path.splitext(file_name)
    dated_file_name = f"{name}_{date_str}{ext}"
    log_path = os.path.join(log_dir, dated_file_name)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


def get_logger():
    return logging.getLogger(_LOGGER_NAME)
