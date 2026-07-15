import os
import sys
import threading
from pathlib import Path

import yaml

from network.message_handler import MessageHandler
from network.tcp_server import TCPServer
from utils.logger import get_logger, setup_logger


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def load_config(config_path: str = "config.yaml") -> dict:
    if getattr(sys, "frozen", False):
        config_path = Path(sys.executable).parent / config_path
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    app_dir = get_app_dir()
    os.chdir(app_dir)

    config = load_config(str(app_dir / "config.yaml"))

    os.makedirs(config["save"].get("output_root", "./output"), exist_ok=True)
    os.makedirs(config["log"]["dir"], exist_ok=True)

    setup_logger(
        log_dir=config["log"]["dir"],
        file_name=config["log"]["file_name"],
        level=config["log"]["level"],
    )
    logger = get_logger()

    logger.info("系统启动中...")
    logger.info("=" * 50)
    logger.info("当前配置:")
    logger.info("  [服务器] host=%s port=%s", config["server"]["host"], config["server"]["port"])
    logger.info("  [相机] type=%s", config["camera"]["type"])
    logger.info("  [存储] output_root=%s", config["save"].get("output_root", "./output"))
    logger.info("  [日志] dir=%s level=%s", config["log"]["dir"], config["log"]["level"])

    model_cfg = config.get("model", {})
    providers = model_cfg.get("providers", [])
    logger.info("  [模型] providers=%s", providers)

    screw_cfg = model_cfg.get("screw", {})
    logger.info("    screw 模型: path=%s  input_size=%s  conf_threshold=%s  iou_threshold=%s",
                screw_cfg.get("path"), screw_cfg.get("input_size"),
                screw_cfg.get("conf_threshold"), screw_cfg.get("iou_threshold"))

    other_cfg = model_cfg.get("other", {})
    logger.info("    other 模型: path=%s  input_size=%s  conf_threshold=%s  iou_threshold=%s",
                other_cfg.get("path"), other_cfg.get("input_size"),
                other_cfg.get("conf_threshold"), other_cfg.get("iou_threshold"))
    logger.info("=" * 50)

    message_handler = MessageHandler(config_path=str(app_dir / "config.yaml"))
    server = TCPServer(
        host=config["server"]["host"],
        port=config["server"]["port"],
        message_handler=message_handler,
    )

    stop_event = threading.Event()

    def wait_for_quit():
        while True:
            try:
                cmd = input("输入 q 并按回车退出: ").strip().lower()
            except EOFError:
                return

            if cmd == "q":
                stop_event.set()
                server.stop()
                print("正在退出...")
                break

    input_thread = threading.Thread(target=wait_for_quit, daemon=True)
    input_thread.start()

    logger.info("TCP 服务已启动，输入 q 并按回车退出。")
    server.start(stop_event=stop_event)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()

        try:
            logger = get_logger()
            logger.exception("系统启动失败")
        except Exception:
            pass

        input("\n程序启动失败，请按回车键退出...")
