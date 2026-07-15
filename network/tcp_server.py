import socket
import threading
import traceback
from typing import Optional

from network.protocol import encode_message, decode_message
from utils.logger import get_logger


class TCPServer:
    def __init__(self, host: str, port: int, message_handler):
        self.host = host
        self.port = port
        self.message_handler = message_handler
        self.logger = get_logger()
        self._server_socket = None

    def stop(self):
        if self._server_socket is not None:
            try:
                self._server_socket.close()
            except Exception:
                pass
            self._server_socket = None

    def start(self, stop_event: Optional[threading.Event] = None):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_socket = server
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen(5)
        server.settimeout(1.0)

        self.logger.info(f"TCP 服务启动: {self.host}:{self.port}")

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    self.logger.info("收到退出信号，TCP 服务正在关闭")
                    break

                try:
                    conn, addr = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break

                self.logger.info(f"客户端连接: {addr}")

                try:
                    while True:
                        if stop_event is not None and stop_event.is_set():
                            break

                        request = decode_message(conn)
                        if request is None:
                            self.logger.info(f"客户端断开: {addr}")
                            break
                        
                        self.logger.info(f"收到请求: {request}")
                        response = self.message_handler.handle(request)
                        conn.sendall(encode_message(response))
                        self.logger.info(
                            "返回响应: cmd=%s code=%s barcode=%s judge=%s totalMs=%s",
                            response.get("cmd"),
                            response.get("code"),
                            response.get("barcode"),
                            response.get("data", {}).get("judgeResult"),
                            response.get("data", {}).get("costMs", {}).get("total"),)

                except Exception as e:
                    self.logger.error(f"连接处理异常: {e}")
                    self.logger.error(traceback.format_exc())
                finally:
                    conn.close()
        finally:
            self.stop()
