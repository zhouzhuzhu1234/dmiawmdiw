import random
import socket
import string


HOST = "127.0.0.1" # "192.168.1.2"
PORT = 5000
SAVE_DIR = r"D:\MyWork\Ph.D\空调外机检测\vision_system\output" # D:\空调外机检测\vision_system\output
# E:/JideMv/Images

def recv_line(conn):
    buffer = bytearray()

    while True:
        try:
            packet = conn.recv(1)
        except ConnectionResetError:
            return None

        if not packet:
            return None if not buffer else buffer.decode("utf-8", errors="ignore")

        buffer.extend(packet)
        if buffer.endswith(b"\r\n"):
            return buffer[:-2].decode("utf-8", errors="ignore")


def recv_all_lines(conn):
    """接收多行响应，直到收到末尾的\r\n"""
    lines = []
    while True:
        line = recv_line(conn)
        if line is None:
            return None
        lines.append(line)
        # 如果收到MR2,05说明是最后一行的下一行（空行），结束接收
        if line == "MR2,05":
            break
    return lines


def random_barcode():
    prefix = str(random.randint(10000, 99999))
    suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=12))
    return f"{prefix}_{suffix}"


def build_detect_message(barcode: str, save_dir: str = "") -> str:
    return f"T0,{barcode},{save_dir}\r\n"


def build_update_rules_message() -> str:
    """构建更新配置指令 - PW指令
    格式: PW,正面螺钉数量(相机1),正面螺钉数量(相机2),上面螺钉数量(相机3),左侧面螺钉(相机4),右侧面螺钉(相机5)
    """
    return "PW,4,5,0,6,8\r\n"


def build_capture_only_message() -> str:
    """构建只存图不检测指令 - PW2指令
    格式: PW2
    """
    return "PW2\r\n"


def main():
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    try:
        client.connect((HOST, PORT))

        while True:
            cmd = input("输入 d 发送检测，输入 m 发送更新螺丝配置，并开始检测，输入 p 只存图不检测，输入 q 退出: ").strip().lower()
            if cmd == "q":
                break
            
            if cmd == "p":
                # 发送只存图不检测指令
                message = build_capture_only_message()
                try:
                    client.sendall(message.encode("utf-8"))
                except (ConnectionResetError, BrokenPipeError):
                    print("连接已断开，请先运行 vision_system/main.py。")
                    break
                
                # 接收响应
                print("发送:", message.strip())
                continue
            
            if cmd == "m":
                # 发送更新配置指令
                message = build_update_rules_message()
                try:
                    client.sendall(message.encode("utf-8"))
                except (ConnectionResetError, BrokenPipeError):
                    print("连接已断开，请先运行 vision_system/main.py。")
                    break

                # response_lines = recv_all_lines(client)
                # if response_lines is None:
                #     print("服务端已断开连接，请检查 vision_system/main.py 是否仍在运行。")
                #     break

                print("发送:", message.strip())
                # print("接收:")
                # for line in response_lines:
                #     print(f"  {line}")
                continue
            
            if cmd != "d":
                continue

            barcode = random_barcode()
            message = build_detect_message(barcode, SAVE_DIR)


            try:
                client.sendall(message.encode("utf-8"))
            except (ConnectionResetError, BrokenPipeError):
                print("连接已断开，请先运行 vision_system/main.py。")
                break

            response_lines = recv_all_lines(client)
            if response_lines is None:
                print("服务端已断开连接，请检查 vision_system/main.py 是否仍在运行。")
                break

            print("发送:", message.strip())
            print("接收:")
            for line in response_lines:
                print(f"  {line}")
    except ConnectionRefusedError:
        print(f"连接失败：{HOST}:{PORT} 没有服务在监听，请先运行 vision_system/main.py。")
    finally:
        client.close()


if __name__ == "__main__":
    main()
