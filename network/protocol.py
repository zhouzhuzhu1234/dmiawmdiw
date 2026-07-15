from typing import Optional


CRLF = "\r\n"
LOGO_ITEM_NAME = "正面logo"
SCREW_ITEM_PREFIXES = {
    1: "正面螺钉",
    2: "背面螺钉",
    3: "上面螺钉",
    4: "左侧面螺钉",
    5: "右侧面螺钉",
}
LOGO_CAMERA_ID = 1
SCREW_CAMERA_IDS = [1, 2, 3, 4, 5]

def recv_line(conn) -> Optional[str]:
    buffer = bytearray()

    while True:
        packet = conn.recv(1)
        if not packet:
            return None if not buffer else buffer.decode("utf-8", errors="ignore")

        buffer.extend(packet)
        if buffer.endswith(b"\r\n"):
            return buffer[:-2].decode("utf-8", errors="ignore")


def decode_message(conn) -> Optional[dict]:
    line = recv_line(conn)
    if line is None:
        return None

    parts = [part.strip() for part in line.split(",")]
    if not parts or not parts[0]:
        return {"cmd": "invalid", "raw": line, "error": "empty request"}

    command = parts[0].upper()
    if command == "T0":
        barcode = parts[1] if len(parts) > 1 else ""
        save_dir = parts[2] if len(parts) > 2 else ""
        return {
            "cmd": "detect",
            "barcode": barcode,
            "saveDir": save_dir,
            "raw": line,
        }

    if command == "PW2":
        return {
            "cmd": "capture_only",
            "raw": line,
        }

    if command == "PW":
        # PW,正面螺钉数量(相机1),正面螺钉数量(相机2),上面螺钉数量(相机3),左侧面螺钉(相机4),右侧面螺钉(相机5)
        try:
            front_screw_1 = int(parts[1]) if len(parts) > 1 else 0
            front_screw_2 = int(parts[2]) if len(parts) > 2 else 0
            top_screw = int(parts[3]) if len(parts) > 3 else 0
            left_screw = int(parts[4]) if len(parts) > 4 else 0
            right_screw = int(parts[5]) if len(parts) > 5 else 0
            return {
                "cmd": "update_rules",
                "screw_counts": {
                    1: front_screw_1,
                    2: front_screw_2,
                    3: top_screw,
                    4: left_screw,
                    5: right_screw,
                },
                "raw": line,
            }
        except (ValueError, IndexError) as e:
            return {
                "cmd": "invalid",
                "raw": line,
                "error": f"invalid PW format: {str(e)}",
            }

    return {
        "cmd": "invalid",
        "raw": line,
        "error": f"unknown command: {command}",
    }


def encode_message(response: dict) -> bytes:
    cmd = response.get("cmd")
    if cmd == "detect":
        lines = _encode_detect_response(response)
    elif cmd == "update_rules":
        # PW指令不返回结果
        return b""
    elif cmd == "capture_only":
        # PW2 command does not return a response.
        return b""
    else:
        lines = [f"RT,99,NG,{response.get('msg', 'invalid request')}"]
    
    # 组装多行响应，每行以\r\n结尾
    response_data = CRLF.join(lines) + CRLF
    return response_data.encode("utf-8")


def _encode_detect_response(response: dict) -> list:
    """生成检测响应，每行对应一个相机的结果"""
    data = response.get("data", {})
    camera_results = data.get("cameras", [])
    
    lines = []
    
    # 相机1：正面logo + 正面螺钉
    lines.append(_encode_camera1_response(camera_results))
    
    # 相机2：正面螺钉
    lines.append(_encode_camera2_response(camera_results))
    
    # 相机3：上面螺钉
    lines.append(_encode_camera3_response(camera_results))
    
    # 相机4：左侧面螺钉
    lines.append(_encode_camera4_response(camera_results))
    
    # 相机5：右侧面螺钉
    lines.append(_encode_camera5_response(camera_results))
    
    # 添加MR2固定指令
    for i in range(1, 6):
        lines.append(f"MR2,{i:02d}")
    
    return lines


def _encode_camera1_response(camera_results: list) -> str:
    """相机1响应：正面logo + 正面螺钉"""
    camera_id = 1
    camera_item = _find_camera_result(camera_results, camera_id)
    overall_status = _camera_overall_status(camera_item)
    
    logo_status = _item_status(camera_results, camera_id, "logo")
    screw_status = _item_status(camera_results, camera_id, "screw")
    
    return f"RT,01,{overall_status},正面logo,{logo_status},{_status_flag(logo_status)},正面螺钉,{screw_status},{_status_flag(screw_status)}"


def _encode_camera2_response(camera_results: list) -> str:
    """相机2响应：背面螺钉 + 开关"""
    camera_id = 2
    camera_item = _find_camera_result(camera_results, camera_id)
    overall_status = _camera_overall_status(camera_item)
    
    screw_status = _item_status(camera_results, camera_id, "screw")
    switch_status = _item_status(camera_results, camera_id, "switch")
    back_fin_status = _back_fin_status(camera_item)
    parts = [f"RT,02,{overall_status}"]
    for item_name, status in [
        ("背面螺钉", screw_status),
        ("开关", switch_status),
        ("倒片", back_fin_status),
    ]:
        parts.extend([item_name, status, _status_flag(status)])
    return ",".join(parts)


def _encode_camera3_response(camera_results: list) -> str:
    """相机3响应：上面螺钉"""
    camera_id = 3
    camera_item = _find_camera_result(camera_results, camera_id)
    overall_status = _camera_overall_status(camera_item)
    
    screw_status = _item_status(camera_results, camera_id, "screw")
    
    return f"RT,03,{overall_status},上面螺钉,{screw_status},{_status_flag(screw_status)}"


def _encode_camera4_response(camera_results: list) -> str:
    """相机4响应：左侧面螺钉"""
    camera_id = 4
    camera_item = _find_camera_result(camera_results, camera_id)
    overall_status = _camera_overall_status(camera_item)
    
    screw_status = _item_status(camera_results, camera_id, "screw")
    
    return f"RT,04,{overall_status},左侧面螺钉,{screw_status},{_status_flag(screw_status)}"


def _encode_camera5_response(camera_results: list) -> str:
    """相机5响应：右侧面螺钉 + 铭牌"""
    camera_id = 5
    camera_item = _find_camera_result(camera_results, camera_id)
    overall_status = _camera_overall_status(camera_item)
    
    screw_status = _item_status(camera_results, camera_id, "screw")
    nameplate_status = _item_status(camera_results, camera_id, "nameplate")
    
    return (f"RT,05,{overall_status},右侧面螺钉,{screw_status},{_status_flag(screw_status)}"
            f",铭牌,{nameplate_status},{_status_flag(nameplate_status)}")


def _camera_overall_status(camera_item: dict) -> str:
    """获取相机总体状态"""
    if not camera_item:
        return "NG"
    judge = str(camera_item.get("judgeResult", "")).upper()
    if judge == "SKIP":
        return "OK"  # 跳过的相机视为OK
    return judge


def _item_status(camera_results: list, camera_id: int, item_name: str) -> str:
    camera_item = _find_camera_result(camera_results, camera_id)
    if not camera_item:
        return "NG"

    check_items = camera_item.get("checkItems", {})
    if not bool(check_items.get(item_name, False)):
        return "OK"

    judge_result = str(camera_item.get("judgeResult", "")).upper()
    if judge_result == "ERROR":
        return "NG"
    if judge_result == "SKIP":
        return "OK"  # 跳过的相机，该项检测视为OK

    ng_items = camera_item.get("ngItems", [])
    if any(str(item.get("name", "")).lower() == item_name for item in ng_items):
        return "NG"

    return "OK"


def _back_fin_status(camera_item: dict) -> str:
    back_fin_spot = camera_item.get("backFinSpot", {})
    if not back_fin_spot or not bool(back_fin_spot.get("enabled", False)):
        return "OK"

    status = str(back_fin_spot.get("judgeResult", "")).upper()
    if status == "OK":
        return "OK"
    if status in ("NG", "ERROR"):
        return "NG"
    return "OK"


def _find_camera_result(camera_results: list, camera_id: int) -> dict:
    for item in camera_results:
        if int(item.get("cameraId", -1)) == int(camera_id):
            return item
    return {}


def _status_flag(status: str) -> str:
    return "1" if str(status).upper() == "OK" else "0"


def _normalize_judge(judge_result: str) -> str:
    return "OK" if str(judge_result).upper() == "OK" else "NG"
