from typing import Optional


CLASS_NAMES = {
    0: "logo",
    1: "screw",
    2: "nameplate",
    3: "switch",
}


def judge_result(
    boxes: list,
    logic_config: dict,
    camera_id: Optional[int] = None,
    class_ids: Optional[list] = None,
    spot_count: int = 0,
) -> str:
    camera_rule = _get_camera_rule(logic_config, camera_id)
    if camera_rule:
        class_counts = _count_classes(class_ids or [])
        min_counts = camera_rule.get("min_counts", {})

        for class_name, min_count in min_counts.items():
            if class_counts.get(str(class_name), 0) < int(min_count):
                return "NG"

        # 倒片检测：如果检测到光斑则判定 NG
        back_fin_config = camera_rule.get("back_fin_spot", {})
        if back_fin_config.get("enabled", False) and spot_count > 0:
            return "NG"

        return "OK"

    ng_if_any_box = logic_config.get("ng_if_any_box", True)
    if ng_if_any_box:
        return "NG" if len(boxes) > 0 else "OK"

    return "OK"


def get_ng_items(
    logic_config: dict,
    camera_id: Optional[int],
    class_ids: Optional[list],
    spot_count: int = 0,
) -> list:
    camera_rule = _get_camera_rule(logic_config, camera_id)
    if not camera_rule:
        return []

    class_counts = _count_classes(class_ids or [])
    min_counts = camera_rule.get("min_counts", {})
    ng_items = []

    for class_name, min_count in min_counts.items():
        actual_count = class_counts.get(str(class_name), 0)
        required_count = int(min_count)
        if actual_count < required_count:
            ng_items.append({
                "name": str(class_name),
                "actual": actual_count,
                "required": required_count,
            })

    # 倒片检测：检测到光斑时添加到不良项
    back_fin_config = camera_rule.get("back_fin_spot", {})
    if back_fin_config.get("enabled", False) and spot_count > 0:
        ng_items.append({
            "name": "back_fin_spot",
            "actual": spot_count,
            "required": 0,
        })

    return ng_items


def _get_camera_rule(logic_config: dict, camera_id: Optional[int]) -> dict:
    if camera_id is None:
        return {}

    camera_rules = logic_config.get("camera_rules", {})
    return camera_rules.get(camera_id) or camera_rules.get(str(camera_id)) or {}


def _count_classes(class_ids: list) -> dict:
    counts = {}

    for class_id in class_ids:
        class_name = CLASS_NAMES.get(int(class_id), str(class_id))
        counts[class_name] = counts.get(class_name, 0) + 1
        counts[str(class_id)] = counts.get(str(class_id), 0) + 1

    return counts
