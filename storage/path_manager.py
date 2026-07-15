from datetime import datetime
from pathlib import Path


class PathManager:
    def __init__(self, output_root: str):
        self.output_root = Path(output_root)

    def build_paths(self, barcode: str) -> dict:
        date_str = datetime.now().strftime("%Y%m%d")
        barcode_dir = self.output_root / date_str / barcode
        barcode_dir.mkdir(parents=True, exist_ok=True)
        raw_dir = barcode_dir / "raw"
        result_dir = barcode_dir / "result"
        ng_dir = barcode_dir / "ng"
        raw_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)
        ng_dir.mkdir(parents=True, exist_ok=True)

        return {
            "barcode": barcode,
            "date_dir": str(self.output_root / date_str),
            "barcode_dir": str(barcode_dir),
            "raw_dir": str(raw_dir),
            "result_dir": str(result_dir),
            "ng_dir": str(ng_dir),
            "result_json_path": str(barcode_dir / "result.json"),
        }

    def build_camera_paths(self, barcode_paths: dict, camera_id: int) -> dict:
        barcode_dir = Path(barcode_paths["barcode_dir"])
        image_name = f"{barcode_dir.name}_{camera_id:02d}.jpg"

        return {
            "image_name": image_name,
            "raw_image_path": str(Path(barcode_paths["raw_dir"]) / image_name),
            "result_image_path": str(Path(barcode_paths["result_dir"]) / image_name),
            "ng_image_path": str(Path(barcode_paths["ng_dir"]) / image_name),
        }
