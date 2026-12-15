from pathlib import Path
from ultralytics import YOLO


class LittleYOLOClassifier:
    """Lekki klasyfikator materiałowy (yolo11n-cls) dla potoku dwuetapowego na Radxa ROCK 5C."""

    def __init__(self, weights: str = "yolo11n-cls.pt", imgsz: int = 224):
        self.weights = weights
        self.imgsz = imgsz
        self.model = YOLO(weights)

    def train(
        self,
        data_dir: str | Path,
        epochs: int = 30,
        batch: int = 32,
        workers: int = 4,
        project: str = "runs/twostage",
        name: str = "cls",
        seed: int = 42,
        **kwargs,
    ):
        return self.model.train(
            data=str(data_dir),
            epochs=epochs,
            imgsz=self.imgsz,
            batch=batch,
            workers=workers,
            project=project,
            name=name,
            seed=seed,
            **kwargs,
        )

    def validate(self, data_dir: str | Path, split: str = "val", workers: int = 4, **kwargs):
        return self.model.val(
            data=str(data_dir),
            split=split,
            imgsz=self.imgsz,
            workers=workers,
            **kwargs,
        )

    def predict_crops(self, crops: list, **kwargs):
        if not crops:
            return []
        return self.model.predict(
            source=crops,
            imgsz=self.imgsz,
            verbose=False,
            **kwargs,
        )

    def export_edge(self, format: str = "onnx", target_platform: str = "rk3588") -> Path:
        export_kwargs = {"format": format, "imgsz": self.imgsz}
        if format == "rknn":
            export_kwargs["name"] = target_platform
        elif format == "onnx":
            export_kwargs["opset"] = 12
            export_kwargs["simplify"] = True

        exported_path = self.model.export(**export_kwargs)
        return Path(exported_path)
