from pathlib import Path
from ultralytics import YOLO


class LittleYOLO:
    """Lekki model detekcji (klasa 'n') przeznaczony na urządzenie brzegowe Radxa ROCK 5C."""

    def __init__(self, weights: str = "yolo11n.pt", imgsz: int = 640):
        self.weights = weights
        self.imgsz = imgsz
        self.model = YOLO(weights)

    def train(self, data_yaml: str | Path, epochs: int = 50, batch: int = 16, workers: int = 4, project: str = "runs/little", name: str = "train", **kwargs):
        return self.model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=self.imgsz,
            batch=batch,
            project=project,
            workers=workers,
            name=name,
            **kwargs,
        )

    def validate(self, data_yaml: str | Path, split: str = "test", workers: int = 4, **kwargs):
        return self.model.val(
            data=str(data_yaml),
            split=split,
            imgsz=self.imgsz,
            workers=workers,
            **kwargs,
        )

    def predict(self, source: str | Path, conf: float = 0.25, **kwargs):
        return self.model.predict(
            source=str(source),
            imgsz=self.imgsz,
            conf=conf,
            **kwargs,
        )

    def export_edge(self, format: str = "onnx", target_platform: str = "rk3588") -> Path:
        """
        Eksportuje wytrenowany model pod NPU Radxa ROCK 5C.
        - format='rknn': bezpośredni eksport (wymaga środowiska Linux x86_64 z rknn-toolkit2)
        - format='onnx': eksport pośredni na Windows do późniejszej konwersji w WSL2/Linux
        """
        export_kwargs = {"format": format, "imgsz": self.imgsz}
        if format == "rknn":
            export_kwargs["name"] = target_platform
        elif format == "onnx":
            export_kwargs["opset"] = 12
            export_kwargs["simplify"] = True

        exported_path = self.model.export(**export_kwargs)
        return Path(exported_path)