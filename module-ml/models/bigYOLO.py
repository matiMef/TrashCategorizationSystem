from pathlib import Path
from ultralytics import YOLO


class BigYOLO:
    """Większy model referencyjny (klasa 'm'/'l') uruchamiany na PC / serwerze."""

    def __init__(self, weights: str = "yolo11m.pt", imgsz: int = 640):
        self.weights = weights
        self.imgsz = imgsz
        self.model = YOLO(weights)

    def train(self, data_yaml: str | Path, epochs: int = 50, batch: int = 8, project: str = "runs/big", name: str = "train", **kwargs):
        return self.model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=self.imgsz,
            batch=batch,
            project=project,
            name=name,
            **kwargs,
        )

    def validate(self, data_yaml: str | Path, split: str = "test", **kwargs):
        return self.model.val(
            data=str(data_yaml),
            split=split,
            imgsz=self.imgsz,
            **kwargs,
        )

    def predict(self, source: str | Path, conf: float = 0.25, **kwargs):
        return self.model.predict(
            source=str(source),
            imgsz=self.imgsz,
            conf=conf,
            **kwargs,
        )