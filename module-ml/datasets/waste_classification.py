import shutil
from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split


class WasteClassificationDataset:
    def __init__(self, dataset_dir: str, output_dir: str = "data/yolo_waste", seed: int = 42):
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.seed = seed

    def yolo_convert(self) -> Path:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        samples = []

        for p in self.dataset_dir.rglob("*"):
            if p.suffix.lower() not in exts:
                continue
            cls_name = p.parent.parent.name if p.parent.name in {"default", "real_world"} else p.parent.name
            samples.append((p, cls_name))

        class_names = sorted({cls for _, cls in samples})
        name_to_id = {name: i for i, name in enumerate(class_names)}

        labels = [cls for _, cls in samples]
        train, temp = train_test_split(samples, test_size=0.30, stratify=labels, random_state=self.seed)
        val, test = train_test_split(temp, test_size=0.50, stratify=[cls for _, cls in temp], random_state=self.seed)

        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)

        for split, items in [("train", train), ("val", val), ("test", test)]:
            (self.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

            for i, (src, cls_name) in enumerate(items):
                stem = f"waste_{split}_{i:05d}"
                shutil.copy2(src, self.output_dir / "images" / split / f"{stem}{src.suffix.lower()}")
                (self.output_dir / "labels" / split / f"{stem}.txt").write_text(
                    f"{name_to_id[cls_name]} 0.5 0.5 1.0 1.0\n", encoding="utf-8"
                )

        yaml_path = self.output_dir / "data.yaml"
        yaml_path.write_text(yaml.safe_dump({
            "path": str(self.output_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(class_names),
            "names": dict(enumerate(class_names)),
        }, sort_keys=False), encoding="utf-8")

        return yaml_path