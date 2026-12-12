import json
import shutil
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

# Mapowanie kategorii TACO -> wspólne frakcje materiałowe (brak 'Unlabeled litter' = odrzucenie)
TACO_TO_FRACTION = {
    "Glass bottle": "Glass",
    "Glass cup": "Glass",
    "Paper cup": "Paper_Cardboard",
    "Bottle": "Plastic",
    "Bottle cap": "Plastic",
    "Cup": "Plastic",
    "Lid": "Plastic",
    "Other plastic": "Plastic",
    "Plastic bag & wrapper": "Plastic",
    "Plastic container": "Plastic",
    "Plastic glooves": "Plastic",
    "Plastic utensils": "Plastic",
    "Squeezable tube": "Plastic",
    "Straw": "Plastic",
    "Styrofoam piece": "Plastic",
    "Aluminium foil": "Metal",
    "Can": "Metal",
    "Pop tab": "Metal",
    "Scrap metal": "Metal",
    "Broken glass": "Glass",
    "Glass jar": "Glass",
    "Carton": "Paper_Cardboard",
    "Paper": "Paper_Cardboard",
    "Paper bag": "Paper_Cardboard",
    "Food waste": "Bio",
    "Battery": "Other",
    "Blister pack": "Other",
    "Cigarette": "Other",
    "Rope & strings": "Other",
    "Shoe": "Other",
}

TARGET_CLASSES = ["Bio", "Glass", "Metal", "Other", "Paper_Cardboard", "Plastic"]


class TacoDataset:
    def __init__(self, dataset_dir: str, output_dir: str = "data/yolo_taco", seed: int = 42):
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.seed = seed

    def yolo_convert(self) -> Path:
        ann_path = next(self.dataset_dir.rglob("annotations*.json"))
        coco = json.loads(ann_path.read_text(encoding="utf-8"))

        name_to_id = {name: i for i, name in enumerate(TARGET_CLASSES)}
        cat_to_yolo = {}
        for c in coco["categories"]:
            fraction = TACO_TO_FRACTION.get(c["name"]) or TACO_TO_FRACTION.get(c["supercategory"])
            if fraction in name_to_id:
                cat_to_yolo[c["id"]] = name_to_id[fraction]

        anns_by_img = defaultdict(list)
        for ann in coco["annotations"]:
            if ann["category_id"] in cat_to_yolo:
                anns_by_img[ann["image_id"]].append(ann)

        samples = []
        for img in coco["images"]:
            img_path = ann_path.parent / img["file_name"]
            if not img_path.exists() or not anns_by_img[img["id"]]:
                continue

            with Image.open(img_path) as im:
                raw_w, raw_h = im.size
            meta_w, meta_h = img["width"], img["height"]
            needs_transpose = (raw_w != meta_w) and (raw_w == meta_h and raw_h == meta_w)
            w, h = (meta_w, meta_h) if needs_transpose else (raw_w, raw_h)

            lines = []
            for ann in anns_by_img[img["id"]]:
                x, y, bw, bh = ann["bbox"]
                if bw > 0 and bh > 0:
                    lines.append(
                        f"{cat_to_yolo[ann['category_id']]} {(x + bw/2)/w:.6f} {(y + bh/2)/h:.6f} {bw/w:.6f} {bh/h:.6f}"
                    )

            if lines:
                samples.append((img_path, lines, needs_transpose))

        train, temp = train_test_split(samples, test_size=0.30, random_state=self.seed)
        val, test = train_test_split(temp, test_size=0.50, random_state=self.seed)

        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)

        for split, items in [("train", train), ("val", val), ("test", test)]:
            (self.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

            for i, (src, lines, transpose) in enumerate(items):
                stem = f"taco_{split}_{i:05d}"
                dst_img = self.output_dir / "images" / split / f"{stem}{src.suffix.lower()}"
                if transpose:
                    with Image.open(src) as im:
                        ImageOps.exif_transpose(im).save(dst_img)
                else:
                    shutil.copy2(src, dst_img)
                (self.output_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        yaml_path = self.output_dir / "data.yaml"
        yaml_path.write_text(yaml.safe_dump({
            "path": str(self.output_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(TARGET_CLASSES),
            "names": dict(enumerate(TARGET_CLASSES)),
        }, sort_keys=False), encoding="utf-8")

        return yaml_path