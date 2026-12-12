import shutil
from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split

from datasets.taco import TARGET_CLASSES

WASTE_TO_FRACTION = {
    # Bio
    "coffee_grounds": "Bio",
    "eggshells": "Bio",
    "food_waste": "Bio",
    "tea_bags": "Bio",
    # Glass
    "glass_beverage_bottles": "Glass",
    "glass_cosmetic_containers": "Glass",
    "glass_food_jars": "Glass",
    # Metal
    "aerosol_cans": "Metal",
    "aluminum_food_cans": "Metal",
    "aluminum_soda_cans": "Metal",
    "steel_food_cans": "Metal",
    # Paper_Cardboard
    "cardboard_boxes": "Paper_Cardboard",
    "cardboard_packaging": "Paper_Cardboard",
    "magazines": "Paper_Cardboard",
    "newspaper": "Paper_Cardboard",
    "office_paper": "Paper_Cardboard",
    "paper_cups": "Paper_Cardboard",
    # Plastic
    "disposable_plastic_cutlery": "Plastic",
    "plastic_cup_lids": "Plastic",
    "plastic_detergent_bottles": "Plastic",
    "plastic_food_containers": "Plastic",
    "plastic_shopping_bags": "Plastic",
    "plastic_soda_bottles": "Plastic",
    "plastic_straws": "Plastic",
    "plastic_trash_bags": "Plastic",
    "plastic_water_bottles": "Plastic",
    "styrofoam_cups": "Plastic",
    "styrofoam_food_containers": "Plastic",
    # Other
    "clothing": "Other",
    "shoes": "Other",
}


class WasteClassificationDataset:
    def __init__(self, dataset_dir: str, output_dir: str = "data/yolo_waste", only_real_world: bool = False, seed: int = 42):
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.only_real_world = only_real_world
        self.seed = seed

    def yolo_convert(self) -> Path:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        name_to_id = {name: i for i, name in enumerate(TARGET_CLASSES)}
        samples = []
        unmapped = set()

        for p in self.dataset_dir.rglob("*"):
            if p.suffix.lower() not in exts:
                continue
            if self.only_real_world and p.parent.name.lower() != "real_world":
                continue

            raw_cls = p.parent.parent.name if p.parent.name.lower() in {"default", "real_world"} else p.parent.name
            fraction = WASTE_TO_FRACTION.get(raw_cls.lower().strip())
            if fraction is None:
                unmapped.add(raw_cls)
                continue

            samples.append((p, fraction))

        if unmapped:
            print(f"[Waste] Pominięte nieznane foldery: {sorted(unmapped)}")

        labels = [frac for _, frac in samples]
        train, temp = train_test_split(samples, test_size=0.30, stratify=labels, random_state=self.seed)
        val, test = train_test_split(temp, test_size=0.50, stratify=[frac for _, frac in temp], random_state=self.seed)

        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)

        for split, items in [("train", train), ("val", val), ("test", test)]:
            (self.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

            for i, (src, frac) in enumerate(items):
                stem = f"waste_{split}_{i:05d}"
                shutil.copy2(src, self.output_dir / "images" / split / f"{stem}{src.suffix.lower()}")
                (self.output_dir / "labels" / split / f"{stem}.txt").write_text(
                    f"{name_to_id[frac]} 0.5 0.5 1.0 1.0\n", encoding="utf-8"
                )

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