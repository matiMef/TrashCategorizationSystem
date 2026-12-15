import argparse
from pathlib import Path

from datasets.taco import TacoDataset
from datasets.waste_classification import WasteClassificationDataset
from models.bigYOLO import BigYOLO
from models.littleYOLO import LittleYOLO
from models.littleYOLO_cls import LittleYOLOClassifier
from train.evaluate import run_evaluation
from train.interleaved import run_interleaved_training
from train.train import run_training
from train.twostage import (
    evaluate_twostage,
    prepare_twostage_datasets,
    train_twostage_classifier,
    train_twostage_detector,
)

TACO_RAW_DIR = r"datasets\taco\data"
WASTE_RAW_DIR = r"datasets\waste_classification\images\images"

DATASET_YAMLS = {
    "taco": Path("data/yolo_taco/data.yaml"),
    "waste": Path("data/yolo_waste/data.yaml"),
    "mixed": Path("data/yolo_mixed/data_mixed.yaml"),
    "taco-1cls": Path("data/yolo_taco_1cls/data.yaml"),
    "cls-waste": Path("data/cls_waste"),
    "cls-waste-taco": Path("data/cls_waste_taco"),
}


def prepare_datasets(seed: int) -> None:
    taco_yaml = TacoDataset(TACO_RAW_DIR, output_dir="data/yolo_taco", seed=seed).yolo_convert()
    waste_yaml = WasteClassificationDataset(WASTE_RAW_DIR, output_dir="data/yolo_waste", seed=seed).yolo_convert()
    print(f"Dane gotowe:\n  TACO  -> {taco_yaml}\n  WASTE -> {waste_yaml}")


def build_model(model_type: str, weights: str | None, imgsz: int | None):
    if model_type == "little":
        return LittleYOLO(weights=weights or "yolo11n.pt", imgsz=imgsz or 640)
    if model_type == "little-cls":
        return LittleYOLOClassifier(weights=weights or "yolo11n-cls.pt", imgsz=imgsz or 224)
    return BigYOLO(weights=weights or "yolo11m.pt", imgsz=imgsz or 640)


def main() -> None:
    parser = argparse.ArgumentParser(description="System wykrywania i kategoryzacji odpadów")
    parser.add_argument(
        "--step",
        choices=[
            "prepare",
            "prepare-twostage",
            "train",
            "interleaved",
            "eval",
            "eval-twostage",
            "export",
            "train-det-1cls",
            "train-cls",
        ],
        default="prepare",
    )
    parser.add_argument("--model", choices=["little", "little-cls", "big"], default="little")
    parser.add_argument("--dataset", choices=list(DATASET_YAMLS.keys()), default="taco")
    parser.add_argument("--weights", type=str, default=None, help="Ścieżka do wag (.pt)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None, help="Domyślnie 640 dla detektora, 224 dla klasyfikatora")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cycles", type=int, default=10, help="Liczba cykli (2x TACO + 1x Waste) dla W4")
    parser.add_argument("--det-weights", type=str, default="runs/twostage/det_1cls_640/weights/best.pt")
    parser.add_argument("--cls-weights", type=str, default="runs/twostage/cls_cls_waste/weights/best.pt")
    parser.add_argument("--cls-data", type=str, default="data/cls_waste")
    args = parser.parse_args()

    if args.step == "prepare":
        prepare_datasets(seed=args.seed)
        return

    if args.step == "prepare-twostage":
        prepare_twostage_datasets()
        return

    if args.step == "interleaved":
        run_interleaved_training(
            taco_yaml=Path("data/yolo_taco/data.yaml"),
            waste_yaml=Path("data/yolo_waste/data.yaml"),
            base_weights=args.weights or "yolo11n.pt",
            cycles=args.cycles,
            imgsz=args.imgsz or 640,
            batch=args.batch,
        )
        return

    if args.step == "train-det-1cls":
        train_twostage_detector(
            epochs=args.epochs,
            imgsz=args.imgsz or 640,
            batch=args.batch or 16,
            seed=args.seed,
            weights=args.weights or "yolo11n.pt",
        )
        return

    if args.step == "train-cls":
        train_twostage_classifier(
            data_dir=Path(args.cls_data),
            epochs=args.epochs,
            imgsz=args.imgsz or 224,
            batch=args.batch or 32,
            seed=args.seed,
            weights=args.weights or "yolo11n-cls.pt",
        )
        return

    if args.step == "eval-twostage":
        det_imgsz = args.imgsz or 640
        evaluate_twostage(
            det_weights=args.det_weights,
            cls_weights=args.cls_weights,
            det_imgsz=det_imgsz,
            save_dir=Path(f"runs/twostage/eval_{det_imgsz}_{Path(args.cls_data).name}"),
        )
        return

    data_yaml = DATASET_YAMLS[args.dataset]
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Brak {data_yaml}. Uruchom najpierw: py main.py --step prepare (lub --step prepare-twostage)"
        )

    weights = args.weights
    if weights is None and args.step in {"eval", "export"}:
        weights = f"runs/{args.model}/train/weights/best.pt"

    model = build_model(args.model, weights=weights, imgsz=args.imgsz)

    if args.step == "train":
        run_training(model, data_yaml=data_yaml, epochs=args.epochs, batch=args.batch, seed=args.seed)

    elif args.step == "eval":
        eval_split = "val" if args.model == "little-cls" else "test"
        run_evaluation(model, data_yaml=data_yaml, split=eval_split)

    elif args.step == "export":
        if args.model not in {"little", "little-cls"}:
            raise ValueError("Eksport na urządzenie brzegowe dotyczy tylko modeli 'little' oraz 'little-cls'.")
        out = model.export_edge(format="onnx")
        print(f"Wyeksportowano model pod konwersję RKNN: {out}")


if __name__ == "__main__":
    main()