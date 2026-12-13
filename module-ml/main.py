import argparse
from pathlib import Path

from datasets.taco import TacoDataset
from datasets.waste_classification import WasteClassificationDataset
from models.bigYOLO import BigYOLO
from models.littleYOLO import LittleYOLO
from train.evaluate import run_evaluation
from train.train import run_training
from train.interleaved import run_interleaved_training

TACO_RAW_DIR = r"datasets\taco\data"
WASTE_RAW_DIR = r"datasets\waste_classification\images\images"

DATASET_YAMLS = {
    "taco": Path("data/yolo_taco/data.yaml"),
    "waste": Path("data/yolo_waste/data.yaml"),
    "mixed": Path("data/yolo_mixed/data_mixed.yaml"),
}


def prepare_datasets(seed: int) -> None:
    taco_yaml = TacoDataset(TACO_RAW_DIR, output_dir="data/yolo_taco", seed=seed).yolo_convert()
    waste_yaml = WasteClassificationDataset(WASTE_RAW_DIR, output_dir="data/yolo_waste", seed=seed).yolo_convert()
    print(f"Dane gotowe:\n  TACO  -> {taco_yaml}\n  WASTE -> {waste_yaml}")


def build_model(model_type: str, weights: str | None, imgsz: int):
    if model_type == "little":
        return LittleYOLO(weights=weights or "yolo11n.pt", imgsz=imgsz)
    return BigYOLO(weights=weights or "yolo11m.pt", imgsz=imgsz)


def main() -> None:
    parser = argparse.ArgumentParser(description="System wykrywania i kategoryzacji odpadów")
    parser.add_argument("--step", choices=["prepare", "train", "interleaved", "eval", "export"], default="prepare")
    parser.add_argument("--model", choices=["little", "big"], default="little")
    parser.add_argument("--dataset", choices=["taco", "waste", "mixed"], default="taco")
    parser.add_argument("--weights", type=str, default=None, help="Ścieżka do wag (.pt)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cycles", type=int, default=10, help="Liczba cykli (2x TACO + 1x Waste) dla W4")
    args = parser.parse_args()

    if args.step == "prepare":
        prepare_datasets(seed=args.seed)
        return

    data_yaml = DATASET_YAMLS[args.dataset]
    if not data_yaml.exists():
        raise FileNotFoundError(f"Brak pliku {data_yaml}. Uruchom najpierw: python main.py --step prepare")

    weights = args.weights
    if weights is None and args.step in {"eval", "export"}:
        weights = f"runs/{args.model}/train/weights/best.pt"

    model = build_model(args.model, weights=weights, imgsz=args.imgsz)

    if args.step == "train":
        run_training(model, data_yaml=data_yaml, epochs=args.epochs, batch=args.batch, seed=args.seed)

    elif args.step == "eval":
        run_evaluation(model, data_yaml=data_yaml, split="test")

    elif args.step == "export":
        if args.model != "little":
            raise ValueError("Eksport na urządzenie brzegowe dotyczy tylko modelu 'little'.")
        out = model.export_edge(format="onnx")
        print(f"Wyeksportowano model pod konwersję RKNN: {out}")

    elif args.step == "interleaved":
        run_interleaved_training(
            taco_yaml=Path("data/yolo_taco/data.yaml"),
            waste_yaml=Path("data/yolo_waste/data.yaml"),
            base_weights=args.weights or "yolo11n.pt",
            cycles=args.cycles,
            imgsz=args.imgsz,
            batch=args.batch,
        )

if __name__ == "__main__":
    main()