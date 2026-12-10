from pathlib import Path


def run_evaluation(model, data_yaml: Path, split: str = "test") -> dict[str, float]:
    metrics = model.validate(data_yaml=data_yaml, split=split)

    summary = {
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50-95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "inference_ms": round(float(metrics.speed["inference"]), 2),
    }

    print(f"\nWyniki ewaluacji ({split}):")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    return summary