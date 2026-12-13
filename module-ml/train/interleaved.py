import csv
import math
import shutil
from pathlib import Path

from models.littleYOLO import LittleYOLO


def _cosine_lr(cycle: int, total_cycles: int, lr_start: float = 0.005, lr_end: float = 0.0005) -> float:
    """Płynny kosinusowy spadek lr0 między kolejnymi cyklami treningu przeplatanego."""
    if total_cycles <= 1:
        return lr_start
    progress = (cycle - 1) / (total_cycles - 1)
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * progress))


def _append_run_csv(run_dir: Path, history_csv: Path, cycle: int, phase: str, global_epoch_start: int, lr_used: float) -> tuple[int, float]:
    """Dopisuje wiersze z lokalnego results.csv do zbiorczego history.csv i zwraca (nowy_licznik_epok, max_mAP50_95)."""
    src_csv = run_dir / "results.csv"
    if not src_csv.exists():
        return global_epoch_start, 0.0

    best_map = 0.0
    epoch_cursor = global_epoch_start

    with src_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in reader]

    write_header = not history_csv.exists()
    with history_csv.open("a", newline="", encoding="utf-8") as f:
        fieldnames = [
            "global_epoch", "cycle", "phase", "lr0",
            "train_box_loss", "train_cls_loss", "train_dfl_loss",
            "val_box_loss", "val_cls_loss", "val_dfl_loss",
            "precision", "recall", "mAP50", "mAP50_95",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for row in rows:
            epoch_cursor += 1
            map50_95 = float(row.get("metrics/mAP50-95(B)", 0.0))
            best_map = max(best_map, map50_95)

            writer.writerow({
                "global_epoch": epoch_cursor,
                "cycle": cycle,
                "phase": phase,
                "lr0": f"{lr_used:.6f}",
                "train_box_loss": row.get("train/box_loss", ""),
                "train_cls_loss": row.get("train/cls_loss", ""),
                "train_dfl_loss": row.get("train/dfl_loss", ""),
                "val_box_loss": row.get("val/box_loss", ""),
                "val_cls_loss": row.get("val/cls_loss", ""),
                "val_dfl_loss": row.get("val/dfl_loss", ""),
                "precision": row.get("metrics/precision(B)", ""),
                "recall": row.get("metrics/recall(B)", ""),
                "mAP50": row.get("metrics/mAP50(B)", ""),
                "mAP50_95": f"{map50_95:.6f}",
            })

    return epoch_cursor, best_map


def run_interleaved_training(
    taco_yaml: Path = Path("data/yolo_taco/data.yaml"),
    waste_yaml: Path = Path("data/yolo_waste/data.yaml"),
    base_weights: str = "yolo11n.pt",
    cycles: int = 10,
    taco_epochs: int = 2,
    waste_epochs: int = 1,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "runs/interleaved",
) -> Path:
    project_dir = Path(project)
    if project_dir.exists():
        shutil.rmtree(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)

    history_csv = project_dir / "history.csv"
    best_overall_weights = project_dir / "best_interleaved.pt"

    weights = base_weights
    global_epoch = 0
    best_taco_map = -1.0

    for cycle in range(1, cycles + 1):
        warmup = 3 if cycle == 1 else 0
        lr_cycle = 0.01 if cycle == 1 else _cosine_lr(cycle, cycles)
        close_mosaic = 10 if cycle > int(cycles * 0.8) else 0

        res_taco = LittleYOLO(weights=weights, imgsz=imgsz).train(
            data_yaml=taco_yaml,
            epochs=taco_epochs,
            batch=batch,
            project=str(project_dir),
            name=f"c{cycle:02d}_taco",
            warmup_epochs=warmup,
            lr0=lr_cycle,
            lrf=1.0,
            close_mosaic=close_mosaic,
        )
        taco_run_dir = Path(res_taco.save_dir)
        weights = str(taco_run_dir / "weights" / "last.pt")

        global_epoch, block_map = _append_run_csv(
            taco_run_dir, history_csv, cycle=cycle, phase="taco", global_epoch_start=global_epoch, lr_used=lr_cycle
        )

        if block_map > best_taco_map and (taco_run_dir / "weights" / "best.pt").exists():
            best_taco_map = block_map
            shutil.copy2(taco_run_dir / "weights" / "best.pt", best_overall_weights)

        res_waste = LittleYOLO(weights=weights, imgsz=imgsz).train(
            data_yaml=waste_yaml,
            epochs=waste_epochs,
            batch=batch,
            project=str(project_dir),
            name=f"c{cycle:02d}_waste",
            warmup_epochs=0,
            lr0=lr_cycle * 0.5,
            lrf=1.0,
            close_mosaic=close_mosaic,
        )
        waste_run_dir = Path(res_waste.save_dir)
        weights = str(waste_run_dir / "weights" / "last.pt")

        global_epoch, _ = _append_run_csv(
            waste_run_dir, history_csv, cycle=cycle, phase="waste", global_epoch_start=global_epoch, lr_used=lr_cycle * 0.5
        )

    print(f"\n[W4 Interleaved] Zakończono {cycles} cykli ({global_epoch} epok).")
    print(f"[W4 Interleaved] Historia epok: {history_csv}")
    print(f"[W4 Interleaved] Najlepsze wagi (wg TACO val, mAP50-95={best_taco_map:.4f}): {best_overall_weights}")
    print(f"[W4 Interleaved] Ostatnie wagi (po ostatnim bloku Waste): {weights}")
    return best_overall_weights


if __name__ == "__main__":
    run_interleaved_training()