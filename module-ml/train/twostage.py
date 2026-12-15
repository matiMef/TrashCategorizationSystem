import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics.utils.metrics import ap_per_class, box_iou

from models.littleYOLO import LittleYOLO
from models.littleYOLO_cls import LittleYOLOClassifier

CLASS_NAMES = ["Bio", "Glass", "Metal", "Other", "Paper_Cardboard", "Plastic"]
NAME_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_twostage_datasets(
    taco_dir: Path = Path("data/yolo_taco"),
    waste_dir: Path = Path("data/yolo_waste"),
    out_det_dir: Path = Path("data/yolo_taco_1cls"),
    out_cls_waste_dir: Path = Path("data/cls_waste"),
    out_cls_mixed_dir: Path = Path("data/cls_waste_taco"),
    crop_pad: float = 0.08,
) -> None:
    """
    Tworzy osobne zbiory dla potoku dwuetapowego bez naruszania data/yolo_taco i data/yolo_waste:
    1) data/yolo_taco_1cls  -> TACO z jedną klasą (0: Trash)
    2) data/cls_waste       -> struktura folderów klasyfikacyjnych wyłącznie z Waste
    3) data/cls_waste_taco  -> Waste + wycinki obiektów z TACO train/val (bez TACO test)
    """
    # 1. Przygotowanie detektora 1-klasowego (TACO -> 0: Trash)
    for split in ("train", "val", "test"):
        src_img_dir = taco_dir / "images" / split
        src_lbl_dir = taco_dir / "labels" / split
        if not src_img_dir.exists():
            continue

        dst_img_dir = out_det_dir / "images" / split
        dst_lbl_dir = out_det_dir / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in src_img_dir.iterdir():
            if not img_path.is_file():
                continue
            _link_or_copy(img_path, dst_img_dir / img_path.name)

            src_lbl = src_lbl_dir / f"{img_path.stem}.txt"
            dst_lbl = dst_lbl_dir / f"{img_path.stem}.txt"
            if src_lbl.exists():
                lines_1cls = []
                for line in src_lbl.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        lines_1cls.append(f"0 {' '.join(parts[1:5])}")
                dst_lbl.write_text("\n".join(lines_1cls) + ("\n" if lines_1cls else ""), encoding="utf-8")
            else:
                dst_lbl.write_text("", encoding="utf-8")

    det_yaml = {
        "path": str(out_det_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "Trash"},
    }
    (out_det_dir / "data.yaml").write_text(yaml.safe_dump(det_yaml, sort_keys=False), encoding="utf-8")

    # 2. Przygotowanie klasyfikatora wyłącznie ze zbioru Waste (train, val)
    for split in ("train", "val"):
        src_img_dir = waste_dir / "images" / split
        src_lbl_dir = waste_dir / "labels" / split
        if not src_img_dir.exists():
            continue

        for cls_name in CLASS_NAMES:
            (out_cls_waste_dir / split / cls_name).mkdir(parents=True, exist_ok=True)
            (out_cls_mixed_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

        for img_path in src_img_dir.iterdir():
            if not img_path.is_file():
                continue
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            first_line = lbl_path.read_text(encoding="utf-8").strip().splitlines()
            if not first_line:
                continue
            cls_id = int(first_line[0].split()[0])
            cls_name = CLASS_NAMES[cls_id]

            _link_or_copy(img_path, out_cls_waste_dir / split / cls_name / f"waste_{img_path.name}")
            _link_or_copy(img_path, out_cls_mixed_dir / split / cls_name / f"waste_{img_path.name}")

    # 3. Opcjonalne dogranie wycinków (crops) z TACO train i TACO val do data/cls_waste_taco
    for split in ("train", "val"):
        src_img_dir = taco_dir / "images" / split
        src_lbl_dir = taco_dir / "labels" / split
        for img_path in src_img_dir.iterdir():
            if not img_path.is_file():
                continue
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            lines = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if not lines:
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            for idx, line in enumerate(lines):
                parts = line.split()
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])

                # Margines kontekstowy wokół obiektu (crop_pad)
                bw_pad = bw * (1.0 + 2.0 * crop_pad)
                bh_pad = bh * (1.0 + 2.0 * crop_pad)

                x1 = max(0, int((xc - bw_pad / 2.0) * w))
                y1 = max(0, int((yc - bh_pad / 2.0) * h))
                x2 = min(w, int((xc + bw_pad / 2.0) * w))
                y2 = min(h, int((yc + bh_pad / 2.0) * h))

                if (x2 - x1) < 8 or (y2 - y1) < 8:
                    continue

                crop = img[y1:y2, x1:x2]
                cls_name = CLASS_NAMES[cls_id]
                out_crop = out_cls_mixed_dir / split / cls_name / f"taco_{img_path.stem}_{idx}.jpg"
                if not out_crop.exists():
                    cv2.imwrite(str(out_crop), crop)

    print("Gotowe. Utworzono niezależne zbiory:")
    print(f"  - Detektor 1-klasowy:        {out_det_dir / 'data.yaml'}")
    print(f"  - Klasyfikator (Waste):      {out_cls_waste_dir}")
    print(f"  - Klasyfikator (Waste+TACO): {out_cls_mixed_dir}")


def train_twostage_detector(
    epochs: int = 40,
    imgsz: int = 640,
    batch: int = 16,
    seed: int = 42,
    weights: str = "yolo11n.pt",
) -> Path:
    detector = LittleYOLO(weights=weights, imgsz=imgsz)
    results = detector.train(
        data_yaml=Path("data/yolo_taco_1cls/data.yaml"),
        epochs=epochs,
        batch=batch,
        workers=4,
        project="runs/twostage",
        name=f"det_1cls_{imgsz}",
        seed=seed,
    )
    return Path(results.save_dir) / "weights" / "best.pt"


def train_twostage_classifier(
    data_dir: Path = Path("data/cls_waste"),
    epochs: int = 30,
    imgsz: int = 224,
    batch: int = 32,
    seed: int = 42,
    weights: str = "yolo11n-cls.pt",
) -> Path:
    classifier = LittleYOLOClassifier(weights=weights, imgsz=imgsz)
    results = classifier.train(
        data_dir=data_dir,
        epochs=epochs,
        batch=batch,
        workers=4,
        project="runs/twostage",
        name=f"cls_{data_dir.name}",
        seed=seed,
    )
    return Path(results.save_dir) / "weights" / "best.pt"


def _match_predictions(pred_classes: torch.Tensor, true_classes: torch.Tensor, iou: torch.Tensor, iouv: torch.Tensor) -> torch.Tensor:
    correct = torch.zeros((pred_classes.shape[0], iouv.shape[0]), dtype=torch.bool)
    correct_class = true_classes[:, None] == pred_classes
    iou_masked = iou * correct_class

    for i, threshold in enumerate(iouv):
        matches = torch.nonzero(iou_masked >= threshold)
        if matches.shape[0] > 0:
            if matches.shape[0] > 1:
                matches = matches[iou_masked[matches[:, 0], matches[:, 1]].argsort(descending=True)]
                matches = matches[np.unique(matches[:, 1].numpy(), return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0].numpy(), return_index=True)[1]]
            correct[matches[:, 1], i] = True
    return correct


def evaluate_twostage(
    det_weights: str | Path,
    cls_weights: str | Path,
    taco_test_dir: Path = Path("data/yolo_taco"),
    det_imgsz: int = 640,
    cls_imgsz: int = 224,
    conf_thres: float = 0.001,
    iou_thres: float = 0.7,
    crop_pad: float = 0.08,
    save_dir: Path = Path("runs/twostage/eval_test"),
) -> dict:
    """
    Ewaluuje połączony potok (Detektor 1-kl. + Klasyfikator 6-kl.) na oryginalnym TACO test
    z użyciem ap_per_class (identyczna metodologia mAP50 i mAP50-95 jak w Ultralytics val).
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    detector = LittleYOLO(weights=str(det_weights), imgsz=det_imgsz)
    classifier = LittleYOLOClassifier(weights=str(cls_weights), imgsz=cls_imgsz)

    test_img_dir = taco_test_dir / "images" / "test"
    test_lbl_dir = taco_test_dir / "labels" / "test"
    image_paths = sorted([p for p in test_img_dir.iterdir() if p.is_file()])

    iouv = torch.linspace(0.5, 0.95, 10)
    stats = []
    det_times_ms = []
    cls_times_ms = []

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        # Wczytanie etykiet referencyjnych GT (6 klas)
        lbl_path = test_lbl_dir / f"{img_path.stem}.txt"
        gt_boxes, gt_classes = [], []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                c = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                gt_boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
                gt_classes.append(c)

        gt_boxes_t = torch.tensor(gt_boxes, dtype=torch.float32) if gt_boxes else torch.zeros((0, 4), dtype=torch.float32)
        gt_classes_t = torch.tensor(gt_classes, dtype=torch.int64) if gt_classes else torch.zeros((0,), dtype=torch.int64)

        # Etap 1: Detekcja jednoklasowa
        t0 = time.perf_counter()
        det_res = detector.model.predict(
            source=img,
            imgsz=det_imgsz,
            conf=conf_thres,
            iou=iou_thres,
            verbose=False,
        )[0]
        det_times_ms.append((time.perf_counter() - t0) * 1000.0)

        boxes_xyxy = det_res.boxes.xyxy.cpu()
        det_confs = det_res.boxes.conf.cpu()

        if len(boxes_xyxy) == 0:
            stats.append((
                torch.zeros((0, 10), dtype=torch.bool),
                torch.zeros((0,), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.int64),
                gt_classes_t,
            ))
            continue

        # Wycięcie ramek z marginesem kontekstowym
        crops = []
        for box in boxes_xyxy.numpy():
            x1, y1, x2, y2 = box
            bw_px = max(0.0, x2 - x1)
            bh_px = max(0.0, y2 - y1)
            cx1 = int(np.clip(x1 - crop_pad * bw_px, 0, w - 1))
            cy1 = int(np.clip(y1 - crop_pad * bh_px, 0, h - 1))
            cx2 = int(np.clip(x2 + crop_pad * bw_px, cx1 + 1, w))
            cy2 = int(np.clip(y2 + crop_pad * bh_px, cy1 + 1, h))
            crops.append(img[cy1:cy2, cx1:cx2])

        # Etap 2: Klasyfikacja wycinków
        t1 = time.perf_counter()
        cls_results = classifier.predict_crops(crops, batch=32)
        cls_times_ms.append((time.perf_counter() - t1) * 1000.0)

        pred_classes = []
        fused_confs = []
        for det_c, cls_res in zip(det_confs.tolist(), cls_results):
            top1_idx = int(cls_res.probs.top1)
            top1_conf = float(cls_res.probs.top1conf)
            cls_label = cls_res.names[top1_idx]
            mapped_id = NAME_TO_ID[cls_label]

            pred_classes.append(mapped_id)
            fused_confs.append(det_c * top1_conf)

        pred_classes_t = torch.tensor(pred_classes, dtype=torch.int64)
        fused_confs_t = torch.tensor(fused_confs, dtype=torch.float32)

        # Sortowanie malejąco po łącznej pewności
        order = torch.argsort(fused_confs_t, descending=True)
        boxes_xyxy = boxes_xyxy[order]
        fused_confs_t = fused_confs_t[order]
        pred_classes_t = pred_classes_t[order]

        if len(gt_boxes_t) > 0:
            iou = box_iou(gt_boxes_t, boxes_xyxy)
            tp = _match_predictions(pred_classes_t, gt_classes_t, iou, iouv)
        else:
            tp = torch.zeros((len(boxes_xyxy), 10), dtype=torch.bool)

        stats.append((tp, fused_confs_t, pred_classes_t, gt_classes_t))

    tp, conf, pred_cls, target_cls = [torch.cat(x, 0).numpy() for x in zip(*stats)]
    names_dict = {i: n for i, n in enumerate(CLASS_NAMES)}

    _, _, p, r, f1, ap, unique_classes, *_ = ap_per_class(
        tp,
        conf,
        pred_cls,
        target_cls,
        plot=True,
        save_dir=save_dir,
        names=names_dict,
    )

    ap50 = ap[:, 0]
    ap50_95 = ap.mean(axis=1)

    print("\nWyniki ewaluacji potoku dwuetapowego (TACO test):")
    print(f"  mAP50:        {ap50.mean():.4f}")
    print(f"  mAP50-95:     {ap50_95.mean():.4f}")
    print(f"  precision:    {p.mean():.4f}")
    print(f"  recall:       {r.mean():.4f}")
    print(f"  det_ms/img:   {np.mean(det_times_ms):.2f}")
    print(f"  cls_ms/img:   {np.mean(cls_times_ms) if cls_times_ms else 0.0:.2f}")
    print(f"  total_ms/img: {np.mean(det_times_ms) + (np.mean(cls_times_ms) if cls_times_ms else 0.0):.2f}\n")

    print("Wyniki per klasa:")
    for idx, cls_id in enumerate(unique_classes):
        print(
            f"  {CLASS_NAMES[int(cls_id)]:<16} "
            f"P={p[idx]:.3f}  R={r[idx]:.3f}  mAP50={ap50[idx]:.4f}  mAP50-95={ap50_95[idx]:.4f}"
        )

    return {
        "mAP50": float(ap50.mean()),
        "mAP50-95": float(ap50_95.mean()),
        "precision": float(p.mean()),
        "recall": float(r.mean()),
    }