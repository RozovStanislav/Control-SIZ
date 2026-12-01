import json
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# Цвета (BGR)
VIOLATION_COLOR = (0, 0, 255)   # красный
NORMAL_COLOR    = (0, 200, 0)   # зелёный
TEXT_COLOR      = (255, 255, 255)


class PPEEngine:
    def __init__(self, model_path: str, device="cpu", conf: float = 0.4):
        self.model = YOLO(model_path)
        self.device = device
        self.conf = conf

        # Собираем классы-нарушения: явный список + авто-подхват "no_*"
        explicit = {
            "no_helmet", "no_vest", "no_gloves",
            "no_goggles", "no_boots", "no_mask",
            "no_hat", "no_hardhat",
        }
        auto = {
            n for n in self.model.names.values()
            if isinstance(n, str) and n.startswith("no_")
        }
        model_classes = set(self.model.names.values())
        self.violation_names = (explicit | auto) & model_classes

        print(f"[PPEEngine] Модель: {model_path}")
        print(f"[PPEEngine] Классов: {len(self.model.names)}")
        print(f"[PPEEngine] Нарушений: {sorted(self.violation_names)}")

    # ---------- Один кадр ----------
    def annotate(self, img_bgr: np.ndarray):
        """
        Возвращает (annotated_bgr, detections, violations).
        detections: список {class, conf, violation}
        violations: отсортированный уникальный список имён нарушений
        """
        res = self.model.predict(
            img_bgr, conf=self.conf, verbose=False, device=self.device
        )[0]

        img = img_bgr.copy()
        h, w = img.shape[:2]
        violations = []
        detections = []

        for box in res.boxes:
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            conf_score = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Клампим в границы кадра
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            is_violation = cls_name in self.violation_names
            color = VIOLATION_COLOR if is_violation else NORMAL_COLOR

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            label = f"{cls_name} {conf_score:.2f}"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )

            # Подпись сверху; если не влезает — снизу
            top = y1 - th - 8
            if top < 0:
                top = y1
                text_y = y1 + th + 4
            else:
                text_y = y1 - 5

            right = min(w - 1, x1 + tw + 6)
            bottom = min(h - 1, top + th + 8)
            cv2.rectangle(img, (x1, top), (right, bottom), color, -1)
            cv2.putText(
                img, label, (x1 + 3, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_COLOR, 2,
            )

            detections.append({
                "class": cls_name,
                "conf": round(conf_score, 3),
                "violation": is_violation,
            })
            if is_violation:
                violations.append(cls_name)

        # Баннер сверху, если есть нарушения
        if violations:
            unique = sorted(set(violations))
            text = f"ALERT: {', '.join(unique)}"
            (tw, th), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
            )
            cv2.rectangle(img, (10, 10), (20 + tw, 20 + th + 10),
                          (0, 0, 200), -1)
            cv2.putText(
                img, text, (15, 15 + th + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
            )

        return img, detections, sorted(set(violations))

    # ---------- Видео ----------
    def process_video(self, input_path, output_path, log_path=None):
        """
        Обрабатывает видео покадрово. Возвращает словарь со статистикой.
        """
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            return None

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            cap.release()
            return None

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (w, h),
        )
        if not writer.isOpened():
            cap.release()
            return None

        total = 0
        alert_frames = 0
        log_entries = []
        violation_counts = {}

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                annotated, dets, viols = self.annotate(frame)
                if viols:
                    alert_frames += 1
                    log_entries.append({
                        "frame": total,
                        "time_sec": round(total / fps, 2),
                        "violations": viols,
                    })
                    for v in viols:
                        violation_counts[v] = violation_counts.get(v, 0) + 1
                writer.write(annotated)
                total += 1
        finally:
            cap.release()
            writer.release()

        result = {
            "total_frames": total,
            "alert_frames": alert_frames,
            "has_violation": alert_frames > 0,
            "violation_counts": violation_counts,
            "log": log_entries,
        }
        if log_path:
            Path(log_path).write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return result