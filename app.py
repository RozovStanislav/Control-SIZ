import os
import uuid
from pathlib import Path

import cv2
from flask import (
    Flask, request, render_template, redirect, url_for,
    flash, send_from_directory,
)

from ppe_engine import PPEEngine

# ============================================================
#  НАСТРОЙКИ
# ============================================================
MODELS_DIR = Path("models")
DEVICE = "cpu"                # "0" — если GPU с CUDA
CONF_THRESHOLD = 0.40

UPLOAD_DIR = Path("static/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_IMG = {"jpg", "jpeg", "png", "bmp", "webp"}
ALLOWED_VID = {"mp4", "avi", "mov", "mkv"}
MAX_CONTENT_MB = 200


def find_model(models_dir: Path) -> Path:
    """Ищет .pt-модель: ppe_latest.pt → любая ppe_*.pt → best.pt → любая .pt."""
    models_dir.mkdir(exist_ok=True)

    latest = models_dir / "ppe_latest.pt"
    if latest.exists():
        return latest

    candidates = [
        p for p in models_dir.glob("ppe_*.pt")
        if p.name != "ppe_latest.pt"
    ]
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime)

    best = models_dir / "best.pt"
    if best.exists():
        return best

    any_pt = list(models_dir.glob("*.pt"))
    if any_pt:
        return max(any_pt, key=lambda p: p.stat().st_mtime)

    raise FileNotFoundError(
        f"В {models_dir}/ нет ни одной .pt-модели.\n"
        f"Положи ppe_latest.pt в папку {models_dir}/"
    )


MODEL_PATH = find_model(MODELS_DIR)
print(f"[APP] Модель: {MODEL_PATH}")

# ============================================================
#  ИНИЦИАЛИЗАЦИЯ
# ============================================================
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_MB * 1024 * 1024
app.secret_key = "change-me-in-prod"

engine = PPEEngine(str(MODEL_PATH), device=DEVICE, conf=CONF_THRESHOLD)


# ============================================================
#  ГЛОБАЛЬНЫЕ ПЕРЕМЕННЫЕ ДЛЯ ВСЕХ ШАБЛОНОВ
# ============================================================
@app.context_processor
def inject_globals():
    """Автоматически передаёт эти переменные во ВСЕ шаблоны."""
    return {
        "n_classes": len(engine.model.names),
        "n_violations": len(engine.violation_names),
        "all_classes": list(engine.model.names.values()),
    }


# ============================================================
#  УТИЛИТЫ
# ============================================================
def ext_of(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


# ============================================================
#  МАРШРУТЫ
# ============================================================
@app.route("/")
def index():
    return render_template("index.html", mode="index")


@app.route("/detect", methods=["POST"])
def detect():
    file = request.files.get("file")
    if not file or not file.filename:
        flash("Загрузите фото или видео", "error")
        return redirect(url_for("index"))

    ext = ext_of(file.filename)
    if ext not in ALLOWED_IMG | ALLOWED_VID:
        flash(f"Недопустимый формат: .{ext}", "error")
        return redirect(url_for("index"))

    uid = uuid.uuid4().hex
    in_path = UPLOAD_DIR / f"{uid}_in.{ext}"
    file.save(in_path)

    # ---------- ФОТО ----------
    if ext in ALLOWED_IMG:
        img = cv2.imread(str(in_path))
        if img is None:
            flash("Не удалось прочитать изображение", "error")
            return redirect(url_for("index"))

        annotated, dets, viols = engine.annotate(img)
        out_name = f"{uid}_out.jpg"
        cv2.imwrite(str(UPLOAD_DIR / out_name), annotated)

        counts = {}
        for d in dets:
            counts[d["class"]] = counts.get(d["class"], 0) + 1

        return render_template(
            "index.html",
            mode="result_image",
            image_url=url_for("uploaded", filename=out_name),
            has_violation=bool(viols),
            violations=viols,
            detections=dets,
            counts=counts,
            is_video=False,
        )

    # ---------- ВИДЕО ----------
    out_name = f"{uid}_out.mp4"
    log_name = f"{uid}_log.json"
    result = engine.process_video(
        in_path, UPLOAD_DIR / out_name, UPLOAD_DIR / log_name
    )
    if result is None:
        flash("Не удалось обработать видео (проверь кодек)", "error")
        return redirect(url_for("index"))

    return render_template(
        "index.html",
        mode="result_video",
        video_url=url_for("uploaded", filename=out_name),
        has_violation=result["has_violation"],
        total_frames=result["total_frames"],
        alert_frames=result["alert_frames"],
        violation_counts=result["violation_counts"],
        is_video=True,
    )


@app.route("/uploads/<filename>")
def uploaded(filename):
    return send_from_directory(UPLOAD_DIR, filename)


# ============================================================
#  ЗАПУСК
# ============================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)