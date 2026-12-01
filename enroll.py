import cv2
import numpy as np
from pathlib import Path
from face_engine import FaceEngine

FACES_DIR = Path("data/faces")
IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")


def main():
    engine = FaceEngine(use_gpu=True)
    all_names, all_embs = [], []

    for person_dir in sorted(FACES_DIR.iterdir()):
        if not person_dir.is_dir():
            continue
        name = person_dir.name
        person_embs = []

        for ext in IMAGE_EXTS:
            for img_path in person_dir.glob(ext):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                faces = engine.get_faces(img)
                if not faces:
                    print(f"  ⚠ {img_path.name}: лицо не найдено")
                    continue
                # самое крупное лицо
                face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                person_embs.append(face.normed_embedding)
                print(f"  ✓ {img_path.name}")

        if not person_embs:
            print(f"⚠ {name}: нет валидных фото\n")
            continue

        mean_emb = np.mean(np.stack(person_embs), axis=0)
        mean_emb /= np.linalg.norm(mean_emb)

        all_names.append(name)
        all_embs.append(mean_emb)
        print(f"✅ {name}: {len(person_embs)} фото → 1 эмбеддинг\n")

    if not all_names:
        print("Некого регистрировать.")
        return

    engine.names = all_names
    engine.embeddings = np.stack(all_embs).astype(np.float32)
    engine.save_db()
    print(f"Готово: {len(all_names)} человек.")


if __name__ == "__main__":
    main()