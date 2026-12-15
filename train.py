import os
import shutil
import zipfile
import yaml
from ultralytics import YOLO

auto_dataset_dir = "yolo_ready_dataset"

def extract_all_zips():
    for f in os.listdir(os.getcwd()):
        if f.lower().endswith(".zip"):
            zip_path = os.path.abspath(f)
            if os.path.getsize(zip_path) < 1000:
                continue
            extract_to = os.path.splitext(f)[0] + "_extracted"
            if not os.path.exists(extract_to):
                print(f"Unzipping '{f}' -> '{extract_to}'...")
                try:
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        zf.extractall(extract_to)
                except zipfile.BadZipFile:
                    print(f"Warning: Could not unzip '{f}'. Please extract manually if needed.")

def collect_all_source_images():
    ignore_dirs = {auto_dataset_dir, "runs", "runs_human", "__pycache__", ".venv", "venv"}
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    all_images = []

    for item in os.listdir(os.getcwd()):
        if os.path.isdir(item) and item not in ignore_dirs:
            for root, _, files in os.walk(item):
                for file in files:
                    if file.lower().endswith(valid_exts):
                        all_images.append(os.path.abspath(os.path.join(root, file)))
    return sorted(all_images)

def merge_and_prepare_dataset(target_dir):
    for split in ["train", "val"]:
        os.makedirs(os.path.join(target_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(target_dir, "labels", split), exist_ok=True)

    all_images = collect_all_source_images()
    if not all_images:
        raise FileNotFoundError("No images found in any dataset folder!")

    print(f"Total photos across datasets: {len(all_images)}")
    helper_model = YOLO("yolov8n.pt")
    new_count = 0

    for idx, img_path in enumerate(all_images):
        split = "val" if idx % 5 == 0 else "train"
        base_name = f"img_{idx:05d}"
        ext = os.path.splitext(img_path)[1]

        dest_img = os.path.join(target_dir, "images", split, base_name + ext)
        dest_lbl = os.path.join(target_dir, "labels", split, base_name + ".txt")

        if not os.path.exists(dest_img) or not os.path.exists(dest_lbl):
            shutil.copy2(img_path, dest_img)

            # Re-use label if already provided
            possible_lbl1 = os.path.splitext(img_path)[0] + ".txt"
            possible_lbl2 = img_path.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
            possible_lbl2 = os.path.splitext(possible_lbl2)[0] + ".txt"

            if os.path.exists(possible_lbl1) and not possible_lbl1.endswith("classes.txt"):
                shutil.copy2(possible_lbl1, dest_lbl)
            elif os.path.exists(possible_lbl2):
                shutil.copy2(possible_lbl2, dest_lbl)
            else:
                results = helper_model.predict(source=img_path, classes=[0], conf=0.30, verbose=False)
                with open(dest_lbl, "w") as lf:
                    for box in results[0].boxes:
                        xywhn = box.xywhn[0].tolist()
                        lf.write(f"0 {xywhn[0]:.6f} {xywhn[1]:.6f} {xywhn[2]:.6f} {xywhn[3]:.6f}\n")
            new_count += 1

    print(f"Merged {new_count} new images. Total ready for training: {len(all_images)}")

    yaml_path = os.path.abspath(os.path.join(target_dir, "data.yaml"))
    yaml_data = {
        "path": os.path.abspath(target_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["person"]
    }
    with open(yaml_path, "w") as yf:
        yaml.safe_dump(yaml_data, yf)
    return yaml_path

def main():
    extract_all_zips()
    yaml_path = merge_and_prepare_dataset(auto_dataset_dir)

    print("\nStarting 100-Epoch Optimized Training...")
    # Continue from previous best weights if they exist, otherwise base yolov8n.pt
    prev_best = os.path.join("runs", "detect", "runs_human", "custom_train", "weights", "best.pt")
    if os.path.exists(prev_best):
        print(f"Fine-tuning from existing best model: {prev_best}")
        model = YOLO(prev_best)
    else:
        model = YOLO("yolov8n.pt")

    # High-efficiency CPU settings for 100 epochs
    model.train(
        data=yaml_path,
        epochs=100,         # 100 epochs
        patience=15,        # Early stop if no improvement for 15 epochs
        imgsz=480,          # 480x480 gives ~40% faster speed per epoch on CPU
        batch=8,            # Stable gradient updates
        workers=4,          # Match i5 4-core parallelism
        cache=True,         # Load dataset to RAM once
        freeze=10,          # Freezes backbone for 2x faster forward/backward passes
        optimizer="AdamW",  # Optimal convergence for transfer learning
        lr0=0.001,          # Starting learning rate
        cos_lr=True,        # Smooth cosine learning rate decay
        device="cpu",
        project="runs_human",
        name="custom_train",
        exist_ok=True
    )
    print("\n100-epoch training complete! Run 'python run_cam.py' to test.")

if __name__ == "__main__":
    main()