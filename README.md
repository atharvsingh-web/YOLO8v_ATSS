# YOLO_ATSS

A YOLOv8 project for training a person detector and testing it with a webcam.

## Features

- Combines images from dataset folders into a YOLO-format training dataset.
- Uses existing YOLO labels when available; otherwise, generates person labels with a pretrained YOLOv8 model.
- Trains a YOLO model.
- Runs real-time person detection from a webcam.

## Project files

- `train.py` — prepares the dataset and starts training.
- `resume.py` — resumes training from a saved checkpoint.
- `run_cam.py` — runs webcam detection.
- `pack_for_cloud.py` — combines dataset images and labels into a ZIP archive.

## Requirements

- Python 3.9 or later
- A webcam for `run_cam.py`
- Python packages: `ultralytics`, `opencv-python`, and `PyYAML`

Install the packages with:

```bash
pip install ultralytics opencv-python PyYAML
```

## Dataset

The training script looks for image files in dataset folders inside the project directory. It creates a `yolo_ready_dataset` folder with train and validation splits.

Before training:

1. Place your dataset folders inside the project directory.
2. Include YOLO-format `.txt` label files where available.
3. Make sure you have permission to use and share the dataset.
4. Review the generated labels before relying on them: images without labels are automatically labeled using the pretrained model, so those labels may need correction.

The generated dataset configuration uses one class:

```text
0: person
```

Dataset source: **[Add the dataset name and source link]**  
Dataset license: **[Add the license or usage terms]**

## Pretrained model

The scripts use `yolov8n.pt` as the pretrained model. Obtain it through Ultralytics or place the model file in the project directory before running the scripts.

## Train

From the project directory, run:

```bash
python train.py
```

Training uses the CPU settings defined in `train.py`. Results are saved under `runs_human/custom_train`.

## Resume training

If a `last.pt` checkpoint exists in one of the paths checked by `resume.py`, run:

```bash
python resume.py
```

## Run webcam detection

Run:

```bash
python run_cam.py
```

The script uses the custom `best.pt` model when available; otherwise, it falls back to `yolov8n.pt`. Press `q` in the camera window to exit.

## Dataset archive

To create a ZIP containing dataset images and labels, run:

```bash
python pack_for_cloud.py
```

The script writes `all_datasets_combined.zip` in the current directory. This archive can be very large; avoid committing it to a regular GitHub repository.

## Files to keep out of Git

Do not commit full datasets, generated datasets, training runs, checkpoints, or virtual environments. Add suitable exclusions to `.gitignore`, for example:

```gitignore
__pycache__/
.venv/
venv/
runs/
runs_human/
yolo_ready_dataset/
*.pt
*.zip
```

## License

**[Add your project's license here.]**
