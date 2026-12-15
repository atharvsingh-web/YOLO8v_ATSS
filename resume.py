import os
from ultralytics import YOLO

path1 = os.path.join("runs", "detect", "runs_human", "custom_train", "weights", "last.pt")
path2 = os.path.join("runs_human", "custom_train", "weights", "last.pt")

checkpoint = path1 if os.path.exists(path1) else path2

if os.path.exists(checkpoint):
    print(f"Resuming training from checkpoint: {checkpoint}")
    model = YOLO(checkpoint)
    model.train(resume=True)
else:
    print("ERROR: 'last.pt' checkpoint was not found. You may need to run 'python train.py' to start a fresh run.")
