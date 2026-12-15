import os
import zipfile

output_zip = "all_datasets_combined.zip"
ignore_dirs = {"runs", "runs_human", "yolo_ready_dataset", "__pycache__", ".venv", "venv"}
valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".txt")

print("Scanning all folders and .zip files in your project directory...")
added_count = 0

with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as out_zf:
    for item in os.listdir(os.getcwd()):
        # 1. If it's a normal unzipped dataset folder, grab all images & labels inside it
        if os.path.isdir(item) and item not in ignore_dirs:
            print(f"Adding folder: {item}")
            for root, _, files in os.walk(item):
                for f in files:
                    if f.lower().endswith(valid_exts):
                        full_path = os.path.join(root, f)
                        rel_path = os.path.relpath(full_path, os.getcwd())
                        out_zf.write(full_path, rel_path)
                        added_count += 1

        # 2. If it's another .zip dataset, copy its contents directly into the combined zip
        elif item.lower().endswith(".zip") and item != output_zip:
            if os.path.getsize(item) > 1000:
                print(f"Merging zip file: {item}")
                try:
                    with zipfile.ZipFile(item, "r") as in_zf:
                        zip_prefix = os.path.splitext(item)[0]
                        for member in in_zf.namelist():
                            if member.lower().endswith(valid_exts):
                                data = in_zf.read(member)
                                out_zf.writestr(f"{zip_prefix}/{member}", data)
                                added_count += 1
                except zipfile.BadZipFile:
                    print(f"Skipping corrupted zip: {item}")

print(f"\nDone! Packed {added_count} files into '{output_zip}'!")
print(f"Location: {os.path.abspath(output_zip)}")