import os
import shutil
import pandas as pd
import kagglehub
import hashlib
from PIL import Image
from tqdm import tqdm

def download_corn_leaf_disease():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_data_dir = os.path.join(base_dir, "..", "data", "01_raw")
    corn_dir = os.path.join(raw_data_dir, "CornLeafDisease")
    images_dir = os.path.join(corn_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    print("Mengunduh dataset dari Kaggle (smaranjitghose/corn-or-maize-leaf-disease-dataset)...")
    # Download latest version
    download_path = kagglehub.dataset_download("smaranjitghose/corn-or-maize-leaf-disease-dataset")
    print("Path hasil download dari Kaggle:", download_path)

    records = []

    # Kita akan me-traverse direktori cache hasil download Kaggle
    file_list = []
    for root, dirs, files in os.walk(download_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_list.append(os.path.join(root, file))

    for src_path in tqdm(file_list, desc="Mengekstrak gambar Corn Disease"):
        # Nama foldernya merepresentasikan label (contoh: 'Blight', 'Common_Rust', dll)
        label = os.path.basename(os.path.dirname(src_path))

        # Buat image_id unik agar nama file tidak bentrok
        path_hash = hashlib.md5(src_path.encode('utf-8')).hexdigest()[:8]
        image_id = f"corn_{path_hash}"
        file_name = f"{image_id}.jpg"
        file_path = os.path.join(images_dir, file_name)

        try:
            if not os.path.exists(file_path):
                with Image.open(src_path) as img:
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    img.save(file_path)
                    width, height = img.size
            else:
                with Image.open(file_path) as img:
                    width, height = img.size

            records.append({
                "image_id": image_id,
                "split": "train",
                "absolute_path": file_path,
                "relative_path": f"images/{file_name}",
                "label": label,
                "width": width,
                "height": height
            })
        except Exception as e:
            pass # Lewati jika ada error membaca gambar

    if records:
        df = pd.DataFrame(records)
        output_csv = os.path.join(base_dir, "..", "data", "02_fused", "metadata_corn_leaf_disease.csv")
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"Berhasil menyimpan {len(df)} gambar dan metadata di:\n{os.path.abspath(output_csv)}")

if __name__ == "__main__":
    download_corn_leaf_disease()
