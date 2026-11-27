import os
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

def download_plantpathology():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_data_dir = os.path.join(base_dir, "..", "data", "01_raw")
    pp_dir = os.path.join(raw_data_dir, "PlantPathology2021")
    images_dir = os.path.join(pp_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    print("Mengunduh dataset timm/plant-pathology-2021 dari Hugging Face...")
    # Load dataset menggunakan library 'datasets'
    dataset = load_dataset("timm/plant-pathology-2021")
    
    records = []

    # Iterasi untuk train dan validation splits
    for split_name in dataset.keys():
        print(f"Memproses split: {split_name}")
        split_data = dataset[split_name]
        
        for item in tqdm(split_data, desc=f"Mengekstrak gambar {split_name}"):
            try:
                image_id = item.get("image_id", "unknown")
                if not image_id.endswith(".jpg"):
                    file_name = f"{image_id}.jpg"
                else:
                    file_name = image_id
                    image_id = file_name.replace(".jpg", "")
                
                file_path = os.path.join(images_dir, file_name)
                
                # Simpan gambar dari memory ke disk (jika belum ada)
                if not os.path.exists(file_path):
                    img = item["image"]
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    img.save(file_path)
                    width, height = img.size
                else:
                    # Kalau gambar sudah ada, ambil saja dimensinya (optional)
                    with __import__('PIL').Image.open(file_path) as img:
                        width, height = img.size

                # Ambil label_names sebagai string gabungan
                label_names = item.get("label_names", [])
                if isinstance(label_names, list):
                    label_str = ", ".join(label_names)
                else:
                    label_str = str(label_names)
                    
                records.append({
                    "image_id": image_id,
                    "split": split_name,
                    "absolute_path": file_path,
                    "relative_path": f"images/{file_name}",
                    "label": label_str,
                    "width": width,
                    "height": height
                })
            except Exception as e:
                pass # Abaikan kalau ada baris/gambar yang error

    if records:
        df = pd.DataFrame(records)
        output_csv = os.path.join(base_dir, "..", "data", "02_fused", "metadata_plantpathology.csv")
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"Berhasil menyimpan {len(df)} gambar dan metadata di:\n{os.path.abspath(output_csv)}")

if __name__ == "__main__":
    download_plantpathology()
