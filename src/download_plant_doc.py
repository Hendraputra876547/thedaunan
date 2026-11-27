import os
import urllib.request
import zipfile
import pandas as pd
from PIL import Image
from tqdm import tqdm
import hashlib

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_plantdoc():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_data_dir = os.path.join(base_dir, "..", "data", "01_raw")
    plantdoc_dir = os.path.join(raw_data_dir, "PlantDoc")
    images_dir = os.path.join(plantdoc_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    zip_url = "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip"
    zip_path = os.path.join(raw_data_dir, "PlantDoc-Dataset.zip")
    repo_dir = os.path.join(raw_data_dir, "PlantDoc-Dataset-master")
    
    # 1. Download & Extract ZIP manual karena Git error pada Windows (karakter '?')
    if not os.path.exists(repo_dir):
        if not os.path.exists(zip_path):
            print(f"Mendownload repository ZIP dari {zip_url} ")
            with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc="Downloading") as t:
                urllib.request.urlretrieve(zip_url, zip_path, reporthook=t.update_to)
            
        print("Mengekstrak file ZIP...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Ekstrak manual agar bisa me-rename file yang invalid (misal ada '?' di namanya)
            members = zip_ref.namelist()
            for member in tqdm(members, desc="Mengekstrak"):
                member_clean = member.replace("?", "_").replace(":", "_")
                if member.endswith('/'):
                    os.makedirs(os.path.join(raw_data_dir, member_clean), exist_ok=True)
                else:
                    target_path = os.path.join(raw_data_dir, member_clean)
                    os.makedirs(os.path.dirname(target_path), exist_ok=True)
                    try:
                        with zip_ref.open(member) as source, open(target_path, "wb") as target:
                            target.write(source.read())
                    except Exception as e:
                        print(f"Melewati {member} karena error: {e}")
                        
        print("Selesai mengekstrak data.")
    else:
        print(f"Data sudah ada di {repo_dir}, melewati proses download.")

    records = []

    # 2. Traverse dataset train dan test
    for split in ["train", "test"]:
        print(f"Memproses split: {split}")
        split_dir = os.path.join(repo_dir, split)
        
        if not os.path.exists(split_dir):
            print(f"Peringatan: Folder {split_dir} tidak ditemukan.")
            continue
            
        # Cari semua folder di dalam split (yang menjadi nama class/label)
        labels = [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
        
        for label in tqdm(labels, desc=f"Folder Kelas {split}"):
            class_dir = os.path.join(split_dir, label)
            
            for img_file in os.listdir(class_dir):
                if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                    
                src_path = os.path.join(class_dir, img_file)
                
                # Buat image_id deterministik dari hash nama file dan labelnya
                path_hash = hashlib.md5(img_file.encode('utf-8')).hexdigest()[:8]
                image_id = f"{split}_{path_hash}"
                file_name = f"{image_id}.jpg"
                file_path = os.path.join(images_dir, file_name)
                
                try:
                    with Image.open(src_path) as img:
                        if img.mode != "RGB":
                            img = img.convert("RGB")
                        width, height = img.size
                        img.save(file_path)
                        
                    records.append({
                        "image_id": image_id,
                        "split": split,
                        "absolute_path": file_path,
                        "relative_path": f"images/{file_name}",
                        "label": label, # Nama folder
                        "width": width,
                        "height": height
                    })
                except Exception:
                    pass # Abaikan file korup jika ada
            
    if records:
        df = pd.DataFrame(records)
        output_csv = os.path.join("data/02_fused", "metadata_plantdoc.csv")
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"Berhasil menyimpan {len(df)} gambar dan metadata di:\n{output_csv}")
    
if __name__ == "__main__":
    download_plantdoc()
