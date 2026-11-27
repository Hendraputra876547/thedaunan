import os
import zipfile
import shutil
import hashlib
import pandas as pd
from PIL import Image
from tqdm import tqdm

def process_tomato_leaf_disease():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_data_dir = os.path.join(base_dir, "..", "data", "01_raw")
    target_dir = os.path.join(raw_data_dir, "TomatoLeafDisease")
    os.makedirs(target_dir, exist_ok=True)
    
    zip_path = os.path.join(raw_data_dir, "Tomato Leaf Dataset  A dataset for multiclass disease detection and classification.zip")
    
    if not os.path.exists(zip_path):
        print("="*60)
        print("⚠️ PERHATIAN: File zip dataset tidak ditemukan!")
        print("Situs Mendeley memblokir script untuk melakukan unduhan otomatis (Error 403 Forbidden).")
        print("Oleh karena itu, silakan ikuti langkah manual ini:")
        print("1. Buka link browser: https://data.mendeley.com/datasets/bpfd9cns5g/2")
        print("2. Klik tombol 'Download All' (atau unduh file zip-nya).")
        print("3. Ganti nama file zip yang diunduh menjadi 'Tomato_Leaf_Dataset.zip'")
        print(f"4. Pindahkan/Cut file tersebut ke dalam folder:\n   {raw_data_dir}")
        print("5. Jalankan kembali script ini.")
        print("="*60)
        return
            
    print(f"Mengekstrak file {zip_path} ...")
    
    # Mengekstrak
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(target_dir)

    # Metadata Generation
    print("Membuat metadata berdasarkan anotasinya...")
    # Berdasarkan paper:
    # 1. Early Blight
    # 2. Black Spot
    # 3. Late Blight
    # 4. Leaf Mold
    # 5. Bacterial Spot
    # 6. Target Spot
    # 7. Healthy
    # Asumsi format YOLO dimulai dari 0:
    label_map = {
        0: 'Early_blight',
        1: 'Black_Spot',
        2: 'Late_blight',
        3: 'Leaf_Mold',
        4: 'Bacterial_spot',
        5: 'Target_Spot',
        6: 'Healthy'
    }
    
    records = []
    
    # Mencari semua gambar secara rekursif (karena struktur ZIP Mendeley kadang acak)
    all_files = []
    for root, dirs, files in os.walk(target_dir):
        for file in files:
            all_files.append(os.path.join(root, file))
            
    image_files = [f for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    for img_path in tqdm(image_files, desc="Memproses metadata"):
        img_dir = os.path.dirname(img_path)
        img_name = os.path.basename(img_path)
        
        # Format YOLO txt biasanya bernama sama dengan gambar
        txt_name = os.path.splitext(img_name)[0] + '.txt'
        txt_path = os.path.join(img_dir, txt_name)
        
        # Jika text tidak ada di folder yg sama, coba cari di subfolder 'labels' terdekat
        if not os.path.exists(txt_path):
            parent_dir = os.path.dirname(img_dir)
            alt_txt_path = os.path.join(parent_dir, 'labels', txt_name)
            if os.path.exists(alt_txt_path):
                txt_path = alt_txt_path
                
        labels_found = set()
        if os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        try:
                            # class_id di YOLO biasanya di urutan pertama
                            class_id = int(float(parts[0]))
                            if class_id in label_map:
                                labels_found.add(label_map[class_id])
                        except ValueError:
                            pass
        
        # Jika tidak ada bounding box, anggap Unlabeled (bisa jadi Healthy, tapi butuh cek label asli)
        label_str = ", ".join(sorted(list(labels_found))) if labels_found else "Unlabeled"
        
        # Membuat Deterministic ID
        path_hash = hashlib.md5(img_name.encode('utf-8')).hexdigest()[:8]
        image_id = f"TLD_{path_hash}"
        
        try:
            with Image.open(img_path) as img:
                width, height = img.size
                
            relative_path = os.path.relpath(img_path, raw_data_dir).replace('\\', '/')
                
            records.append({
                "image_id": image_id,
                "split": "train",
                "absolute_path": os.path.abspath(img_path),
                "relative_path": relative_path,
                "label": label_str,
                "width": width,
                "height": height
            })
        except Exception:
            pass
            
    if records:
        df = pd.DataFrame(records)
        output_csv = os.path.join(base_dir, "..", "data", "02_fused", "metadata_tomato_leaf_disease.csv")
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"\nBerhasil menyimpan {len(df)} metadata gambar Tomato Leaf Disease di:\n{output_csv}")
    else:
        print("\nTidak ada metadata yang berhasil diproses.")

if __name__ == "__main__":
    process_tomato_leaf_disease()
