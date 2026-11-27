import os
from datasets import load_dataset
from tqdm import tqdm
from PIL import Image

def download_and_prepare_yolo_dataset():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    yolo_dir = os.path.join(base_dir, "..", "data", "YOLO_PlantDoc")
    
    # 1. Menyiapkan Struktur Folder YOLO
    # YOLO mewajibkan struktur folder yang sangat ketat: images/(train/val) dan labels/(train/val)
    print("Mempersiapkan struktur folder YOLO...")
    hf_splits = ["train", "test"] # HF PlantDoc agyaatcoder memiliki split train dan test
    
    for yolo_split in ["train", "val"]:
        os.makedirs(os.path.join(yolo_dir, "images", yolo_split), exist_ok=True)
        os.makedirs(os.path.join(yolo_dir, "labels", yolo_split), exist_ok=True)
        
    # 2. Mendownload Dataset Object Detection dari HuggingFace
    print("Mendownload dataset dari HuggingFace (agyaatcoder/PlantDoc)...")
    print("Tunggu sebentar, butuh waktu untuk mendownload gambar-gambar...")
    try:
        ds = load_dataset("agyaatcoder/PlantDoc")
    except Exception as e:
        print(f"Gagal mendownload dataset: {e}")
        print("Pastikan kamu sudah menginstall: pip install datasets")
        return

    # Kita kumpulkan semua nama kelas yang ada (karena string 'category' harus dipetakan ke angka/ID 0, 1, 2 dst)
    print("Memindai seluruh kelas (category) yang tersedia...")
    all_categories = set()
    for split in hf_splits:
        for row in ds[split]:
            all_categories.update(row['objects']['category'])
            
    # Urutkan secara alfabetis agar ID-nya deterministik dan tidak berubah-ubah
    class_names = sorted(list(all_categories))
    class_map = {name: i for i, name in enumerate(class_names)}
    
    print(f"Ditemukan {len(class_names)} kelas unik!")

    # 3. Konversi format Bounding Box ke YOLO
    # HF Format: [xmin, ymin, width, height] dalam satuan piksel
    # YOLO Format: [x_center, y_center, width, height] dalam persentase (0.0 - 1.0)
    for split in hf_splits:
        print(f"Mengkonversi dan menyimpan split: {split}...")
        
        # Karena PlantDoc dari HF memakai nama split "test" tapi YOLO butuh "val", 
        # kita petakan foldernya. 'test' di HF masuk ke folder 'val' di YOLO.
        target_split = "val" if split == "test" else "train"
        
        for idx, row in enumerate(tqdm(ds[split], desc=f"Processing {split}")):
            img = row['image']
            width, height = img.size
            
            # Buat nama unik
            file_name = f"{target_split}_{idx}"
            
            # A. Simpan Gambar (.jpg)
            img_path = os.path.join(yolo_dir, "images", target_split, f"{file_name}.jpg")
            # Konversi ke RGB untuk menghindari error gambar CMYK/RGBA
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(img_path)
            
            # B. Simpan Label (.txt)
            label_path = os.path.join(yolo_dir, "labels", target_split, f"{file_name}.txt")
            
            with open(label_path, 'w') as f:
                # Iterasi setiap bounding box di dalam 1 gambar
                for i in range(len(row['objects']['category'])):
                    cat_name = row['objects']['category'][i]
                    class_id = class_map[cat_name]
                    
                    # Ambil kotak [xmin, ymin, box_width, box_height]
                    bbox = row['objects']['bbox'][i]
                    xmin, ymin, box_w, box_h = bbox
                    
                    # Konversi ke Center YOLO
                    x_center = (xmin + (box_w / 2.0)) / width
                    y_center = (ymin + (box_h / 2.0)) / height
                    norm_w = box_w / width
                    norm_h = box_h / height
                    
                    # Tulis ke TXT: class_id x_center y_center width height
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")
                    
    # 4. Membuat file konfigurasi dataset (data.yaml) yang diwajibkan YOLO
    print("\nMembuat file konfigurasi data.yaml...")
    yaml_path = os.path.join(yolo_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        f.write(f"path: {os.path.abspath(yolo_dir).replace(chr(92), '/')}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n\n")
        f.write(f"nc: {len(class_names)}\n")
        f.write("names:\n")
        for i, name in enumerate(class_names):
            f.write(f"  {i}: '{name}'\n")

    print("\n" + "="*60)
    print("✅ DATASET YOLO SELESAI DISIAPKAN!")
    print(f"Data tersimpan di: {yolo_dir}")
    print("="*60)
    print("\n>>> CARA MEMULAI TRAINING YOLOv8 <<<")
    print("Buka terminalmu, pastikan sudah 'pip install ultralytics', lalu jalankan perintah ini:")
    print(f"\nyolo task=detect mode=train model=yolov8n.pt data={os.path.abspath(yaml_path).replace(chr(92), '/')} epochs=50 imgsz=640")
    print("\nNanti hasil training (model terbaik) akan muncul di folder: runs/detect/train/weights/best.pt")

if __name__ == "__main__":
    download_and_prepare_yolo_dataset()
