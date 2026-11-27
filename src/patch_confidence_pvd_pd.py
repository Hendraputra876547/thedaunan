import os
import pandas as pd
from PIL import Image
from ultralytics import YOLO
from tqdm import tqdm

def main():
    print("Memuat model YOLOv8 (Best.pt)...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    yolo_model = YOLO(os.path.join(base_dir, "..", "runs", "detect", "train-2", "weights", "best.pt"))
    
    csv_224 = os.path.join(base_dir, "..", "data", "03_preprocessed", "224", "PVD-PD", "Metadata_PVD-PD.csv")
    csv_299 = os.path.join(base_dir, "..", "data", "03_preprocessed", "299", "PVD-PD", "Metadata_PVD-PD.csv")
    
    if not os.path.exists(csv_224):
        print(f"File tidak ditemukan: {csv_224}")
        return
        
    print(f"Membaca {csv_224}...")
    df = pd.read_csv(csv_224)
    
    # Tambahkan kolom jika belum ada
    if 'yolo_confidence' not in df.columns:
        df['yolo_confidence'] = None
    if 'process_time_sec' not in df.columns:
        df['process_time_sec'] = 0.0
        
    # Kita hanya perlu mengekstrak path gambar asli yang unik
    unique_images = df['absolute_path'].unique()
    
    # Loop hanya pada gambar asli (sekitar 10.000 gambar, bukan 21.000 daun)
    for img_path in tqdm(unique_images, desc="Menghitung ulang Confidence YOLO"):
        # Cari semua baris daun yang berasal dari gambar ini
        rows_mask = df['absolute_path'] == img_path
        
        # Jika semua daun di gambar ini sudah punya nilai confidence (tidak null), skip
        if df.loc[rows_mask, 'yolo_confidence'].notna().all():
            continue
            
        if not os.path.exists(img_path):
            continue
            
        try:
            # Jalankan YOLO lagi
            original_img = Image.open(img_path).convert("RGB")
            results = yolo_model(original_img, verbose=False)
            boxes = results[0].boxes
            
            # Cocokkan hasil YOLO dengan baris CSV berdasarkan koordinat
            if len(boxes) > 0:
                for bbox in boxes:
                    box_coords = bbox.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = map(int, box_coords)
                    conf = round(float(bbox.conf[0].cpu().numpy()), 4)
                    
                    # Beri margin error 2 pixel jika ada pembulatan angka
                    coord_mask = (
                        (df['absolute_path'] == img_path) &
                        (df['bbox_x1'] >= x1 - 2) & (df['bbox_x1'] <= x1 + 2) &
                        (df['bbox_y1'] >= y1 - 2) & (df['bbox_y1'] <= y1 + 2)
                    )
                    
                    # Update nilai confidence di DataFrame
                    df.loc[coord_mask, 'yolo_confidence'] = conf
        except Exception as e:
            pass

    print("Menyimpan kembali ke CSV...")
    df.to_csv(csv_224, index=False)
    
    # Karena resolusi 299 barisnya sama persis dengan 224, kita copy saja DF-nya
    # Tapi kita ubah nama folder '224' jadi '299' di path_224 -> path_299
    # Untungnya kolom processed_path_299 sudah ada, jadi langsung save aja
    if os.path.exists(csv_299):
        df.to_csv(csv_299, index=False)
        
    print("SELESAI! Kolom yolo_confidence sukses ditambahkan ke PVD-PD.")

if __name__ == "__main__":
    main()
