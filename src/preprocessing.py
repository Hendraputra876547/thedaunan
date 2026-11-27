#%%
import os
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

try:
    from ultralytics import YOLO
    from tqdm import tqdm
    import time
except ImportError:
    print("⚠️ LIBRARY KURANG! Jalankan: pip install ultralytics matplotlib tqdm")

#%% [markdown]
# # INISIALISASI MODEL & PATH
# Sel ini untuk memuat model AI (YOLO dan U2-Net) ke dalam memori.

print("Memuat model YOLOv8 (Best.pt)...")
base_dir = os.path.dirname(os.path.abspath(__file__))

# Pastikan path ini menunjuk ke model hasil training-mu yang terbaik!
yolo_model = YOLO(os.path.join(base_dir, "..", "runs", "detect", "train-2", "weights", "best.pt"))

#%% [markdown]
# # UJI COBA PIPELINE PADA 1 GAMBAR SAMPEL
# Contoh gambar untuk testing
sample_image_path = os.path.join(base_dir, "..", "data", "01_raw", "PlantDoc", "images", "train_b6330986.jpg")

print(f"Memproses sampel: {sample_image_path}")
original_img = Image.open(sample_image_path).convert("RGB")

#%% [markdown]
# ## EKSTRAKSI & PADDED CROPPING (YOLOv8)

print("1. Mendeteksi letak daun (YOLOv8)...")
results = yolo_model(original_img, verbose=False)
boxes = results[0].boxes
img_with_boxes = results[0].plot()[..., ::-1]

# Kita tambahkan PADDING agar U2-Net punya "ruang bernapas" untuk melihat background
PADDING = 50

if len(boxes) > 0:
    print(f"YOLO mendeteksi {len(boxes)} daun!")
    fig, axes = plt.subplots(1, len(boxes) + 1, figsize=(5 * (len(boxes) + 1), 5))
    
    axes[0].imshow(img_with_boxes)
    axes[0].set_title("Deteksi YOLO")
    axes[0].axis("off")
    
    first_cropped_img = None
    for i, bbox in enumerate(boxes):
        box = bbox.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = map(int, box)
        
        # Tambahkan Padding
        px1 = max(0, x1 - PADDING)
        py1 = max(0, y1 - PADDING)
        px2 = min(original_img.width, x2 + PADDING)
        py2 = min(original_img.height, y2 + PADDING)
        
        # Potong dengan Padding
        cropped_img = original_img.crop((px1, py1, px2, py2))
        
        if i == 0:
            first_cropped_img = cropped_img
            
        axes[i+1].imshow(cropped_img)
        axes[i+1].set_title(f"Crop (Padding) Daun {i+1}")
        axes[i+1].axis("off")
        
    cropped_img = first_cropped_img
else:
    print("YOLO tidak mendeteksi daun. Menggunakan gambar utuh.")
    cropped_img = original_img
    fig, axes = plt.subplots(1, 1, figsize=(6, 6))
    axes.imshow(cropped_img)
    axes.set_title("Gambar Utuh")
    axes.axis("off")

final_img = cropped_img

#%% [markdown]
# ## RESIZING MULTI-ARSITEKTUR

img_224 = final_img.resize((224, 224), Image.Resampling.LANCZOS)
img_299 = final_img.resize((299, 299), Image.Resampling.LANCZOS)

# Visualisasi Hasil Resize
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(img_224)
axes[0].set_title(f"ResNeXt ({img_224.size[0]}x{img_224.size[1]})")

axes[1].imshow(img_299)
axes[1].set_title(f"InceptionV3 ({img_299.size[0]}x{img_299.size[1]})")
plt.show()

# Visualisasi Zoom-In (Membuktikan ketajaman piksel)
# Kita potong bagian tengah dengan ukuran piksel yang sama persis (misal 50x50 piksel)
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(img_224.crop((100, 100, 150, 150)))
axes[0].set_title("Zoom In (224x224)\nTerlihat lebih pecah/besar")
axes[0].axis("off")

# Proporsi tengah untuk 299 adalah sekitar koordinat 133
axes[1].imshow(img_299.crop((133, 133, 183, 183))) 
axes[1].set_title("Zoom In (299x299)\nTerlihat lebih tajam/detail")
axes[1].axis("off")
plt.show()

print("Pipeline sampel sukses!")

#%% [markdown]
# # ==========================================
# # EKSEKUSI BATCH UNTUK SELURUH DATASET
# # ==========================================

fused_dir = os.path.join(base_dir, "..", "data", "02_fused")
out_dir = os.path.join(base_dir, "..", "data", "03_preprocessed")

def process_dataset(ds_name):
    csv_path = os.path.join(fused_dir, ds_name, f"Dataset {ds_name}.csv")
    if not os.path.exists(csv_path):
        print(f"Dataset {ds_name} tidak ditemukan di {csv_path}. Melewati...")
        return
        
    print(f"\n--- Memproses {ds_name} ---")
    df = pd.read_csv(csv_path)
    
    # Siapkan direktori output untuk resolusi 224 dan 299
    ds_out_dir_224 = os.path.join(out_dir, "224", ds_name)
    ds_out_dir_299 = os.path.join(out_dir, "299", ds_name)
    os.makedirs(ds_out_dir_224, exist_ok=True)
    os.makedirs(ds_out_dir_299, exist_ok=True)
    
    # Tentukan path CSV Output
    out_csv_224 = os.path.join(ds_out_dir_224, f"Metadata_{ds_name}.csv")
    out_csv_299 = os.path.join(ds_out_dir_299, f"Metadata_{ds_name}.csv")
    
    # Siapkan list untuk menampung baris data baru & Fitur RESUME
    new_rows = []
    processed_paths = set()
    
    if os.path.exists(out_csv_224):
        try:
            print("Membaca file backup (Resume) yang sudah ada...")
            df_exist = pd.read_csv(out_csv_224)
            processed_paths = set(df_exist['absolute_path'].dropna())
            new_rows = df_exist.to_dict('records')
            print(f"Melanjutkan memproses sisa data... (Sudah diproses: {len(processed_paths)} gambar)")
        except Exception as e:
            print("Gagal membaca backup, memulai dari awal...", e)

    # Menggunakan tqdm agar ada progress bar (Loading)
    for index, row in tqdm(df.iterrows(), total=len(df), desc=f"Memproses {ds_name}"):
        img_path = str(row['absolute_path'])
        label = row['label']
        leaf_id = row['leaf_id']
        dataset = str(row.get('dataset', ''))
        
        if not os.path.exists(img_path):
            # Coba perbaiki masalah path yang sering salah saat penggabungan CSV
            if "PlantVillage" in dataset and "PlantVillage" not in img_path:
                img_path = img_path.replace("01_raw\\raw", "01_raw\\PlantVillage\\data\\raw").replace("01_raw/raw", "01_raw/PlantVillage/data/raw")
            elif "TomatoLeafDisease" in dataset and "Tomato Leaf Dataset" not in img_path:
                img_path = img_path.replace("01_raw\\images", "01_raw\\TomatoLeafDisease\\Tomato Leaf Dataset  A dataset for multiclass disease detection and classification\\TomatoLeafMulticlass (Raw Data)\\images")
            elif "PlantDoc" in dataset and "PlantDoc-Dataset-master" not in img_path:
                img_path = img_path.replace("01_raw\\PlantDoc", "01_raw\\PlantDoc").replace("01_raw/PlantDoc", "01_raw/PlantDoc")

        if not os.path.exists(img_path):
            # print(f"Skipping (File tidak ditemukan): {img_path}") # Dimatikan agar tidak spam di progress bar
            continue
            
        # FITUR RESUME: Skip jika gambar ini sudah ada di dalam CSV backup
        if str(row['absolute_path']) in processed_paths:
            continue
            
        try:
            start_time = time.time()
            original_img = Image.open(img_path).convert("RGB")
            
            # 1. YOLO Deteksi
            results = yolo_model(original_img, verbose=False)
            boxes = results[0].boxes
            
            # Jika terdeteksi daun
            if len(boxes) > 0:
                PADDING = 50
                for i, bbox in enumerate(boxes):
                    box = bbox.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = map(int, box)
                    conf = round(float(bbox.conf[0].cpu().numpy()), 4)
                    
                    # Berikan padding agar U2-Net tidak bingung
                    px1 = max(0, x1 - PADDING)
                    py1 = max(0, y1 - PADDING)
                    px2 = min(original_img.width, x2 + PADDING)
                    py2 = min(original_img.height, y2 + PADDING)
                    
                    cropped_img = original_img.crop((px1, py1, px2, py2))
                    
                    # Segmentasi U2-Net dihapus dari sini (akan diproses di segmentasi.py)
                    final_img = cropped_img

                    # 3. Resizing
                    img_224 = final_img.resize((224, 224), Image.Resampling.LANCZOS)
                    img_299 = final_img.resize((299, 299), Image.Resampling.LANCZOS)
                    
                    # Buat leaf_id unik jika daunnya > 1 (tambahkan suffix _1, _2, dst)
                    current_leaf_id = f"{leaf_id}_{i}" if i > 0 else leaf_id
                    safe_leaf_id = str(current_leaf_id).replace(":", "-").replace("/", "-").replace("\\", "-")
                    
                    save_dir_224 = os.path.join(ds_out_dir_224, label)
                    save_dir_299 = os.path.join(ds_out_dir_299, label)
                    os.makedirs(save_dir_224, exist_ok=True)
                    os.makedirs(save_dir_299, exist_ok=True)
                    
                    path_224 = os.path.join(save_dir_224, f"{safe_leaf_id}.jpg")
                    path_299 = os.path.join(save_dir_299, f"{safe_leaf_id}.jpg")
                    
                    img_224.save(path_224)
                    img_299.save(path_299)
                    
                    process_time = round(time.time() - start_time, 2)
                    
                    # Buat baris baru untuk CSV
                    new_row = row.to_dict()
                    new_row['leaf_id'] = current_leaf_id
                    new_row['bbox_x1'] = x1
                    new_row['bbox_y1'] = y1
                    new_row['bbox_x2'] = x2
                    new_row['bbox_y2'] = y2
                    new_row['yolo_confidence'] = conf
                    new_row['process_time_sec'] = process_time
                    new_row['processed_path_224'] = path_224
                    new_row['processed_path_299'] = path_299
                    new_rows.append(new_row)
                    
            else:
                # Fallback: Jika YOLO tidak mendeteksi apa-apa, gunakan gambar utuh
                cropped_img = original_img
                
                final_img = cropped_img
                
                img_224 = final_img.resize((224, 224), Image.Resampling.LANCZOS)
                img_299 = final_img.resize((299, 299), Image.Resampling.LANCZOS)
                
                safe_leaf_id = str(leaf_id).replace(":", "-").replace("/", "-").replace("\\", "-")
                
                save_dir_224 = os.path.join(ds_out_dir_224, label)
                save_dir_299 = os.path.join(ds_out_dir_299, label)
                os.makedirs(save_dir_224, exist_ok=True)
                os.makedirs(save_dir_299, exist_ok=True)
                
                path_224 = os.path.join(save_dir_224, f"{safe_leaf_id}.jpg")
                path_299 = os.path.join(save_dir_299, f"{safe_leaf_id}.jpg")
                
                img_224.save(path_224)
                img_299.save(path_299)
                
                process_time = round(time.time() - start_time, 2)
                
                new_row = row.to_dict()
                new_row['bbox_x1'] = None
                new_row['bbox_y1'] = None
                new_row['bbox_x2'] = None
                new_row['bbox_y2'] = None
                new_row['yolo_confidence'] = None
                new_row['process_time_sec'] = process_time
                new_row['processed_path_224'] = path_224
                new_row['processed_path_299'] = path_299
                new_rows.append(new_row)
                
            # Tambahkan ke daftar yang sudah diproses
            processed_paths.add(str(row['absolute_path']))
            
            # FITUR AUTO-SAVE: Simpan sementara ke CSV setiap kelipatan 10 gambar
            if len(processed_paths) % 10 == 0:
                pd.DataFrame(new_rows).to_csv(out_csv_224, index=False)
                pd.DataFrame(new_rows).to_csv(out_csv_299, index=False)
                
        except Exception as e:
            # print(f"Gagal memproses {img_path}: {e}") # Dimatikan agar tidak spam di progress bar
            pass
            
    # Konversi list hasil menjadi DataFrame baru
    df_new = pd.DataFrame(new_rows)
            
    # Tulis CSV BARU khusus untuk masing-masing ukuran (Penyimpanan Final)
    
    df_new.to_csv(out_csv_224, index=False)
    df_new.to_csv(out_csv_299, index=False)
    print(f"\nSelesai! Metadata CSV baru dibuat di:")
    print(f"- {out_csv_224}")
    print(f"- {out_csv_299}")
 
#%% [markdown]
# # PROSES DATASET 1: PVD-PD
# Mengeksekusi gabungan PlantVillage dan PlantDoc.
process_dataset("PVD-PD")

#%% [markdown]
# # PROSES DATASET 2: PVD-PP
# Mengeksekusi gabungan PlantVillage dan PlantPathology.
process_dataset("PVD-PP")

#%% [markdown]
# # PROSES DATASET 3: PVD-CLD
# Mengeksekusi gabungan PlantVillage dan Corn Leaf Disease.
process_dataset("PVD-CLD")

#%% [markdown]
# # PROSES DATASET 4: PVD-TLD
# Mengeksekusi gabungan PlantVillage dan Tomato Leaf Disease.
process_dataset("PVD-TLD")
