#%% [markdown]
# # SEGMENTASI U2-NET PADA DAUN (POST-AUGMENTATION)
# Tahap ini akan menghapus latar belakang kotor (tanah, pot, dll) dari daun
# yang sudah melewati tahap augmentasi. Menghasilkan daun murni berlatar hitam.

import os
import time
import pandas as pd
from PIL import Image
from tqdm import tqdm
from rembg import remove, new_session

base_dir = os.path.dirname(os.path.abspath(__file__))

print("Memuat model U2-Net (Rembg)...")
# Menggunakan U2-Net standar yang ringan namun sangat akurat
u2net_session = new_session("u2net")

def process_segmentation_serentak(ds_name, strat, split_type="train"):
    """
    Memproses segmentasi untuk 2 resolusi (224 & 299) SERENTAK dalam 1 kali komputasi U2-Net
    untuk menghemat waktu 50%!
    """
    if strat == "raw_NST_khare" and split_type == "train":
        in_dir_299 = os.path.join(base_dir, "..", "data", "04_split", "299", ds_name)
        in_csv_299 = os.path.join(in_dir_299, "train.csv")
        
        out_dir_299 = os.path.join(base_dir, "..", "data", "06_segmented", "raw_NST_khare", "299", ds_name)
        out_dir_224 = os.path.join(base_dir, "..", "data", "06_segmented", "raw_NST_khare", "224", ds_name)
        
        out_csv_299 = os.path.join(out_dir_299, f"train_segmented_{ds_name}.csv")
        out_csv_224 = os.path.join(out_dir_224, f"train_segmented_{ds_name}.csv")

    elif split_type == "train":
        in_dir_299 = os.path.join(base_dir, "..", "data", "05_augmented", strat, "299", ds_name)
        in_csv_299 = os.path.join(in_dir_299, f"train_augmented_{ds_name}.csv")
        
        out_dir_299 = os.path.join(base_dir, "..", "data", "06_segmented", strat, "299", ds_name)
        out_dir_224 = os.path.join(base_dir, "..", "data", "06_segmented", strat, "224", ds_name)
        
        out_csv_299 = os.path.join(out_dir_299, f"train_segmented_{ds_name}.csv")
        out_csv_224 = os.path.join(out_dir_224, f"train_segmented_{ds_name}.csv")
    else: # val / test
        in_dir_299 = os.path.join(base_dir, "..", "data", "04_split", "299", ds_name)
        in_csv_299 = os.path.join(in_dir_299, f"{split_type}.csv")
        
        out_dir_299 = os.path.join(base_dir, "..", "data", "06_segmented", "asli", "299", ds_name)
        out_dir_224 = os.path.join(base_dir, "..", "data", "06_segmented", "asli", "224", ds_name)
        
        out_csv_299 = os.path.join(out_dir_299, f"{split_type}.csv")
        out_csv_224 = os.path.join(out_dir_224, f"{split_type}.csv")

    if not os.path.exists(in_csv_299):
        return

    df = pd.read_csv(in_csv_299)
    new_rows_299 = []
    new_rows_224 = []
    
    # Fitur Resume
    processed_paths = set()
    if os.path.exists(out_csv_299) and os.path.exists(out_csv_224):
        try:
            df_exist_299 = pd.read_csv(out_csv_299)
            df_exist_224 = pd.read_csv(out_csv_224)
            # Ambil dari segmented_path_299 agar pembacaan resume 100% akurat
            if 'segmented_path_299' in df_exist_299.columns:
                processed_paths = set(df_exist_299['segmented_path_299'].dropna())
            else:
                processed_paths = set(df_exist_299['processed_path_299'].dropna())
            new_rows_299 = df_exist_299.to_dict('records')
            new_rows_224 = df_exist_224.to_dict('records')
            print(f"[RESUME] Melanjutkan dari {len(processed_paths)} data...")
        except Exception as e:
            print(f"Gagal memuat backup resume: {e}")

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Segmenting {ds_name} | {strat} | {split_type.upper()}"):
        label = row['label']
        leaf_id = row['leaf_id']
        
        # Ekstrak nama file dari path lama Windows
        if split_type == "train":
            if 'augmented_path_299' in df.columns:
                old_path = str(row['augmented_path_299'])
            else:
                old_path = str(row['processed_path_299'])
        else:
            old_path = str(row['processed_path_299'])
        filename = os.path.basename(old_path)
        
        # Rekonstruksi path secara dinamis agar jalan di Colab (Linux)
        # Pisahkan path lama berdasarkan kata 'data', ambil ekornya, ubah \ jadi /
        relative_tail = old_path.split('data')[-1].replace('\\', '/')
        # Hilangkan slash di awal jika ada agar os.path.join tidak error
        if relative_tail.startswith('/'): relative_tail = relative_tail[1:]
        
        img_path_299 = os.path.join(base_dir, "..", "data", relative_tail)
        
        if not os.path.exists(img_path_299):
            continue
        
        save_dir_299 = os.path.join(out_dir_299, label)
        save_dir_224 = os.path.join(out_dir_224, label)
        os.makedirs(save_dir_299, exist_ok=True)
        os.makedirs(save_dir_224, exist_ok=True)
        
        new_img_path_299 = os.path.join(save_dir_299, filename)
        new_img_path_224 = os.path.join(save_dir_224, filename)
        
        if new_img_path_299 in processed_paths:
            continue
            
        try:
            img_299 = Image.open(img_path_299).convert("RGB")
            
            # --- 1. PROSES U2-NET HANYA 1x (PADA RESOLUSI 299) ---
            bg_removed = remove(
                img_299, 
                session=u2net_session,
                alpha_matting=True,
                alpha_matting_foreground_threshold=240,
                alpha_matting_background_threshold=10,
                alpha_matting_erode_size=10
            )
            
            # --- SAFETY CHECK ---
            # --- SAFETY CHECK & EVALUASI FALLBACK ---
            mask = bg_removed.split()[3]
            import numpy as np
            is_fallback = False # Status awal: Berhasil
            
            if np.mean(np.array(mask)) < 5.0:
                log_path = os.path.join(base_dir, "..", "log_gambar_susah.csv")
                if not os.path.exists(log_path):
                    with open(log_path, "w") as log_file:
                        log_file.write("Status,Image_Path\n")
                
                with open(log_path, "a") as log_file:
                    log_file.write(f"Gagal Alpha Matting,{img_path_299}\n")
                    
                bg_removed = remove(img_299, session=u2net_session)
                mask = bg_removed.split()[3]
                
                if np.mean(np.array(mask)) < 5.0:
                    with open(log_path, "a") as log_file:
                        log_file.write(f"Gagal Total (Kena Fallback),{img_path_299}\n")
                    bg_removed = img_299.convert("RGBA")
                    mask = Image.new("L", bg_removed.size, 255)
                    bg_removed.putalpha(mask)
                    is_fallback = True # TANDAI UNTUK EVALUASI DI BAB 4
            # --------------------
            
            # Tempel ke background hitam murni
            final_img_299 = Image.new("RGB", bg_removed.size, (0, 0, 0))
            final_img_299.paste(bg_removed, mask=bg_removed.split()[3])
            
            final_img_224 = final_img_299.resize((224, 224), Image.Resampling.LANCZOS)
            
            final_img_299.save(new_img_path_299)
            final_img_224.save(new_img_path_224)
            
            # Buat row metadata baru dan isi kolom kosong buatan kita tadi
            new_row_299 = row.to_dict()
            new_row_299['segmented_path_299'] = new_img_path_299
            new_row_299['segmentation_fallback'] = is_fallback
            
            new_row_224 = row.to_dict()
            new_row_224['segmented_path_224'] = new_img_path_224
            new_row_224['segmentation_fallback'] = is_fallback
            
            new_rows_299.append(new_row_299)
            new_rows_224.append(new_row_224)
            
            processed_paths.add(new_img_path_299)
            
            # Auto-save setiap 50 gambar
            if len(processed_paths) % 50 == 0:
                pd.DataFrame(new_rows_299).to_csv(out_csv_299, index=False)
                pd.DataFrame(new_rows_224).to_csv(out_csv_224, index=False)
                
        except Exception as e:
            pass
            
    pd.DataFrame(new_rows_299).to_csv(out_csv_299, index=False)
    pd.DataFrame(new_rows_224).to_csv(out_csv_224, index=False)


def run_full_segmentation():
    datasets = ["PVD-PD", "PVD-PP", "PVD-CLD", "PVD-TLD"]
    strategies = ["baseline", "traditional", "NST", "NST_PVD", "raw_NST_khare"]
    
    for ds in datasets:
        # 1. SEGMENTASI DATA TRAIN (DARI FOLDER AUGMENTED)
        for strat in strategies:
            process_segmentation_serentak(ds, strat, split_type="train")
            
        # 2. SEGMENTASI DATA VAL & TEST (DARI FOLDER SPLIT)
        # Karena Val dan Test tidak diaugmentasi, kita ambil dari split dan letakkan di 06_segmented/asli
        for split_type in ["val", "test"]:
            process_segmentation_serentak(ds, strat="asli", split_type=split_type)

if __name__ == "__main__":          
    print("="*50)
    print("MEMULAI PROSES SEGMENTASI MASAL U2-NET")
    print("="*50)
    run_full_segmentation()
    print("\n[OK] SELURUH PROSES SEGMENTASI SELESAI!")
