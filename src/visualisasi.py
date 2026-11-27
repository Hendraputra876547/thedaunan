#%%
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os

datasets_to_check = ["PVD-PD", "PVD-PP", "PVD-CLD", "PVD-TLD"]

for ds_name in datasets_to_check:
    file_path = os.path.join("data", "02_fused", ds_name, f"Dataset {ds_name}.csv")
    if os.path.exists(file_path):
        print(f"\n{'='*40}")
        print(f"--- Ringkasan Dataset {ds_name} ---")
        df_fused = pd.read_csv(file_path)
        print(df_fused.value_counts("dataset"))
        print(f"\n--- Distribusi {ds_name} per Label ---")
        print(pd.crosstab(df_fused['label'], df_fused['dataset']))

# plt.figure(figsize=(12,6))
# sns.countplot(data=df, x="crop", palette="viridis")
# plt.title("Count of Crops in Dataset")
# plt.show()

# plt.figure(figsize=(12,6))
# sns.countplot(data=df, x="disease", palette="viridis")
# plt.title("Count of Diseases in Dataset")
# plt.show()

# ==============================================================
# TAMBAHAN: PENGECEKAN DATASET PREPROCESSED
# ==============================================================
print("\n\n" + "#"*60)
print("### RINGKASAN DATASET PREPROCESSED (Resolusi 224) ###")
print("#"*60)

for ds_name in datasets_to_check:
    file_path_prep = os.path.join("data", "03_preprocessed", "224", ds_name, f"Metadata_{ds_name}.csv")
    if os.path.exists(file_path_prep):
        print(f"\n{'='*50}")
        print(f"--- Ringkasan Preprocessed {ds_name} ---")
        df_prep = pd.read_csv(file_path_prep)
        
        # Statistik Daun & Bounding Box
        total_rows = len(df_prep)
        unique_images = df_prep['absolute_path'].nunique()
        multi_leaves = total_rows - unique_images
        null_bboxes = df_prep['bbox_x1'].isna().sum()
        valid_bboxes = total_rows - null_bboxes
        
        print(f"Total baris (Jumlah Daun)  : {total_rows}")
        print(f"Total gambar asli unik     : {unique_images}")
        print(f"Ekstra daun (multi-crop)   : +{multi_leaves}")
        print(f"Deteksi YOLO Sukses        : {valid_bboxes} daun")
        print(f"Fallback (Gagal deteksi)   : {null_bboxes} daun")
        
        print(f"\n--- Distribusi Asal Dataset ---")
        print(df_prep.value_counts("dataset").to_string())
        
        print(f"\n--- Distribusi {ds_name} per Label ---")
        print(pd.crosstab(df_prep['label'], df_prep['dataset']))
    else:
        print(f"\n{'='*50}")
        print(f"Dataset Preprocessed {ds_name} belum tersedia.")

# ==============================================================
# TAMBAHAN: PENGECEKAN DATASET AUGMENTED
# ==============================================================
print("\n\n" + "#"*60)
print("### RINGKASAN DATASET AUGMENTED (Resolusi 224) ###")
print("#"*60)

strategies = ["baseline", "traditional", "NST"]

for ds_name in datasets_to_check:
    print(f"\n{'='*50}")
    print(f"--- Ringkasan Augmented {ds_name} ---")
    
    for strat in strategies:
        file_path_aug = os.path.join("data", "05_augmented", strat, "224", ds_name, f"train_augmented_{ds_name}.csv")
        
        if os.path.exists(file_path_aug):
            df_aug = pd.read_csv(file_path_aug)
            total = len(df_aug)
            
            print(f"\n[SKENARIO: {strat.upper()}] Total Gambar: {total}")
            
            if 'aug_type' in df_aug.columns:
                print("Distribusi Sumber Data (Asli vs Augmentasi):")
                print(df_aug['aug_type'].value_counts().to_string())
                
            print("Distribusi per Kelas:")
            print(df_aug['label'].value_counts().to_string())
            print("-" * 30)
        else:
            print(f"\n[SKENARIO: {strat.upper()}] File CSV belum tersedia di: {file_path_aug}")

import matplotlib.pyplot as plt
import numpy as np

#%%
# ==============================================================
# TAMBAHAN: VISUALISASI BARCHART AUGMENTASI PER DATASET
# ==============================================================
current_dir = os.getcwd()
if current_dir.endswith('src') or current_dir.endswith('notebooks'):
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
else:
    base_dir = current_dir

labels_dict = {
    "PVD-PD": [
        'Apple - Scab', 'Apple - Cedar rust', 'Apple - Healthy',
        'Blueberry - Healthy', 'Cherry - Healthy',
        'Corn - Gray leaf spot', 'Corn - Leaf blight', 'Corn - Rust', 'Corn - Healthy',
        'Grape - Leaf black rot', 'Grape - Healthy', 'Peach - Healthy',
        'Pepper Bell - Spot', 'Pepper Bell - Healthy',
        'Potato - Early blight', 'Potato - Late blight', 'Potato - Healthy',
        'Raspberry - Healthy', 'Soybean - Healthy', 'Squash - Powdery mildew',
        'Strawberry - Healthy',
        'Tomato - Bacterial spot', 'Tomato - Early blight', 'Tomato - Late blight',
        'Tomato - Mold', 'Tomato - Septoria spot', 'Tomato - Spider mites',
        'Tomato - Yellow virus', 'Tomato - Mosaic virus', 'Tomato - Healthy'
    ],
    "PVD-PP": [
        'Apple - Black rot', 'Apple - Scab', 'Apple - Cedar rust', 'Apple - Healthy'
    ],
    "PVD-CLD": [
        'Corn - Gray leaf spot', 'Corn - Rust', 'Corn - Healthy', 'Corn - Leaf blight'
    ],
    "PVD-TLD": [
        'Tomato - Bacterial spot', 'Tomato - Early blight', 'Tomato - Healthy', 
        'Tomato - Late blight', 'Tomato - Mold', 'Tomato - Target spot'
    ]
}

datasets_to_check = ["PVD-PD", "PVD-PP", "PVD-CLD", "PVD-TLD"]
resolusi = "224"

print("\n\n" + "#"*60)
print("### MEMBUAT VISUALISASI BARCHART (LANDSCAPE & ELEGAN) ###")
print("#"*60)

for ds_name in datasets_to_check:
    path_base = os.path.join(base_dir, "data", "05_augmented", "baseline", resolusi, ds_name, f"train_augmented_{ds_name}.csv")
    path_trad = os.path.join(base_dir, "data", "05_augmented", "traditional", resolusi, ds_name, f"train_augmented_{ds_name}.csv")
    path_nst  = os.path.join(base_dir, "data", "05_augmented", "NST", resolusi, ds_name, f"train_augmented_{ds_name}.csv")
    
    # Cek apakah ketiga file ada
    if os.path.exists(path_base) and os.path.exists(path_trad) and os.path.exists(path_nst):
        
        # 1. Baca data dan urutkan sesuai abjad (sort_index) agar sejajar persis dengan labels_dict
        c_base = pd.read_csv(path_base)['label'].value_counts().sort_index()
        c_trad = pd.read_csv(path_trad)['label'].value_counts().sort_index()
        c_nst  = pd.read_csv(path_nst)['label'].value_counts().sort_index()
        
        # 2. Gabungkan ke DataFrame dan ganti indexnya pakai labels_dict punyamu
        df_counts = pd.DataFrame({
            'Baseline': c_base.values, 
            'Traditional': c_trad.values, 
            'NST': c_nst.values
        }, index=labels_dict[ds_name])
        
        # 3. Urutkan dari jumlah Baseline terkecil agar bentuknya seperti anak tangga yang rapi
        df_counts = df_counts.sort_values(by='Baseline', ascending=True)
        
        kelas = df_counts.index
        y = np.arange(len(kelas))
        lebar_bar = 0.25 
        
        # Setup Figure (Tinggi disesuaikan dinamis, PVD-PD butuh grafik yang tinggi)
        fig_height = max(6, len(kelas) * 0.45) 
        fig, ax = plt.subplots(figsize=(12, fig_height))
        
        # Plot 3 Batang secara HORIZONTAL (barh)
        bar1 = ax.barh(y - lebar_bar, df_counts['Baseline'], lebar_bar, label='Baseline (Asli)', color='#95A5A6')
        bar2 = ax.barh(y, df_counts['Traditional'], lebar_bar, label='Traditional Augmentation', color='#2980B9')
        bar3 = ax.barh(y + lebar_bar, df_counts['NST'], lebar_bar, label='Neural Style Transfer', color='#27AE60')
        
        # TAMBAHAN: Menyematkan Label Angka di setiap batang
        ax.bar_label(bar1, padding=4, fontsize=8, color='#7F8C8D')
        ax.bar_label(bar2, padding=4, fontsize=8, color='#2980B9')
        ax.bar_label(bar3, padding=4, fontsize=8, color='#27AE60')
        
        ax.set_xlabel('Jumlah Citra (Daun)', fontsize=12, fontweight='bold', labelpad=15)
        ax.set_title(f'Distribusi Kelas Data Latih {ds_name}', fontsize=15, fontweight='bold', pad=20)
        
        ax.set_yticks(y)
        ax.set_yticklabels(kelas, fontsize=11)
        
        # Penyesuaian panjang sumbu X agar angka di ujung batang tidak terpotong tepi gambar
        max_val = df_counts.max().max()
        ax.set_xlim(0, max_val + (max_val * 0.12))
        
        # Grid vertikal agar angka mudah ditarik garis lurusnya
        ax.xaxis.grid(True, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)
        
        # Legenda ditaruh di pojok kanan bawah
        ax.legend(loc='lower right', fontsize=11, framealpha=0.9)        
        
        plt.tight_layout()
        # output_filename = f"barchart_3skenario_{ds_name}.png"
        # plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        # print(f"Berhasil membuat grafik: {output_filename}")
        plt.show()
    else:
        print(f"Melewati {ds_name}: CSV tidak lengkap.")
# %%
