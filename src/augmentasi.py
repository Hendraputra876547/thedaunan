# %% [markdown]
# # AUGMENTASI DATA
import os
import time
from datetime import datetime
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
import numpy as np
import random
from skimage.feature import graycomatrix, graycoprops
import warnings
from ultralytics import YOLO
warnings.filterwarnings('ignore') # Mengabaikan warning skimage

# ==========================================
# 1. SETUP AUGMENTASI TRADISIONAL
# ==========================================
trad_transforms_dict = {
    "Rotasi (Max 30 Derajat)": transforms.RandomRotation(degrees=30),
    "Scaling (80% - 120%)": transforms.RandomAffine(degrees=0, scale=(0.8, 1.2)),
    "Shearing (Max 15 Derajat)": transforms.RandomAffine(degrees=0, shear=15),
    "Horizontal Flip": transforms.RandomHorizontalFlip(p=1.0),
    "Vertical Flip": transforms.RandomVerticalFlip(p=1.0),
    "Color Jitter (Bright/Contrast 0.2)": transforms.ColorJitter(brightness=0.2, contrast=0.2)
}

# ==========================================
# 2. GLCM FEATURE EXTRACTION (TEXTURE MATCHING)
# ==========================================
def extract_glcm_features(image_pil):
    """Mengekstrak 4 fitur tekstur GLCM dari sebuah gambar"""
    # Ubah ke Grayscale dan Numpy Array
    gray = np.array(image_pil.convert('L'))
    # Hitung GLCM (jarak 1 piksel, 4 arah sudut)
    glcm = graycomatrix(gray, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=256, symmetric=True, normed=True)
    
    contrast = graycoprops(glcm, 'contrast').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    energy = graycoprops(glcm, 'energy').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    
    return np.array([contrast, correlation, energy, homogeneity])

# ==========================================
# 3. PATHOLOGICAL NEURAL STYLE TRANSFER (GATYS)
# ==========================================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
vgg = None
yolo_backbone = None

def get_vgg_model():
    global vgg
    if vgg is None:
        print(f"Menginisialisasi VGG19 di perangkat: {device}")
        vgg = models.vgg19(weights='IMAGENET1K_V1').features.to(device).eval()
        for param in vgg.parameters():
            param.requires_grad = False
    return vgg

def get_yolo_backbone():
    global yolo_backbone
    if yolo_backbone is None:
        print(f"Menginisialisasi YOLOv8n di perangkat: {device}")
        yolo_wrapper = YOLO("yolov8n.pt")
        yolo_backbone = yolo_wrapper.model.model.to(device).eval()
        for param in yolo_backbone.parameters():
            param.requires_grad = False
    return yolo_backbone

def get_yolo_features(image, backbone, target_layers=None):
    """
    Mengekstrak feature maps dari intermediate convolutional layers YOLOv8.
    Layer 1, 2, 4, 6 = tekstur & pola patologis (Style)
    Layer 8 = struktur bentuk & tulang daun (Content)
    """
    if target_layers is None:
        target_layers = {1: 'conv_1', 2: 'c2f_1', 4: 'c2f_2', 6: 'c2f_3', 8: 'c2f_4'}
        
    features = {}
    hooks = []
    
    def get_hook(name):
        def hook(module, inp, out):
            features[name] = out
        return hook

    for idx, name in target_layers.items():
        hooks.append(backbone[idx].register_forward_hook(get_hook(name)))
        
    # Jalankan forward pass melewati lapisan backbone YOLOv8 (indeks 0 s.d. 9)
    x = image
    for i in range(10):
        x = backbone[i](x)
        
    for h in hooks:
        h.remove()
        
    return features

def get_features(image, model, layers=None):
    if layers is None:
        layers = {'0': 'conv1_1', '5': 'conv2_1', '10': 'conv3_1', '19': 'conv4_1', '21': 'conv4_2', '28': 'conv5_1'}
    features = {}
    x = image
    for name, layer in model._modules.items():
        x = layer(x)
        if name in layers:
            features[layers[name]] = x
    return features

def gram_matrix(tensor):
    _, d, h, w = tensor.size()
    tensor = tensor.view(d, h * w)
    gram = torch.mm(tensor, tensor.t())
    return gram

def apply_leaf_nst_yolov8(content_img_pil, style_img_pil, num_steps=50):
    """
    Object-Based Neural Style Transfer dengan YOLOv8 Backbone (Khare et al., 2024):
    - Menggunakan intermediate layers YOLOv8 untuk ekstraksi fitur Content & Gram Matrix Style.
    - Menerapkan ROI Leaf Masking agar transfer gaya hanya terjadi pada segmen daun.
    """
    # 1. Buat Binary Mask ROI dari segmen daun sehat (hasil segmentasi U2-Net)
    backbone = get_yolo_backbone()
    content_resized = content_img_pil.resize((224, 224), Image.Resampling.BILINEAR)
    gray_np = np.array(content_resized.convert('L'))
    leaf_mask_np = (gray_np > 10).astype(np.float32)
    leaf_mask = torch.from_numpy(leaf_mask_np).unsqueeze(0).unsqueeze(0).to(device)

    # YOLOv8 menerima input tensor RGB dalam rentang [0, 1]
    prep = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    content = prep(content_img_pil).unsqueeze(0).to(device)
    style = prep(style_img_pil).unsqueeze(0).to(device)
    
    target = content.clone().requires_grad_(True).to(device)
    optimizer = optim.Adam([target], lr=0.02)
    
    content_features = get_yolo_features(content, backbone)
    style_features = get_yolo_features(style, backbone)
    
    style_weights = {
        'conv_1': 1.0,
        'c2f_1': 0.8,
        'c2f_2': 0.5,
        'c2f_3': 0.2
    }
    style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_weights}
    
    for _ in range(num_steps):
        # Kunci area luar segmen daun agar background tetap murni tanpa distorsi
        masked_target = target * leaf_mask + content * (1.0 - leaf_mask)
        
        target_features = get_yolo_features(masked_target, yolo_backbone)
        content_loss = torch.mean((target_features['c2f_4'] - content_features['c2f_4'])**2)
        
        style_loss = 0
        for layer in style_weights:
            target_feature = target_features[layer]
            target_gram = gram_matrix(target_feature)
            _, d, h, w = target_feature.shape
            style_gram = style_grams[layer]
            layer_style_loss = style_weights[layer] * torch.mean((target_gram - style_gram)**2)
            style_loss += layer_style_loss / (d * h * w)
            
        total_loss = content_loss + (style_loss * 1e5)
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
    final_tensor = (target * leaf_mask + content * (1.0 - leaf_mask)).cpu().clone().detach().squeeze(0)
    final_tensor = torch.clamp(final_tensor, 0, 1)
    target_pil = transforms.ToPILImage()(final_tensor)
    
    return target_pil

def apply_leaf_nst(content_img_pil, style_img_pil, num_steps=50):
    """
    Menerapkan transfer gaya (Style Transfer) dari daun sakit ke daun sehat.
    num_steps=50 (Iterasi rendah agar cepat, cukup untuk transfer tekstur patologis)
    """
    vgg_model = get_vgg_model()
    prep = transforms.Compose([
        transforms.Resize((224, 224)), # Pastikan ukuran selalu 224
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    content = prep(content_img_pil).unsqueeze(0).to(device)
    style = prep(style_img_pil).unsqueeze(0).to(device)
    
    # Target adalah duplikat dari content (Canvas = Daun Sehat)
    target = content.clone().requires_grad_(True).to(device)
    optimizer = optim.Adam([target], lr=0.03) # Learning rate besar agar konvergensi cepat
    
    content_features = get_features(content, vgg_model)
    style_features = get_features(style, vgg_model)
    
    style_weights = {'conv1_1': 1.0, 'conv2_1': 0.8, 'conv3_1': 0.5, 'conv4_1': 0.2, 'conv5_1': 0.1}
    style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_features}
    
    for _ in range(num_steps):
        target_features = get_features(target, vgg)
        content_loss = torch.mean((target_features['conv4_2'] - content_features['conv4_2'])**2)
        
        style_loss = 0
        for layer in style_weights:
            target_feature = target_features[layer]
            target_gram = gram_matrix(target_feature)
            _, d, h, w = target_feature.shape
            style_gram = style_grams[layer]
            layer_style_loss = style_weights[layer] * torch.mean((target_gram - style_gram)**2)
            style_loss += layer_style_loss / (d * h * w)
            
        total_loss = content_loss + (style_loss * 1e6)
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
    # Un-normalize hasil akhirnya agar bisa disave jadi gambar normal
    target = target.cpu().clone().detach().squeeze(0)
    un_normalize = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225], 
        std=[1/0.229, 1/0.224, 1/0.225]
    )
    target = un_normalize(target)
    target = torch.clamp(target, 0, 1)
    target_pil = transforms.ToPILImage()(target)
    
    return target_pil

# %% [markdown]
# # ==========================================
# # FUNGSI UTAMA AUGMENTASI (DENGAN GLCM)
# # ==========================================
def run_augmentation(ds_name, strategy):
    print(f"\n{'='*50}")
    print(f"Memulai Augmentasi [{strategy.upper()}] untuk: {ds_name} (Res: 224 & 299 Serentak)")
    print(f"{'='*50}")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Kita jadikan resolusi 299 sebagai patokan kualitas tertinggi untuk dibaca
    if strategy == "raw_NST_khare":
        train_csv_path_299 = os.path.join(base_dir, "..", "data", "06_segmented", "raw_NST_khare", "299", ds_name, f"train_segmented_{ds_name}.csv")
        train_csv_path_224 = os.path.join(base_dir, "..", "data", "06_segmented", "raw_NST_khare", "224", ds_name, f"train_segmented_{ds_name}.csv")
        path_col_299 = "segmented_path_299"
        path_col_224 = "segmented_path_224"
    else:
        train_csv_path_299 = os.path.join(base_dir, "..", "data", "04_split", "299", ds_name, "train.csv")
        train_csv_path_224 = os.path.join(base_dir, "..", "data", "04_split", "224", ds_name, "train.csv")
        path_col_299 = "processed_path_299"
        path_col_224 = "processed_path_224"
    
    if not os.path.exists(train_csv_path_299) or not os.path.exists(train_csv_path_224):
        print(f"File CSV split tidak ditemukan!")
        return
        
    df_train_299 = pd.read_csv(train_csv_path_299)
    df_train_224 = pd.read_csv(train_csv_path_224)

    for df in [df_train_299, df_train_224]:
        if 'parent_content_path' not in df.columns:
            df['parent_content_path'] = df['relative_path'] 
            df['parent_style_path'] = df['relative_path']
            df['parent_leaf_ids'] = df['leaf_id']

    # Siapkan direktori output untuk kedua resolusi
    out_dir_299 = os.path.join(base_dir, "..", "data", "05_augmented", strategy, "299", ds_name)
    out_dir_224 = os.path.join(base_dir, "..", "data", "05_augmented", strategy, "224", ds_name)
    os.makedirs(out_dir_299, exist_ok=True)
    os.makedirs(out_dir_224, exist_ok=True)
    
    out_csv_path_299 = os.path.join(out_dir_299, f"train_augmented_{ds_name}.csv")
    out_csv_path_224 = os.path.join(out_dir_224, f"train_augmented_{ds_name}.csv")
    
    if strategy == "baseline":
        for df, out_path in zip([df_train_299, df_train_224], [out_csv_path_299, out_csv_path_224]):
            df['aug_type'] = 'baseline'
            df['aug_detail'] = 'Asli (Tanpa Augmentasi)'
            df['execution_time_sec'] = 0.0
            df['augmented_path_' + ('299' if '299' in out_path else '224')] = df['processed_path_' + ('299' if '299' in out_path else '224')]
            df.to_csv(out_path, index=False)
        print(f"[OK] Mode Baseline selesai. File CSV di-copy ke {out_dir_299}")
        return

    class_counts = df_train_299['label'].value_counts().to_dict()
    target_threshold = max(class_counts.values())
    print(f"Target menyamaratakan dataset menjadi {target_threshold} gambar per kelas (Mengikuti kelas mayoritas).")

    kanvas_data = []
    if strategy in ["NST", "NST_PVD", "raw_NST_khare"]:
        sumber_df = df_train_299[df_train_299['dataset'] == 'PlantVillage'] if strategy == "NST_PVD" else df_train_299
        healthy_pool = sumber_df[sumber_df['label'].str.lower().str.contains('healthy')]
        if len(healthy_pool) == 0:
            print("⚠️ Peringatan: Tidak ada kelas daun sehat (healthy) di dataset. Memakai seluruh gambar sebagai fallback.")
            healthy_pool = sumber_df
            
        print("🧬 Mengekstrak fitur GLCM dari Kanvas (Healthy Pool) agar siap dipakai NST...")
        sample_healthy = healthy_pool.sample(min(150, len(healthy_pool)))
        for idx, row in tqdm(sample_healthy.iterrows(), total=len(sample_healthy), desc="Ekstraksi GLCM"):
            try:
                img = Image.open(str(row[path_col_299])).convert('RGB')
                glcm = extract_glcm_features(img)
                kanvas_data.append({'row': row, 'glcm': glcm})
            except Exception as e:
                pass
                
    augmented_rows_299 = []
    augmented_rows_224 = []
    used_nst_pairs = set()
    
    # ==============================
    # FITUR RESUME (AUTO-SAVE)
    # ==============================
    if os.path.exists(out_csv_path_299) and os.path.exists(out_csv_path_224):
        try:
            print(f"\n[RESUME] Menemukan file backup. Melanjutkan progress...")
            df_exist_299 = pd.read_csv(out_csv_path_299)
            df_exist_224 = pd.read_csv(out_csv_path_224)
            
            augmented_rows_299 = df_exist_299.to_dict('records')
            augmented_rows_224 = df_exist_224.to_dict('records')
            
            for row in augmented_rows_299:
                if 'aug_type' in row and row['aug_type'] == strategy:
                    class_counts[row['label']] = class_counts.get(row['label'], 0) + 1
                    used_nst_pairs.add(str(row.get('parent_leaf_ids', '')))
                    
            print(f"Berhasil memulihkan ingatan! Melanjutkan sisa target...")
        except Exception as e:
            print("Gagal membaca backup, mulai dari nol.", e)
            augmented_rows_299 = []
            augmented_rows_224 = []
            used_nst_pairs = set()

    if len(augmented_rows_299) == 0:
        for res, df_train, aug_list in [('299', df_train_299, augmented_rows_299), ('224', df_train_224, augmented_rows_224)]:
            src_col = f'segmented_path_{res}' if strategy == "raw_NST_khare" else f'processed_path_{res}'
            for idx, row in df_train.iterrows():
                new_row = row.to_dict()
                new_row['aug_type'] = 'baseline'
                new_row['aug_detail'] = 'Asli (Tanpa Augmentasi)'
                new_row['execution_time_sec'] = 0.0
                new_row[f'augmented_path_{res}'] = row[src_col]
                new_row[f'segmented_path_{res}'] = row[src_col] if strategy == "raw_NST_khare" else None
                new_row['segmentation_fallback'] = row.get('segmentation_fallback', False)
                
                # 🔥 PASTIKAN KOLOM PARENT TERDAFTAR SEJAK AWAL 🔥
                new_row['parent_content_path'] = row.get('parent_content_path', row['relative_path'])
                new_row['parent_style_path'] = row.get('parent_style_path', row['relative_path'])
                new_row['parent_leaf_ids'] = row.get('parent_leaf_ids', row['leaf_id'])
                
                aug_list.append(new_row)
        
    save_counter = 0
    
    for label, count in class_counts.items():
        kekurangan = target_threshold - count
        
        if kekurangan <= 0:
            print(f"[{label}] Sudah mencapai target aman ({count} >= {target_threshold}). Tidak diaugmentasi.")
            continue
            
        print(f"\n[{label}] Kekurangan {kekurangan} gambar. Memulai augmentasi {strategy}...")
        if strategy == "NST_PVD":
            df_kelas = df_train_299[(df_train_299['label'] == label) & (df_train_299['dataset'] == 'PlantVillage')]
            # Fallback pengaman jika ada kelas yang 0 sampel di PlantVillage
            if len(df_kelas) == 0:
                df_kelas = df_train_299[df_train_299['label'] == label]
        else:
            df_kelas = df_train_299[df_train_299['label'] == label]

        spesies_utama = label.split('___')[0] if '___' in label else label
        
        for i in tqdm(range(kekurangan), desc=f"Proses {strategy.upper()} - {label}"):
            row_bahan_299 = df_kelas.sample(1).iloc[0]
            
            try:
                row_bahan_224 = df_train_224[df_train_224['leaf_id'] == row_bahan_299['leaf_id']].iloc[0]
                img_path = str(row_bahan_299[path_col_299])
                if not os.path.exists(img_path): continue
                
                original_img = Image.open(img_path).convert('RGB')
                start_time = time.time()
                
                # Variabel pelacak Parent (Default ke gambar aslinya sendiri)
                parent_content_path_str = str(row_bahan_299['relative_path'])
                parent_style_path_str = str(row_bahan_299['relative_path'])
                parent_ids_str = str(row_bahan_299['leaf_id'])
                
                if strategy == "traditional":
                    nama_operasi = random.choice(list(trad_transforms_dict.keys()))
                    operasi_transform = trad_transforms_dict[nama_operasi]
                    aug_img = operasi_transform(original_img)
                    detail_log = nama_operasi
                    
                elif strategy in ["NST", "NST_PVD", "raw_NST_khare"]:
                    style_glcm = extract_glcm_features(original_img)
                    
                    kanvas_sejenis = [kd for kd in kanvas_data if spesies_utama in kd['row']['label']]
                    pool_kanvas_pilihan = kanvas_sejenis if len(kanvas_sejenis) > 0 else kanvas_data
                    
                    # Urutkan kanvas dari yang teksturnya paling mirip (GLCM Terdekat)
                    kanvas_sorted = sorted(pool_kanvas_pilihan, key=lambda kd: np.linalg.norm(style_glcm - kd['glcm']))
                    
                    best_kanvas = None
                    
                    # 1. Coba cari pasangan unik yang BELUM PERNAH dipakai
                    for kd in kanvas_sorted:
                        pair_id = f"C:{kd['row']['leaf_id']} | S:{row_bahan_299['leaf_id']}"
                        if pair_id not in used_nst_pairs:
                            best_kanvas = kd['row']
                            used_nst_pairs.add(pair_id) # Catat ke ingatan
                            break
                            
                    # 2. Jika best_kanvas masih None, artinya semua Kanvas untuk daun ini sudah pernah dipakai! (Mentok)
                    if best_kanvas is None:
                        best_kanvas = kanvas_sorted[0]['row'] # Terpaksa ambil juara 1 lagi
                        pair_id = f"C:{best_kanvas['leaf_id']} | S:{row_bahan_299['leaf_id']}"
                        # 👇 PRINT PENANDA DITARUH DI SINI 👇
                        print(f"⚠️ [WARNING] Kombinasi unik habis! Terpaksa menduplikasi Kanvas untuk Style: {row_bahan_299['leaf_id']}")
                    
                    kanvas_img = Image.open(str(best_kanvas[path_col_299])).convert('RGB')
                    if strategy == "raw_NST_khare":
                        aug_img = apply_leaf_nst_yolov8(content_img_pil=kanvas_img, style_img_pil=original_img, num_steps=50)
                        detail_log = "Object-Based LeafNST (YOLOv8)"
                    else:
                        aug_img = apply_leaf_nst(content_img_pil=kanvas_img, style_img_pil=original_img, num_steps=50)
                        detail_log = "Neural Style Transfer"
                    
                    # 🎯 SIMPAN JEJAK PARENT NST!
                    parent_content_path_str = str(best_kanvas['relative_path']) # Si Sehat (Kanvas)
                    parent_style_path_str = str(row_bahan_299['relative_path']) # Si Sakit (Style)
                    parent_ids_str = pair_id
                    
                # Pembuatan Nama File Output Unik
                safe_leaf_id = str(row_bahan_299['leaf_id']).replace(":", "-").replace("/", "-").replace("\\", "-")
                unique_id = random.randint(100000, 999999)
                new_filename = f"{safe_leaf_id}_aug_{unique_id}_{strategy}.jpg"

                # Simpan versi 299
                for res, out_dir, img_res in [('299', out_dir_299, 299), ('224', out_dir_224, 224)]:
                    save_folder = os.path.join(out_dir, label)
                    os.makedirs(save_folder, exist_ok=True)
                    new_img_path = os.path.join(save_folder, new_filename)
                    resized_img = aug_img.resize((img_res, img_res), Image.Resampling.LANCZOS)
                    resized_img.save(new_img_path)
                    
                    # Menambahkan data ke baris CSV
                    target_row = row_bahan_299 if res == '299' else row_bahan_224
                    target_list = augmented_rows_299 if res == '299' else augmented_rows_224
                    
                    new_row = target_row.to_dict()
                    new_row[f'augmented_path_{res}'] = new_img_path
                    new_row[f'segmented_path_{res}'] = new_img_path if strategy == "raw_NST_khare" else None         
                    new_row['segmentation_fallback'] = target_row.get('segmentation_fallback', False)        
                    new_row['aug_type'] = strategy
                    new_row['aug_detail'] = detail_log 
                    new_row['execution_time_sec'] = round(time.time() - start_time, 4)
                    
                    # 📝 REKAM JEJAK PARENT KE DALAM CSV
                    new_row['parent_content_path'] = parent_content_path_str
                    new_row['parent_style_path'] = parent_style_path_str
                    new_row['parent_leaf_ids'] = parent_ids_str
                    
                    target_list.append(new_row)
                
                save_counter += 1
                
                if save_counter % 20 == 0:
                    pd.DataFrame(augmented_rows_299).to_csv(out_csv_path_299, index=False)
                    pd.DataFrame(augmented_rows_224).to_csv(out_csv_path_224, index=False)
                    
            except Exception as e:
                pass # Abaikan jika gambar rusak

    pd.DataFrame(augmented_rows_299).to_csv(out_csv_path_299, index=False)
    pd.DataFrame(augmented_rows_224).to_csv(out_csv_path_224, index=False)
    print(f"\nSelesai! Metadata gabungan tersimpan di:\n- {out_csv_path_299}\n- {out_csv_path_224}")


# %% [markdown]
# # ==========================================
# # EKSEKUSI UNTUK SELURUH SKENARIO
# # ==========================================
if __name__ == "__main__":
    datasets = ["PVD-PD", "PVD-PP", "PVD-CLD", "PVD-TLD"]
    strategies = ["baseline", "traditional", "NST", "NST_PVD", "raw_NST_khare"]
    
    for ds in datasets:
        for strat in strategies:
            try:
                run_augmentation(ds_name=ds, strategy=strat)
            except Exception as e:
                print(f"Gagal memproses {ds} strat {strat}: {e}")
                
    print("\nPROSES AUGMENTASI SELURUH DATASET & SKENARIO SELESAI! [OK]")
