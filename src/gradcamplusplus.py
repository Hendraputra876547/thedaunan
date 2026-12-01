# %%
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models, transforms
from tqdm import tqdm

# Import dataset custom kita
from normalisasi import data_transforms
from hierarchical_mapping import parse_hierarchical_label

# ==========================================
# 1. KELAS CORE GRAD-CAM (Pencari Layer Dinamis)
# ==========================================
from pytorch_grad_cam import GradCAMPlusPlus as PyTorchGradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

class GradCAMPlusPlus:
    def __init__(self, model):
        self.model = model
        self.model.eval()
        # Matikan aux_logits khusus InceptionV3 agar library tidak error saat forward pass
        if hasattr(self.model, 'aux_logits'):
            self.model.aux_logits = False
            
        self.target_layers = [self._find_last_conv_layer(model)]
        self.cam = PyTorchGradCAMPlusPlus(model=self.model, target_layers=self.target_layers)

    def _find_last_conv_layer(self, model):
        if hasattr(model, 'layer4'):      # ResNet / ResNeXt
            return model.layer4[-1]
        if hasattr(model, 'Mixed_7c'):    # InceptionV3
            return model.Mixed_7c
        last_conv = None
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        return last_conv

    def generate_heatmap(self, input_tensor, class_idx):
        targets = [ClassifierOutputTarget(class_idx)]
        # Library otomatis mengembalikan array 2D (H, W) ternormalisasi [0, 1]
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=targets)
        return grayscale_cam[0, :]

# ==========================================
# 2. FUNGSI OVERLAY HEATMAP KE GAMBAR ASLI
# ==========================================
def overlay_heatmap(img_path, heatmap, resolution):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"❌ File gambar tidak ditemukan di path: {img_path}")
        
    # Buka gambar asli
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"❌ cv2.imread gagal membaca gambar (file korup atau format tidak didukung): {img_path}")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (resolution, resolution))
    
    # Skalakan heatmap ke ukuran gambar asli
    heatmap = cv2.resize(heatmap, (resolution, resolution))
    
    # Konversi ke format warna JET (Panas/Merah di area fokus)
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Tumpuk (Superimposed) 60% gambar asli + 40% warna heatmap
    superimposed_img = heatmap_colored * 0.4 + img * 0.6
    superimposed_img = superimposed_img.astype(np.uint8)
    
    return img, superimposed_img

# ==========================================
# 3. FUNGSI PEMANGGIL (KOMPARASI 3 SKENARIO)
# ==========================================
def run_gradcam_comparison(img_path_raw, img_path_baseline, img_path_trad, img_path_nst, model_name, dataset_name, true_class_idx):
    """
    Menjalankan komparasi forensik Grad-CAM dengan memetakan masing-masing skenario 
    ke path gambar uniknya (Raw/Original, Baseline, Traditional, NST).
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    resolution = 299 if model_name.lower() == 'inception' else 224
    num_classes = 30 # Asumsi PVD-PD
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    results = []
    
    # 1. Kolom Pertama: Gambar Asli / Raw
    img_orig, _ = overlay_heatmap(img_path_raw, np.zeros((7,7)), resolution)
    results.append(('Original / Raw', img_orig))
    
    # Mapping strategi ke path gambarnya masing-masing
    strategy_mapping = [
        ('baseline', img_path_baseline),
        ('traditional', img_path_trad),
        ('NST', img_path_nst)
    ]
    
    for strategy, specific_img_path in strategy_mapping:
        # Load Model Kosong
        if model_name.lower() == 'resnext':
            model = models.resnext50_32x4d(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        else: # Inception
            model = models.inception_v3(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
            
        weights_path = os.path.join(base_dir, "..", "models", f"best_{model_name}_{dataset_name}_{strategy}.pth")
        
        if not os.path.exists(weights_path):
            print(f"⚠️ Melewati Skenario {strategy.upper()} (Model belum dilatih).")
            placeholder = np.zeros_like(img_orig)
            cv2.putText(placeholder, "Belum Ditraining", (20, resolution//2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            results.append((f'{strategy.upper()}', placeholder))
            continue
            
        # Load bobot terlatih
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device)
        
        # Pre-processing menggunakan path gambar khususnya masing-masing
        if os.path.exists(specific_img_path):
            image_pil = Image.open(specific_img_path).convert('RGB')
            input_tensor = data_transforms(image_pil).unsqueeze(0).to(device)
            
            model.eval()
            with torch.no_grad():
                out = model(input_tensor)
                if isinstance(out, tuple): out = out[0]
                pred_class_idx = out.argmax(dim=1).item() 
            
            grad_cam = GradCAMPlusPlus(model)
            heatmap = grad_cam.generate_heatmap(input_tensor, class_idx=pred_class_idx)
            
            _, overlay = overlay_heatmap(specific_img_path, heatmap, resolution)
            
            # Tambahkan status TEPAT/SALAH di judul gambarnya
            status = "✅ Benar" if pred_class_idx == true_class_idx else "❌ Salah Tebak"
            results.append((f'{strategy.upper()}\n({status})', overlay))
        else:
            print(f"❌ Path gambar untuk {strategy} tidak ditemukan: {specific_img_path}")
            placeholder = np.zeros_like(img_orig)
            cv2.putText(placeholder, "File Not Found", (20, resolution//2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
            results.append((f'{strategy.upper()}', placeholder))

    # Tampilkan Grid Visualisasinya (Total 4 Kolom: Original, Baseline, Tradisional, NST)
    fig, axes = plt.subplots(1, len(results), figsize=(18, 5))
    fig.suptitle(f'Analisis Forensik Explainable AI (Grad-CAM 4-Variasi Background)\nModel: {model_name.upper()} | Dataset: {dataset_name}', fontsize=16)
    
    for ax, (title, img) in zip(axes, results):
        ax.imshow(img)
        ax.set_title(title, fontsize=14)
        ax.axis('off')
        
    plt.tight_layout()
    
    output_path = os.path.join(base_dir, "..", "models", f"GradCAMPlusPlus_Comparison_MultiBackground_{dataset_name}.png")
    plt.savefig(output_path, dpi=300)
    print(f"✅ Visualisasi XAI multi-background berhasil disimpan di: {output_path}")
    plt.show()

# ==========================================
# 4. FUNGSI PEMANGGIL KHUSUS HIERARKIS
# ==========================================
def run_gradcam_hierarchical(img_path, model_name, strategy, target_species_name, true_species_idx, true_disease_idx):
    """
    Menghasilkan 2 Heatmap sekaligus untuk membuktikan cara berpikir model hierarkis:
    Heatmap 1: Kenapa dia yakin ini daun X?
    Heatmap 2: Kenapa dia yakin ini penyakit Y?
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    resolution = 299 if model_name.lower() == 'inception' else 224
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "..", "models")
    
    # Pre-processing input
    image_pil = Image.open(img_path).convert('RGB')
    input_tensor = data_transforms(image_pil).unsqueeze(0).to(device)
    
    # 1. Ambil Gambar Original
    img_orig, _ = overlay_heatmap(img_path, np.zeros((7,7)), resolution)
    results = [('Original', img_orig)]
    
    # Helper pembangun arsitektur
    def build_empty_model(num_cls):
        if model_name.lower() == 'inception':
            m = models.inception_v3(weights='IMAGENET1K_V1')
            m.fc = nn.Linear(m.fc.in_features, num_cls)
            m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, num_cls)
            m.aux_logits = False # Matikan aux untuk eval
        else:
            m = models.resnext50_32x4d(weights='IMAGENET1K_V1')
            m.fc = nn.Linear(m.fc.in_features, num_cls)
        return m.to(device)

    import pandas as pd
    csv_train_path = os.path.join(base_dir, "..", "data", "06_segmented", "NST", "224", "PVD-PD", "train_segmented_PVD-PD.csv")
    df_train = pd.read_csv(csv_train_path)
    
    # =======================================
    # PROSES TAHAP 1 (SPESIES)
    # =======================================
    df_train[['species', 'disease']] = df_train['label'].str.split('___', expand=True)
    num_species = df_train['species'].nunique()
    
    model_t1 = build_empty_model(num_species)
    weight_t1_path = os.path.join(models_dir, f"best_{model_name}_Hierarchical_Tahap1_{strategy}.pth")
    model_t1.load_state_dict(torch.load(weight_t1_path, map_location=device))
    
    grad_cam_t1 = GradCAMPlusPlus(model_t1)
    heatmap_t1 = grad_cam_t1.generate_heatmap(input_tensor, true_species_idx)
    _, overlay_t1 = overlay_heatmap(img_path, heatmap_t1, resolution)
    results.append(('Tahap 1 (Fokus Spesies)', overlay_t1))

    # =======================================
    # PROSES TAHAP 2 (PENYAKIT SPESIFIK)
    # =======================================
    df_t2 = df_train[df_train['species'] == target_species_name]
    num_diseases = df_t2['label'].nunique()
    
    if num_diseases > 1:
        model_t2 = build_empty_model(num_diseases)
        weight_t2_path = os.path.join(models_dir, f"best_{model_name}_Hierarchical_Tahap2_{target_species_name}_{strategy}.pth")
        model_t2.load_state_dict(torch.load(weight_t2_path, map_location=device))
        
        grad_cam_t2 = GradCAMPlusPlus(model_t2)
        heatmap_t2 = grad_cam_t2.generate_heatmap(input_tensor, true_disease_idx)
        _, overlay_t2 = overlay_heatmap(img_path, heatmap_t2, resolution)
        results.append((f'Tahap 2 (Fokus Penyakit)', overlay_t2))
        
        # 🚀 JALANKAN EVALUASI KUANTITATIF (MoRF & AvgDrop) DI SINI 🚀
        print("\n" + "="*40)
        print("MEMULAI UJI KUANTITATIF XAI (Tahap 2)")
        print("="*40)
        evaluate_xai_fidelity(
            model=model_t2,           
            input_tensor=input_tensor, 
            heatmap=heatmap_t2,       
            class_idx=true_disease_idx, 
            resolution=resolution
        )
        
    else:
        # Jika spesies hanya punya 1 kelas penyakit (misal Raspberry healthy)
        placeholder = np.zeros_like(img_orig)
        cv2.putText(placeholder, "Spesies Tunggal (Skip T2)", (10, resolution//2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        results.append(('Tahap 2 (Skip)', placeholder))

    # =======================================
    # RENDER PLOT
    # =======================================
    fig, axes = plt.subplots(1, len(results), figsize=(14, 5))
    fig.suptitle(f'Explainable AI Hierarkis ({strategy.upper()})\nKelas: {target_species_name}', fontsize=16)
    
    for ax, (title, img) in zip(axes, results):
        ax.imshow(img)
        ax.set_title(title, fontsize=14)
        ax.axis('off')
        
    plt.tight_layout()
    output_path = os.path.join(models_dir, f"GradCAMPlusPlus_Hierarchical_{target_species_name}_{strategy}.png")
    plt.savefig(output_path, dpi=300)
    print(f"✅ Visualisasi XAI Hierarkis disimpan di: {output_path}")
    plt.show()

# ==========================================
# FUNGSI EVALUASI KUANTITATIF XAI (MoRF & AvgDrop)
# Sesuai Bab 3 (Deletion / Perturbasi Grad-CAM)
# ==========================================
def evaluate_xai_fidelity(model, input_tensor, heatmap, class_idx, resolution):
    """
    Menghitung metrik Deletion (MoRF) dan Average Drop (AvgDrop).
    Logika: Menghapus (menghitamkan) piksel-piksel yang dianggap 'paling penting' 
    oleh Grad-CAM secara bertahap (10%, 20%, ..., 100%), lalu mencatat 
    penurunan tingkat keyakinan (confidence score) dari model.
    """
    model.eval()
    
    # 1. Hitung Confidence Score Asli (Sebelum dihapus)
    with torch.no_grad():
        orig_output = model(input_tensor)
        if isinstance(orig_output, tuple): # Handle Inception
            orig_output = orig_output[0]
        orig_probs = torch.nn.functional.softmax(orig_output, dim=1)
        orig_confidence = orig_probs[0, class_idx].item()
        
    # Resize heatmap agar sesuai dengan dimensi input tensor (224x224 / 299x299)
    heatmap_resized = cv2.resize(heatmap, (resolution, resolution))
    heatmap_flat = heatmap_resized.flatten()
    
    # Urutkan indeks piksel dari yang PALING PENTING (Merah) ke paling tidak penting
    morf_indices = np.argsort(heatmap_flat)[::-1]
    
    drop_steps = np.linspace(0.0, 1.0, 11) # Step 0%, 10%, 20% ... 100%
    confidence_scores = []
    
    total_pixels = len(heatmap_flat)
    
    print(f"\n🔬 [XAI FIDELITY TEST] Confidence Awal (Original): {orig_confidence*100:.2f}%")
    
    # 2. Iterasi Penghapusan Piksel (Deletion Curve)
    for step in drop_steps:
        num_pixels_to_drop = int(step * total_pixels)
        
        # Bikin duplikat input tensor
        perturbed_tensor = input_tensor.clone()
        
        if num_pixels_to_drop > 0:
            # Cari koordinat X, Y piksel yang mau dihapus (di-masking jadi 0)
            drop_idx = morf_indices[:num_pixels_to_drop]
            y_coords = np.unravel_index(drop_idx, (resolution, resolution))[0]
            x_coords = np.unravel_index(drop_idx, (resolution, resolution))[1]
            
            # Hapus piksel di semua channel warna (RGB)
            perturbed_tensor[0, :, y_coords, x_coords] = 0.0
            
        # Prediksi ulang menggunakan gambar yang sudah "dilubangi"
        with torch.no_grad():
            new_output = model(perturbed_tensor)
            if isinstance(new_output, tuple):
                new_output = new_output[0]
            new_probs = torch.nn.functional.softmax(new_output, dim=1)
            new_confidence = new_probs[0, class_idx].item()
            
        confidence_scores.append(new_confidence)
        if step > 0:
            print(f"   - Menghapus top {step*100:.0f}% piksel penting -> Confidence turun jadi: {new_confidence*100:.2f}%")

    # 3. Hitung Metrik Average Drop (AvgDrop)
    # Rumus: Rata-rata persentase penurunan confidence di setiap step (relatif terhadap confidence awal)
    drops = [max(0, orig_confidence - c) / orig_confidence for c in confidence_scores[1:]]
    avg_drop = np.mean(drops) * 100
    
    print(f"📉 HASIL: Average Drop (AvgDrop) = {avg_drop:.2f}%\n")
    
    # 4. Plot Kurva Deletion (MoRF)
    plt.figure(figsize=(8, 5))
    plt.plot(drop_steps * 100, [c * 100 for c in confidence_scores], marker='o', color='red', linewidth=2)
    plt.fill_between(drop_steps * 100, [c * 100 for c in confidence_scores], alpha=0.1, color='red')
    plt.title(f'Kurva Deletion (MoRF) - Grad-CAM Fidelity\nAvgDrop: {avg_drop:.2f}%')
    plt.xlabel('Persentase Piksel Penting Dihapus (%)')
    plt.ylabel('Model Confidence Score (%)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Save Kurva
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(base_dir, "..", "models", "XAI_GradCAMPlusPlus_MoRF_Curve.png")
    plt.savefig(output_path, dpi=300)
    plt.show()
    
    return avg_drop, confidence_scores

def evaluate_single_image_xai(model, input_tensor, class_idx, resolution):
    """
    Menghitung AvgDrop (Nuhash et al., 2025) dan MoRF (M4 Benchmark) secara tepat:
    - AvgDrop (%) : Makin RENDAH makin baik (pertahankan area heatmap, hapus background).
    - MoRF (%)    : Makin TINGGI makin baik (hapus piksel terpenting secara bertahap).
    """
    grad_cam = GradCAMPlusPlus(model)
    heatmap = grad_cam.generate_heatmap(input_tensor, class_idx=class_idx)
    
    model.eval()
    with torch.no_grad():
        orig_output = model(input_tensor)
        if isinstance(orig_output, tuple):
            orig_output = orig_output[0]
        orig_conf = torch.nn.functional.softmax(orig_output, dim=1)[0, class_idx].item()

    if orig_conf < 1e-4:
        return None, None

    heatmap_resized = cv2.resize(heatmap, (resolution, resolution))

    # ==========================================================
    # 1. AVERAGE DROP (Nuhash et al., 2025)
    # Pertahankan area penting (explanation map), tutupi background!
    # ==========================================================
    # Gunakan pembobotan kontinu heatmap (explanation map = I * M) 
    # atau masking area di luar heatmap (misal threshold > 0.2)
    mask_tensor = torch.from_numpy(heatmap_resized).float().to(input_tensor.device)
    explanation_tensor = input_tensor * mask_tensor.unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        exp_output = model(explanation_tensor)
        if isinstance(exp_output, tuple):
            exp_output = exp_output[0]
        masked_conf = torch.nn.functional.softmax(exp_output, dim=1)[0, class_idx].item()

    # Rumus Nuhash et al.: max(0, OrigConf - MaskedConf) / OrigConf * 100%
    avg_drop = (max(0.0, orig_conf - masked_conf) / orig_conf) * 100.0

    # ==========================================================
    # 2. MoRF - MOST RELEVANT FIRST (M4 Benchmark)
    # Hapus piksel terpenting secara bertahap & hitung rata-rata drop!
    # ==========================================================
    morf_indices = np.argsort(heatmap_resized.flatten())[::-1]
    drop_steps = np.linspace(0.0, 1.0, 11) # 0%, 10%, ..., 100%
    total_pixels = resolution * resolution
    
    morf_drops = []
    for step in drop_steps:
        num_drop = int(step * total_pixels)
        perturbed = input_tensor.clone()
        if num_drop > 0:
            drop_idx = morf_indices[:num_drop]
            y_c, x_c = np.unravel_index(drop_idx, (resolution, resolution))
            perturbed[0, :, y_c, x_c] = 0.0
            
        with torch.no_grad():
            out = model(perturbed)
            if isinstance(out, tuple):
                out = out[0]
            curr_conf = torch.nn.functional.softmax(out, dim=1)[0, class_idx].item()
            
        # Selisih penurunan ternormalisasi: (f(x^0) - f(x^k)) / f(x^0)
        rel_drop = max(0.0, orig_conf - curr_conf) / orig_conf
        morf_drops.append(rel_drop)

    # Makin TINGGI makin jujur/faithful (keyakinan langsung runtuh saat fitur penting dihapus)
    morf_score = np.mean(morf_drops) * 100.0

    return avg_drop, morf_score

def generate_xai_summary_csv(max_samples=60):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "..", "models")
    
    models_to_test = ['inception', 'resnext']
    datasets_to_test = ['PVD-PD', 'PVD-PP', 'PVD-CLD', 'PVD-TLD']
    strategies = ['baseline', 'traditional', 'NST']
    
    summary_rows = []
    print("🚀 Mengekstrak metrik XAI (AvgDrop & MoRF AUC) menggunakan gambar asli test.csv...")

    for dataset_name in datasets_to_test:
        for strategy in strategies:
            for model_name in models_to_test:
                res = 299 if model_name == 'inception' else 224
                res_str = str(res)
                eval_tf = transforms.Compose([
                            transforms.Resize((res, res)),
                            transforms.ToTensor(),
                            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                        ])
                
                # Ambil test.csv asli dari folder 06_segmented/asli
                test_csv_path = os.path.join(base_dir, "..", "data", "06_segmented", "asli", res_str, dataset_name, f"test_segmented_{dataset_name}.csv")
                if not os.path.exists(test_csv_path):
                    test_csv_path = os.path.join(base_dir, "..", "data", "04_split", res_str, dataset_name, "test.csv")
                
                if not os.path.exists(test_csv_path):
                    print(f"⚠️ CSV Test tidak ditemukan untuk {dataset_name} ({res_str})")
                    continue
                    
                df_test = pd.read_csv(test_csv_path)
                train_csv_ref = os.path.join(base_dir, "..", "data", "04_split", res_str, dataset_name, "train.csv")
                df_train_ref = pd.read_csv(train_csv_ref)
                classes = sorted(df_train_ref['label'].unique())
                num_classes = len(classes)
                
                # --- A. EVALUASI MODEL FLAT ---
                weights_path = os.path.join(models_dir, f"best_{model_name}_{dataset_name}_{strategy}.pth")
                if os.path.exists(weights_path):
                    if model_name == 'resnext':
                        model = models.resnext50_32x4d(weights=None)
                        model.fc = nn.Linear(model.fc.in_features, num_classes)
                    else:
                        model = models.inception_v3(weights=None)
                        model.fc = nn.Linear(model.fc.in_features, num_classes)
                        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
                        model.aux_logits = False
                        
                    model.load_state_dict(torch.load(weights_path, map_location=device))
                    model = model.to(device).eval()
                    
                    df_sample = df_test.sample(min(max_samples, len(df_test)), random_state=42)
                    avg_drops, morfs = [], []
                    
                    for _, row in tqdm(df_sample.iterrows(), total=len(df_sample), desc=f"{dataset_name} | {strategy} | {model_name} (Flat)", leave=False):
                        img_col = f'segmented_path_{res_str}' if f'segmented_path_{res_str}' in row and pd.notna(row[f'segmented_path_{res_str}']) else f'processed_path_{res_str}'
                        img_path = str(row[img_col])
                        if not os.path.exists(img_path): continue
                        
                        tensor = eval_tf(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
                        with torch.no_grad():
                            out = model(tensor)
                            if isinstance(out, tuple): out = out[0]
                            pred_idx = out.argmax(dim=1).item()
                            true_idx = classes.index(row['label'])
                            if pred_idx != true_idx:
                                continue
                            
                        ad, mf = evaluate_single_image_xai(model, tensor, pred_idx, res)
                        if ad is not None:
                            avg_drops.append(ad)
                            morfs.append(mf)
                            
                    if avg_drops:
                        summary_rows.append({
                            "Dataset": dataset_name, "Metode": strategy, "Model": model_name,
                            "Klasifikasi": "Flat",
                            "AvgDrop (%)": round(np.mean(avg_drops), 2),
                            "MoRF (%)": round(np.mean(morfs), 2)
                        })
                        print(f"✅ {dataset_name} | {strategy} | {model_name} | Flat -> AvgDrop: {np.mean(avg_drops):.2f}%, MoRF: {np.mean(morfs):.2f}%")
                    
                    del model
                    torch.cuda.empty_cache()

                # --- B. EVALUASI MODEL HIERARKIS (Khusus PVD-PD Tahap 2) ---
                if dataset_name == 'PVD-PD':
                    weight_t1 = os.path.join(models_dir, f"best_{model_name}_Hierarchical_Tahap1_{strategy}.pth")
                    if os.path.exists(weight_t1):
                        df_sample = df_test.sample(min(max_samples, len(df_test)), random_state=42)
                        avg_drops_h, morfs_h = [], []
                        
                        # Kelompokkan sampel per spesies agar tidak bolak-balik load model Tahap 2
                        df_sample[['species', 'disease']] = df_sample['label'].str.split('___', expand=True)
                        for sp_name, group in df_sample.groupby('species'):
                            sp_classes = sorted(df_train_ref[df_train_ref['label'].str.startswith(sp_name + '___')]['label'].unique())
                            if len(sp_classes) <= 1: continue
                            
                            w_t2 = os.path.join(models_dir, f"best_{model_name}_Hierarchical_Tahap2_{sp_name}_{strategy}.pth")
                            if not os.path.exists(w_t2): continue
                            
                            if model_name == 'resnext':
                                m_t2 = models.resnext50_32x4d(weights=None)
                                m_t2.fc = nn.Linear(m_t2.fc.in_features, len(sp_classes))
                            else:
                                m_t2 = models.inception_v3(weights=None)
                                m_t2.fc = nn.Linear(m_t2.fc.in_features, len(sp_classes))
                                m_t2.AuxLogits.fc = nn.Linear(m_t2.AuxLogits.fc.in_features, len(sp_classes))
                                m_t2.aux_logits = False
                                
                            m_t2.load_state_dict(torch.load(w_t2, map_location=device))
                            m_t2 = m_t2.to(device).eval()
                            
                            for _, row in tqdm(group.iterrows(), total=len(group), desc=f"{dataset_name} | {strategy} | {model_name} ({sp_name})", leave=False):
                                img_col = f'segmented_path_{res_str}' if f'segmented_path_{res_str}' in row and pd.notna(row[f'segmented_path_{res_str}']) else f'processed_path_{res_str}'
                                img_path = str(row[img_col])
                                if not os.path.exists(img_path): continue
                                
                                tensor = eval_tf(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
                                with torch.no_grad():
                                    out = m_t2(tensor)
                                    if isinstance(out, tuple): out = out[0]
                                    pred_idx = out.argmax(dim=1).item()
                                    true_idx = sp_classes.index(row['label'])
                                    if pred_idx != true_idx:
                                        continue
                                    
                                ad, mf = evaluate_single_image_xai(m_t2, tensor, pred_idx, res)
                                if ad is not None:
                                    avg_drops_h.append(ad)
                                    morfs_h.append(mf)
                                    
                        if avg_drops_h:
                            summary_rows.append({
                                "Dataset": dataset_name, "Metode": strategy, "Model": model_name,
                                "Klasifikasi": "Hierarkis",
                                "AvgDrop (%)": round(np.mean(avg_drops_h), 2),
                                "MoRF (%)": round(np.mean(morfs_h), 2)
                            })
                            print(f"✅ {dataset_name} | {strategy} | {model_name} | Hierarkis -> AvgDrop: {np.mean(avg_drops_h):.2f}%, MoRF: {np.mean(morfs_h):.2f}%")
                        
                        del m_t2
                        torch.cuda.empty_cache()

    if summary_rows:
        df_res = pd.DataFrame(summary_rows)
        out_csv = os.path.join(models_dir, "XAI_GradCAMPlusPlus_Summary_Report.csv")
        df_res.to_csv(out_csv, index=False)
        print(f"\n🎉 Selesai! Ringkasan XAI tersimpan di: {out_csv}")

def find_best_xai_leaf_id(dataset_name="PVD-PD", model_name="inception", strategy="NST", search_limit=40):
    """
    Mencari leaf_id yang terprediksi benar dengan nilai AvgDrop tertinggi dan MoRF terendah.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res = 299 if model_name.lower() == 'inception' else 224
    res_str = str(res)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "..", "models")

    eval_tf = transforms.Compose([
        transforms.Resize((res, res)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_seg_csv = os.path.join(base_dir, "..", "data", "06_segmented", "asli", res_str, dataset_name, f"test.csv")
    train_split_csv = os.path.join(base_dir, "..", "data", "04_split", res_str, dataset_name, "train.csv")

    df_test = pd.read_csv(test_seg_csv)
    classes = sorted(pd.read_csv(train_split_csv)['label'].unique())

    # Load model target
    if model_name.lower() == 'resnext':
        model = models.resnext50_32x4d(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
    else:
        model = models.inception_v3(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, len(classes))
        model.aux_logits = False

    w_path = os.path.join(models_dir, f"best_{model_name}_{dataset_name}_{strategy}.pth")
    model.load_state_dict(torch.load(w_path, map_location=device))
    model = model.to(device).eval()

    best_score = -999.0
    best_record = None

    df_sub = df_test.sample(min(search_limit, len(df_test)), random_state=42)
    print(f"🔍 Mencari sampel daun terbaik berdasarkan skor AvgDrop & MoRF ({dataset_name} | {strategy})...")

    for _, row in tqdm(df_sub.iterrows(), total=len(df_sub), desc="Mencari Best Leaf ID", leave=False):
        img_col = f'segmented_path_{res_str}' if f'segmented_path_{res_str}' in row and pd.notna(row[f'segmented_path_{res_str}']) else f'processed_path_{res_str}'
        img_path = str(row[img_col])
        if not os.path.exists(img_path): continue

        tensor = eval_tf(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(tensor)
            if isinstance(out, tuple): out = out[0]
            pred_idx = out.argmax(dim=1).item()
            true_idx = classes.index(row['label'])
            if pred_idx != true_idx: continue

        ad, mf = evaluate_single_image_xai(model, tensor, pred_idx, res)
        if ad is not None:
            # Skor komposit: AvgDrop tinggi dikurangi MoRF rendah
            composite = mf - ad
            if composite > best_score:
                best_score = composite
                best_record = {
                    "leaf_id": row['leaf_id'],
                    "label": row['label'],
                    "avg_drop": ad,
                    "morf": mf,
                    "seg_asli_path": img_path
                }

    del model
    torch.cuda.empty_cache()
    print(f"🏆 Terpilih leaf_id: {best_record['leaf_id']} ({best_record['label']}) | AvgDrop: {best_record['avg_drop']:.2f}%, MoRF: {best_record['morf']:.2f}%")
    return best_record


def visualize_4panel_by_leaf_id(leaf_id, dataset_name="PVD-PD", model_name="inception"):
    """
    Membuat visualisasi 4 panel berdasarkan leaf_id yang sama:
    1. Raw (Tanpa Segmentasi) | 2. Baseline (Seg) | 3. Tradisional (Seg) | 4. NST (Seg)
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res = 299 if model_name.lower() == 'inception' else 224
    res_str = str(res)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "..", "models")

    eval_tf = transforms.Compose([
        transforms.Resize((res, res)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 1. Cari path masing-masing berdasarkan leaf_id
    df_raw = pd.read_csv(os.path.join(base_dir, "..", "data", "04_split", res_str, dataset_name, "test.csv"))
    df_asli = pd.read_csv(os.path.join(base_dir, "..", "data", "06_segmented", "asli", res_str, dataset_name, f"test.csv"))
    
    # Cari di train/test segmented untuk traditional & NST
    def lookup_path(folder_type, col_prefix):
        for split_name in ["test", "train"]:
            for fname in [f"{split_name}_segmented_{dataset_name}.csv", f"{split_name}.csv"]:
                csv_p = os.path.join(base_dir, "..", "data", "06_segmented", folder_type, res_str, dataset_name, fname)
                if os.path.exists(csv_p):
                    df_tmp = pd.read_csv(csv_p)
                    match = df_tmp[df_tmp['leaf_id'] == leaf_id]
                    if not match.empty:
                        col = f"{col_prefix}_{res_str}" if f"{col_prefix}_{res_str}" in df_tmp.columns else f"processed_path_{res_str}"
                        return str(match.iloc[0][col]), str(match.iloc[0]['label'])
        return None, None

    raw_match = df_raw[df_raw['leaf_id'] == leaf_id]
    raw_col = f'processed_path_{res_str}' if f'processed_path_{res_str}' in df_raw.columns else 'image_path'
    path_raw = str(raw_match.iloc[0][raw_col])
    true_label = str(raw_match.iloc[0]['label'])

    path_base, _ = lookup_path("asli", "segmented_path")
    path_trad, _ = lookup_path("traditional", "segmented_path")
    path_nst, _  = lookup_path("NST", "segmented_path")
    if not path_base or not os.path.exists(path_base):
        base_match = df_asli[df_asli['leaf_id'] == leaf_id]
        base_col = f'segmented_path_{res_str}' if f'segmented_path_{res_str}' in df_asli.columns else f'processed_path_{res_str}'
        path_base = str(base_match.iloc[0][base_col])

    # Fallback jika leaf_id tertentu belum ada versi aug-nya di split tersebut
    path_trad = path_trad if (path_trad and os.path.exists(path_trad)) else path_base
    path_nst  = path_nst if (path_nst and os.path.exists(path_nst)) else path_base

    classes = sorted(pd.read_csv(os.path.join(base_dir, "..", "data", "04_split", res_str, dataset_name, "train.csv"))['label'].unique())
    true_idx = classes.index(true_label)

    # Panel 1: Raw tanpa segmentasi
    img_raw, _ = overlay_heatmap(path_raw, np.zeros((7, 7)), res)
    panels = [("1. Citra Asli (Tanpa Segmentasi)", img_raw)]

    for strat, img_p in [("baseline", path_base), ("traditional", path_trad), ("NST", path_nst)]:
        if model_name.lower() == 'resnext':
            m = models.resnext50_32x4d(weights=None)
            m.fc = nn.Linear(m.fc.in_features, len(classes))
        else:
            m = models.inception_v3(weights=None)
            m.fc = nn.Linear(m.fc.in_features, len(classes))
            m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, len(classes))
            m.aux_logits = False

        w_p = os.path.join(models_dir, f"best_{model_name}_{dataset_name}_{strat}.pth")
        m.load_state_dict(torch.load(w_p, map_location=device))
        m = m.to(device).eval()

        tensor = eval_tf(Image.open(img_p).convert('RGB')).unsqueeze(0).to(device)
        with torch.no_grad():
            out = m(tensor)
            if isinstance(out, tuple): out = out[0]
            pred_idx = out.argmax(dim=1).item()

        heatmap = GradCAMPlusPlus(m).generate_heatmap(tensor, class_idx=pred_idx)
        _, overlay = overlay_heatmap(img_p, heatmap, res)
        ad, mf = evaluate_single_image_xai(m, tensor, pred_idx, res)

        status = "Benar" if pred_idx == true_idx else "Salah"
        title = f"{strat.upper()} ({status})\nAvgDrop: {ad:.1f}% | MoRF: {mf:.1f}%"
        panels.append((title, overlay))

        del m
        torch.cuda.empty_cache()

    fig, axes = plt.subplots(1, 4, figsize=(20, 6.0))
    fig.suptitle(
        f"Komparasi Grad-CAM++ 4 Tahapan ({model_name.upper()} - {dataset_name})\n"
        f"Leaf ID: {leaf_id}",
        fontsize=13, fontweight='bold', y=0.98
    )
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(t, fontsize=11, pad=10)
        ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.86])
    safe_leaf_id = str(leaf_id).replace(":", "_").replace(" ", "_")
    save_file = os.path.join(models_dir, f"GradCAMPlusPlus_4Panel_{dataset_name}_{model_name}_{safe_leaf_id}.png")
    plt.savefig(save_file, dpi=300)
    print(f"✅ Gambar 4-Panel tersimpan di: {save_file}")
    plt.show()

def visualize_flat_vs_hierarchical(leaf_id, model_name="inception", strategy="NST"):
    """
    Membandingkan fokus perhatian pada leaf_id yang sama (PVD-PD):
    1. Input Tersegmentasi | 2. Model Flat | 3. Hierarkis Tahap 1 (Spesies) | 4. Hierarkis Tahap 2 (Penyakit)
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res = 299 if model_name.lower() == 'inception' else 224
    res_str = str(res)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "..", "models")

    eval_tf = transforms.Compose([
        transforms.Resize((res, res)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    df_test = pd.read_csv(os.path.join(base_dir, "..", "data", "06_segmented", "asli", res_str, "PVD-PD", "test.csv"))
    df_train = pd.read_csv(os.path.join(base_dir, "..", "data", "04_split", res_str, "PVD-PD", "train.csv"))
    row = df_test[df_test['leaf_id'] == leaf_id].iloc[0]

    img_col = f'segmented_path_{res_str}' if f'segmented_path_{res_str}' in row and pd.notna(row[f'segmented_path_{res_str}']) else f'processed_path_{res_str}'
    img_path = str(row[img_col])
    true_label = str(row['label'])
    sp_name = true_label.split('___')[0]

    tensor = eval_tf(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
    img_orig, _ = overlay_heatmap(img_path, np.zeros((7, 7)), res)
    panels = [("1. Input Tersegmentasi", img_orig)]

    def load_arch(num_cls, w_path):
        if model_name.lower() == 'resnext':
            m = models.resnext50_32x4d(weights=None)
            m.fc = nn.Linear(m.fc.in_features, num_cls)
        else:
            m = models.inception_v3(weights=None)
            m.fc = nn.Linear(m.fc.in_features, num_cls)
            m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, num_cls)
            m.aux_logits = False
        m.load_state_dict(torch.load(w_path, map_location=device))
        return m.to(device).eval()

    # 2. Model Flat (30 Kelas)
    flat_classes = sorted(df_train['label'].unique())
    m_flat = load_arch(len(flat_classes), os.path.join(models_dir, f"best_{model_name}_PVD-PD_{strategy}.pth"))
    pred_flat = m_flat(tensor).argmax(dim=1).item()
    hm_flat = GradCAMPlusPlus(m_flat).generate_heatmap(tensor, pred_flat)
    _, ov_flat = overlay_heatmap(img_path, hm_flat, res)
    panels.append((f"2. Klasifikasi Flat\nPred: {flat_classes[pred_flat].split('___')[1]}", ov_flat))
    del m_flat; torch.cuda.empty_cache()

    # 3. Hierarkis Tahap 1 (Spesies)
    sp_list = sorted(df_train['label'].str.split('___').str[0].unique())
    m_t1 = load_arch(len(sp_list), os.path.join(models_dir, f"best_{model_name}_Hierarchical_Tahap1_{strategy}.pth"))
    pred_t1 = m_t1(tensor).argmax(dim=1).item()
    hm_t1 = GradCAMPlusPlus(m_t1).generate_heatmap(tensor, pred_t1)
    _, ov_t1 = overlay_heatmap(img_path, hm_t1, res)
    panels.append((f"3. Hierarkis Tahap 1 (Spesies)\nPred: {sp_list[pred_t1]}", ov_t1))
    del m_t1; torch.cuda.empty_cache()

    # 4. Hierarkis Tahap 2 (Penyakit Spesialis)
    dis_classes = sorted(df_train[df_train['label'].str.startswith(sp_name + '___')]['label'].unique())
    m_t2 = load_arch(len(dis_classes), os.path.join(models_dir, f"best_{model_name}_Hierarchical_Tahap2_{sp_name}_{strategy}.pth"))
    pred_t2 = m_t2(tensor).argmax(dim=1).item()
    hm_t2 = GradCAMPlusPlus(m_t2).generate_heatmap(tensor, pred_t2)
    _, ov_t2 = overlay_heatmap(img_path, hm_t2, res)
    panels.append((f"4. Hierarkis Tahap 2 (Penyakit)\nPred: {dis_classes[pred_t2].split('___')[1]}", ov_t2))
    del m_t2; torch.cuda.empty_cache()

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
    fig.suptitle(f"Perbandingan Atensi Spasial Flat vs. Hierarkis ({model_name.upper()} - {strategy.upper()})\nLeaf ID: {leaf_id} | Ground Truth: {true_label}", fontsize=14, fontweight='bold')
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(t, fontsize=11)
        ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    safe_leaf_id = str(leaf_id).replace(":", "_").replace(" ", "_")
    save_file = os.path.join(models_dir, f"GradCAMPlusPlus_Flat_vs_Hierarchical_{model_name}_{safe_leaf_id}.png")
    plt.savefig(save_file, dpi=300)
    print(f"✅ Gambar Flat vs Hierarkis tersimpan di: {save_file}")
    plt.show()

# %%
if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_test_img = os.path.normpath(os.path.join(base_dir, "..", "data", "01_raw", "PlantDoc", "images", "train_465d78f8.jpg"))
    baseline_test_img = os.path.normpath(os.path.join(base_dir, "..", "data", "06_segmented", "NST", "299", "PVD-PD", "Apple___Apple_scab", "Apple___Apple_scab---train_465d78f8.jpg"))
    trad_test_img = os.path.normpath(os.path.join(base_dir, "..", "data", "06_segmented", "traditional", "299", "PVD-PD", "Apple___Apple_scab", "Apple___Apple_scab---train_465d78f8_aug_61456_traditional.jpg"))
    nst_test_img = os.path.normpath(os.path.join(base_dir, "..", "data", "06_segmented", "NST", "299", "PVD-PD", "Apple___Apple_scab", "Apple___Apple_scab---train_465d78f8_aug_40299_NST.jpg"))
    target_class_name = "Apple___Apple_scab"
    model_choice = "inception"   
    dataset_choice = "PVD-PD"
    
    csv_train_path = os.path.join(base_dir, "..", "data", "04_split", "224", dataset_choice, f"train.csv")
    
    # Cek keberadaan file gambar di komputer
    if os.path.exists(csv_train_path):
        df_train = pd.read_csv(csv_train_path)
        unique_classes = sorted(df_train['label'].unique())
        
        if target_class_name in unique_classes:
            true_class_idx = unique_classes.index(target_class_name)
            print(f"🎯 Target Kelas Ditemukan: '{target_class_name}' pada indeks ke-{true_class_idx}")
            
            # Jalankan perbandingan 4 jalur gambar unik
            run_gradcam_comparison(
                img_path_raw=raw_test_img,
                img_path_baseline=baseline_test_img,
                img_path_trad=trad_test_img,
                img_path_nst=nst_test_img,
                model_name=model_choice,
                dataset_name=dataset_choice,
                true_class_idx=true_class_idx
            )
        else:
            print(f"❌ Error: Nama kelas '{target_class_name}' tidak ditemukan di dalam kolom label CSV!")
    else:
        print(f"❌ Error: File CSV referensi tidak ditemukan di path: {csv_train_path}")
def compare_cross_dataset_xai(leaf_id, species_name, single_dataset, model_name="inception", strategy="traditional", save_dir=None):
    """
    Membandingkan peta atensi Grad-CAM++ pada daun yang SAMA (leaf_id) antara:
    1. Input Tersegmentasi
    2. Model Multi-Spesies (PVD-PD)
    3. Model Spesies Tunggal (PVD-PP / PVD-CLD / PVD-TLD)
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res = 299 if model_name.lower() == 'inception' else 224
    res_str = str(res)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "..", "models")
    if save_dir is None:
        save_dir = models_dir

    eval_tf = transforms.Compose([
        transforms.Resize((res, res)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Cari file gambar berdasarkan leaf_id di dataset tunggal (cek test & train)
    img_path = None
    true_label_single = None
    for split in ["test", "train"]:
        csv_p = os.path.join(base_dir, "..", "data", "06_segmented", "asli", res_str, single_dataset, f"{split}.csv")
        if os.path.exists(csv_p):
            df_s = pd.read_csv(csv_p)
            # Pencocokan eksak atau berdasarkan ID suffix setelah ':::'
            leaf_suffix = str(leaf_id).split(":::")[-1]
            match = df_s[df_s['leaf_id'].astype(str).str.endswith(leaf_suffix)]
            if not match.empty:
                row = match.iloc[0]
                img_col = f'segmented_path_{res_str}' if f'segmented_path_{res_str}' in row and pd.notna(row[f'segmented_path_{res_str}']) else f'processed_path_{res_str}'
                img_path = str(row[img_col])
                true_label_single = str(row['label'])
                break

    if not img_path or not os.path.exists(img_path):
        print(f"⚠️ Leaf ID '{leaf_id}' tidak ditemukan di split dataset {single_dataset}. Komparasi lintas dataset dilewati.")
        return

    img_orig, _ = overlay_heatmap(img_path, np.zeros((7, 7)), res)
    panels = [("1. Citra Input Tersegmentasi", img_orig)]
    tensor = eval_tf(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)

    for ds in ["PVD-PD", single_dataset]:
        train_csv = os.path.join(base_dir, "..", "data", "04_split", res_str, ds, "train.csv")
        classes = sorted(pd.read_csv(train_csv)['label'].unique())

        if model_name.lower() == 'resnext':
            m = models.resnext50_32x4d(weights=None)
            m.fc = nn.Linear(m.fc.in_features, len(classes))
        else:
            m = models.inception_v3(weights=None)
            m.fc = nn.Linear(m.fc.in_features, len(classes))
            m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, len(classes))
            m.aux_logits = False

        w_p = os.path.join(models_dir, f"best_{model_name}_{ds}_{strategy}.pth")
        if not os.path.exists(w_p):
            continue

        m.load_state_dict(torch.load(w_p, map_location=device))
        m = m.to(device).eval()

        with torch.no_grad():
            out = m(tensor)
            if isinstance(out, tuple):
                out = out[0]
            pred_idx = out.argmax(dim=1).item()

        hm = GradCAMPlusPlus(m).generate_heatmap(tensor, class_idx=pred_idx)
        _, overlay = overlay_heatmap(img_path, hm, res)
        ad, mf = evaluate_single_image_xai(m, tensor, pred_idx, res)

        pred_name = classes[pred_idx].split("___")[-1]
        panels.append((f"{ds} ({strategy.upper()})\nPred: {pred_name}\nAvgDrop: {ad:.1f}% | MoRF: {mf:.1f}%", overlay))

        del m
        torch.cuda.empty_cache()

    fig, axes = plt.subplots(1, len(panels), figsize=(16, 5.5))
    fig.suptitle(
        f"Komparasi Lintas Dataset: {species_name} (PVD-PD vs {single_dataset})\n"
        f"Model: {model_name.upper()} | Leaf ID: {leaf_id}",
        fontsize=13, fontweight='bold', y=0.98
    )
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(t, fontsize=11, pad=10)
        ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.86])
    safe_id = str(leaf_id).replace(":", "_").replace(" ", "_")
    out_file = os.path.join(save_dir, f"CrossDataset_XAI_{species_name}_PVD-PD_vs_{single_dataset}_{safe_id}.png")
    plt.savefig(out_file, dpi=300)
    print(f"✅ Komparasi lintas dataset tersimpan di: {out_file}")
    plt.close(fig)

# ==========================================
# 5. GENERATOR LAMPIRAN XAI GABUNGAN 14x4 (56 PANEL TERINTEGRASI)
# ==========================================
def generate_appendix_best_per_scenario_14x4(model_name="inception", search_limit_per_pool=None):
    """
    Menyusun 1 gambar utuh 14 baris (spesies) x 4 kolom = 56 panel:
      - Pre-check ketersediaan folder gambar & bobot model per spesies di awal
      - Kolom 1: Citra Asli (Tanpa Segmentasi)
      - Kolom 2..4: Hasil Terbaik BASELINE, TRADITIONAL, NST (Lintas Dataset)
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"⚙️ Device aktif: {device} | Arsitektur: {model_name.upper()}")
    res = 299 if model_name.lower() == 'inception' else 224
    res_str = str(res)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "..", "models")
    appendix_dir = os.path.join(models_dir, "Lampiran_XAI_Per_Spesies")
    os.makedirs(appendix_dir, exist_ok=True)

    eval_tf = transforms.Compose([
        transforms.Resize((res, res)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    species_datasets_map = {
        "Apple": ["PVD-PD", "PVD-PP"],
        "Corn_(maize)": ["PVD-PD", "PVD-CLD"],
        "Tomato": ["PVD-PD", "PVD-TLD"]
    }

    def build_model(num_cls, weights_file):
        if model_name.lower() == 'resnext':
            m = models.resnext50_32x4d(weights=None)
            m.fc = nn.Linear(m.fc.in_features, num_cls)
        else:
            m = models.inception_v3(weights=None)
            m.fc = nn.Linear(m.fc.in_features, num_cls)
            m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, num_cls)
            m.aux_logits = False
        m.load_state_dict(torch.load(weights_file, map_location=device))
        return m.to(device).eval()

    all_datasets = ["PVD-PD", "PVD-PP", "PVD-CLD", "PVD-TLD"]
    strategies = ["baseline", "traditional", "NST"]
    folder_map = {"baseline": "asli", "traditional": "traditional", "NST": "NST"}

    test_dfs = {}
    raw_dfs = {}
    classes_map = {}

    # 1. Pre-check & muat CSV test serta referensi kelas
    print("📂 Memuat file CSV test & referensi kelas...")
    for ds in all_datasets:
        t_seg = os.path.join(base_dir, "..", "data", "06_segmented", "asli", res_str, ds, "test.csv")
        t_raw = os.path.join(base_dir, "..", "data", "04_split", res_str, ds, "test.csv")
        tr_csv = os.path.join(base_dir, "..", "data", "04_split", res_str, ds, "train.csv")
        if os.path.exists(t_seg) and os.path.exists(tr_csv):
            df_t = pd.read_csv(t_seg)
            df_t['species'] = df_t['label'].apply(lambda x: x.split('___')[0] if '___' in str(x) else ds)
            test_dfs[ds] = df_t
            classes_map[ds] = sorted(pd.read_csv(tr_csv)['label'].unique())
        if os.path.exists(t_raw):
            raw_dfs[ds] = pd.read_csv(t_raw)

    # 2. Pre-index seluruh path gambar dari CSV maupun langsung dari struktur folder fisik
    print("🗂️ Mengindeks & memverifikasi file gambar fisik per folder & kelas...")
    aug_lookup_cache = {}
    physical_class_files = {}  # (ds, folder_type, label) -> list of valid file paths

    for ds in all_datasets:
        for folder_type in ["asli", "traditional", "NST"]:
            # A. Indeks dari CSV
            for split_name in ["test", "train"]:
                for fname in [f"{split_name}_segmented_{ds}.csv", f"{split_name}.csv"]:
                    csv_p = os.path.join(base_dir, "..", "data", "06_segmented", folder_type, res_str, ds, fname)
                    if os.path.exists(csv_p):
                        df_tmp = pd.read_csv(csv_p)
                        col = f"segmented_path_{res_str}" if f"segmented_path_{res_str}" in df_tmp.columns else f"processed_path_{res_str}"
                        for lid, lbl, p_val in zip(df_tmp['leaf_id'], df_tmp['label'], df_tmp[col]):
                            if pd.notna(p_val) and os.path.exists(str(p_val)):
                                key = (ds, folder_type, lid)
                                if key not in aug_lookup_cache:
                                    aug_lookup_cache[key] = str(p_val)
                                physical_class_files.setdefault((ds, folder_type, str(lbl)), []).append(str(p_val))

            # B. Scan folder fisik langsung sebagai cadangan jika path di CSV tidak cocok
            base_folder = os.path.join(base_dir, "..", "data", "06_segmented", folder_type, res_str, ds)
            if os.path.isdir(base_folder):
                for cls_dir in os.listdir(base_folder):
                    full_cls_dir = os.path.join(base_folder, cls_dir)
                    if os.path.isdir(full_cls_dir):
                        imgs = [
                            os.path.join(full_cls_dir, fn)
                            for fn in os.listdir(full_cls_dir)
                            if fn.lower().endswith(('.jpg', '.jpeg', '.png'))
                        ]
                        if imgs:
                            physical_class_files.setdefault((ds, folder_type, cls_dir), []).extend(imgs)

    def lookup_aug_image(ds, folder_type, leaf_id, fallback_path):
        return aug_lookup_cache.get((ds, folder_type, leaf_id), fallback_path)

    # 3. Pre-check & muat bobot model
    print("🧠 Memuat bobot model ke memori...")
    loaded_models = {ds: {} for ds in all_datasets}
    for ds in all_datasets:
        if ds not in classes_map:
            continue
        for strat in strategies:
            w_p = os.path.join(models_dir, f"best_{model_name}_{ds}_{strat}.pth")
            if os.path.exists(w_p):
                loaded_models[ds][strat] = build_model(len(classes_map[ds]), w_p)
                print(f"   ✔ Loaded: best_{model_name}_{ds}_{strat}.pth")
            else:
                print(f"   ⚠️ Bobot tidak ditemukan: {w_p}")

    species_list = sorted(test_dfs["PVD-PD"]['species'].unique())

    # 4. Audit ketersediaan data per spesies sebelum evaluasi Grad-CAM++
    print("\n🔎 AUDIT KETERSEDIAAN DATA PER SPESIES & SKENARIO:")
    for sp in species_list:
        cand_ds = species_datasets_map.get(sp, ["PVD-PD"])
        status_str = []
        for strat in strategies:
            ftype = folder_map[strat]
            total_valid_files = 0
            for ds in cand_ds:
                if ds not in test_dfs:
                    continue
                df_p = test_dfs[ds] if ds != "PVD-PD" else test_dfs["PVD-PD"][test_dfs["PVD-PD"]['species'] == sp]
                base_col = f'segmented_path_{res_str}' if f'segmented_path_{res_str}' in df_p.columns else f'processed_path_{res_str}'
                valid_csv_cnt = sum(1 for p in df_p[base_col].dropna() if os.path.exists(str(p)))
                # Hitung juga dari scan folder fisik jika CSV kosong
                if valid_csv_cnt == 0:
                    for lbl in classes_map.get(ds, []):
                        if lbl.startswith(sp + "___") or ds != "PVD-PD":
                            valid_csv_cnt += len(physical_class_files.get((ds, ftype, lbl), []))
                total_valid_files += valid_csv_cnt
            status_str.append(f"{strat.upper()}: {total_valid_files} file")
        print(f"   • {sp:<24} -> {' | '.join(status_str)}")

    summary_logs = []
    n_rows = len(species_list)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 3.3 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_headers = [
        "1. Citra Asli\n(Tanpa Segmentasi)",
        "2. Terbaik BASELINE\n(Lintas Dataset)",
        "3. Terbaik TRADITIONAL\n(Lintas Dataset)",
        "4. Terbaik NST\n(Lintas Dataset)"
    ]

    print(f"\n🚀 Mulai pencarian XAI terbaik untuk {n_rows} spesies...\n")

    for r_idx, sp in enumerate(species_list, start=1):
        candidate_datasets = species_datasets_map.get(sp, ["PVD-PD"])
        sp_clean = sp.replace("_", " ")
        print(f"📌 [{r_idx}/{n_rows}] Spesies: {sp_clean} (Pool: {candidate_datasets})")
        best_per_strat = {}

        for strat in strategies:
            best_score = -999.0
            best_item = None
            fallback_conf = -1.0
            fallback_item = None
            ftype = folder_map[strat]

            for ds in candidate_datasets:
                m = loaded_models.get(ds, {}).get(strat)
                if m is None or ds not in test_dfs:
                    continue

                cls_list = classes_map[ds]
                df_pool = test_dfs[ds] if ds != "PVD-PD" else test_dfs["PVD-PD"][test_dfs["PVD-PD"]['species'] == sp]

                # Kumpulkan kandidat (eval_img_path, leaf_id, label) dari CSV, ditambah scan folder fisik jika perlu
                candidates = []
                base_col = f'segmented_path_{res_str}' if f'segmented_path_{res_str}' in df_pool.columns else f'processed_path_{res_str}'
                for _, row in df_pool.iterrows():
                    bp = str(row[base_col]) if pd.notna(row[base_col]) else ""
                    ep = lookup_aug_image(ds, ftype, row['leaf_id'], bp)
                    if ep and os.path.exists(ep):
                        candidates.append((ep, row['leaf_id'], str(row['label'])))

                # Jika CSV tidak menemukan file fisik sama sekali, ambil langsung dari folder fisik kelas
                if not candidates:
                    for lbl in cls_list:
                        if ds != "PVD-PD" or lbl.startswith(sp + "___"):
                            for fp in physical_class_files.get((ds, ftype, lbl), []):
                                candidates.append((fp, os.path.basename(fp), lbl))

                if search_limit_per_pool is not None and len(candidates) > search_limit_per_pool:
                    candidates = candidates[:search_limit_per_pool]

                pbar = tqdm(
                    candidates,
                    total=len(candidates),
                    desc=f"   ↳ {strat.upper():<11} | {ds:<7}",
                    leave=False
                )
                for eval_img_path, lid, lbl in pbar:
                    tensor = eval_tf(Image.open(eval_img_path).convert('RGB')).unsqueeze(0).to(device)

                    with torch.no_grad():
                        out = m(tensor)
                        if isinstance(out, tuple):
                            out = out[0]
                        probs = torch.nn.functional.softmax(out, dim=1)
                        pred_idx = out.argmax(dim=1).item()
                        true_idx = cls_list.index(lbl)
                        true_conf = probs[0, true_idx].item()

                    # 1. Prioritas Utama: Terprediksi BENAR
                    if pred_idx == true_idx:
                        ad, mf = evaluate_single_image_xai(m, tensor, pred_idx, res)
                        if ad is not None and (mf - ad) > best_score:
                            best_score = mf - ad
                            hm = GradCAMPlusPlus(m).generate_heatmap(tensor, class_idx=pred_idx)
                            _, ov = overlay_heatmap(eval_img_path, hm, res)
                            best_item = {
                                "dataset": ds,
                                "leaf_id": lid,
                                "label": lbl,
                                "avg_drop": ad,
                                "morf": mf,
                                "overlay": ov,
                                "status": "Benar"
                            }
                            pbar.set_postfix({"best": f"{best_score:.1f}", "AD": f"{ad:.1f}%", "MoRF": f"{mf:.1f}%"})

                    # 2. Fallback: Pilih confidence kelas asli tertinggi & pastikan heatmap tetap di-generate
                    elif best_item is None and true_conf > fallback_conf:
                        fallback_conf = true_conf
                        ad, mf = evaluate_single_image_xai(m, tensor, true_idx, res)
                        hm = GradCAMPlusPlus(m).generate_heatmap(tensor, class_idx=true_idx)
                        _, ov = overlay_heatmap(eval_img_path, hm, res)
                        fallback_item = {
                            "dataset": ds,
                            "leaf_id": lid,
                            "label": lbl,
                            "avg_drop": ad if ad is not None else 0.0,
                            "morf": mf if mf is not None else 0.0,
                            "overlay": ov,
                            "status": f"Fallback (conf={true_conf*100:.1f}%)"
                        }

            chosen = best_item if best_item is not None else fallback_item
            best_per_strat[strat] = chosen
            if chosen:
                print(f"   ✔ {strat.upper():<11} -> [{chosen['dataset']}] {chosen['leaf_id']} ({chosen['status']}) | AD: {chosen['avg_drop']:.2f}%, MoRF: {chosen['morf']:.2f}%")
            else:
                print(f"   ⚠️ {strat.upper():<11} -> Folder/file gambar tidak ditemukan di disk")

        # Plotting ke grid
        grid_r = r_idx - 1
        ref_item = best_per_strat.get("traditional") or best_per_strat.get("baseline") or best_per_strat.get("NST")
        if ref_item:
            ref_ds = ref_item['dataset']
            ref_lid = ref_item['leaf_id']
            df_r = raw_dfs.get(ref_ds, pd.DataFrame())
            r_match = df_r[df_r['leaf_id'] == ref_lid] if not df_r.empty else pd.DataFrame()
            if not r_match.empty:
                r_col = f'processed_path_{res_str}' if f'processed_path_{res_str}' in r_match.columns else 'image_path'
                raw_p = str(r_match.iloc[0][r_col])
                if os.path.exists(raw_p):
                    img_raw, _ = overlay_heatmap(raw_p, np.zeros((7, 7)), res)
                    axes[grid_r, 0].imshow(img_raw)
        axes[grid_r, 0].set_ylabel(sp_clean, fontsize=10, fontweight='bold', rotation=90, labelpad=8)
        axes[grid_r, 0].set_xticks([])
        axes[grid_r, 0].set_yticks([])
        for spine in axes[grid_r, 0].spines.values():
            spine.set_visible(False)

        for c_idx, strat in enumerate(strategies, start=1):
            ax = axes[grid_r, c_idx]
            item = best_per_strat.get(strat)
            if item is None:
                ax.text(0.5, 0.5, "File Gambar Tidak Ada", ha='center', va='center', fontsize=9)
                ax.axis('off')
                continue

            dis_short = item['label'].split("___")[-1].replace("_", " ")
            ax.imshow(item['overlay'])
            ax.set_title(
                f"[{item['dataset']}] {dis_short}\nAD: {item['avg_drop']:.1f}% | MoRF: {item['morf']:.1f}%",
                fontsize=8.5, pad=3
            )
            ax.axis('off')

            summary_logs.append({
                "Spesies": sp,
                "Skenario": strat,
                "Dataset_Terbaik": item['dataset'],
                "Leaf_ID": item['leaf_id'],
                "Kelas": item['label'],
                "Status": item['status'],
                "AvgDrop (%)": round(item['avg_drop'], 2),
                "MoRF (%)": round(item['morf'], 2)
            })

    print("\n🎨 Merender & menyimpan gambar utuh resolusi 300 DPI...")
    for c_idx, h_text in enumerate(col_headers):
        axes[0, c_idx].annotate(
            h_text, xy=(0.5, 1.22), xytext=(0, 0),
            xycoords='axes fraction', textcoords='offset points',
            ha='center', va='bottom', fontsize=10.5, fontweight='bold'
        )

    fig.suptitle(
        f"Lampiran Komparasi Visual Grad-CAM++ Terbaik per Spesies dan Skenario ({n_rows} × 4 = {n_rows * 4} Panel)\n"
        f"Arsitektur: {model_name.upper()} | Evaluasi Lintas Dataset (PVD-PD, PVD-PP, PVD-CLD, PVD-TLD)",
        fontsize=13.5, fontweight='bold', y=0.995
    )

    plt.tight_layout(rect=[0.02, 0.01, 0.99, 0.962])
    out_img = os.path.join(appendix_dir, f"Lampiran_GradCAMPlusPlus_BestPerScenario_14x4_{model_name}.png")
    plt.savefig(out_img, dpi=300)
    plt.close(fig)

    pd.DataFrame(summary_logs).to_csv(os.path.join(appendix_dir, f"Rekap_XAI_Terbaik_Per_Spesies_{model_name}.csv"), index=False)
    print(f"🎉 Gambar utuh 14x4 (56 panel) tersimpan di: {out_img}")

    for ds_models in loaded_models.values():
        for m in ds_models.values():
            del m
    torch.cuda.empty_cache()

# #%%
# if __name__ == "__main__":
#     generate_xai_summary_csv()

#%%w
# if __name__ == "__main__":
#     best = find_best_xai_leaf_id(dataset_name="PVD-PD", model_name="inception", strategy="NST", search_limit=50)
#     visualize_4panel_by_leaf_id(leaf_id=best['leaf_id'], dataset_name="PVD-PD", model_name="inception")
#     visualize_flat_vs_hierarchical(leaf_id=best['leaf_id'], model_name="inception", strategy="NST")

#%%
if __name__ == "__main__":
    generate_appendix_best_per_scenario_14x4(model_name="inception", search_limit_per_pool=None)
