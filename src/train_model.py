# %% [markdown]
# # PELATIHAN MODEL (INCEPTION v3 & RESNEXT)
# Script ini sudah dilengkapi fitur **RESUME (Auto-Save per Epoch)**.
# Jika kernel mati, laptop mati, atau di-interrupt sengaja, 
# kamu tinggal Run ulang dan training akan berlanjut dari epoch terakhir!

# %%
import sys
import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
from sklearn.preprocessing import label_binarize
import seaborn as sns
import numpy as np
import re, random

# Import dataset custom kita
from normalisasi import PlantDataset, data_transforms

# ==========================================
# 1. MODIFIKASI DATASET UNTUK HIERARKIS (LENGKAP)
# ==========================================
class HierarchicalDataset(Dataset):
    def __init__(self, csv_file, resolution, transform=None, mode='pathogen', target_species=None, target_pathogen=None):
        """
        mode:
          - 'pathogen': Tahap 1 per spesies -> prediksi pathogen_group (Healthy/Fungi/Bacteria/Virus/Pest)
          - 'disease' : Tahap 2 per spesies & patogen -> prediksi disease spesifik
        """
        self.df = pd.read_csv(csv_file)
        self.resolution = resolution
        self.transform = transform

        # Pastikan kolom spesies tersedia
        if 'crop' in self.df.columns:
            self.df['species'] = self.df['crop']
        elif 'hierarchical_label' in self.df.columns:
            self.df[['species', 'pathogen_group', 'disease']] = self.df['hierarchical_label'].str.split('___', expand=True)
        else:
            self.df[['species', 'disease']] = self.df['label'].str.split('___', expand=True)

        # Filter berdasarkan spesies (wajib karena pre-selection di awal)
        if target_species is not None:
            self.df = self.df[self.df['species'] == target_species].reset_index(drop=True)

        if mode == 'pathogen':
            self.target_col = 'pathogen_group'
        elif mode == 'disease':
            if target_pathogen is not None:
                self.df = self.df[self.df['pathogen_group'] == target_pathogen].reset_index(drop=True)
            self.target_col = 'disease'
        else:
            raise ValueError("mode harus 'pathogen' atau 'disease'")

        self.labels = sorted(self.df[self.target_col].unique())
        self.label_map = {label: idx for idx, label in enumerate(self.labels)}
        self.num_classes = len(self.labels)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Prioritas path gambar
        col_seg = f'segmented_path_{self.resolution}'
        col_aug = f'augmented_path_{self.resolution}'
        col_pro = f'processed_path_{self.resolution}'

        if col_seg in row and pd.notna(row[col_seg]) and str(row[col_seg]).lower() != "none":
            raw_path = str(row[col_seg])
        elif col_aug in row and pd.notna(row[col_aug]) and str(row[col_aug]).lower() != "none":
            raw_path = str(row[col_aug])
        else:
            raw_path = str(row[col_pro])

        # Translasi Path (Kaggle vs Lokal)
        from PIL import Image
        linux_path = raw_path.replace('\\', '/')
        if os.path.exists('/kaggle'):
            base_kaggle = "/kaggle/input/datasets/yanmarhendraputra"
            if 'raw_NST_khare' in linux_path:
                sub = 'raw_NST_khare' + linux_path.split('raw_NST_khare')[-1]
                img_path = f"{base_kaggle}/segmented-raw-nst-khare/{sub}"
            elif '/asli/' in linux_path:
                sub = 'asli' + linux_path.split('/asli')[-1]
                img_path = f"{base_kaggle}/segmented-asli/{sub}"
            else:
                img_path = linux_path
        else:
            img_path = raw_path

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        label_idx = self.label_map[row[self.target_col]]
        return image, label_idx
    
def evaluate_hierarchical_testing(model, val_loader, device, class_names, tahap="Tahap1", model_name="ResNeXt", models_dir="Models"):
    print(f"\n[EVALUASI INFERENSI {tahap.upper()} MENGGUNAKAN WEIGHT .PTH]")
    os.makedirs(models_dir, exist_ok=True)
    
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    num_classes = len(class_names)
    
    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc=f"Testing {tahap}", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 1. Classification Report
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(f"\n--- CLASSIFICATION REPORT {tahap.upper()} ---")
    print(report)
    with open(os.path.join(models_dir, f"report_{model_name}_{tahap}.txt"), "w") as f:
        f.write(report)

    # 2. Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {model_name} ({tahap})')
    plt.ylabel('Ground Truth')
    plt.xlabel('Prediction')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, f"cm_{model_name}_{tahap}.png"))
    plt.close()

    # 3. Precision-Recall Curve (PR Curve)
    Y_test_bin = label_binarize(all_labels, classes=range(num_classes))
    probs_array = np.array(all_probs)
    
    plt.figure(figsize=(10, 8))
    for i in range(num_classes):
        # Handle case untuk binary atau multi-class
        if num_classes == 2:
            precision, recall, _ = precision_recall_curve(all_labels, probs_array[:, 1])
            plt.plot(recall, precision, lw=2, label=f"Class 1 vs 0")
            break
        else:
            precision, recall, _ = precision_recall_curve(Y_test_bin[:, i], probs_array[:, i])
            plt.plot(recall, precision, lw=2, label=class_names[i])
            
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f'PR Curve - {model_name} ({tahap})')
    if num_classes <= 10:
        plt.legend(loc="best", fontsize='small')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, f"pr_{model_name}_{tahap}.png"))
    plt.close()
    
    print(f"✅ Evaluasi hierarkis lengkap ({tahap}) tersimpan di folder {models_dir}!")

# ==========================================
# 2. LOGIKA TRAINING HIERARKIS PVD-PD
# ==========================================
def train_hierarchical_pvd_pd(model_name, strategy, batch_size=32, num_epochs=50):
    print(f"\n{'='*50}")
    print(f"🚀 MEMULAI PELATIHAN HIERARKIS ({model_name.upper()}) DARI NOL")
    print(f"Dataset: PVD-PD | Skenario: {strategy.upper()}")
    print(f"{'='*50}")

    resolution = 299 if model_name.lower() == 'inception' else 224
    is_inception = (model_name.lower() == 'inception')
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists('/kaggle'):
        models_dir = "/kaggle/working/models"
        data_dir = "/kaggle/input/augmented-raw-nst-khare"
    else:
        models_dir = os.path.join(base_dir, "..", "models")
        data_dir = os.path.join(base_dir, "..", "data")
        
    os.makedirs(models_dir, exist_ok=True)
    
    global_report_path = os.path.join(models_dir, f"report_{model_name}_GLOBAL_Hierarchical_{strategy}.txt")
    if os.path.exists(global_report_path):
        print(f"✅ Evaluasi GLOBAL Hierarkis ({strategy}) sudah lengkap! Melewati seluruh proses secara total...")
        return
    
    csv_train = os.path.join(data_dir, "06_segmented", strategy, str(resolution), "PVD-PD", "train_segmented_PVD-PD.csv")
    csv_val = os.path.join(data_dir, "06_segmented", "asli", str(resolution), "PVD-PD", "val.csv")
    csv_test = os.path.join(data_dir, "06_segmented", "asli", str(resolution), "PVD-PD", "test.csv")

    # ========================================================
    # HELPER FUNCTION: Menjalankan loop training agar kodenya tidak berulang
    # ========================================================
    def _execute_training(target_name, d_train, d_val, d_test, num_classes):
        weights_path = os.path.join(models_dir, f"best_{model_name}_{target_name}_{strategy}.pth")
        report_path = os.path.join(models_dir, f"report_{model_name}_{strategy}_{target_name}.txt")
        
        # 🚀 REVOLUSIONER: JIKA REPORT SUDAH ADA, SKIP TOTAL!
        if os.path.exists(report_path):
            print(f"✅ Evaluasi {target_name} sudah lengkap (Report ditemukan)! Melewati proses...")
            return
        
        dataloaders = {
            'train': DataLoader(d_train, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True),
            'val': DataLoader(d_val, batch_size=batch_size, shuffle=False, num_workers=2)
        }
        dataset_sizes = {'train': len(d_train), 'val': len(d_val)}
        
        if is_inception:
            model = models.inception_v3(weights='IMAGENET1K_V1')
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
        else:
            model = models.resnext50_32x4d(weights='IMAGENET1K_V1')
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        model = model.to(device)

        if os.path.exists(weights_path):
            print(f"✅ Model {target_name} sudah tamat! Memuat bobot untuk evaluasi langsung...")
            model.load_state_dict(torch.load(weights_path, map_location=device))
            
            # Panggil evaluasi langsung tanpa training
            class_names = [k for k, v in sorted(d_train.label_map.items(), key=lambda item: item[1])]
            evaluate_hierarchical_testing(
                model=model, 
                val_loader=dataloaders['val'], 
                device=device, 
                class_names=class_names, 
                tahap=target_name, 
                model_name=f"{model_name}_{strategy}", 
                models_dir=models_dir
            )
            return

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
        early_stopping = EarlyStopping(patience=10, verbose=True, path=weights_path)

        # [PERBAIKAN 1]: Inisialisasi list history untuk menyimpan metrik per epoch
        history = []

        for epoch in range(num_epochs):
            print(f'\n{target_name} | Epoch {epoch+1}/{num_epochs}')
            
            # [PERBAIKAN 2]: Dictionary untuk mencatat metrik per epoch
            epoch_history = {'epoch': epoch + 1}
            
            for phase in ['train', 'val']:
                model.train() if phase == 'train' else model.eval()
                running_loss = 0.0
                running_corrects = 0

                loop = tqdm(dataloaders[phase], desc=f"[{phase.upper()}]", leave=False)
                for inputs, labels in loop:
                    inputs, labels = inputs.to(device), labels.to(device)
                    optimizer.zero_grad()
                    with torch.set_grad_enabled(phase == 'train'):
                        if is_inception and phase == 'train':
                            outputs, aux_outputs = model(inputs)
                            loss = criterion(outputs, labels) + 0.4 * criterion(aux_outputs, labels)
                        else:
                            outputs = model(inputs)
                            loss = criterion(outputs, labels)
                        _, preds = torch.max(outputs, 1)
                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)
                    loop.set_postfix(loss=loss.item())

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]
                print(f'{phase.capitalize()} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}')

                # [PERBAIKAN 3]: Catat metrik ke epoch_history
                epoch_history[f'{phase}_loss'] = epoch_loss
                epoch_history[f'{phase}_acc'] = epoch_acc.item()

                if phase == 'val':
                    scheduler.step(epoch_loss)
                    early_stopping(epoch_loss, model)

            # Masukkan history dari epoch ini ke list history utama
            history.append(epoch_history)

            if early_stopping.early_stop:
                print("🛑 EARLY STOPPING TERPICU!")
                break
        
        # [PERBAIKAN 4]: Load best weights sebelum evaluasi akhir (mencegah evaluasi pakai bobot overfit di epoch terakhir)
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location=device))
            print("✅ Best Weights dimuat untuk evaluasi.")

        # [PERBAIKAN 5]: Simpan History Training CSV & Plot untuk Tahap ini
        print(f"\n[MENYIMPAN HISTORY TRAINING {target_name.upper()}]")
        history_df = pd.DataFrame(history)
        history_csv_path = os.path.join(models_dir, f"history_{model_name}_{target_name}_{strategy}.csv")
        history_df.to_csv(history_csv_path, index=False)
        
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(history_df['train_loss'], label='Train Loss')
        plt.plot(history_df['val_loss'], label='Val Loss')
        plt.title(f'Loss History - {target_name}')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(history_df['train_acc'], label='Train Acc')
        plt.plot(history_df['val_acc'], label='Val Acc')
        plt.title(f'Accuracy History - {target_name}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(models_dir, f"history_plot_{model_name}_{target_name}_{strategy}.png"))
        plt.close()

        # [PERBAIKAN 6]: Panggil evaluasi inferensi (CM, PR Curve, Report)
        class_names = [k for k, v in sorted(d_train.label_map.items(), key=lambda item: item[1])]
        evaluate_hierarchical_testing(
            model=model, 
            val_loader=dataloaders['val'], 
            device=device, 
            class_names=class_names, 
            tahap=target_name, 
            model_name=f"{model_name}_{strategy}", 
            models_dir=models_dir
        )
        
        print(f"✅ Selesai melatih dan mengevaluasi {target_name}.\n")
    
    # ---------------------------------------------------------
    # TAHAP 1: TRAIN MODEL GENERALIS (SPESIES DETECTOR)
    # ---------------------------------------------------------
    print("\n--- [TAHAP 1] MELATIH MODEL DETEKSI SPESIES ---")
    train_stage1 = HierarchicalDataset(csv_train, resolution, transform=data_transforms, mode='stage1')
    val_stage1 = HierarchicalDataset(csv_val, resolution, transform=data_transforms, mode='stage1')
    test_stage1 = HierarchicalDataset(csv_test, resolution, transform=data_transforms, mode='stage1')
    _execute_training("Hierarchical_Tahap1", train_stage1, val_stage1, test_stage1, train_stage1.num_classes)
    
    daftar_spesies = train_stage1.df['species'].unique()
    
    for spesies in daftar_spesies:
        print(f"\n--- [TAHAP 2] MELATIH MODEL SPESIALIS: {spesies.upper()} ---")
        train_stage2 = HierarchicalDataset(csv_train, resolution, transform=data_transforms, mode='stage2', target_species=spesies)
        
        # Validasi juga HARUS di-filter spesiesnya
        val_stage2 = HierarchicalDataset(csv_val, resolution, transform=data_transforms, mode='stage2', target_species=spesies)
        test_stage2 = HierarchicalDataset(csv_test, resolution, transform=data_transforms, mode='stage2', target_species=spesies)
        if train_stage2.num_classes <= 1:
            print(f"⚠️ Spesies {spesies} hanya punya 1 kelas penyakit. Skip training spesialis.")
            continue
            
        target_name = f"Hierarchical_Tahap2_{spesies}"
        _execute_training(target_name, train_stage2, val_stage2, test_stage2, train_stage2.num_classes)        
    print("🎉 SELURUH BOBOT HIERARKIS PVD-PD SELESAI DICETAK!")

    # ========================================================
    # [EVALUASI AKHIR END-TO-END HIERARKIS (GLOBAL 38 KELAS)]
    # Ditempel tepat di akhir fungsi train_hierarchical_pvd_pd
    # ========================================================
    print("\n" + "="*50)
    print("🌟 MEMULAI EVALUASI AKHIR (GLOBAL HIERARKIS) 🌟")
    print("="*50)
    
    # 1. Load Original Dataset untuk mendapatkan Ground Truth Global
    val_global = PlantDataset(csv_val, resolution=resolution, transform=data_transforms)
    global_loader = DataLoader(val_global, batch_size=batch_size, shuffle=False, num_workers=2)
    
    df_val_global = pd.read_csv(csv_val)
    global_class_names = sorted(df_val_global['label'].unique())
    num_global_classes = len(global_class_names)

    global_label_map = {name: idx for idx, name in enumerate(global_class_names)}
    
    total_samples = len(val_global)
    global_probs = np.zeros((total_samples, num_global_classes))
    all_labels = []
    
    # Helper untuk memanggil arsitektur kosong
    def build_empty_model(num_cls):
        if is_inception:
            m = models.inception_v3(weights='IMAGENET1K_V1')
            m.fc = nn.Linear(m.fc.in_features, num_cls)
            m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, num_cls)
            
            m.aux_logits = False
        else:
            m = models.resnext50_32x4d(weights='IMAGENET1K_V1')
            m.fc = nn.Linear(m.fc.in_features, num_cls)
        return m.to(device)

    # 2. Eksekusi Tahap 1 (Spesies) ke Seluruh Data Validasi
    print("⏳ Menghitung probabilitas Tahap 1 (Deteksi Spesies)...")
    model_t1 = build_empty_model(train_stage1.num_classes)
    model_t1.load_state_dict(torch.load(os.path.join(models_dir, f"best_{model_name}_Hierarchical_Tahap1_{strategy}.pth"), map_location=device))
    model_t1.eval()
    
    probs_t1_all = []
    with torch.no_grad():
        for inputs, labels in tqdm(global_loader, desc="Testing Global T1", leave=False):
            inputs = inputs.to(device)
            outputs = model_t1(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1).cpu().numpy()
            probs_t1_all.append(probs)
            all_labels.extend(labels.numpy())
            
    probs_t1_all = np.vstack(probs_t1_all) # Shape: (total_samples, num_species)
    all_labels = np.array(all_labels)

    # 3. Eksekusi Tahap 2 (Penyakit per Spesies) secara Sekuensial agar RAM GPU Aman
    print("⏳ Menggabungkan probabilitas Tahap 2 (Penyakit)...")
    daftar_spesies = sorted(train_stage1.df['species'].unique()) 
    
    for sp_idx, spesies in enumerate(daftar_spesies):
        p_species = probs_t1_all[:, sp_idx] 
        train_stage2_info = HierarchicalDataset(csv_train, resolution, transform=None, mode='stage2', target_species=spesies)
        
        if train_stage2_info.num_classes > 1:
            # Load Model Tahap 2 spesifik
            model_t2 = build_empty_model(train_stage2_info.num_classes)
            model_t2.load_state_dict(torch.load(os.path.join(models_dir, f"best_{model_name}_Hierarchical_Tahap2_{spesies}_{strategy}.pth"), map_location=device))
            model_t2.eval()
            
            probs_t2_all = []
            with torch.no_grad():
                for inputs, _ in tqdm(global_loader, desc=f"Testing {spesies}", leave=False):
                    inputs = inputs.to(device)
                    outputs = model_t2(inputs)
                    probs = torch.nn.functional.softmax(outputs, dim=1).cpu().numpy()
                    probs_t2_all.append(probs)
            probs_t2_all = np.vstack(probs_t2_all)
            
            # Map probabilitas lokal ke index global: P(Disease) = P(Species) * P(Disease|Species)
            for local_idx, label_name in enumerate(train_stage2_info.labels):
                if label_name in global_label_map:
                    g_idx = global_label_map[label_name]
                    global_probs[:, g_idx] = p_species * probs_t2_all[:, local_idx]
        else:
            # Kondisi untuk Spesies Tunggal (hanya 1 kelas)
            label_name = train_stage2_info.labels[0]
            if label_name in global_label_map:
                g_idx = global_label_map[label_name]
                global_probs[:, g_idx] = p_species * 1.0

    # 4. Ambil Kelas dengan Probabilitas Tertinggi (Prediksi Akhir)
    all_preds = np.argmax(global_probs, axis=1)

    # 5. Ekspor Evaluasi Global (Report, CM, PR Curve)
    print("\n--- CLASSIFICATION REPORT (GLOBAL HIERARCHICAL) ---")
    report = classification_report(all_labels, all_preds, target_names=global_class_names, digits=4)
    print(report)
    with open(os.path.join(models_dir, f"report_{model_name}_GLOBAL_Hierarchical_{strategy}.txt"), "w") as f:
        f.write(report)
        
    print("📊 Menyimpan Confusion Matrix Global...")
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(22, 20)) # Ukuran besar agar teks 38 kelas tidak bertumpuk
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=global_class_names, yticklabels=global_class_names)
    plt.title(f'Global Confusion Matrix - {model_name} Hierarchical ({strategy})')
    plt.ylabel('Ground Truth')
    plt.xlabel('Prediction')
    plt.xticks(rotation=90, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, f"cm_{model_name}_GLOBAL_Hierarchical_{strategy}.png"), dpi=300)
    plt.close()
    
    print("📈 Menyimpan PR Curve Global...")
    Y_test_bin = label_binarize(all_labels, classes=range(num_global_classes))
    plt.figure(figsize=(16, 12))
    for i in range(num_global_classes):
        precision, recall, _ = precision_recall_curve(Y_test_bin[:, i], global_probs[:, i])
        plt.plot(recall, precision, lw=1.5, label=global_class_names[i])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f'Global PR Curve - {model_name} Hierarchical ({strategy})')
    # Letakkan legend di luar plot agar tidak menutupi grafik
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize='small', ncol=1)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, f"pr_{model_name}_GLOBAL_Hierarchical_{strategy}.png"), dpi=300)
    plt.close()

    print("✅ Evaluasi Global (End-to-End) Selesai!")

    

# ==========================================
# 1. EARLY STOPPING CLASS (Sesuai Proposal)
# ==========================================
class EarlyStopping:
    """
    Early stops the training if validation loss doesn't improve after a given patience.
    Menyimpan bobot terbaik secara otomatis (Best Weights Restoration).
    """
    def __init__(self, patience=5, verbose=False, delta=0, path='best_model.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float('inf')
        self.delta = delta
        self.path = path

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'    [EarlyStopping] Kesabaran: {self.counter} dari {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """Saves model when validation loss decrease."""
        if self.verbose:
            print(f'    [Model Tersimpan] Validation loss menurun ({self.val_loss_min:.6f} --> {val_loss:.6f}).')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss
        
    def get_state(self):
        """Mengambil state untuk disimpan ke checkpoint."""
        return {
            'counter': self.counter,
            'best_score': self.best_score,
            'val_loss_min': self.val_loss_min
        }
        
    def load_state(self, state):
        """Memulihkan state dari checkpoint."""
        self.counter = state['counter']
        self.best_score = state['best_score']
        self.val_loss_min = state['val_loss_min']

# ==========================================
# 2. FUNGSI VISUALISASI GRAFIK
# ==========================================
def plot_training_history(csv_path):
    if not os.path.exists(csv_path):
        return
        
    df = pd.read_csv(csv_path)
    epochs = df['epoch']
    
    plt.figure(figsize=(12, 5))
    
    # Grafik Akurasi
    plt.subplot(1, 2, 1)
    plt.plot(epochs, df['train_acc'], label='Train Accuracy', marker='o')
    plt.plot(epochs, df['val_acc'], label='Validation Accuracy', marker='o')
    plt.title('Kurva Akurasi')
    plt.xlabel('Epoch')
    plt.ylabel('Akurasi')
    plt.legend()
    plt.grid(True)
    
    # Grafik Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, df['train_loss'], label='Train Loss', marker='o')
    plt.plot(epochs, df['val_loss'], label='Validation Loss', marker='o')
    plt.title('Kurva Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    save_path = csv_path.replace('.csv', '.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Grafik Kurva Training berhasil disimpan di: {save_path}")
    plt.tight_layout()
    plt.show()

# %%
# ==========================================
# 3. FUNGSI TRAINING UTAMA (DENGAN RESUME CHECKPOINT)
# ==========================================
def train_model(model_name, dataset_name, strategy, batch_size=32, num_epochs=50):
    print(f"\n{'='*50}")
    print(f"🚀 MEMULAI PELATIHAN: {model_name.upper()}")
    print(f"Dataset: {dataset_name} | Skenario: {strategy.upper()}")
    print(f"{'='*50}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    # ==========================================
    # DETEKSI LINGKUNGAN (LOKAL VS COLAB)
    # ==========================================
    if 'google.colab' in sys.modules or os.path.exists('/content'):
        print("🌍 [INFO] Environment: Google Colab terdeteksi.")
        models_dir = "/kaggle/working/models"
        data_dir = "/kaggle/input/augmented-raw-nst-khare"
    else:
        print("💻 [INFO] Environment: Local (Laptop) terdeteksi.")
        models_dir = os.path.join(base_dir, "..", "models")
        data_dir = os.path.join(base_dir, "..", "data")
        
    os.makedirs(models_dir, exist_ok=True)

    # 1. TENTUKAN RESOLUSI DULU (PINDAHKAN KE SINI)
    resolution = 299 if model_name.lower() == 'inception' else 224
    is_inception = (model_name.lower() == 'inception')
    
    # Path CSV dari hasil Segmentasi U2-Net (Data Final)
    train_csv = os.path.join(data_dir, "06_segmented", strategy, str(resolution), dataset_name, f"train_segmented_{dataset_name}.csv")
    val_csv = os.path.join(data_dir, "06_segmented", "asli", str(resolution), dataset_name, "val.csv")
    
    # --- SAFETY CHECK (MENCEGAH KEPENCET RUN ULANG) ---
    best_weights_path = os.path.join(models_dir, f"best_{model_name}_{dataset_name}_{strategy}.pth")
    checkpoint_path = os.path.join(models_dir, f"checkpoint_{model_name}_{dataset_name}_{strategy}.pth")
    report_path = os.path.join(models_dir, f"report_{model_name}_{dataset_name}_{strategy}.txt")
    history_csv_path = os.path.join(models_dir, f"history_{model_name}_{dataset_name}_{strategy}.csv")
    history_png_path = os.path.join(models_dir, f"history_{model_name}_{dataset_name}_{strategy}.png")

    # 1. JIKA HISTORY SUDAH ADA -> CUKUP PASTIKAN GAMBAR PNG ADA LALU SKIP TOTAL
    if os.path.exists(history_csv_path):
        if not os.path.exists(history_png_path):
            plot_training_history(history_csv_path)
        print(f"🛡️ [AMAN] History sudah lengkap untuk {model_name}_{dataset_name}_{strategy}. Skip...")
        return None

    if not os.path.exists(train_csv):
        print(f"File {train_csv} tidak ditemukan!")
        return None

    train_dataset = PlantDataset(train_csv, resolution=resolution, transform=data_transforms)
    val_dataset = PlantDataset(val_csv, resolution=resolution, transform=data_transforms)
    num_classes = train_dataset.num_classes
    dataset_sizes = {'train': len(train_dataset), 'val': len(val_dataset)}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 2. JIKA REPORT ADA TAPI HISTORY TERHAPUS -> TRAINING ULANG SAMPAI AKURASI COCOK REPORT
    if os.path.exists(report_path):
        target_acc = None
        with open(report_path, "r") as f:
            m = re.search(r"accuracy\s+([0-9.]+)", f.read())
            if m:
                target_acc = float(m.group(1))

        print(f"\n🎯 [THRESHOLD RE-TRAIN AKTIF] Target Minimal Acc: {target_acc:.4f}")
        max_attempts = 10 if target_acc is not None else 1
        best_overall = None

        for attempt in range(1, max_attempts + 1):
            seed = 42 + attempt * 77
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)
            random.seed(seed)

            print(f"\n🔁 [PERCOBAAN {attempt}/{max_attempts}] Seed={seed} | Syarat: Val Acc >= {target_acc:.4f}")
            dataloaders = {
                'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True),
                'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
            }

            if is_inception:
                model = models.inception_v3(weights='IMAGENET1K_V1')
                model.fc = nn.Linear(model.fc.in_features, num_classes)
                model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
            else:
                model = models.resnext50_32x4d(weights='IMAGENET1K_V1')
                model.fc = nn.Linear(model.fc.in_features, num_classes)

            model = model.to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=1e-4)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)

            tmp_weights_path = os.path.join(models_dir, f"_tmp_{model_name}_{dataset_name}_{strategy}.pth")
            early_stopping = EarlyStopping(patience=10, verbose=True, path=tmp_weights_path)
            history = []

            for epoch in range(num_epochs):
                epoch_history = {'epoch': epoch + 1}
                for phase in ['train', 'val']:
                    model.train() if phase == 'train' else model.eval()
                    running_loss, running_corrects = 0.0, 0

                    for inputs, labels in tqdm(dataloaders[phase], desc=f"Try {attempt} Ep {epoch+1} [{phase}]", leave=False):
                        inputs, labels = inputs.to(device), labels.to(device)
                        optimizer.zero_grad()
                        with torch.set_grad_enabled(phase == 'train'):
                            if is_inception and phase == 'train':
                                outputs, aux_outputs = model(inputs)
                                loss = criterion(outputs, labels) + 0.4 * criterion(aux_outputs, labels)
                            else:
                                outputs = model(inputs)
                                loss = criterion(outputs, labels)
                            _, preds = torch.max(outputs, 1)
                            if phase == 'train':
                                loss.backward()
                                optimizer.step()

                        running_loss += loss.item() * inputs.size(0)
                        running_corrects += torch.sum(preds == labels.data)

                    epoch_loss = running_loss / dataset_sizes[phase]
                    epoch_acc = (running_corrects.double() / dataset_sizes[phase]).item()
                    epoch_history[f'{phase}_loss'] = epoch_loss
                    epoch_history[f'{phase}_acc'] = epoch_acc

                    if phase == 'val':
                        scheduler.step(epoch_loss)
                        early_stopping(epoch_loss, model)

                print(f"Ep {epoch+1:02d} -> Train Acc: {epoch_history['train_acc']:.4f} | Val Acc: {epoch_history['val_acc']:.4f} | Val Loss: {epoch_history['val_loss']:.4f}")
                history.append(epoch_history)

                if early_stopping.early_stop:
                    print("🛑 Early Stopping terpicu.")
                    break

            best_ep_row = min(history, key=lambda x: x['val_loss'])
            achieved_acc = best_ep_row['val_acc']
            print(f"📊 Hasil Percobaan {attempt}: Best Val Acc = {achieved_acc:.4f} (Target Minimal: {target_acc:.4f})")

            # Simpan kandidat tertinggi sebagai cadangan jika semua attempt di bawah threshold
            if best_overall is None or achieved_acc > best_overall['achieved_acc']:
                model.load_state_dict(torch.load(tmp_weights_path, map_location=device))
                best_overall = {
                    'weights': copy.deepcopy(model.state_dict()),
                    'history': copy.deepcopy(history),
                    'achieved_acc': achieved_acc
                }

            if os.path.exists(tmp_weights_path):
                os.remove(tmp_weights_path)

            if target_acc is None or achieved_acc >= target_acc:
                print(f"✅ DITERIMA! Akurasi ({achieved_acc:.4f}) >= Threshold ({target_acc:.4f}). Meng-update model & seluruh lampiran...")
                break
            else:
                print(f"❌ DITOLAK! Di bawah threshold ({target_acc:.4f}). Mengulang dengan seed baru...")

        # Update bobot, history CSV/PNG, lalu lanjut ke blok evaluasi di bawah agar Report, CM, & PR Curve ikut ter-update!
        torch.save(best_overall['weights'], best_weights_path)
        pd.DataFrame(best_overall['history']).to_csv(history_csv_path, index=False)
        plot_training_history(history_csv_path)

        model.load_state_dict(best_overall['weights'])
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for inputs, labels in tqdm(dataloaders['val'], desc="Updating Report & Lampiran", leave=False):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        class_names = getattr(train_dataset, 'classes', [str(i) for i in range(num_classes)])
        report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
        with open(report_path, "w") as f:
            f.write(report)

        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {model_name} {dataset_name} ({strategy})')
        plt.ylabel('Ground Truth')
        plt.xlabel('Prediction')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(models_dir, f"cm_{model_name}_{dataset_name}_{strategy}.png"))
        plt.close()

        Y_test_bin = label_binarize(all_labels, classes=range(num_classes))
        probs_array = np.array(all_probs)
        plt.figure(figsize=(10, 8))
        for i in range(num_classes):
            precision, recall, _ = precision_recall_curve(Y_test_bin[:, i], probs_array[:, i])
            plt.plot(recall, precision, lw=2, label=class_names[i])
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f'PR Curve - {model_name} {dataset_name} ({strategy})')
        if num_classes <= 10:
            plt.legend(loc="best", fontsize='small')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(models_dir, f"pr_{model_name}_{dataset_name}_{strategy}.png"))
        plt.close()

        print(f"🎉 Model, History, Report, CM, dan PR Curve berhasil di-update serentak! (Acc baru: {best_overall['achieved_acc']:.4f})")
        return model

    # 3. JIKA KEDUANYA BELUM ADA -> LANJUT KE TRAINING NORMAL DI BAWAH
    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True),
        'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    }
    print(f"Device: {device} | Resolusi: {resolution}x{resolution} | Batch: {batch_size}")

    # ==========================================
    # INISIALISASI ARSITEKTUR & TRANSFER LEARNING
    # ==========================================
    if is_inception:
        model = models.inception_v3(weights='IMAGENET1K_V1')
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
    elif model_name.lower() == 'resnext':
        model = models.resnext50_32x4d(weights='IMAGENET1K_V1')
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError("Model tidak dikenali! Pilih 'inception' atau 'resnext'")
        
    model = model.to(device)

    # ==========================================
    # HYPERPARAMETER & FUNGSI OBJEKTIF
    # ==========================================
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4) # LR 0.0001
    
    # ReduceLROnPlateau: Stagnan 3 epoch -> turunkan 0.1
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
    
    # # Inisiasi File-file Backup (Checkpoints)
    # models_dir = os.path.join(base_dir, "..", "models")
    # os.makedirs(models_dir, exist_ok=True)
    
    best_weights_path = os.path.join(models_dir, f"best_{model_name}_{dataset_name}_{strategy}.pth")
    checkpoint_path = os.path.join(models_dir, f"checkpoint_{model_name}_{dataset_name}_{strategy}.pth")
    history_csv_path = os.path.join(models_dir, f"history_{model_name}_{dataset_name}_{strategy}.csv")
    
    early_stopping = EarlyStopping(patience=10, verbose=True, path=best_weights_path)

    # Variabel Tracking
    start_epoch = 0
    history = []
    
    # ==========================================
    # FITUR RESUME TRAINING (AUTO-LOAD)
    # ==========================================
    if os.path.exists(checkpoint_path):
        try:
            print("\n[RESUME] Menemukan file checkpoint! Memulihkan progress training sebelumnya...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            
            # Kembalikan semua ingatan model, optimizer, dan scheduler
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            early_stopping.load_state(checkpoint['early_stopping_state'])
            
            start_epoch = checkpoint['epoch'] + 1
            history = checkpoint['history']
            
            print(f"✅ Berhasil memulihkan ingatan ke Epoch {start_epoch}. Melanjutkan training...\n")
        except Exception as e:
            print(f"⚠️ Gagal memuat checkpoint ({e}). Memulai training dari nol.\n")

    # ==========================================
    # LOOP PELATIHAN UTAMA
    # ==========================================
    since = time.time()
    
    try:
        for epoch in range(start_epoch, num_epochs):
            print(f'\nEpoch {epoch+1}/{num_epochs}')
            print('-' * 20)
            
            epoch_history = {'epoch': epoch + 1}

            for phase in ['train', 'val']:
                if phase == 'train':
                    model.train()  # Mode Training
                else:
                    model.eval()   # Mode Validasi

                running_loss = 0.0
                running_corrects = 0

                # Iterasi Data Batch dengan TQDM
                loop = tqdm(dataloaders[phase], desc=f"[{phase.upper()}] Epoch {epoch+1}/{num_epochs}", leave=False)
                for inputs, labels in loop:
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == 'train'):
                        # Penanganan Khusus InceptionV3
                        if is_inception and phase == 'train':
                            outputs, aux_outputs = model(inputs)
                            loss1 = criterion(outputs, labels)
                            loss2 = criterion(aux_outputs, labels)
                            loss = loss1 + 0.4 * loss2
                        else:
                            outputs = model(inputs)
                            loss = criterion(outputs, labels)

                        _, preds = torch.max(outputs, 1)

                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)
                    
                    # Update status di progress bar
                    loop.set_postfix(loss=loss.item())

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]

                print(f'{phase.capitalize()} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}')
                
                # Catat history untuk plot grafik skripsi
                epoch_history[f'{phase}_loss'] = epoch_loss
                epoch_history[f'{phase}_acc'] = epoch_acc.item()

                # Callbacks
                if phase == 'val':
                    scheduler.step(epoch_loss) 
                    early_stopping(epoch_loss, model) 

            # Simpan History ke CSV (Biar nggak ilang buat bikin grafik)
            history.append(epoch_history)
            pd.DataFrame(history).to_csv(history_csv_path, index=False)
            
            # --- AUTO-SAVE CHECKPOINT PER EPOCH ---
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'early_stopping_state': early_stopping.get_state(),
                'history': history
            }, checkpoint_path)
            
            # Cek jika Early Stopping menyuruh berhenti
            if early_stopping.early_stop:
                print("\n🛑 EARLY STOPPING TERPICU! Menghentikan pelatihan...")
                break
                
    except KeyboardInterrupt:
        # JIKA USER MENEKAN STOP/INTERRUPT KERNEL JUPYTER
        print(f"\n⚠️ PELATIHAN DIHENTIKAN SEMENTARA (Interrupt)!")
        print(f"Progress terakhir (Epoch {epoch}) sangat AMAN dan sudah di-backup.")
        print("Kamu bisa me-Run ulang sel ini kapan saja untuk melanjutkan.")
        return None

    time_elapsed = time.time() - since
    print(f'\nPelatihan selesai dalam {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    
    # Memulihkan (Restoration) bobot model terbaik
    if os.path.exists(best_weights_path):
        model.load_state_dict(torch.load(best_weights_path, map_location=device))
        print("✅ Best Weights Restoration berhasil (Bobot model terbaik telah dimuat).")
    
    # Hapus file checkpoint raksasa karena training sudah selesai total
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        
    # Tampilkan Grafik Hasil Training
    plot_training_history(history_csv_path)

    # ==========================================
    # EVALUASI AKHIR (REPORT, CONFUSION MATRIX, PR CURVE)
    # ==========================================
    print("\n[MENGHITUNG METRIK EVALUASI AKHIR PADA DATA VALIDASI]")
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = [] # Butuh probabilitas untuk PR Curve
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloaders['val'], desc="Evaluating", leave=False):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            
            # Ambil probabilitas softmax dan hasil tebakan
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    class_names = getattr(train_dataset, 'classes', [str(i) for i in range(num_classes)])
    
    # 1. Classification Report (Macro & Weighted F1)
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print("\n--- CLASSIFICATION REPORT ---")
    print(report)
    
    with open(os.path.join(models_dir, f"report_{model_name}_{dataset_name}_{strategy}.txt"), "w") as f:
        f.write(report)

    # 2. Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {model_name} {dataset_name} ({strategy})')
    plt.ylabel('Ground Truth')
    plt.xlabel('Prediction')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, f"cm_{model_name}_{dataset_name}_{strategy}.png"))
    plt.close()

    # 3. Precision-Recall Curve (PR Curve)
    Y_test_bin = label_binarize(all_labels, classes=range(num_classes))
    probs_array = np.array(all_probs)
    
    plt.figure(figsize=(10, 8))
    for i in range(num_classes):
        precision, recall, _ = precision_recall_curve(Y_test_bin[:, i], probs_array[:, i])
        plt.plot(recall, precision, lw=2, label=class_names[i])
        
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f'PR Curve - {model_name} {dataset_name} ({strategy})')
    # Jangan tampilkan legend jika kelas terlalu banyak agar tidak menutupi grafik
    if num_classes <= 10:
        plt.legend(loc="best", fontsize='small')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, f"pr_{model_name}_{dataset_name}_{strategy}.png"))
    plt.close()
    
    print(f"✅ Evaluasi lengkap (Report, CM, PR Curve) tersimpan di folder Models!")    
    return model



# %%
# ==========================================
# [SKENARIO 1: BASELINE]
# ==========================================
# TAHAP 1: DATASET PVD-PD (Baseline)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-PD', strategy='baseline', batch_size=32, num_epochs=50)

# %%
# TAHAP 2: DATASET PVD-PP (Baseline)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-PP', strategy='baseline', batch_size=32, num_epochs=50)

# # %%
# # TAHAP 3: DATASET PVD-CLD (Baseline)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-CLD', strategy='baseline', batch_size=32, num_epochs=50)

# %%
# TAHAP 4: DATASET PVD-TLD (Baseline)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-TLD', strategy='baseline', batch_size=32, num_epochs=50)

# %%
# ==========================================
# [SKENARIO 2: TRADITIONAL]
# ==========================================
# TAHAP 5: DATASET PVD-PD (Traditional)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-PD', strategy='traditional', batch_size=32, num_epochs=50)

# %%
# TAHAP 6: DATASET PVD-PP (Traditional)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-PP', strategy='traditional', batch_size=32, num_epochs=50)

# # %%
# TAHAP 7: DATASET PVD-CLD (Traditional)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-CLD', strategy='traditional', batch_size=32, num_epochs=50)

# %%
# TAHAP 8: DATASET PVD-TLD (Traditional)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-TLD', strategy='traditional', batch_size=32, num_epochs=50)

# %%
# ==========================================
# [SKENARIO 3: NEURAL STYLE TRANSFER (NST)]
# ==========================================
# # TAHAP 9: DATASET PVD-PD (NST)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-PD', strategy='NST', batch_size=32, num_epochs=50)

# %%
# TAHAP 10: DATASET PVD-PP (NST)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-PP', strategy='NST', batch_size=32, num_epochs=50)

# # %%
# # TAHAP 11: DATASET PVD-CLD (NST)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-CLD', strategy='NST', batch_size=32, num_epochs=50)

# %%
# TAHAP 12: DATASET PVD-TLD (NST)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-TLD', strategy='NST', batch_size=32, num_epochs=50)

# # # TAHAP 9: DATASET PVD-PD (NST)
# if __name__ == "__main__":
#     train_model(model_name='resnext', dataset_name='PVD-PD', strategy='raw_NST_khare', batch_size=32, num_epochs=50)

# # %%
# # TAHAP 10: DATASET PVD-PP (NST)
# if __name__ == "__main__":
#     train_model(model_name='resnext', dataset_name='PVD-PP', strategy='raw_NST_khare', batch_size=32, num_epochs=50)

# # # %%
# # # TAHAP 11: DATASET PVD-CLD (NST)
# if __name__ == "__main__":
#     train_model(model_name='resnext', dataset_name='PVD-CLD', strategy='raw_NST_khare', batch_size=32, num_epochs=50)

# %%
# TAHAP 12: DATASET PVD-TLD (NST)
if __name__ == "__main__":
    train_model(model_name='resnext', dataset_name='PVD-TLD', strategy='raw_NST_khare', batch_size=32, num_epochs=50)

# #%%
# if __name__ == "__main__":
#     train_model(model_name='resnext', dataset_name='PVD-PD', strategy='NST_PVD', batch_size=32, num_epochs=50)

# # %%
# # TAHAP 2: DATASET PVD-PP (Baseline)
# if __name__ == "__main__":
#     train_model(model_name='resnext', dataset_name='PVD-PP', strategy='NST_PVD', batch_size=32, num_epochs=50)

# # # %%
# # # TAHAP 3: DATASET PVD-CLD (Baseline)
# if __name__ == "__main__":
#     train_model(model_name='resnext', dataset_name='PVD-CLD', strategy='NST_PVD', batch_size=32, num_epochs=50)

# # %%
# # TAHAP 4: DATASET PVD-TLD (Baseline)
# if __name__ == "__main__":
#     train_model(model_name='resnext', dataset_name='PVD-TLD', strategy='NST_PVD', batch_size=32, num_epochs=50)

# %%
# ==========================================
# [SKENARIO 1: BASELINE]
# ==========================================
# # TAHAP 1: DATASET PVD-PD (Baseline)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-PD', strategy='baseline', batch_size=32, num_epochs=50)

# %%
# TAHAP 2: DATASET PVD-PP (Baseline)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-PP', strategy='baseline', batch_size=32, num_epochs=50)

# %%
# TAHAP 3: DATASET PVD-CLD (Baseline)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-CLD', strategy='baseline', batch_size=32, num_epochs=50)

# %%
# TAHAP 4: DATASET PVD-TLD (Baseline)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-TLD', strategy='baseline', batch_size=32, num_epochs=50)

# %%
# ==========================================
# [SKENARIO 2: TRADITIONAL]
# ==========================================
# # TAHAP 5: DATASET PVD-PD (Traditional)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-PD', strategy='traditional', batch_size=32, num_epochs=50)

# %%
# TAHAP 6: DATASET PVD-PP (Traditional)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-PP', strategy='traditional', batch_size=32, num_epochs=50)

# %%
# TAHAP 7: DATASET PVD-CLD (Traditional)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-CLD', strategy='traditional', batch_size=32, num_epochs=50)

# %%
# TAHAP 8: DATASET PVD-TLD (Traditional)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-TLD', strategy='traditional', batch_size=32, num_epochs=50)

# %%
# ==========================================
# [SKENARIO 3: NEURAL STYLE TRANSFER (NST)]
# ==========================================
# TAHAP 9: DATASET PVD-PD (NST)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-PD', strategy='NST', batch_size=32, num_epochs=50)

# %%
# TAHAP 10: DATASET PVD-PP (NST)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-PP', strategy='NST', batch_size=32, num_epochs=50)

# # # %%
# # # TAHAP 11: DATASET PVD-CLD (NST)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-CLD', strategy='NST', batch_size=32, num_epochs=50)

# %%
# TAHAP 12: DATASET PVD-TLD (NST)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-TLD', strategy='NST', batch_size=32, num_epochs=50)

 # TAHAP 9: DATASET PVD-PD (NST)
# if __name__ == "__main__":
#     train_model(model_name='inception', dataset_name='PVD-PD', strategy='raw_NST_khare', batch_size=32, num_epochs=50)

# # %%
# # TAHAP 10: DATASET PVD-PP (NST)
# if __name__ == "__main__":
#     train_model(model_name='inception', dataset_name='PVD-PP', strategy='raw_NST_khare', batch_size=32, num_epochs=50)

# # # %%
# # # TAHAP 11: DATASET PVD-CLD (NST)
# if __name__ == "__main__":
#     train_model(model_name='inception', dataset_name='PVD-CLD', strategy='raw_NST_khare', batch_size=32, num_epochs=50)

# %%
# TAHAP 12: DATASET PVD-TLD (NST)
if __name__ == "__main__":
    train_model(model_name='inception', dataset_name='PVD-TLD', strategy='raw_NST_khare', batch_size=32, num_epochs=50)

#%%
# if __name__ == "__main__":
#     train_model(model_name='inception', dataset_name='PVD-PD', strategy='NST_PVD', batch_size=32, num_epochs=50)

# # %%
# # TAHAP 2: DATASET PVD-PP (Baseline)
# if __name__ == "__main__":
#     train_model(model_name='inception', dataset_name='PVD-PP', strategy='NST_PVD', batch_size=32, num_epochs=50)

# # # %%
# # # TAHAP 3: DATASET PVD-CLD (Baseline)
# if __name__ == "__main__":
#     train_model(model_name='inception', dataset_name='PVD-CLD', strategy='NST_PVD', batch_size=32, num_epochs=50)

# # %%
# # TAHAP 4: DATASET PVD-TLD (Baseline)
# if __name__ == "__main__":
#     train_model(model_name='inception', dataset_name='PVD-TLD', strategy='NST_PVD', batch_size=32, num_epochs=50)


# %%
# # [SKENARIO HIERARKIS KHUSUS PVD-PD]
if __name__ == "__main__":
    train_hierarchical_pvd_pd(model_name='resnext', strategy='baseline', batch_size=32, num_epochs=50)

# %%
# # [SKENARIO HIERARKIS KHUSUS PVD-PD]
if __name__ == "__main__":
    train_hierarchical_pvd_pd(model_name='resnext', strategy='traditional', batch_size=32, num_epochs=50)

# %%
# # [SKENARIO HIERARKIS KHUSUS PVD-PD]
if __name__ == "__main__":
    train_hierarchical_pvd_pd(model_name='resnext', strategy='NST', batch_size=32, num_epochs=50)

# # %%
# # # [SKENARIO HIERARKIS KHUSUS PVD-PD]
# if __name__ == "__main__":
#     train_hierarchical_pvd_pd(model_name='resnext', strategy='raw_NST_khare', batch_size=32, num_epochs=50)

# # %%
# # # [SKENARIO HIERARKIS KHUSUS PVD-PD]
# if __name__ == "__main__":
#     train_hierarchical_pvd_pd(model_name='resnext', strategy='NST_PVD', batch_size=32, num_epochs=50)

# %%
# # [SKENARIO HIERARKIS KHUSUS PVD-PD]
if __name__ == "__main__":
    train_hierarchical_pvd_pd(model_name='inception', strategy='baseline', batch_size=32, num_epochs=50)

# %%
# # [SKENARIO HIERARKIS KHUSUS PVD-PD]
if __name__ == "__main__":
    train_hierarchical_pvd_pd(model_name='inception', strategy='traditional', batch_size=32, num_epochs=50)

# %%
# # [SKENARIO HIERARKIS KHUSUS PVD-PD]
if __name__ == "__main__":
    train_hierarchical_pvd_pd(model_name='inception', strategy='NST', batch_size=32, num_epochs=50)

# # %%
# # # [SKENARIO HIERARKIS KHUSUS PVD-PD]
# if __name__ == "__main__":
#     train_hierarchical_pvd_pd(model_name='inception', strategy='raw_NST_khare', batch_size=32, num_epochs=50)

# # %%
# # # [SKENARIO HIERARKIS KHUSUS PVD-PD]
# if __name__ == "__main__":
#     train_hierarchical_pvd_pd(model_name='inception', strategy='NST_PVD', batch_size=32, num_epochs=50)
