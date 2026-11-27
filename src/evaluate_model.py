# %%
import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import label_binarize
from sklearn.metrics import precision_recall_curve, average_precision_score

# Import dataset dari normalisasi kita
from normalisasi import PlantDataset, data_transforms

# ==========================================
# FUNGSI EVALUASI UTAMA
# ==========================================
def evaluate_model(model_name, dataset_name, strategy, batch_size=32):
    print(f"\n{'='*60}")
    print(f"📊 MEMULAI EVALUASI MODEL: {model_name.upper()}")
    print(f"Dataset: {dataset_name} | Skenario Training: {strategy.upper()}")
    print(f"{'='*60}")

    resolution = 299 if model_name.lower() == 'inception' else 224
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 1. LOAD TEST DATASET (Data 10% yang belum pernah dilihat model!)
    test_csv = os.path.join(base_dir, "..", "data", "04_split", str(resolution), dataset_name, "test.csv")
    if not os.path.exists(test_csv):
        print(f"File Test CSV tidak ditemukan: {test_csv}")
        return
        
    test_dataset = PlantDataset(test_csv, resolution=resolution, transform=data_transforms)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    num_classes = test_dataset.num_classes
    class_names = list(test_dataset.label_map.keys()) # Array nama penyakit
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Menggunakan Device: {device} | Total Kelas: {num_classes}")

    # 2. INISIALISASI ARSITEKTUR KOSONG
    if model_name.lower() == 'inception':
        model = models.inception_v3(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
    elif model_name.lower() == 'resnext':
        model = models.resnext50_32x4d(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError("Model tidak dikenali!")

    # 3. LOAD BEST WEIGHTS HASIL TRAINING
    weights_path = os.path.join(base_dir, "..", "models", f"best_{model_name}_{dataset_name}_{strategy}.pth")
    if not os.path.exists(weights_path):
        print(f"Bobot model belum ada! Jalankan train_model.py dulu. ({weights_path})")
        return
        
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)
    model.eval()
    print("✅ Berhasil memuat bobot model terbaik dari skenario ini!\n")

    # 4. INFERENSI (PREDIKSI TEST SET)
    all_preds = []
    all_labels = []
    all_probs = [] # Untuk grafik PR-Curve

    print("Sedang melakukan prediksi pada Test Set...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1) # Dapatkan probabilitas (0.0 - 1.0)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 5. KALKULASI METRIK (Sesuai Bab 3.8.1 Proposal)
    print("\n" + "="*40)
    print("HASIL EVALUASI KINERJA MODEL (FLAT CLASSIFICATION)")
    print("="*40)
    
    acc = accuracy_score(all_labels, all_preds)
    
    # Menghitung Precision, Recall, F1 secara keseluruhan
    # (Menggunakan Macro & Weighted Averaged persis seperti proposal)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    print(f"Accuracy Global     : {acc*100:.2f}%")
    print(f"Macro-Averaged F1   : {macro_f1*100:.2f}%")
    print(f"Weighted-Averaged F1: {weighted_f1*100:.2f}%\n")
    
    print("Detail Performa per Kelas Penyakit:")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

    # ==========================================
    # VISUALISASI 1: CONFUSION MATRIX
    # ==========================================
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(15, 12))
    sns.heatmap(cm, annot=False, cmap='Blues', fmt='d', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix: {model_name.upper()} ({strategy.upper()})')
    plt.ylabel('Ground Truth (Aktual)')
    plt.xlabel('Prediksi Model')
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "..", "models", f"CM_{model_name}_{dataset_name}_{strategy}.png"))
    plt.show()

    # ==========================================
    # VISUALISASI 2: PRECISION-RECALL (PR) CURVE
    # ==========================================
    # (Sesuai Proposal: Karena kelas highly imbalanced, PR-Curve lebih informatif dari ROC)
    all_labels_bin = label_binarize(all_labels, classes=range(num_classes))
    all_probs_np = np.array(all_probs)
    
    plt.figure(figsize=(12, 10))
    # Hitung rata-rata PR-Curve secara global (Micro-average)
    precision, recall, _ = precision_recall_curve(all_labels_bin.ravel(), all_probs_np.ravel())
    avg_precision = average_precision_score(all_labels_bin, all_probs_np, average="micro")
    
    plt.plot(recall, precision, color='b', lw=2, label=f'Micro-average PR Curve (Area = {avg_precision:.2f})')
    
    plt.xlabel('Recall (Sensitivity)')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve: {model_name.upper()} ({strategy.upper()})')
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.savefig(os.path.join(base_dir, "..", "models", f"PR_Curve_{model_name}_{dataset_name}_{strategy}.png"))
    plt.show()

# %%
if __name__ == "__main__":
    # Contoh Evaluasi untuk Skenario Traditional (PVD-PD)
    evaluate_model(
        model_name='resnext',
        dataset_name='PVD-PD',
        strategy='traditional',
        batch_size=32
    )
