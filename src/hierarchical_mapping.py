"""
Script: hierarchical_mapping.py
Fungsi: Mempersiapkan pondasi untuk Hierarchical Classification (Multi-Task Learning) di masa depan.

Penjelasan: 
Saat ini skripsi menggunakan Flat Classification (1 cabang prediksi, misal menebak 30 kelas sekaligus).
Ke depannya, jika ingin mengembangkan Hierarchical Classification, model AI akan memiliki 2 cabang prediksi (Branching):
- Cabang 1 (Level 1): Menebak jenis tanaman (Crop) -> misal: Tomato, Apple, Corn.
- Cabang 2 (Level 2): Menebak jenis penyakit (Disease) -> misal: Late_blight, Healthy, Rust.

Script ini memecah label flat `Crop___Disease` menjadi format hierarki yang siap dimasukkan ke dalam arsitektur Multi-Task.
"""

import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import os

def parse_hierarchical_label(flat_label):
    """
    Memecah flat label seperti 'Tomato___Late_blight' menjadi (Crop, Disease).
    """
    if "___" in str(flat_label):
        parts = flat_label.split("___")
        crop = parts[0]
        disease = parts[1]
        return crop, disease
    else:
        # Fallback jika format berbeda
        return "Unknown", str(flat_label)

def get_hierarchical_mappings(df):
    """
    Menghasilkan dictionary untuk memetakan nama Tanaman dan Penyakit menjadi angka (Index/ID).
    """
    unique_flat_labels = sorted(df['label'].dropna().unique())
    
    crop_classes = set()
    disease_classes = set()
    
    for label in unique_flat_labels:
        crop, disease = parse_hierarchical_label(label)
        crop_classes.add(crop)
        disease_classes.add(disease)
        
    crop_to_idx = {crop: idx for idx, crop in enumerate(sorted(crop_classes))}
    disease_to_idx = {disease: idx for idx, disease in enumerate(sorted(disease_classes))}
    
    return crop_to_idx, disease_to_idx

# =========================================================
# IMPLEMENTASI DATASET UNTUK HIERARCHICAL
# =========================================================
class HierarchicalPlantDataset(Dataset):
    def __init__(self, dataframe, crop_to_idx, disease_to_idx, resolution=224, transform=None):
        """
        Dataset ini akan me-return 2 target sekaligus: (crop_label, disease_label).
        Nantinya arsitektur (misal ResNet) harus dimodifikasi bagian ujung (FC layer)-nya
        untuk memiliki 2 output terpisah. (Ini akan dibahas kalau kamu siap beralih ke Hierarchical).
        """
        self.df = dataframe.reset_index(drop=True)
        self.crop_to_idx = crop_to_idx
        self.disease_to_idx = disease_to_idx
        self.resolution = resolution
        self.transform = transform
        self.path_col = f'processed_path_{resolution}'

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = str(row[self.path_col])
        
        # Buka gambar
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
            
        # Parse Hierarchical Labels
        flat_label = row['label']
        crop_name, disease_name = parse_hierarchical_label(flat_label)
        
        # Convert string label menjadi angka (Tensor)
        crop_target = torch.tensor(self.crop_to_idx[crop_name], dtype=torch.long)
        disease_target = torch.tensor(self.disease_to_idx[disease_name], dtype=torch.long)
        
        # Perhatikan bahwa kita me-return TIGA item (bukan dua seperti flat classification)
        return image, crop_target, disease_target

if __name__ == "__main__":
    print("Script Hierarchical Classification Template Ready! 📁")
    print("Saat ini kita tetap pakai Flat Classification untuk training awal.")
    print("Jika suatu saat model Flat mentok akurasinya, kita tinggal panggil file ini untuk upgrade ke Hierarchical!")
