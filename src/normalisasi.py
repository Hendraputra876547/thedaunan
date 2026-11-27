import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ==========================================
# 1. DEFINISI NORMALISASI (IMAGE-NET STANDARD)
# ==========================================
data_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])

# ==========================================
# 2. PEMBUATAN CUSTOM DATASET YANG DINAMIS
# ==========================================
class PlantDataset(Dataset):
    def __init__(self, csv_file, resolution=224, transform=None):
        """
        Membaca file CSV hasil dari preprocessing.py
        Parameter `resolution` menentukan kolom path mana yang akan dibaca (224 atau 299)
        """
        self.csv_dir = os.path.dirname(csv_file)
        self.data_frame = pd.read_csv(csv_file)
        self.transform = transform
        
        # Validasi resolusi
        if resolution not in [224, 299]:
            raise ValueError("Resolusi harus 224 atau 299")
        self.resolution = resolution
        self.path_column = f'processed_path_{self.resolution}'

        # Buat dictionary pemetaan label ke angka (0, 1, 2, dst)
        unique_labels = sorted(self.data_frame['label'].unique())
        self.label_map = {label: idx for idx, label in enumerate(unique_labels)}
        self.num_classes = len(unique_labels)

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.data_frame.iloc[idx]
        
        # ---------------------------------------------------------
        # 1. PRIORITAS BACA KOLOM (Segmented -> Augmented -> Processed)
        # ---------------------------------------------------------
        col_segmented = f'segmented_path_{self.resolution}'
        col_augmented = f'augmented_path_{self.resolution}'
        col_processed = f'processed_path_{self.resolution}'
        
        if col_segmented in row and pd.notna(row[col_segmented]) and row[col_segmented] != "None":
            raw_path = str(row[col_segmented])
        elif col_augmented in row and pd.notna(row[col_augmented]) and row[col_augmented] != "None":
            raw_path = str(row[col_augmented])
        else:
            raw_path = str(row[col_processed])
            
        # ---------------------------------------------------------
        # 2. DETEKSI ENVIRONMENT & TRANSLATE PATH WINDOWS -> LINUX
        # ---------------------------------------------------------
        import sys, os
        img_path = raw_path
        if 'google.colab' in sys.modules or os.path.exists('/content'):
            # Ganti backslash Windows (\) jadi slash Linux (/)
            linux_path = raw_path.replace('\\', '/')
            if os.path.exists('/kaggle'):
                if '06_segmented' in linux_path:
                    sub = '06_segmented' + linux_path.split('06_segmented')[-1]
                    img_path = f"/kaggle/input/augmented-raw-nst-khare/{sub}"
                elif '05_augmented' in linux_path:
                    sub = '05_augmented' + linux_path.split('05_augmented')[-1]
                    img_path = f"/kaggle/input/augmented-raw-nst-khare/{sub}"
                elif '/data/' in linux_path:
                    sub = linux_path.split('/data/')[-1]
                    img_path = f"/kaggle/input/augmented-raw-nst-khare/{sub}"
                else:
                    img_path = linux_path
            else:
                img_path = raw_path

        # ---------------------------------------------------------
        # 3. LOAD GAMBAR
        # ---------------------------------------------------------
        image = Image.open(img_path).convert('RGB')
        label = self.label_map[row['label']]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label


# ==========================================
# 3. UJI COBA SCRIPT UNTUK SEMUA DATASET & RESOLUSI
# ==========================================
if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    datasets = ["PVD-PD", "PVD-PP", "PVD-CLD", "PVD-TLD"]
    resolutions = [224, 299]
    
    for ds_name in datasets:
        print(f"\n{'='*50}")
        print(f"Mengecek Dataset: {ds_name}")
        print(f"{'='*50}")
        
        for res in resolutions:
            csv_path = os.path.join(base_dir, "..", "data", "03_preprocessed", str(res), ds_name, f"Metadata_{ds_name}.csv")
            
            if not os.path.exists(csv_path):
                print(f"⚠️ [Skip] CSV tidak ditemukan untuk resolusi {res}: {csv_path}")
                continue
                
            print(f"--> Load {ds_name} (Resolusi {res}x{res})...")
            dataset = PlantDataset(csv_file=csv_path, resolution=res, transform=data_transforms)
            
            # Ambil sampel pertama
            sample_img, sample_label = dataset[0]
            
            print(f"    Total Gambar  : {len(dataset)}")
            print(f"    Total Kelas   : {dataset.num_classes}")
            print(f"    Shape Tensor  : {sample_img.shape} (Benar!" if sample_img.shape[1] == res else f"Salah shape!)")
            print(f"    Min/Max Pixel : {sample_img.min():.4f} / {sample_img.max():.4f}")
            print("-" * 30)
