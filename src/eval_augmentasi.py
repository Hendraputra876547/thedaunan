import os
import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

def compute_metrics(original, enhanced):
    # Pakai float64 khusus di MSE agar tidak kena uint8 underflow
    mse = np.mean((original.astype(np.float64) - enhanced.astype(np.float64)) ** 2)
    if mse == 0:
        return mse, float('inf'), 1.0
    psnr = cv2.PSNR(original, enhanced)
    nilai_ssim = ssim(original, enhanced, data_range=255)
    return mse, psnr, nilai_ssim

def evaluasi_augmentasi(folder_asli, folder_aug, dataset_name, resolusi, metode_name):
    all_mse = []
    all_psnr = []
    all_ssim = []

    aug_files = []
    for root, _, files in os.walk(folder_aug):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                aug_files.append(os.path.join(root, file))

    for aug_path in tqdm(aug_files, desc=f"{dataset_name} ({resolusi}) | {metode_name}", leave=False):
        file = os.path.basename(aug_path)
        rel_path = os.path.relpath(aug_path, folder_aug)
        asli_path = os.path.join(folder_asli, rel_path)

        # Fallback jika nama file augmentasi punya akhiran (misal _aug atau _nst)
        if not os.path.exists(asli_path):
            nama_dasar = file.split('_aug')[0].split('_nst')[0].split('_trad')[0]
            ext = os.path.splitext(file)[1]
            kandidat = os.path.join(folder_asli, os.path.dirname(rel_path), nama_dasar + ext)
            if os.path.exists(kandidat):
                asli_path = kandidat

        if not os.path.exists(asli_path):
            continue

        img_asli = cv2.imread(asli_path)
        img_aug = cv2.imread(aug_path)
        if img_asli is None or img_aug is None:
            continue

        if img_asli.shape[:2] != img_aug.shape[:2]:
            img_aug = cv2.resize(img_aug, (img_asli.shape[1], img_asli.shape[0]))

        grey_asli = cv2.cvtColor(img_asli, cv2.COLOR_BGR2GRAY)
        grey_aug = cv2.cvtColor(img_aug, cv2.COLOR_BGR2GRAY)

        mse, psnr, nilai_ssim = compute_metrics(grey_asli, grey_aug)
        if np.isfinite(psnr):
            all_mse.append(mse)
            all_psnr.append(psnr)
            all_ssim.append(nilai_ssim)

    return {
        'Dataset': dataset_name,
        'Resolusi': resolusi,
        'Metode': metode_name,
        'Jumlah_Gambar': len(all_psnr),
        'Mean_MSE': np.mean(all_mse) if all_mse else 0,
        'Mean_PSNR': np.mean(all_psnr) if all_psnr else 0,
        'Mean_SSIM': np.mean(all_ssim) if all_ssim else 0
    }

# ==========================================================
# JALANKAN DI KAGGLE
# ==========================================================
BASE_INPUT = "/kaggle/input/datasets/yanmarhendraputra"
hasil = []

for ds in ['PVD-PD', 'PVD-PP', 'PVD-CLD', 'PVD-TLD']:
    for res in ['224', '299']:
        path_asli = os.path.join(BASE_INPUT, "augmented-baseline", "baseline", res, ds)
        path_nst  = os.path.join(BASE_INPUT, "augmented-nst", "NST", res, ds)
        path_trad = os.path.join(BASE_INPUT, "augmented-traditional", "traditional", res, ds)

        if os.path.exists(path_nst):
            hasil.append(evaluasi_augmentasi(path_asli, path_nst, ds, res, "NST"))
        if os.path.exists(path_trad):
            hasil.append(evaluasi_augmentasi(path_asli, path_trad, ds, res, "Tradisional"))

df_hasil = pd.DataFrame(hasil)
print("\n", df_hasil.to_string(index=False))
df_hasil.to_csv("/kaggle/working/hasil_psnr_ssim.csv", index=False)