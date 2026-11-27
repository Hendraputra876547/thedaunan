import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

def split_dataset(ds_name, resolution=224):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_csv = os.path.join(base_dir, "..", "data", "03_preprocessed", str(resolution), ds_name, f"Metadata_{ds_name}.csv")
    out_dir = os.path.join(base_dir, "..", "data", "04_split", str(resolution), ds_name)
    
    if not os.path.exists(input_csv):
        print(f"Skipping {ds_name}: CSV tidak ditemukan di {input_csv}")
        return
        
    print(f"\nMelakukan Splitting (80-10-10) untuk Dataset: {ds_name} (Res: {resolution})")
    df = pd.read_csv(input_csv)
    
    # Kunci utama untuk Grouping adalah 'absolute_path' dari gambar RAW aslinya
    # Kita buat grup ID dari absolute_path tersebut
    df['group_id'] = df.groupby('absolute_path').ngroup()
    
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, temp_idx = next(gss1.split(df, groups=df['group_id']))
    
    df_train = df.iloc[train_idx]
    df_temp = df.iloc[temp_idx]
    
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    val_idx, test_idx = next(gss2.split(df_temp, groups=df_temp['group_id']))
    
    df_val = df_temp.iloc[val_idx]
    df_test = df_temp.iloc[test_idx]
    
    # Buat direktori output
    os.makedirs(out_dir, exist_ok=True)
    
    # Simpan ke CSV
    df_train.drop(columns=['group_id']).to_csv(os.path.join(out_dir, "train.csv"), index=False)
    df_val.drop(columns=['group_id']).to_csv(os.path.join(out_dir, "val.csv"), index=False)
    df_test.drop(columns=['group_id']).to_csv(os.path.join(out_dir, "test.csv"), index=False)
    
    # Cetak Hasilnya
    total = len(df)
    print(f"  Total Data Asli : {total} Daun")
    print(f"  Training (80%)  : {len(df_train)} Daun ({len(df_train)/total*100:.1f}%)")
    print(f"  Validation (10%): {len(df_val)} Daun ({len(df_val)/total*100:.1f}%)")
    print(f"  Testing (10%)   : {len(df_test)} Daun ({len(df_test)/total*100:.1f}%)")
    print(f"  Tersimpan di    : {out_dir}")


if __name__ == "__main__":
    datasets = ["PVD-PD", "PVD-PP", "PVD-CLD", "PVD-TLD"]
    resolutions = [224, 299]
    
    for ds in datasets:
        for res in resolutions:
            split_dataset(ds, res)
            
    print("\nPROSES SPLIT DATA SELESAI! 🚀")
