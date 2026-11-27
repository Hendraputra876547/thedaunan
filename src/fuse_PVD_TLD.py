import os
import pandas as pd

# Mapping of Tomato Leaf Disease classes to PlantVillage format
MAPPING = {
    "Early_blight": "Tomato___Early_blight",
    "Late_blight": "Tomato___Late_blight",
    "Leaf_Mold": "Tomato___Leaf_Mold",
    "Bacterial_spot": "Tomato___Bacterial_spot",
    "Target_Spot": "Tomato___Target_Spot",
    "Healthy": "Tomato___healthy"
}

def fuse_metadata():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fused_dir = os.path.join(base_dir, "data", "02_fused")
    os.makedirs(fused_dir, exist_ok=True)

    pvd_csv = os.path.join(fused_dir, "plant_village_color_metadata.csv")
    tv_csv = os.path.join(fused_dir, "metadata_tomato_leaf_disease.csv")
    
    # Dataset PVD-TLD (Tomato Leaf Disease)
    output_dir = os.path.join(fused_dir, "PVD-TLD")
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, "Dataset PVD-TLD.csv")

    if not os.path.exists(pvd_csv):
        print(f"Error: {pvd_csv} tidak ditemukan.")
        return
    if not os.path.exists(tv_csv):
        print(f"Error: {tv_csv} tidak ditemukan. Harap jalankan download_tomato_leaf_disease.py terlebih dahulu.")
        return

    df_pvd = pd.read_csv(pvd_csv)
    df_tv = pd.read_csv(tv_csv)

    # 1. Process Tomato Leaf Disease labels
    if 'label' in df_tv.columns:
        # Menangani multiple label (koma separated) dengan mengambil yang pertama,
        # Atau melakukan explode jika kita ingin mempertahankan gambar untuk setiap label
        df_tv['label'] = df_tv['label'].astype(str).str.split(r',\s*')
        df_tv = df_tv.explode('label')
        df_tv['label'] = df_tv['label'].map(MAPPING)

    # 2. Keep only labels that exist in BOTH datasets (Intersection)
    valid_tv_labels = set(df_tv['label'].dropna().unique())
    valid_pv_labels = set(df_pvd['label'].dropna().unique())
    common_labels = valid_tv_labels.intersection(valid_pv_labels)

    df_tv = df_tv[df_tv['label'].isin(common_labels)].copy()
    df_pvd = df_pvd[df_pvd['label'].isin(common_labels)].copy()

    # 3. Generate missing columns for Tomato Village to match PlantVillage schema
    if 'label' in df_tv.columns:
        df_tv['crop'] = df_tv['label'].apply(lambda x: x.split('___')[0] if pd.notnull(x) else None)
        df_tv['disease'] = df_tv['label'].apply(lambda x: x.split('___')[1] if pd.notnull(x) else None)
    
    if 'image_id' in df_tv.columns and 'label' in df_tv.columns:
        df_tv['leaf_id'] = df_tv['label'].astype(str) + ":::" + df_tv['image_id'].astype(str)

    # 4. Add source identifier and filter columns to standard schema
    df_tv['dataset'] = 'TomatoLeafDisease'
    df_pvd['dataset'] = 'PlantVillage'
    
    expected_cols = ["absolute_path", "relative_path", "label", "crop", "disease", "leaf_id", "split", "dataset"]
    
    # Ensure all expected columns exist in df_tv before filtering
    for col in expected_cols:
        if col not in df_tv.columns:
            df_tv[col] = None
            
    df_tv = df_tv[expected_cols]
    df_pvd = df_pvd[expected_cols]

    # 5. Fuse datasets
    df_fused = pd.concat([df_pvd, df_tv], ignore_index=True)

    df_fused.to_csv(output_csv, index=False)

    print(f"Sukses menggabungkan {len(df_pvd)} PlantVillage records dan {len(df_tv)} TomatoLeafDisease records ke dalam:\n    {output_csv}")

if __name__ == "__main__":
    fuse_metadata()
