import os
import pandas as pd

# Mapping of Plant Pathology 2021 classes to PlantVillage format
MAPPING = {
    "scab": "Apple___Apple_scab",
    "healthy": "Apple___healthy",
    "rust": "Apple___Cedar_apple_rust",
    "frog_eye_leaf_spot": "Apple___Black_rot",
}

def fuse_metadata():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fused_dir = os.path.join(base_dir, "data", "02_fused")
    os.makedirs(fused_dir, exist_ok=True)

    pvd_csv = os.path.join(fused_dir, "plant_village_color_metadata.csv")
    pp_csv = os.path.join(fused_dir, "metadata_plantpathology.csv")
    output_dir = os.path.join(fused_dir, "PVD-PP")
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, "Dataset PVD-PP.csv")

    df_pvd = pd.read_csv(pvd_csv)
    
    df_pp = pd.read_csv(pp_csv)

    # 1. Process Plant Pathology labels (handle comma-separated strings, explode to rows, map to PlantVillage names)
    if 'label' in df_pp.columns:
        df_pp['label'] = df_pp['label'].astype(str).str.split(r',\s*')
        df_pp = df_pp.explode('label')
        df_pp['label'] = df_pp['label'].map(MAPPING)

    # 2. Keep only labels that exist in BOTH datasets (Intersection)
    valid_pp_labels = set(df_pp['label'].dropna().unique())
    valid_pv_labels = set(df_pvd['label'].dropna().unique())
    common_labels = valid_pp_labels.intersection(valid_pv_labels)
    df_pp = df_pp[df_pp['label'].isin(common_labels)].copy()
    df_pvd = df_pvd[df_pvd['label'].isin(common_labels)].copy()

    # 3. Generate missing columns for Plant Pathology to match PlantVillage schema
    if 'label' in df_pp.columns:
        df_pp['crop'] = df_pp['label'].apply(lambda x: x.split('___')[0] if pd.notnull(x) else None)
        df_pp['disease'] = df_pp['label'].apply(lambda x: x.split('___')[1] if pd.notnull(x) else None)
    
    if 'image_id' in df_pp.columns and 'label' in df_pp.columns:
        df_pp['leaf_id'] = df_pp['label'].astype(str) + ":::" + df_pp['image_id'].astype(str)

    # 4. Add source identifier and filter columns to standard schema
    df_pp['dataset'] = 'PlantPathology'
    df_pvd['dataset'] = 'PlantVillage'
    
    expected_cols = ["absolute_path", "relative_path", "label", "crop", "disease", "leaf_id", "split", "dataset"]
    
    # Ensure all expected columns exist in df_pp before filtering
    for col in expected_cols:
        if col not in df_pp.columns:
            df_pp[col] = None
            
    df_pp = df_pp[expected_cols]
    df_pvd = df_pvd[expected_cols]

    # 5. Fuse datasets
    df_fused = pd.concat([df_pvd, df_pp], ignore_index=True)

    df_fused.to_csv(output_csv, index=False)

    print(f"Sukses menggabungkan {len(df_pvd)} PlantVillage records dan {len(df_pp)} PlantPathology records ke dalam:\n    {output_csv}")

if __name__ == "__main__":
    fuse_metadata()