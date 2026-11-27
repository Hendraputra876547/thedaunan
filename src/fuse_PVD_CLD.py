import os
import pandas as pd

# Mapping of Corn Leaf Disease classes to PlantVillage format
MAPPING = {
    "Common_Rust": "Corn_(maize)___Common_rust_",
    "Healthy": "Corn_(maize)___healthy",
    "Blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Gray_Leaf_Spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"
}

def fuse_metadata():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fused_dir = os.path.join(base_dir, "data", "02_fused")
    os.makedirs(fused_dir, exist_ok=True)

    pvd_csv = os.path.join(fused_dir, "plant_village_color_metadata.csv")
    cld_csv = os.path.join(fused_dir, "metadata_corn_leaf_disease.csv")
    output_dir = os.path.join(fused_dir, "PVD-CLD")
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, "Dataset PVD-CLD.csv")

    df_pvd = pd.read_csv(pvd_csv)
    
    df_cld = pd.read_csv(cld_csv)

    # 1. Process Corn Leaf Disease labels
    if 'label' in df_cld.columns:
        df_cld['label'] = df_cld['label'].map(MAPPING)

    # 2. Keep only labels that exist in BOTH datasets (Intersection)
    valid_cld_labels = set(df_cld['label'].dropna().unique())
    valid_pv_labels = set(df_pvd['label'].dropna().unique())
    common_labels = valid_cld_labels.intersection(valid_pv_labels)

    df_cld = df_cld[df_cld['label'].isin(common_labels)].copy()
    df_pvd = df_pvd[df_pvd['label'].isin(common_labels)].copy()

    # 3. Generate missing columns for Corn Leaf Disease to match PlantVillage schema
    if 'label' in df_cld.columns:
        df_cld['crop'] = df_cld['label'].apply(lambda x: x.split('___')[0] if pd.notnull(x) else None)
        df_cld['disease'] = df_cld['label'].apply(lambda x: x.split('___')[1] if pd.notnull(x) else None)
    
    if 'image_id' in df_cld.columns and 'label' in df_cld.columns:
        df_cld['leaf_id'] = df_cld['label'].astype(str) + ":::" + df_cld['image_id'].astype(str)

    # 4. Add source identifier and filter columns to standard schema
    df_cld['dataset'] = 'CornLeafDisease'
    df_pvd['dataset'] = 'PlantVillage'
    
    expected_cols = ["absolute_path", "relative_path", "label", "crop", "disease", "leaf_id", "split", "dataset"]
    
    # Ensure all expected columns exist in df_cld before filtering
    for col in expected_cols:
        if col not in df_cld.columns:
            df_cld[col] = None
            
    df_cld = df_cld[expected_cols]
    df_pvd = df_pvd[expected_cols]

    # 5. Fuse datasets
    df_fused = pd.concat([df_pvd, df_cld], ignore_index=True)

    df_fused.to_csv(output_csv, index=False)

    print(f"Sukses menggabungkan {len(df_pvd)} PlantVillage records dan {len(df_cld)} CornLeafDisease records ke dalam:\n    {output_csv}")

if __name__ == "__main__":
    fuse_metadata()