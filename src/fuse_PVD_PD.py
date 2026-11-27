import os
import pandas as pd

# Mapping of PlantDoc classes to PlantVillage format
MAPPING = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Potato leaf": "Potato___healthy",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf": "Tomato___healthy",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf black rot": "Grape___Black_rot",
    "grape leaf": "Grape___healthy",
}

def fuse_metadata():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fused_dir = os.path.join(base_dir, "data", "02_fused")
    os.makedirs(fused_dir, exist_ok=True)

    pvd_csv = os.path.join(fused_dir, "plant_village_color_metadata.csv")
    pd_csv = os.path.join(fused_dir, "metadata_plantdoc.csv")
    output_dir = os.path.join(fused_dir, "PVD-PD")
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, "Dataset PVD-PD.csv")

    df_pvd = pd.read_csv(pvd_csv)
    
    # Lakukan Stratified Random Sampling sebesar 20% pada dataset PlantVillage
    # dengan mempertahankan proporsi (distribusi) dari masing-masing label.
    df_pvd = df_pvd.groupby('label').sample(frac=0.20, random_state=42).reset_index(drop=True)
    
    df_pd = pd.read_csv(pd_csv)

    # 1. Process PlantDoc labels (handle comma-separated strings, explode to rows, map to PlantVillage names)
    if 'label' in df_pd.columns:  
        df_pd['label'] = df_pd['label'].astype(str).str.split(r',\s*')
        df_pd = df_pd.explode('label')
        df_pd['label'] = df_pd['label'].map(MAPPING)

    # 2. Filter dataset:
    # - Dari PlantDoc: Hanya ambil baris yang berhasil di-mapping (bukan NaN)
    df_pd = df_pd.dropna(subset=['label']).copy()
    valid_pd_labels = set(df_pd['label'].unique())
    df_pvd = df_pvd[df_pvd['label'].apply(lambda x: (x in valid_pd_labels) or ('healthy' in str(x).lower()))].copy()
    # 3. Generate missing columns for PlantDoc to match PlantVillage schema
    if 'label' in df_pd.columns:
        df_pd['crop'] = df_pd['label'].apply(lambda x: x.split('___')[0] if pd.notnull(x) else None)
        df_pd['disease'] = df_pd['label'].apply(lambda x: x.split('___')[1] if pd.notnull(x) else None)
    
    if 'image_id' in df_pd.columns and 'label' in df_pd.columns:
        df_pd['leaf_id'] = df_pd['label'].astype(str) + ":::" + df_pd['image_id'].astype(str)

    # 4. Add source identifier and filter columns to standard schema
    df_pd['dataset'] = 'PlantDoc'
    df_pvd['dataset'] = 'PlantVillage'
    
    expected_cols = ["absolute_path", "relative_path", "label", "crop", "disease", "leaf_id", "split", "dataset"]
    
    # Ensure all expected columns exist in df_pd before filtering
    for col in expected_cols:
        if col not in df_pd.columns:
            df_pd[col] = None
            
    df_pd = df_pd[expected_cols]
    df_pvd = df_pvd[expected_cols]

    # 5. Fuse datasets
    df_fused = pd.concat([df_pvd, df_pd], ignore_index=True)

    df_fused.to_csv(output_csv, index=False)

    print(f"Sukses menggabungkan {len(df_pvd)} PlantVillage records dan {len(df_pd)} PlantDoc records ke dalam:\n    {output_csv}")

if __name__ == "__main__":
    fuse_metadata()