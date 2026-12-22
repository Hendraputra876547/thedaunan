import pandas as pd

PATHOGEN_MAP = {
    'healthy': 'Healthy',
    'apple_scab': 'Fungi',
    'cedar_apple_rust': 'Fungi',
    'cercospora_leaf_spot': 'Fungi',
    'common_rust': 'Fungi',
    'northern_leaf_blight': 'Fungi',
    'black_rot': 'Fungi',
    'early_blight': 'Fungi',
    'late_blight': 'Fungi',        # Oomycete, dikelompokkan ke Fungi secara praktis
    'powdery_mildew': 'Fungi',
    'leaf_mold': 'Fungi',
    'septoria_leaf_spot': 'Fungi',
    'target_spot': 'Fungi',       
    'bacterial_spot': 'Bacteria',
    'spider_mites': 'Pest',
    'yellow_leaf_curl_virus': 'Virus',
    'mosaic_virus': 'Virus',
}

def get_pathogen(disease: str) -> str:
    d = str(disease).lower()
    for key, grp in PATHOGEN_MAP.items():
        if key in d:
            return grp
    return 'Unknown'

def update_csv(filepath: str, output_path: str):
    df = pd.read_csv(filepath)
    df['pathogen_group'] = df['disease'].apply(get_pathogen)
    df['hierarchical_label'] = df['crop'] + '___' + df['pathogen_group'] + '___' + df['disease']
    
    # Cek apakah ada yang belum terpetakan
    unknown = df[df['pathogen_group'] == 'Unknown']['disease'].unique()
    if len(unknown) > 0:
        print(f"[PERINGATAN] Kelas belum terpetakan di {filepath}: {unknown}")
    else:
        print(f"[OK] {filepath} -> {len(df)} baris beres!")
        
    df.to_csv(output_path, index=False)

# Pakai prefix r"..." untuk path Windows + tambahkan koma di baris NST 224
files = [
    r"D:\College\SKRIPSI\code-skripsi\data\06_segmented\asli\224\PVD-TLD\test.csv",
    r"D:\College\SKRIPSI\code-skripsi\data\06_segmented\asli\224\PVD-TLD\val.csv",
    r"D:\College\SKRIPSI\code-skripsi\data\06_segmented\asli\299\PVD-TLD\test.csv",
    r"D:\College\SKRIPSI\code-skripsi\data\06_segmented\asli\299\PVD-TLD\val.csv",
    r"D:\College\SKRIPSI\code-skripsi\data\06_segmented\baseline\224\PVD-TLD\train_segmented_PVD-TLD.csv",
    r"D:\College\SKRIPSI\code-skripsi\data\06_segmented\baseline\299\PVD-TLD\train_segmented_PVD-TLD.csv",
    r"D:\College\SKRIPSI\code-skripsi\data\06_segmented\traditional\224\PVD-TLD\train_segmented_PVD-TLD.csv",
    r"D:\College\SKRIPSI\code-skripsi\data\06_segmented\traditional\299\PVD-TLD\train_segmented_PVD-TLD.csv",
    r"D:\College\SKRIPSI\code-skripsi\data\06_segmented\NST\224\PVD-TLD\train_segmented_PVD-TLD.csv",
    r"D:\College\SKRIPSI\code-skripsi\data\06_segmented\NST\299\PVD-TLD\train_segmented_PVD-TLD.csv",
]

for f in files:
    update_csv(f, f.replace('.csv', '_hierarchical.csv'))