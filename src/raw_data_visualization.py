#%%
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches

#%%
# Data dari Tabel 3.1 PVD-PD (30 Kelas)
labels = [
    'Apple - Scab', 'Apple - Cedar rust', 'Apple - Healthy',
    'Blueberry - Healthy', 'Cherry - Healthy',
    'Corn - Gray leaf spot', 'Corn - Leaf blight', 'Corn - Rust', 'Corn - Healthy',
    'Grape - Leaf black rot', 'Grape - Healthy', 'Peach - Healthy',
    'Pepper Bell - Spot', 'Pepper Bell - Healthy',
    'Potato - Early blight', 'Potato - Late blight', 'Potato - Healthy',
    'Raspberry - Healthy', 'Soybean - Healthy', 'Squash - Powdery mildew',
    'Strawberry - Healthy',
    'Tomato - Bacterial spot', 'Tomato - Early blight', 'Tomato - Late blight',
    'Tomato - Mold', 'Tomato - Septoria spot', 'Tomato - Spider mites',
    'Tomato - Yellow virus', 'Tomato - Mosaic virus', 'Tomato - Healthy'
]

pvd_counts = [126, 55, 329, 300, 171, 103, 197, 238, 232, 236, 85, 72, 199, 296, 200, 200, 30, 74, 1018, 367, 91, 425, 200, 382, 190, 354, 335, 1071, 75, 318]
pd_counts = [93, 88, 91, 115, 57, 68, 191, 116, 0, 64, 69, 111, 71, 61, 116, 105, 0, 119, 65, 130, 96, 110, 88, 111, 91, 151, 2, 76, 54, 63]

# Warna dasar per kelompok tanaman
base_colors = [
    '#1f77b4', '#1f77b4', '#1f77b4',  # Apple
    '#9467bd',                         # Blueberry
    '#e377c2',                         # Cherry
    '#bcbd22', '#bcbd22', '#bcbd22', '#bcbd22', # Corn
    '#8c564b', '#8c564b',             # Grape
    '#ff7f0e',                         # Peach
    '#2ca02c', '#2ca02c',             # Pepper Bell
    '#17becf', '#17becf', '#17becf', # Potato
    '#393b79',                         # Raspberry
    '#8c6d31',                         # Soybean
    '#7b4173',                         # Squash
    '#ce6dbd',                         # Strawberry
    '#d62728', '#d62728', '#d62728', '#d62728', '#d62728', '#d62728', '#d62728', '#d62728', '#d62728' # Tomato
]

fig, ax = plt.subplots(figsize=(16, 8))
width = 0.6 

# Looping pintar untuk ngecek per kelas: Mana yang lebih sedikit, itu yang ditaruh di bawah!
for i in range(len(labels)):
    val_pvd = pvd_counts[i]
    val_pd = pd_counts[i]
    color = base_colors[i]
    total = val_pvd + val_pd
    
    # Skenario 1: Jumlah PVD lebih sedikit (atau sama) dari PD -> PVD (Solid) di BAWAH, PD (Pudar) di ATAS
    if val_pvd <= val_pd:
        ax.bar(labels[i], val_pvd, width, color=color, alpha=1.0)
        ax.bar(labels[i], val_pd, width, bottom=val_pvd, color=color, alpha=0.65)
        
        # Penempatan Teks Angka
        if val_pvd > 0:
            ax.text(labels[i], val_pvd / 2, f'{val_pvd}', ha='center', va='center', rotation=90, fontsize=8, fontweight='bold', color='black')
        if val_pd > 0:
            ax.text(labels[i], val_pvd + (val_pd / 2), f'{val_pd}', ha='center', va='center', rotation=90, fontsize=8, fontweight='bold', color='black')

    # Skenario 2: Jumlah PD lebih sedikit dari PVD -> PD (Pudar) di BAWAH, PVD (Solid) di ATAS
    else:
        ax.bar(labels[i], val_pd, width, color=color, alpha=0.65)
        ax.bar(labels[i], val_pvd, width, bottom=val_pd, color=color, alpha=1.0)
        
        # Penempatan Teks Angka
        if val_pd > 0:
            ax.text(labels[i], val_pd / 2, f'{val_pd}', ha='center', va='center', rotation=90, fontsize=8, fontweight='bold', color='black')
        if val_pvd > 0:
            ax.text(labels[i], val_pd + (val_pvd / 2), f'{val_pvd}', ha='center', va='center', rotation=90, fontsize=8, fontweight='bold', color='black')
    
    # Angka TOTAL ditaruh di pucuk paling atas
    ax.text(labels[i], total + 15, f'{total}', ha='center', va='bottom', rotation=90, fontsize=9, fontweight='bold')

# Labeling & Formatting
ax.set_ylabel('Count', fontsize=12, fontweight='bold')
ax.set_title('Dataset PVD-PD', fontsize=16, fontweight='bold', pad=20)
ax.set_xticklabels(labels, fontsize=9, rotation=45, ha='right')

# Custom Legend biar dosen paham logikanya
patch_pvd = mpatches.Patch(color='#555555', alpha=1.0, label='PlantVillage (PVD)')
patch_pd = mpatches.Patch(color='#555555', alpha=0.65, label='PlantDoc (PD)')
ax.legend(handles=[patch_pvd, patch_pd], fontsize=11, loc='upper left')

ax.set_ylim(0, 1300)
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.tight_layout()
plt.show()

# %%
# Data dari Tabel PVD-PP (Apple Dataset)
labels = [
    'Apple - Scab', 
    'Apple - Black rot', 
    'Apple - Cedar rust', 
    'Apple - Healthy'
]

pvd_counts = [630, 621, 275, 1645]
pp_counts = [5712, 4352, 2077, 4624]

# Warna konsisten mengikuti tema Apple
apple_color = '#1f77b4' 

fig, ax = plt.subplots(figsize=(10, 8)) # Dilebarin dikit jadi 10x8 biar legend dan batang lebih proporsional
width = 0.6 

# Looping pintar untuk ngecek per kelas: Mana yang lebih sedikit, ditaruh di bawah!
for i in range(len(labels)):
    val_pvd = pvd_counts[i]
    val_pp = pp_counts[i]
    total = val_pvd + val_pp
    
    # Skenario 1: Jumlah PVD lebih sedikit (atau sama) dari PP -> PVD (Solid) di BAWAH, PP (Pudar) di ATAS
    if val_pvd <= val_pp:
        ax.bar(labels[i], val_pvd, width, color=apple_color, alpha=1.0)
        ax.bar(labels[i], val_pp, width, bottom=val_pvd, color=apple_color, alpha=0.65)
        
        # Penempatan Teks Angka di dalam batang
        if val_pvd > 0:
            ax.text(labels[i], val_pvd / 2, f'{val_pvd}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')
        if val_pp > 0:
            ax.text(labels[i], val_pvd + (val_pp / 2), f'{val_pp}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')

    # Skenario 2: Jumlah PP lebih sedikit dari PVD -> PP (Pudar) di BAWAH, PVD (Solid) di ATAS
    else:
        ax.bar(labels[i], val_pp, width, color=apple_color, alpha=0.65)
        ax.bar(labels[i], val_pvd, width, bottom=val_pp, color=apple_color, alpha=1.0)
        
        # Penempatan Teks Angka di dalam batang
        if val_pp > 0:
            ax.text(labels[i], val_pp / 2, f'{val_pp}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')
        if val_pvd > 0:
            ax.text(labels[i], val_pp + (val_pvd / 2), f'{val_pvd}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')
    
    # Angka TOTAL ditaruh di pucuk paling atas (Horizontal biar lebih jelas karena ribuan)
    ax.text(labels[i], total + 100, f'{total}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# Labeling & Formatting
ax.set_ylabel('Count', fontsize=12, fontweight='bold')
ax.set_title('Dataset PVD-PP', fontsize=16, fontweight='bold', pad=20)
ax.set_xticklabels(labels, fontsize=11, ha='center')

# Custom Legend pakai warna Apple (Bukan abu-abu lagi)
patch_pvd = mpatches.Patch(color=apple_color, alpha=1.0, label='PlantVillage (PVD)')
patch_pp = mpatches.Patch(color=apple_color, alpha=0.65, label='Plant-Pathology (PP)')
ax.legend(handles=[patch_pvd, patch_pp], fontsize=11, loc='upper center')

# Batasi sumbu Y biar angka total tertinggi (6342) tidak terpotong
ax.set_ylim(0, 7000)

ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.tight_layout()
plt.show()
# %%
# Data dari Tabel PVD-CLD (Corn Dataset)
labels = [
    'Corn - Gray leaf spot', 
    'Corn - Leaf blight', 
    'Corn - Healthy', 
    'Corn - Rust'
]

pvd_counts = [513, 1192, 985, 1162]
cld_counts = [574, 1306, 1146, 1162]

# Warna konsisten mengikuti tema Corn (Kuning Zaitun)
corn_color = '#bcbd22' 

fig, ax = plt.subplots(figsize=(10, 8)) 
width = 0.6 

# Looping pintar untuk ngecek per kelas: Mana yang lebih sedikit, ditaruh di bawah!
for i in range(len(labels)):
    val_pvd = pvd_counts[i]
    val_cld = cld_counts[i]
    total = val_pvd + val_cld
    
    # Skenario 1: Jumlah PVD lebih sedikit (atau sama) dari CLD -> PVD (Solid) di BAWAH, CLD (Pudar) di ATAS
    if val_pvd <= val_cld:
        ax.bar(labels[i], val_pvd, width, color=corn_color, alpha=1.0)
        ax.bar(labels[i], val_cld, width, bottom=val_pvd, color=corn_color, alpha=0.65)
        
        # Penempatan Teks Angka di dalam batang
        if val_pvd > 0:
            ax.text(labels[i], val_pvd / 2, f'{val_pvd}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')
        if val_cld > 0:
            ax.text(labels[i], val_pvd + (val_cld / 2), f'{val_cld}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')

    # Skenario 2: Jumlah CLD lebih sedikit dari PVD -> CLD (Pudar) di BAWAH, PVD (Solid) di ATAS
    else:
        ax.bar(labels[i], val_cld, width, color=corn_color, alpha=0.65)
        ax.bar(labels[i], val_pvd, width, bottom=val_cld, color=corn_color, alpha=1.0)
        
        # Penempatan Teks Angka di dalam batang
        if val_cld > 0:
            ax.text(labels[i], val_cld / 2, f'{val_cld}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')
        if val_pvd > 0:
            ax.text(labels[i], val_cld + (val_pvd / 2), f'{val_pvd}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')
    
    # Angka TOTAL ditaruh di pucuk paling atas
    ax.text(labels[i], total + 50, f'{total}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# Labeling & Formatting
ax.set_ylabel('Count', fontsize=12, fontweight='bold')
ax.set_title('Dataset PVD-CLD', fontsize=16, fontweight='bold', pad=20)
ax.set_xticklabels(labels, fontsize=11, ha='center')

# Custom Legend pakai warna Corn
patch_pvd = mpatches.Patch(color=corn_color, alpha=1.0, label='PlantVillage (PVD)')
patch_cld = mpatches.Patch(color=corn_color, alpha=0.65, label='Corn-Leaf-Diseases (CLD)')
ax.legend(handles=[patch_pvd, patch_cld], fontsize=11, loc='upper left')

# Batasi sumbu Y biar angka total tertinggi (2498) tidak terpotong
ax.set_ylim(0, 2800)

ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.tight_layout()
plt.show()

#%%
# Data dari Tabel PVD-TLD (Tomato Dataset)
labels = [
    'Tomato - Bacterial spot', 
    'Tomato - Early blight', 
    'Tomato - Late blight', 
    'Tomato - Mold', 
    'Tomato - Target spot', 
    'Tomato - Healthy'
]

pvd_counts = [2127, 1000, 1909, 952, 1404, 1591]
tld_counts = [50, 48, 179, 148, 35, 208]

# Warna konsisten mengikuti tema Tomato (Merah)
tomato_color = '#d62728' 

fig, ax = plt.subplots(figsize=(10, 8)) 
width = 0.6 

# Looping pintar untuk ngecek per kelas: Mana yang lebih sedikit, ditaruh di bawah!
for i in range(len(labels)):
    val_pvd = pvd_counts[i]
    val_tld = tld_counts[i]
    total = val_pvd + val_tld
    
    # Skenario 1: Jumlah PVD lebih sedikit (atau sama) dari TLD -> PVD (Solid) di BAWAH, TLD (Pudar) di ATAS
    if val_pvd <= val_tld:
        ax.bar(labels[i], val_pvd, width, color=tomato_color, alpha=1.0)
        ax.bar(labels[i], val_tld, width, bottom=val_pvd, color=tomato_color, alpha=0.65)
        
        # Penempatan Teks Angka di dalam batang
        if val_pvd > 0:
            ax.text(labels[i], val_pvd / 2, f'{val_pvd}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')
        if val_tld > 0:
            ax.text(labels[i], val_pvd + (val_tld / 2), f'{val_tld}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')

    # Skenario 2: Jumlah TLD lebih sedikit dari PVD -> TLD (Pudar) di BAWAH, PVD (Solid) di ATAS
    else:
        ax.bar(labels[i], val_tld, width, color=tomato_color, alpha=0.65)
        ax.bar(labels[i], val_pvd, width, bottom=val_tld, color=tomato_color, alpha=1.0)
        
        # Penempatan Teks Angka di dalam batang
        if val_tld > 0:
            ax.text(labels[i], val_tld / 2, f'{val_tld}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')
        if val_pvd > 0:
            ax.text(labels[i], val_tld + (val_pvd / 2), f'{val_pvd}', ha='center', va='center', rotation=90, fontsize=10, fontweight='bold', color='black')
    
    # Angka TOTAL ditaruh di pucuk paling atas
    ax.text(labels[i], total + 50, f'{total}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# Labeling & Formatting
ax.set_ylabel('Count', fontsize=12, fontweight='bold')
ax.set_title('Dataset PVD-TLD', fontsize=16, fontweight='bold', pad=20)
ax.set_xticklabels(labels, fontsize=11, ha='center')

# Custom Legend pakai warna Tomato
patch_pvd = mpatches.Patch(color=tomato_color, alpha=1.0, label='PlantVillage (PVD)')
patch_tld = mpatches.Patch(color=tomato_color, alpha=0.65, label='Tomato-Leaf-Disease (TLD)')
ax.legend(handles=[patch_pvd, patch_tld], fontsize=11, loc='upper right')

# Batasi sumbu Y biar angka total tertinggi (2177) tidak terpotong
ax.set_ylim(0, 2500)

ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.tight_layout()
plt.show()
# %%