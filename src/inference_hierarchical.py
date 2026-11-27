import torch
import torch.nn as nn

# ==========================================
# 1. SAAT PERSIAPAN DATA (Otomatis memisahkan spesies & penyakit)
# ==========================================
def extract_labels(raw_label):
    species, disease = raw_label.split('___')
    return species, disease

# ==========================================
# 2. SAAT INFERENSI (Tanpa Hardcode Mapping)
# ==========================================
def predict_pvd_pd_hierarchical(image_tensor, model_tahap1_spesies, dict_model_spesialis, daftar_spesies):
    # TAHAP 1: Model Generalis memprediksi kelas
    model_tahap1_spesies.eval()
    output_stage1 = model_tahap1_spesies(image_tensor)
    
    # Model hanya mengeluarkan angka (misal indeks ke-2)
    _, predicted_idx = torch.max(output_stage1, 1)
    
    # Mapping DINAMIS (Angka indeks 2 langsung diterjemahkan jadi 'Tomato' dari array)
    detected_species = daftar_spesies[predicted_idx.item()]
    
    # TAHAP 2: Routing dinamis menuju Model Spesialis
    model_spesialis = dict_model_spesialis[detected_species]
        
    # Model Spesialis menghasilkan diagnosis penyakit akhir
    model_spesialis.eval()
    final_disease_prediction = model_spesialis(image_tensor)
    
    return detected_species, final_disease_prediction