import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Import pustaka Grad-CAM
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

def generate_gradcam(model_name, weights_path, image_path, num_classes, output_path):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 1. Inisialisasi Arsitektur
    if model_name.lower() == 'inception':
        model = models.inception_v3(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
        resolution = 299
        # Target layer untuk InceptionV3 (blok konvolusi terakhir sebelum pooling)
        target_layers = [model.Mixed_7c] 
    elif model_name.lower() == 'resnext':
        model = models.resnext50_32x4d(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        resolution = 224
        # Target layer untuk ResNeXt (blok layer4 terakhir)
        target_layers = [model.layer4[-1]]
        
    # 2. Muat Bobot (Weights) Model
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)
    model.eval()

    # 3. Transformasi Gambar (Sama persis dengan fase Validasi)
    transform = transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img_pil = Image.open(image_path).convert('RGB')
    input_tensor = transform(img_pil).unsqueeze(0).to(device)

    # 4. Inisialisasi Objek Grad-CAM
    cam = GradCAM(model=model, target_layers=target_layers)

    # Menghasilkan heatmap untuk kelas dengan probabilitas tertinggi
    grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]

    # 5. Visualisasi Tumpukan (Overlay) Heatmap ke Gambar Asli
    img_resized = img_pil.resize((resolution, resolution))
    img_float = np.float32(img_resized) / 255
    
    visualization = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)

    # 6. Simpan Hasil
    plt.figure(figsize=(8, 8))
    plt.imshow(visualization)
    plt.axis('off')
    plt.title(f"Grad-CAM: {model_name.upper()}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Visualisasi XAI berhasil disimpan di: {output_path}")

# ==========================================
# CONTOH PEMANGGILAN DI LOKAL
# ==========================================
if __name__ == "__main__":
    # Ganti path ini dengan path model lokalmu yang sudah tamat
    weights_resnext = "../models/best_resnext_PVD-TLD_baseline.pth"
    test_image = "../data/06_segmented/asli/224/PVD-TLD/Tomato___Late_blight/image_01.jpg"
    
    if os.path.exists(weights_resnext):
        generate_gradcam(
            model_name='resnext',
            weights_path=weights_resnext,
            image_path=test_image,
            num_classes=10, # Ganti sesuai jumlah kelas dataset PVD-TLD
            output_path="../models/xai_resnext_late_blight.png"
        )