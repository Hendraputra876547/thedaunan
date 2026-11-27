import os, io, json, uuid
from datetime import datetime
import cv2
import torch
import torch.nn as nn
import pandas as pd
from PIL import Image
from torchvision import models, transforms
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import numpy as np
from rembg import remove, new_session

from src.gradcam import GradCAM, overlay_heatmap

app = FastAPI(title="Leaf Disease API", description="Hierarchical Detection + GradCAM")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(STATIC_DIR, "uploads")
HEATMAP_DIR = os.path.join(STATIC_DIR, "heatmaps")
HISTORY_FILE = os.path.join(STATIC_DIR, "history.json")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(HEATMAP_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# 1. KONFIGURASI PATH BOBOT (Sesuaikan dengan folder aslimu)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def load_classes_from_csv(dataset_name, res="224"):
    csv_path = os.path.join(DATA_DIR, "04_split", res, dataset_name, "train.csv")
    return sorted(pd.read_csv(csv_path)["label"].unique().tolist())

CLASSES_PVD_PD = load_classes_from_csv("PVD-PD", "224")
CLASSES_TAHAP1 = sorted(list(set([lbl.split("___")[0] for lbl in CLASSES_PVD_PD])))
CLASSES_TOMATO = load_classes_from_csv("PVD-TLD", "224")
CLASSES_CORN   = load_classes_from_csv("PVD-CLD", "224")
CLASSES_APPLE  = load_classes_from_csv("PVD-PP", "299")

def build_model(arch_name: str, num_classes: int):
    if arch_name.lower() == "inception":
        model = models.inception_v3(weights='IMAGENET1K_V1')
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
        model.aux_logits = False
    elif arch_name.lower() == "resnext":
        model = models.resnext50_32x4d(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Arsitektur tidak dikenali: {arch_name}")
    return model.to(DEVICE)

def get_transform(res: int):
    return transforms.Compose([
        transforms.Resize((res, res)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# Router Tahap 1 memakai model terbaik (InceptionV3 Hierarkis Tradisional)
TAHAP1_RES = 299
router_path = os.path.join(MODELS_DIR, "best_inception_Hierarchical_Tahap1_traditional.pth")
router_model = build_model("inception", len(CLASSES_TAHAP1))
router_model.load_state_dict(torch.load(router_path, map_location=DEVICE))
router_model.eval()

u2net_session = new_session("u2net")

def segment_leaf_u2net(image_pil: Image.Image) -> Image.Image:
    arr = np.array(image_pil)
    corners = np.concatenate([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]])
    if np.mean(corners) < 5.0:
        return image_pil

    # Gunakan remove standar tanpa alpha_matting yang rawan gagal pada pencahayaan lapangan
    bg_removed = remove(image_pil, session=u2net_session)
    mask = bg_removed.split()[3]
    if np.mean(np.array(mask)) < 5.0:
        return image_pil

    final_img = Image.new("RGB", bg_removed.size, (0, 0, 0))
    final_img.paste(bg_removed, mask=mask)
    return final_img

def save_history_record(record: dict):
    history = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []
    history.insert(0, record)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

@app.get("/")
def health_check():
    return {"status": "online", "device": str(DEVICE)}

@app.get("/history")
def get_scan_history(request: Request):
    if not os.path.exists(HISTORY_FILE):
        return {"status": "success", "data": []}
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        history = json.load(f)
    base_url = str(request.base_url).rstrip("/")
    for item in history:
        item["original_url"] = f"{base_url}/static/uploads/{item['original_filename']}"
        item["heatmap_url"] = f"{base_url}/static/heatmaps/{item['heatmap_filename']}"
    return {"status": "success", "data": history}

class AdminVerifyRequest(BaseModel):
    scan_id: str
    verified_species: str
    verified_disease: str

@app.post("/admin/verify")
def verify_scan_data(payload: AdminVerifyRequest):
    """Endpoint kurasi & labeling ulang oleh Administrator (Continuous Pipeline Bab 3.10.2)"""
    if not os.path.exists(HISTORY_FILE):
        raise HTTPException(status_code=404, detail="Data riwayat tidak ditemukan.")
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        history = json.load(f)
    
    updated = False
    for item in history:
        if item["id"] == payload.scan_id:
            item["species"] = payload.verified_species
            item["disease"] = payload.verified_disease
            item["needs_admin_review"] = False
            item["verified_by_admin"] = True
            updated = True
            break

    if not updated:
        raise HTTPException(status_code=404, detail="ID pemindaian tidak ditemukan.")

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return {"status": "success", "message": "Data berhasil dikurasi dan diverifikasi."}

@app.post("/predict")
async def predict_disease(request: Request, file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="File gambar tidak valid.")

    scan_id = uuid.uuid4().hex[:10]
    orig_filename = f"{scan_id}_orig.jpg"
    orig_filepath = os.path.join(UPLOAD_DIR, orig_filename)
    image_pil.save(orig_filepath, format="JPEG", quality=95)

    segmented_pil = segment_leaf_u2net(image_pil)
    seg_filename = f"{scan_id}_seg.jpg"
    segmented_pil.save(os.path.join(UPLOAD_DIR, seg_filename), format="JPEG", quality=95)

    # 1. Tahap 1 (Spesies)
    tensor_t1 = get_transform(TAHAP1_RES)(segmented_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        SUBCLASS_COUNTS = torch.tensor(
            [len([c for c in CLASSES_PVD_PD if c.startswith(sp + "___")]) for sp in CLASSES_TAHAP1],
            dtype=torch.float32,
            device=DEVICE
        )
        outputs_t1 = router_model(tensor_t1)
        if isinstance(outputs_t1, tuple): outputs_t1 = outputs_t1[0]
        adjusted_logits_t1 = outputs_t1 - torch.log(SUBCLASS_COUNTS)
        probs_t1 = torch.nn.functional.softmax(adjusted_logits_t1, dim=1)[0]
        top3_prob, top3_idx = torch.topk(probs_t1, 3)
        for p, i in zip(top3_prob, top3_idx):
            print(f"DEBUG Tahap 1 -> {CLASSES_TAHAP1[i.item()]}: {p.item()*100:.2f}%")
        confidence_t1, pred_idx_t1 = torch.max(probs_t1, 0)

    confidence_t1 = confidence_t1.item()
    species_name = CLASSES_TAHAP1[pred_idx_t1.item()]

    if confidence_t1 < 0.65:
        return {
            "status": "unknown",
            "species": "Tidak Dikenali",
            "species_confidence": round(confidence_t1 * 100, 2),
            "disease": "Bukan Daun / Di Luar Cakupan",
            "disease_confidence": 0.0,
            "message": "Gambar tidak terdeteksi sebagai spesies tanaman yang didukung sistem."
        }

    # 2. Routing ke Model Pakar Terbaik
    if species_name == "Tomato":
        pakar_arch = "resnext"
        pakar_path = os.path.join(MODELS_DIR, "best_resnext_PVD-TLD_traditional.pth")
        pakar_classes = CLASSES_TOMATO
    elif species_name == "Corn_(maize)":
        pakar_arch = "inception"
        pakar_path = os.path.join(MODELS_DIR, "best_inception_PVD-CLD_traditional.pth")
        pakar_classes = CLASSES_CORN
    elif species_name == "Apple":
        pakar_arch = "inception"
        pakar_path = os.path.join(MODELS_DIR, "best_inception_PVD-PP_traditional.pth")
        pakar_classes = CLASSES_APPLE
    else:
        pakar_arch = "inception"
        pakar_path = os.path.join(MODELS_DIR, f"best_inception_Hierarchical_Tahap2_{species_name}_traditional.pth")
        pakar_classes = sorted([c for c in CLASSES_PVD_PD if c.startswith(species_name + "___")])

    pakar_res = 299 if pakar_arch == "inception" else 224
    tensor_t2 = get_transform(pakar_res)(segmented_pil).unsqueeze(0).to(DEVICE)

    # 3. Eksekusi Tahap 2 & Grad-CAM (Handle spesies tunggal yang tidak punya Tahap 2)
    if len(pakar_classes) <= 1 or not os.path.exists(pakar_path):
        disease_raw = pakar_classes[0] if pakar_classes else f"{species_name}___healthy"
        disease_clean = disease_raw.split("___")[-1].replace("_", " ")
        heatmap = GradCAM(router_model).generate_heatmap(tensor_t1, pred_idx_t1.item())
        _, overlay_rgb = overlay_heatmap(orig_filepath, heatmap, TAHAP1_RES)
        confidence_t2_val = confidence_t1
    else:
        pakar_model = build_model(pakar_arch, len(pakar_classes))
        pakar_model.load_state_dict(torch.load(pakar_path, map_location=DEVICE))
        pakar_model.eval()

        with torch.no_grad():
            outputs_t2 = pakar_model(tensor_t2)
            if isinstance(outputs_t2, tuple): outputs_t2 = outputs_t2[0]
            probs_t2 = torch.nn.functional.softmax(outputs_t2, dim=1)[0]
            confidence_t2, pred_idx_t2 = torch.max(probs_t2, 0)

        confidence_t2_val = confidence_t2.item()
        disease_raw = pakar_classes[pred_idx_t2.item()]
        disease_clean = disease_raw.split("___")[-1].replace("_", " ")

        heatmap = GradCAM(pakar_model).generate_heatmap(tensor_t2, pred_idx_t2.item())
        _, overlay_rgb = overlay_heatmap(orig_filepath, heatmap, pakar_res)

        del pakar_model
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # 4. Simpan Heatmap RGB->BGR agar warna akurat & kembalikan URL Statis
    heatmap_filename = f"{scan_id}_gradcam.jpg"
    heatmap_filepath = os.path.join(HEATMAP_DIR, heatmap_filename)
    cv2.imwrite(heatmap_filepath, cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))

    base_url = str(request.base_url).rstrip("/")
    record = {
        "id": scan_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "species": species_name.replace("_", " "),
        "species_confidence": round(confidence_t1 * 100, 2),
        "disease": disease_clean,
        "disease_confidence": round(confidence_t2_val * 100, 2),
        "needs_admin_review": confidence_t2_val < 0.80,
        "original_filename": orig_filename,
        "heatmap_filename": heatmap_filename
    }
    save_history_record(record)

    return {
        "status": "success",
        "id": scan_id,
        "species": record["species"],
        "species_confidence": record["species_confidence"],
        "disease": record["disease"],
        "disease_confidence": record["disease_confidence"],
        "original_url": f"{base_url}/static/uploads/{orig_filename}",
        "heatmap_url": f"{base_url}/static/heatmaps/{heatmap_filename}"
    }