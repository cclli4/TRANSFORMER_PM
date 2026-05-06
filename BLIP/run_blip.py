from turtle import pd

import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import os

# =========================
# 1. Setup Device
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# =========================
# 2. Load Model & Processor
# =========================
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)

# =========================
# 3. Load Image
# =========================
image_path = "test.jpg"

if not os.path.exists(image_path):
    raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

try:
    image = Image.open(image_path).convert("RGB")
except Exception as e:
    raise ValueError(f"Gagal membuka gambar: {e}")

# =========================
# 4. Preprocessing
# =========================
inputs = processor(image, return_tensors="pt").to(device)

# =========================
# 5. Inference
# =========================
# BAGIAN YANG DIMODIFIKASI
# sebelum (kode asli)
# with torch.no_grad():
#     output = model.generate(**inputs)

# caption = processor.decode(output[0], skip_special_tokens=True)

# setelah modifikasi
with torch.no_grad():
    # Greedy (default)
    out_greedy = model.generate(**inputs)

    # Beam Search
    out_beam = model.generate(**inputs, num_beams=5)

caption_greedy = processor.decode(out_greedy[0], skip_special_tokens=True)
caption_beam = processor.decode(out_beam[0], skip_special_tokens=True)

print("\n=== HASIL PERBANDINGAN ===")
print("Greedy       :", caption_greedy)
print("Beam Search  :", caption_beam)

# =========================
# 6. Output
# =========================
print("\n=== HASIL PERBANDINGAN ===")
print("Greedy       :", caption_greedy)
print("Beam Search  :", caption_beam)

print("\n=== HASIL FINAL ===")
print("Greedy Caption :", caption_greedy)
print("Beam Caption   :", caption_beam)

# =========================
# 7. Tampilkan Gambar
# =========================
image.show()

# =========================
# 8. Debug Info
# =========================
print("\nWorking Directory:", os.getcwd())

# =========================
# 9. Evaluation Table
# =========================

results = pd.DataFrame({
    "Method": ["Greedy", "Beam Search"],
    "Caption": [caption_greedy, caption_beam],
    "Word Count": [
        len(caption_greedy.split()),
        len(caption_beam.split())
    ]
})

print("\n=== HASIL EVALUASI ===")
print(results)