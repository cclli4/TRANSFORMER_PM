from turtle import pd

import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import requests
from io import BytesIO
import matplotlib.pyplot as plt
import os

# =========================
# 1. Setup
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)

# =========================
# 2. Ambil Gambar Random (Internet)
# =========================
url = "https://picsum.photos/400"  # random image

response = requests.get(url)
image = Image.open(BytesIO(response.content)).convert("RGB")

# =========================
# 3. Preprocessing
# =========================
inputs = processor(image, return_tensors="pt").to(device)

# =========================
# 4. Inference (Greedy vs Beam)
# =========================
with torch.no_grad():
    out_greedy = model.generate(**inputs)
    out_beam = model.generate(**inputs, num_beams=5)

caption_greedy = processor.decode(out_greedy[0], skip_special_tokens=True)
caption_beam = processor.decode(out_beam[0], skip_special_tokens=True)

# =========================
# 5. Tampilkan Gambar + Caption
# =========================
plt.imshow(image)
plt.axis("off")

plt.title(f"Greedy: {caption_greedy}\nBeam: {caption_beam}")
plt.show()

# =========================
# 6. Simpan Hasil
# =========================
os.makedirs("output", exist_ok=True)

image.save("output/random_image.jpg")

with open("output/caption.txt", "w") as f:
    f.write(f"Greedy: {caption_greedy}\n")
    f.write(f"Beam: {caption_beam}\n")

print("\n=== HASIL ===")
print("Greedy:", caption_greedy)
print("Beam  :", caption_beam)
print("\nDisimpan di folder: output/")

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