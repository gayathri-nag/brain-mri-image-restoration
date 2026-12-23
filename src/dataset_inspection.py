
import os
import re
from PIL import Image

LQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_LQ"
HQ_PATH = "Brain-MRI-Super-Resolution/dataset/dataset_HQ"

def get_image_files(folder):
    return [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

def extract_id(filename, quality):
    name = os.path.splitext(filename)[0]
    return name.replace(f"_{quality}_", "_")

lq_files = get_image_files(LQ_PATH)
hq_files = get_image_files(HQ_PATH)

lq_dict = {
    extract_id(f, "LQ"): f for f in lq_files
}

hq_dict = {
    extract_id(f, "HQ"): f for f in hq_files
}

lq_ids = set(lq_dict.keys())
hq_ids = set(hq_dict.keys())

common_ids = sorted(lq_ids & hq_ids)

print("========== DATASET PAIRING REPORT ==========")
print("Total LQ images:", len(lq_files))
print("Total HQ images:", len(hq_files))
print("Matched image pairs:", len(common_ids))
print("LQ images without HQ:", len(lq_ids - hq_ids))
print("HQ images without LQ:", len(hq_ids - lq_ids))

print("\nFirst 5 matched pairs:")

for image_id in common_ids[:5]:
    lq_file = lq_dict[image_id]
    hq_file = hq_dict[image_id]

    lq_img = Image.open(os.path.join(LQ_PATH, lq_file))
    hq_img = Image.open(os.path.join(HQ_PATH, hq_file))

    print("\nPair ID:", image_id)
    print("LQ:", lq_file, lq_img.size)
    print("HQ:", hq_file, hq_img.size)

print("\nPairing inspection completed!")
