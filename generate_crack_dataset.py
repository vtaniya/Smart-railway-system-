from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from pathlib import Path
import random

random.seed(42)

source_dir = Path(r"C:\Users\DELL\Desktop\crack")
output_dir = Path(r"C:\Users\DELL\Downloads\IOT EL\Railway_AI\dataset\crack")
if output_dir.exists() and output_dir.is_file():
    output_dir.unlink()
output_dir.mkdir(parents=True, exist_ok=True)

source_images = sorted(source_dir.glob("*"))
if not source_images:
    raise FileNotFoundError(f"No images found in {source_dir}")

# Count existing images so numbering continues naturally
existing_count = len(list(output_dir.glob("*.jpg"))) + len(list(output_dir.glob("*.jpeg"))) + len(list(output_dir.glob("*.png")))
start_index = existing_count + 1
target_count = 300

for i in range(start_index, start_index + target_count):
    src = source_images[(i - start_index) % len(source_images)]
    img = Image.open(src).convert("RGB")

    # Standardize to a square image for training
    img = ImageOps.pad(img, (256, 256), method=Image.Resampling.LANCZOS)

    # Apply a mix of geometric and color variations
    angle = random.uniform(-25, 25)
    img_aug = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(0, 0, 0))

    if random.random() > 0.5:
        img_aug = ImageOps.mirror(img_aug)

    img_aug = ImageEnhance.Brightness(img_aug).enhance(random.uniform(0.85, 1.15))
    img_aug = ImageEnhance.Contrast(img_aug).enhance(random.uniform(0.9, 1.1))

    # Slight zoom/translation to simulate camera variation
    width, height = img_aug.size
    scale = random.uniform(0.95, 1.05)
    new_width, new_height = int(width * scale), int(height * scale)
    img_aug = img_aug.resize((new_width, new_height), Image.Resampling.BICUBIC)
    left = (new_width - width) // 2
    top = (new_height - height) // 2
    img_aug = img_aug.crop((left, top, left + width, top + height))

    if random.random() > 0.7:
        img_aug = img_aug.filter(ImageFilter.GaussianBlur(radius=0.3))

    filename = f"crack_{i:03d}.jpg"
    img_aug.save(output_dir / filename, quality=95)
    print(f"Saved {filename}")

print(f"Completed. Total images in {output_dir}: {len(list(output_dir.glob('*.jpg')))}")
