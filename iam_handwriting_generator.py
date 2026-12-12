
import os
import random
import csv
import glob
import numpy as np

from PIL import Image, ImageDraw, ImageFont, ImageFilter
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ==========================================
# IAM-STYLE HANDWRITING DATASET GENERATOR
# ==========================================

OUTPUT_DIR = "IAM_Handwriting_Dataset"
IMAGE_SIZE = (1200, 100)
TOTAL_SAMPLES = 1000

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Sample text corpus
TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Artificial intelligence is changing the world.",
    "Machine learning improves handwriting recognition.",
    "Deep learning is useful for document analysis.",
    "Handwriting recognition is an important research area.",
    "Digital documents provide secure information storage.",
    "Computer vision helps recognize handwritten characters.",
    "Technology makes our daily life easier.",
    "Education plays an important role in society.",
    "Data science supports intelligent decision making.",
    "The student completed the research experiment.",
    "Natural language processing understands human text.",
    "This document contains handwritten English text.",
    "Image processing improves recognition accuracy.",
    "The research project uses a neural network model."
]

# Windows font directory
FONT_DIR = r"C:\Windows\Fonts"

def get_fonts():
    """Find available fonts on Windows."""
    patterns = [
        "*segoepr*.ttf",
        "*comic*.ttf",
        "*inkfree*.ttf",
        "*bradley*.ttf",
        "*mvboli*.ttf",
        "*script*.ttf",
        "*hand*.ttf"
    ]

    fonts = []

    for pattern in patterns:
        fonts.extend(glob.glob(os.path.join(FONT_DIR, pattern)))

    # Use other available fonts if handwriting fonts are absent
    if not fonts:
        fonts = glob.glob(os.path.join(FONT_DIR, "*.ttf"))

    return list(set(fonts))


FONTS = get_fonts()

if not FONTS:
    raise RuntimeError("No TTF fonts found. Check your Windows Fonts folder.")


def generate_handwriting(text, index):
    """Generate one handwriting-style image."""

    width, height = IMAGE_SIZE

    image = Image.new("RGB", IMAGE_SIZE, "white")
    draw = ImageDraw.Draw(image)

    font_path = random.choice(FONTS)
    font_size = random.randint(23, 34)

    font = ImageFont.truetype(font_path, font_size)

    # Random handwriting-like positioning
    x = random.randint(15, 35)
    y = random.randint(15, 35)

    # Slight rotation of individual image
    draw.text(
        (x, y),
        text,
        font=font,
        fill=(random.randint(0, 50),) * 3
    )

    # Small rotation
    angle = random.uniform(-2.0, 2.0)
    image = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        fillcolor="white"
    )

    # Random augmentation
    if random.random() < 0.30:
        image = image.filter(ImageFilter.GaussianBlur(
            radius=random.uniform(0.2, 0.8)
        ))

    # Add image noise
    if random.random() < 0.40:
        arr = np.array(image).astype(np.int16)
        noise = np.random.normal(0, 4, arr.shape)
        arr = np.clip(arr + noise, 0, 255)
        image = Image.fromarray(arr.astype(np.uint8))

    return image.convert("L")


def create_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    records = []

    print("\nGenerating handwriting images...")

    for i in tqdm(range(TOTAL_SAMPLES)):

        text = random.choice(TEXTS)

        image = generate_handwriting(text, i)

        filename = f"handwriting_{i:05d}.png"

        image_path = os.path.join(OUTPUT_DIR, filename)

        image.save(image_path)

        records.append({
            "image_name": filename,
            "text": text,
            "label": text,
            "sample_id": i
        })

    # Split dataset
    train_data, temp_data = train_test_split(
        records,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=SEED
    )

    val_data, test_data = train_test_split(
        temp_data,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=SEED
    )

    splits = {
        "train": train_data,
        "validation": val_data,
        "test": test_data
    }

    print("\nCreating dataset folders...")

    for split_name, split_records in splits.items():

        split_dir = os.path.join(OUTPUT_DIR, split_name)
        os.makedirs(split_dir, exist_ok=True)

        for record in split_records:

            source = os.path.join(
                OUTPUT_DIR,
                record["image_name"]
            )

            destination = os.path.join(
                split_dir,
                record["image_name"]
            )

            os.replace(source, destination)

    # Generate CSV annotations
    csv_path = os.path.join(OUTPUT_DIR, "annotations.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "sample_id",
            "image_name",
            "text",
            "label",
            "split"
        ])

        for split_name, split_records in splits.items():

            for record in split_records:

                writer.writerow([
                    record["sample_id"],
                    record["image_name"],
                    record["text"],
                    record["label"],
                    split_name
                ])

    print("\n================================")
    print("IAM DATASET GENERATION COMPLETE")
    print("================================")
    print("Total Images:", TOTAL_SAMPLES)
    print("Training:", len(train_data))
    print("Validation:", len(val_data))
    print("Testing:", len(test_data))
    print("CSV:", csv_path)
    print("Output:", os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    create_dataset()
