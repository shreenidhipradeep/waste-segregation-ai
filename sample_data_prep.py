import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CATEGORIES = {
    "Plastic": (255, 160, 0),
    "Organic": (80, 200, 120),
    "Metal": (120, 140, 210),
    "Paper": (220, 220, 180),
    "Glass": (100, 200, 240),
}


def create_directories(base_dir: Path):
    for split in ["train", "val"]:
        for category in CATEGORIES:
            target_dir = base_dir / split / category
            target_dir.mkdir(parents=True, exist_ok=True)


def generate_image(text: str, color: tuple, size=(224, 224)):
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except IOError:
        font = ImageFont.load_default()

    try:
        text_width, text_height = draw.textsize(text, font=font)
    except AttributeError:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
    x = (size[0] - text_width) // 2
    y = (size[1] - text_height) // 2
    draw.text((x, y), text, fill="black", font=font)
    return image


def make_sample_dataset(base_dir: Path, train_per_class=15, val_per_class=5):
    create_directories(base_dir)

    for category, color in CATEGORIES.items():
        for index in range(train_per_class):
            image = generate_image(f"{category} {index+1}", color)
            image.save(base_dir / "train" / category / f"{category}_train_{index+1}.png")

        for index in range(val_per_class):
            image = generate_image(f"{category} V{index+1}", color)
            image.save(base_dir / "val" / category / f"{category}_val_{index+1}.png")


def main():
    base_dir = Path("data")
    print("Creating sample dataset structure in ./data...")
    make_sample_dataset(base_dir)
    print("Sample data has been generated.")
    print("Run `python train_model.py --data_dir data --epochs 3 --batch_size 8` to train a demo model.")


if __name__ == "__main__":
    main()
