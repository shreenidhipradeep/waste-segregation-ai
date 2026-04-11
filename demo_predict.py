import os
import numpy as np
from PIL import Image

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
except ImportError:
    tf = None

CATEGORIES = ["Plastic", "Organic", "Metal", "Paper", "Glass"]


def preprocess_image(image: Image.Image, image_size: int = 224):
    image = image.convert("RGB")
    image_array = np.array(image)
    image_array = np.array(image.resize((image_size, image_size)))
    image_array = image_array.astype(np.float32)
    image_array = preprocess_input(image_array)
    return np.expand_dims(image_array, axis=0)


def main():
    model_path = "waste_model.keras"
    if not os.path.exists(model_path):
        print("Model file not found:", model_path)
        return
    if tf is None:
        print("TensorFlow is not available.")
        return

    image_path = "data/train/Plastic/Plastic_train_1.png"
    if not os.path.exists(image_path):
        print("Sample image not found:", image_path)
        return

    model = load_model(model_path)
    image = Image.open(image_path)
    processed = preprocess_image(image)
    preds = model.predict(processed, verbose=0)[0]
    category = CATEGORIES[int(np.argmax(preds))]
    confidence = float(np.max(preds))
    print("Sample inference result:")
    print(f"  Category: {category}")
    print(f"  Confidence: {confidence:.4f} ({confidence*100:.1f}%)")
    print(f"  Raw scores: {preds}")


if __name__ == '__main__':
    main()
