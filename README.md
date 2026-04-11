# Waste Segregation AI

A professional Flask web app for a college Project Expo, built around SDG 12 - Responsible Consumption and Production.

## Features

- Image upload and webcam capture via web browser
- Waste category classification: Plastic, Organic, Metal, Paper, Glass
- Harm detection for safety awareness
- Smart disposal suggestions and environmental impact metrics
- Prediction history and environmental tracking
- Text and PDF report generation and download
- Custom eco-friendly web UI with modern layout
- Fallback dummy model if real AI weights are unavailable

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the app

```bash
python app.py
```

Then open your browser to `http://127.0.0.1:5000/`

## Notes

- If you provide `waste_model.keras` or `waste_model.h5` in the project folder, the app will use it for real predictions.
- Without a model file, the app still runs using a dummy fallback predictor.
- For voice output, install `pyttsx3` after the core dependencies (though voice is now browser-based).
- Use webcam capture in the browser to demonstrate live detection during the expo.

## Training a real model

1. Create your dataset structure:

```text
data/train/Plastic
 data/train/Organic
 data/train/Metal
 data/train/Paper
 data/train/Glass

data/val/Plastic
 data/val/Organic
 data/val/Metal
 data/val/Paper
 data/val/Glass
```

2. Generate sample data automatically for a quick demo:

```bash
python sample_data_prep.py
```

3. Train the model using the generated dataset:

```bash
python train_model.py --data_dir data --epochs 10 --batch_size 16 --output waste_model.keras
```

4. Start the app:

```bash
streamlit run app.py
```
