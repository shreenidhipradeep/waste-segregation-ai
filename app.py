from flask import Flask, render_template, request, jsonify, send_file, session
import os
import random
import tempfile
import base64
import csv
import io
from io import BytesIO
from datetime import datetime

import cv2
import numpy as np
from PIL import Image

# Optional imports with graceful fallbacks
try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

try:
    import qrcode
except ImportError:
    qrcode = None

# TensorFlow with error handling
TF_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    TF_AVAILABLE = True
except Exception as e:
    print(f"TensorFlow import warning: {e}")
    TF_AVAILABLE = False

app = Flask(__name__)
app.secret_key = 'waste_ai_secret_key'

# Initialize session state
@app.before_request
def init_session():
    if 'history' not in session:
        session['history'] = []
    if 'co2_saved' not in session:
        session['co2_saved'] = 0.0
    if 'recycle_points' not in session:
        session['recycle_points'] = 0
    if 'last_result' not in session:
        session['last_result'] = None
    if 'category_counts' not in session:
        session['category_counts'] = {category: 0 for category in CATEGORIES}
    if 'total_confidence' not in session:
        session['total_confidence'] = 0.0

# Waste categories and guidance data
CATEGORIES = ["Plastic", "Organic", "Metal", "Paper", "Glass"]
HARM_LABELS = {
    "Plastic": ("Harmful ⚠️", "This item may release harmful chemicals when mismanaged."),
    "Organic": ("Non-Harmful ✅", "Compost or food waste bin is the best choice."),
    "Metal": ("Harmful ⚠️", "Sharp edges and heavy metals require safe recycling."),
    "Paper": ("Non-Harmful ✅", "Recycle paper in mixed paper or cardboard streams."),
    "Glass": ("Harmful ⚠️", "Broken glass is dangerous, handle carefully and recycle."),
}

SUGGESTIONS = {
    "Plastic": [
        "Place in plastic recycling or waste bin depending on local rules.",
        "Rinse before recycling and keep away from open fire.",
    ],
    "Organic": [
        "Use a compost bin or organic waste collection.",
        "Avoid putting food waste in landfill bins when possible.",
    ],
    "Metal": [
        "Recycle metal containers at the designated collection point.",
        "Wear gloves when handling sharp or rusty pieces.",
    ],
    "Paper": [
        "Flatten and recycle in paper/cardboard collection.",
        "Keep paper clean and dry for best recycling results.",
    ],
    "Glass": [
        "Place in glass recycling and do not mix with plastics.",
        "Wrap broken glass for safety before disposal.",
    ],
}

WASTE_FACTS = {
    "Plastic": "Plastic can take hundreds of years to decompose, so recycling and reuse are essential.",
    "Organic": "Organic waste supports composting and returns nutrients back to the soil.",
    "Metal": "Metal is highly recyclable and can be reused again and again without losing quality.",
    "Paper": "Recycling paper saves trees, water, and energy compared to making new paper.",
    "Glass": "Glass is infinitely recyclable and can be reused without loss of purity.",
}

BIN_SUGGESTIONS = {
    "Plastic": "Use the plastic recycling bin or a dedicated plastic waste container.",
    "Organic": "Use the compost bin, organic waste bin, or community food waste collection.",
    "Metal": "Use the metal recycling container and handle with gloves if sharp.",
    "Paper": "Use paper/cardboard recycling and keep the paper dry.",
    "Glass": "Use the glass recycling bin and wrap broken glass safely.",
}

REGION_RULES = {
    "Global": {
        "Plastic": "Recycle plastic where accepted; avoid burning or littering.",
        "Organic": "Use composting where available, or local organic waste collection.",
        "Metal": "Recycle metal cans and containers; use safe handling.",
        "Paper": "Keep paper dry and send it to paper/cardboard recycling.",
        "Glass": "Separate glass and recycle through a glass collection program.",
    },
    "India": {
        "Plastic": "Use blue bins for plastic waste in most municipal systems.",
        "Organic": "Use green bins or community composting schemes for food waste.",
        "Metal": "Keep metal items separate for scrap dealers or collection centers.",
        "Paper": "Use paper recycling collections or donated reuse programs.",
        "Glass": "Return glass bottles to collection centers or deposit schemes.",
    },
    "USA": {
        "Plastic": "Most cities use blue carts for plastic recycling; check local rules.",
        "Organic": "Use municipal compost programs or green waste services if available.",
        "Metal": "Recycle metal in curbside or drop-off recycling centers.",
        "Paper": "Use paper recycling bins and keep materials clean and dry.",
        "Glass": "Many locations use separate glass recycling or mixed recycling bins.",
    },
    "EU": {
        "Plastic": "Place plastics in the designated plastic recycling container.",
        "Organic": "Use brown or bio-waste bins for organic and food waste.",
        "Metal": "Rinse metal cans and place them in metal recycling streams.",
        "Paper": "Use paper/cardboard bins; avoid contaminated paper products.",
        "Glass": "Sort glass by color if required and place in glass containers.",
    },
}

ECO_RANKS = [
    (300, "Platinum Eco Champion", "You are a community leader in sustainable waste disposal."),
    (200, "Gold Eco Steward", "Your recycling efforts are making a strong environmental impact."),
    (120, "Silver Eco Guardian", "A consistent recycler who is reducing waste and saving resources."),
    (0, "Bronze Eco Starter", "Keep going! Every correct disposal supports SDG 12."),
]

PDF_STYLE = {
    "title_size": 18,
    "section_size": 12,
    "line_height": 8,
}


def make_qr_code(data: str):
    """Generate a base64-encoded QR code PNG for report sharing."""
    if qrcode is None:
        return None
    try:
        qr = qrcode.QRCode(version=1, box_size=8, border=2)
        qr.add_data(data)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        buffer = BytesIO()
        img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()
    except Exception:
        return None


def determine_leaderboard_title(score: int):
    if score >= 95:
        return "Supreme Eco Leader"
    if score >= 80:
        return "Eco Champion"
    if score >= 60:
        return "Eco Guardian"
    if score >= 40:
        return "Eco Supporter"
    return "Eco Starter"


def load_ai_model():
    """Load the saved model if it exists, otherwise return None."""
    if not TF_AVAILABLE:
        return None, False
    try:
        for model_path in ["waste_model.keras", "waste_model.h5"]:
            if os.path.exists(model_path):
                try:
                    model = load_model(model_path)
                    return model, True
                except Exception:
                    continue
    except Exception:
        pass
    return None, False


def preprocess_image(image: Image.Image, image_size: int = 224):
    """Prepare image data for model prediction."""
    try:
        image = image.convert("RGB")
        image_array = np.array(image)
        image_array = cv2.resize(image_array, (image_size, image_size))
        image_array = image_array.astype(np.float32)
        if TF_AVAILABLE:
            image_array = preprocess_input(image_array)
        else:
            image_array = image_array / 255.0
        return np.expand_dims(image_array, axis=0)
    except Exception:
        return None


def dummy_prediction(image: Image.Image):
    """Simple fallback prediction when no AI model is available."""
    try:
        average_brightness = np.array(image.convert("L")).mean()
        seed = int(average_brightness) + image.size[0] + image.size[1]
        random.seed(seed)
        category = random.choice(CATEGORIES)
        confidence = round(random.uniform(0.65, 0.95), 2)
        return category, confidence
    except Exception:
        return random.choice(CATEGORIES), 0.75


def determine_eco_rank(points: int):
    for threshold, title, description in ECO_RANKS:
        if points >= threshold:
            return {
                "rank": title,
                "description": description,
            }
    return {
        "rank": ECO_RANKS[-1][1],
        "description": ECO_RANKS[-1][2],
    }


def generate_smart_insights(category: str, confidence: float, region: str = "Global"):
    """Create display-ready insights, environmental metrics, and region-specific guidance."""
    harm_status, harm_message = HARM_LABELS.get(category, ("Non-Harmful ✅", "Handle safely."))
    suggestions = SUGGESTIONS.get(category, ["Dispose responsibly."])
    fact = WASTE_FACTS.get(category, "Dispose of this item responsibly to support a cleaner planet.")
    best_bin = BIN_SUGGESTIONS.get(category, "Use general recycling if available.")
    region_rules = REGION_RULES.get(region, REGION_RULES["Global"])
    region_guidance = region_rules.get(category, best_bin)
    co2_saved = round(0.25 + confidence * 0.75, 2)
    recycle_points = 20 if harm_status == "Non-Harmful ✅" else 10
    return {
        "category": category,
        "confidence": confidence,
        "harm_status": harm_status,
        "harm_message": harm_message,
        "suggestions": suggestions,
        "co2_saved": co2_saved,
        "recycle_points": recycle_points,
        "fact": fact,
        "best_bin": best_bin,
        "region": region,
        "region_guidance": region_guidance,
    }


def make_text_report(result: dict):
    """Create a styled text report output."""
    lines = []
    lines.append("Waste Segregation AI Report\n")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"Waste Type: {result.get('category', 'Unknown')}\n")
    lines.append(f"Region: {result.get('region', 'Global')}\n")
    lines.append(f"Harm Status: {result.get('harm_status', 'Unknown')}\n")
    lines.append(f"Confidence: {int(result.get('confidence', 0) * 100)}%\n")
    lines.append("Smart Disposal Suggestions:\n")
    for suggestion in result.get("suggestions", []):
        lines.append(f"  • {suggestion}\n")
    lines.append(f"Best Bin: {result.get('best_bin', 'Use the correct recycling bin.')}\n")
    lines.append(f"Region Guidance: {result.get('region_guidance', '')}\n")
    lines.append("\nEnvironmental Impact:\n")
    lines.append(f"  • Estimated CO₂ saved: {result.get('co2_saved', 0)} kg\n")
    lines.append(f"  • Recycling contribution points: {result.get('recycle_points', 0)}\n")
    if result.get('eco_rank'):
        eco_rank = result['eco_rank']
        if isinstance(eco_rank, dict):
            lines.append(f"\nEco Rank: {eco_rank.get('rank', '')}\n")
        else:
            lines.append(f"\nEco Rank: {eco_rank}\n")
    if result.get('fact'):
        lines.append(f"\nQuick Fact: {result['fact']}\n")
    lines.append("\nMessage: Every correct disposal choice supports SDG 12 and reduces pollution.\n")
    return "".join(lines)


def create_pdf_report(result: dict, image: Image.Image = None):
    """Generate a PDF report for the prediction."""
    if not FPDF_AVAILABLE:
        return make_text_report(result).encode('utf-8')
    
    try:
        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_font("Helvetica", "B", PDF_STYLE["title_size"])
        pdf.cell(0, 12, "Waste Segregation AI Report", ln=True, align="C")
        pdf.ln(4)
        pdf.set_font("Helvetica", size=PDF_STYLE["section_size"])
        pdf.multi_cell(0, 7, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        pdf.ln(4)

        if image is not None:
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                    image.save(tmp.name, format="PNG")
                    pdf.image(tmp.name, x=55, w=100)
                pdf.ln(6)
            except Exception:
                pdf.ln(4)
        
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 7, "Waste Classification", ln=True)
        pdf.set_font("Helvetica", size=PDF_STYLE["section_size"])
        pdf.multi_cell(0, 6, f"Type: {result.get('category', 'Unknown')}")
        pdf.multi_cell(0, 6, f"Region: {result.get('region', 'Global')}")
        pdf.multi_cell(0, 6, f"Harm Status: {result.get('harm_status', 'Unknown')}")
        pdf.multi_cell(0, 6, f"Confidence: {int(result.get('confidence', 0) * 100)}%")
        pdf.ln(2)

        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 7, "Smart Disposal Guidance", ln=True)
        pdf.set_font("Helvetica", size=PDF_STYLE["section_size"])
        for suggestion in result.get("suggestions", []):
            pdf.multi_cell(0, 6, f"- {suggestion}")
        pdf.multi_cell(0, 6, f"Best Bin: {result.get('best_bin', '')}")
        pdf.multi_cell(0, 6, f"Region Guidance: {result.get('region_guidance', '')}")
        pdf.ln(2)

        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 7, "Environmental Impact", ln=True)
        pdf.set_font("Helvetica", size=PDF_STYLE["section_size"])
        pdf.multi_cell(0, 6, f"• CO₂ saved: {result.get('co2_saved', 0)} kg")
        pdf.multi_cell(0, 6, f"• Recycling score: {result.get('recycle_points', 0)} points")
        if result.get('eco_rank'):
            eco_rank = result['eco_rank']
            if isinstance(eco_rank, dict):
                pdf.multi_cell(0, 6, f"• Eco Rank: {eco_rank.get('rank', '')}")
            else:
                pdf.multi_cell(0, 6, f"• Eco Rank: {eco_rank}")
        if result.get('fact'):
            pdf.multi_cell(0, 6, f"• Quick Fact: {result['fact']}")
        pdf.ln(4)

        pdf.set_font("Helvetica", size=PDF_STYLE["section_size"])
        pdf.multi_cell(
            0, 6,
            "By choosing the correct bin and following safe handling guidance, you help protect people, waterways, and wildlife.",
        )

        return pdf.output(dest="S").encode("latin-1")
    except Exception as e:
        print(f"PDF generation error: {e}")
        return make_text_report(result).encode('utf-8')


def update_history(result: dict):
    """Add a prediction to the sidebar history."""
    entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "category": result.get("category", "Unknown"),
        "harm_status": result.get("harm_status", "Unknown"),
        "confidence": int(result.get("confidence", 0) * 100),
    }
    session['history'].insert(0, entry)
    session['history'] = session['history'][:12]
    session['co2_saved'] += result.get("co2_saved", 0)
    session['recycle_points'] += result.get("recycle_points", 0)
    session['category_counts'][result.get("category", "Unknown")] = session['category_counts'].get(result.get("category", "Unknown"), 0) + 1
    session['total_confidence'] += result.get("confidence", 0)
    session['last_result'] = result


def get_multi_object_detection(category: str, image: Image.Image):
    """Simulated multi-object detection for enhanced experience."""
    objects = []
    try:
        if image.width > 250:
            height, width = image.height, image.width
            if category == "Plastic":
                objects = [
                    {"label": "Plastic bottle", "confidence": 0.86, "box": [20, 40, width - 30, height - 100]},
                    {"label": "Plastic wrapper", "confidence": 0.72, "box": [width // 3, height // 4, width - 60, height - 40]},
                ]
            elif category == "Paper":
                objects = [
                    {"label": "Paper sheet", "confidence": 0.88, "box": [40, 30, width - 40, height - 110]},
                ]
            elif category == "Metal":
                objects = [
                    {"label": "Metal can", "confidence": 0.84, "box": [30, 50, width - 50, height - 90]},
                ]
            elif category == "Glass":
                objects = [
                    {"label": "Glass bottle", "confidence": 0.78, "box": [35, 40, width - 45, height - 105]},
                ]
            elif category == "Organic":
                objects = [
                    {"label": "Food waste", "confidence": 0.90, "box": [25, 35, width - 50, height - 95]},
                ]
    except Exception:
        pass
    return objects


def annotate_image(image: Image.Image, detections: list):
    """Draw simulated detection boxes and labels on the image."""
    try:
        annotated = np.array(image.convert("RGB"))
        for detection in detections:
            x1, y1, x2, y2 = detection["box"]
            color = (16, 163, 74) if detection["label"].startswith("Non-Harmful") else (220, 38, 38)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            cv2.putText(
                annotated,
                f"{detection['label']} {int(detection['confidence']*100)}%",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
        return Image.fromarray(annotated)
    except Exception:
        return image


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        image_data = data.get('image', '')
        
        if not image_data:
            return jsonify({"error": "No image provided"}), 400
        
        # Decode base64 image
        try:
            header, encoded = image_data.split(",", 1)
            image_bytes = base64.b64decode(encoded)
            image = Image.open(BytesIO(image_bytes))
        except Exception as e:
            return jsonify({"error": f"Image decoding error: {str(e)}"}), 400
        
        region = data.get('region', 'Global')

        # Try to use model, fallback to dummy
        model, model_available = load_ai_model()
        if model_available and TF_AVAILABLE:
            try:
                processed = preprocess_image(image)
                if processed is not None:
                    preds = model.predict(processed, verbose=0)[0]
                    category_index = int(np.argmax(preds))
                    category = CATEGORIES[category_index]
                    confidence = float(np.max(preds))
                else:
                    category, confidence = dummy_prediction(image)
            except Exception:
                category, confidence = dummy_prediction(image)
        else:
            category, confidence = dummy_prediction(image)

        result = generate_smart_insights(category, confidence, region)
        multi_objects = get_multi_object_detection(category, image)
        display_image = annotate_image(image, multi_objects) if multi_objects else image

        # Convert to base64 for response
        buffered = BytesIO()
        display_image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        update_history(result)
        result['eco_rank'] = determine_eco_rank(session.get('recycle_points', 0))
        qr_text = (
            f"Waste Segregation AI Report\n"
            f"Type: {result['category']}\n"
            f"Region: {result['region']}\n"
            f"Confidence: {int(result['confidence'] * 100)}%\n"
            f"Best Bin: {result['best_bin']}\n"
            f"Guidance: {result['region_guidance']}"
        )
        qr_code_b64 = make_qr_code(qr_text)

        response = {
            "category": result["category"],
            "confidence": result["confidence"],
            "harm_status": result["harm_status"],
            "harm_message": result["harm_message"],
            "suggestions": result["suggestions"],
            "co2_saved": result["co2_saved"],
            "recycle_points": result["recycle_points"],
            "fact": result["fact"],
            "best_bin": result["best_bin"],
            "region": result["region"],
            "region_guidance": result["region_guidance"],
            "eco_rank": result["eco_rank"],
            "qr_code": f"data:image/png;base64,{qr_code_b64}" if qr_code_b64 else None,
            "image": f"data:image/png;base64,{img_str}",
            "multi_objects": multi_objects
        }
        return jsonify(response)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/download/text')
def download_text():
    result = session.get('last_result')
    if not result:
        result = {"category": "No Data", "confidence": 0.0, "harm_status": "Unknown", "harm_message": "No prediction made yet", "suggestions": ["Please make a prediction first"], "co2_saved": 0.0, "recycle_points": 0}
    text = make_text_report(result)
    return send_file(BytesIO(text.encode()), as_attachment=True, download_name='waste_report.txt', mimetype='text/plain')


@app.route('/download/pdf')
def download_pdf():
    result = session.get('last_result')
    if not result:
        result = {"category": "No Data", "confidence": 0.0, "harm_status": "Unknown", "harm_message": "No prediction made yet", "suggestions": ["Please make a prediction first"], "co2_saved": 0.0, "recycle_points": 0}
    pdf_bytes = create_pdf_report(result)
    return send_file(BytesIO(pdf_bytes), as_attachment=True, download_name='waste_report.pdf', mimetype='application/pdf')


@app.route('/download/history')
def download_history():
    history = session.get('history', [])
    text_buffer = io.StringIO()
    writer = csv.writer(text_buffer)
    writer.writerow(['Timestamp', 'Category', 'Harm Status', 'Confidence (%)'])
    for entry in history:
        writer.writerow([entry['timestamp'], entry['category'], entry['harm_status'], entry['confidence']])
    csv_bytes = text_buffer.getvalue().encode('utf-8')
    return send_file(BytesIO(csv_bytes), as_attachment=True, download_name='analysis_history.csv', mimetype='text/csv')


@app.route('/session')
def get_session():
    total_analyses = len(session.get('history', []))
    total_confidence = session.get('total_confidence', 0.0)
    average_confidence = round((total_confidence / total_analyses) * 100, 1) if total_analyses > 0 else 0.0
    eco_rank = determine_eco_rank(session.get('recycle_points', 0))
    eco_score = min(100, int(session.get('recycle_points', 0) + average_confidence * 0.5))
    leaderboard_title = determine_leaderboard_title(eco_score)
    return jsonify({
        'history': session.get('history', []),
        'co2_saved': session.get('co2_saved', 0.0),
        'recycle_points': session.get('recycle_points', 0),
        'total_analyses': total_analyses,
        'average_confidence': average_confidence,
        'eco_rank': eco_rank,
        'eco_score': eco_score,
        'leaderboard_title': leaderboard_title,
        'category_counts': session.get('category_counts', {category: 0 for category in CATEGORIES}),
    })


@app.route('/clear_history')
def clear_history():
    session['history'] = []
    session['co2_saved'] = 0.0
    session['recycle_points'] = 0
    session['last_result'] = None
    session['category_counts'] = {category: 0 for category in CATEGORIES}
    session['total_confidence'] = 0.0
    return jsonify({'status': 'cleared'})


if __name__ == '__main__':
    print("=" * 60)
    print("🌍 WASTE SEGREGATION AI - Starting Server")
    print("=" * 60)
    print(f"✓ TensorFlow Available: {TF_AVAILABLE}")
    print(f"✓ FPDF Available: {FPDF_AVAILABLE}")
    print(f"✓ QR Code Available: {qrcode is not None}")
    print("=" * 60)
    print("🚀 Server running at:")
    print("   Local: http://127.0.0.1:5000")
    print("   Network: http://0.0.0.0:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=False)
