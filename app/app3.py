# ============================================
# FIREPREDICT IA - Scientific Interface
# Wildfire Detection & Risk Analysis System
# ============================================

import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import timm
import os

# ============================================
# CONFIGURATION
# ============================================
MODEL1_PATH = os.path.expanduser("~/FirePredict_IA/models/firepredict_best.pth")
MODEL2_PATH = os.path.expanduser("~/FirePredict_IA/models/firepredict_module2_best.pth")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES_MODULE1 = ["nowildfire", "wildfire"]
CLASSES_MODULE2 = ["fire", "nofire"]

print(f"🔧 Configuration:")
print(f"   Device: {DEVICE}")
print(f"   Risk Analysis Model: {MODEL1_PATH}")
print(f"   Fire Detection Model: {MODEL2_PATH}")

# ============================================
# LOAD MODELS
# ============================================
print("\n📦 Loading AI models...")

model1 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
model1.load_state_dict(torch.load(MODEL1_PATH, map_location=DEVICE))
model1 = model1.to(DEVICE)
model1.eval()
print("   ✅ Risk Analysis Model loaded")

model2 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
model2.load_state_dict(torch.load(MODEL2_PATH, map_location=DEVICE))
model2 = model2.to(DEVICE)
model2.eval()
print("   ✅ Fire Detection Model loaded")

print("\n🚀 System ready!")

# ============================================
# PREPROCESSING
# ============================================
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================================
# ANALYSIS FUNCTIONS
# ============================================

def get_zone_analysis(confidence, is_wildfire_zone):
    if not is_wildfire_zone:
        return "LOW", "Urban/Built Area", "#22c55e"
    else:
        if confidence >= 0.95:
            return "CRITICAL", "High-Risk Forest Zone", "#ef4444"
        elif confidence >= 0.85:
            return "HIGH", "Vulnerable Forest Zone", "#f97316"
        elif confidence >= 0.70:
            return "MODERATE", "Mixed Vegetation Zone", "#eab308"
        else:
            return "UNCERTAIN", "Requires Verification", "#6b7280"

def get_fire_analysis(confidence, is_fire):
    if is_fire:
        if confidence >= 0.90:
            return "CONFIRMED", "Active Fire Detected", "#ef4444"
        elif confidence >= 0.75:
            return "PROBABLE", "Fire Signs Detected", "#f97316"
        else:
            return "POSSIBLE", "Verification Needed", "#eab308"
    else:
        if confidence >= 0.90:
            return "CLEAR", "No Fire Activity", "#22c55e"
        elif confidence >= 0.75:
            return "LIKELY CLEAR", "No Obvious Signs", "#22c55e"
        else:
            return "UNCERTAIN", "Inconclusive", "#6b7280"

def get_combined_alert(is_wildfire_zone, zone_conf, is_fire, fire_conf):
    if is_fire and is_wildfire_zone:
        return "CRITICAL", """🔥 ACTIVE WILDFIRE DETECTED

Critical situation: Active fire identified in high-risk forest zone.

RECOMMENDED ACTIONS:
• Immediately alert fire response teams
• Initiate evacuation protocols for nearby areas
• Deploy aerial firefighting resources if available
• Monitor wind direction for spread prediction

This zone requires PRIORITY intervention.""", "#ef4444"

    elif is_fire and not is_wildfire_zone:
        return "HIGH", """⚠️ FIRE DETECTED IN URBAN AREA

Fire activity detected in built-up zone.

RECOMMENDED ACTIONS:
• Alert local fire department
• Verify if controlled burn or industrial emission
• Assess risk to nearby structures
• Monitor for potential spread""", "#f97316"

    elif not is_fire and is_wildfire_zone:
        return "MONITOR", """📊 HIGH-RISK ZONE - NO ACTIVE FIRE

Forest zone with elevated fire vulnerability.

RECOMMENDATIONS:
• Maintain regular surveillance
• Check vegetation clearance status
• Ensure emergency access routes are clear
• Pre-position resources during high-risk periods""", "#eab308"

    else:
        return "NORMAL", """✅ NO IMMEDIATE THREAT

Area assessment complete. No fire activity detected.

STATUS:
• Urban/developed area
• No signs of active fire
• Standard monitoring sufficient""", "#22c55e"

# ============================================
# MAIN PREDICTION FUNCTION
# ============================================
def analyze_image(image):
    if image is None:
        return None, "", "", "", "", "", "", ""
    
    img_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    
    # Zone Analysis
    with torch.no_grad():
        outputs1 = model1(img_tensor)
        probs1 = F.softmax(outputs1, dim=1)
        conf1, pred1 = torch.max(probs1, 1)
    
    is_wildfire_zone = (pred1.item() == 1)
    zone_confidence = conf1.item()
    zone_level, zone_desc, zone_color = get_zone_analysis(zone_confidence, is_wildfire_zone)
    zone_type = "FOREST ZONE" if is_wildfire_zone else "URBAN ZONE"
    
    # Fire Detection
    with torch.no_grad():
        outputs2 = model2(img_tensor)
        probs2 = F.softmax(outputs2, dim=1)
        conf2, pred2 = torch.max(probs2, 1)
    
    is_fire = (pred2.item() == 0)
    fire_confidence = conf2.item()
    fire_level, fire_desc, fire_color = get_fire_analysis(fire_confidence, is_fire)
    
    # Combined Alert
    alert_level, alert_message, alert_color = get_combined_alert(
        is_wildfire_zone, zone_confidence,
        is_fire, fire_confidence
    )
    
    return (
        f"{zone_type}",
        f"{zone_level}",
        f"{zone_confidence*100:.1f}%",
        f"{fire_level}",
        f"{fire_confidence*100:.1f}%",
        f"{alert_level}",
        alert_message
    )

# ============================================
# CUSTOM CSS
# ============================================
custom_css = """
/* Main container */
.gradio-container {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%) !important;
    min-height: 100vh;
}

/* Header styling */
.header-title {
    text-align: center;
    color: #f8fafc;
    font-size: 2.5rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
    text-shadow: 0 0 30px rgba(249, 115, 22, 0.5);
}

.header-subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

/* Card styling */
.analysis-card {
    background: rgba(30, 41, 59, 0.8) !important;
    border: 1px solid rgba(148, 163, 184, 0.2) !important;
    border-radius: 12px !important;
    padding: 1.5rem !important;
    backdrop-filter: blur(10px);
}

/* Input/Output boxes */
.gr-box {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(148, 163, 184, 0.3) !important;
    border-radius: 8px !important;
}

/* Labels */
.gr-input-label, .gr-box label {
    color: #e2e8f0 !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}

/* Text outputs */
.gr-textbox textarea, .gr-textbox input {
    background: rgba(15, 23, 42, 0.8) !important;
    color: #f1f5f9 !important;
    border: 1px solid rgba(148, 163, 184, 0.2) !important;
    font-family: 'JetBrains Mono', monospace !important;
}

/* Primary button */
.gr-button-primary {
    background: linear-gradient(135deg, #f97316 0%, #ea580c 100%) !important;
    border: none !important;
    font-weight: 600 !important;
    font-size: 1.1rem !important;
    padding: 0.8rem 2rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(249, 115, 22, 0.4) !important;
}

.gr-button-primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(249, 115, 22, 0.6) !important;
}

/* Section headers */
.section-header {
    color: #f97316;
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(249, 115, 22, 0.3);
}

/* Alert box */
.alert-box {
    background: rgba(15, 23, 42, 0.9) !important;
    border-left: 4px solid #f97316 !important;
    padding: 1rem !important;
    border-radius: 0 8px 8px 0 !important;
}

/* Footer */
.footer-text {
    text-align: center;
    color: #64748b;
    font-size: 0.85rem;
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid rgba(148, 163, 184, 0.2);
}

/* Status indicators */
.status-critical { color: #ef4444 !important; font-weight: 700 !important; }
.status-high { color: #f97316 !important; font-weight: 700 !important; }
.status-moderate { color: #eab308 !important; font-weight: 700 !important; }
.status-normal { color: #22c55e !important; font-weight: 700 !important; }

/* Image container */
.image-container {
    border: 2px solid rgba(249, 115, 22, 0.3);
    border-radius: 12px;
    overflow: hidden;
}

/* Metrics display */
.metric-value {
    font-size: 1.5rem;
    font-weight: 700;
    color: #f8fafc;
    font-family: 'JetBrains Mono', monospace;
}

.metric-label {
    font-size: 0.75rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
"""

# ============================================
# GRADIO INTERFACE
# ============================================
with gr.Blocks(title="FirePredict IA", css=custom_css, theme=gr.themes.Base()) as demo:
    
    # Header
    gr.HTML("""
        <div style="text-align: center; padding: 2rem 0;">
            <h1 style="color: #f8fafc; font-size: 2.8rem; font-weight: 800; margin: 0; 
                       text-shadow: 0 0 40px rgba(249, 115, 22, 0.6);">
                🔥 FIREPREDICT IA
            </h1>
            <p style="color: #94a3b8; font-size: 1.2rem; margin-top: 0.5rem;">
                Intelligent Wildfire Detection & Risk Analysis System
            </p>
            <p style="color: #64748b; font-size: 0.9rem; margin-top: 0.25rem;">
                Powered by EfficientNet Deep Learning • Satellite Image Analysis
            </p>
        </div>
    """)
    
    with gr.Row():
        # Left Column - Image Upload
        with gr.Column(scale=1):
            gr.HTML('<div class="section-header">📡 SATELLITE INPUT</div>')
            
            input_image = gr.Image(
                type="pil", 
                label="Upload Satellite Image",
                height=350
            )
            
            analyze_btn = gr.Button(
                "⚡ ANALYZE IMAGE", 
                variant="primary",
                size="lg"
            )
            
            gr.HTML("""
                <div style="margin-top: 1.5rem; padding: 1rem; 
                            background: rgba(15, 23, 42, 0.6); 
                            border-radius: 8px; border: 1px solid rgba(148, 163, 184, 0.2);">
                    <p style="color: #94a3b8; font-size: 0.85rem; margin: 0;">
                        <strong style="color: #f97316;">SUPPORTED FORMATS:</strong><br>
                        JPG, PNG • Satellite & Aerial Imagery<br><br>
                        <strong style="color: #f97316;">ANALYSIS INCLUDES:</strong><br>
                        • Zone Risk Assessment<br>
                        • Active Fire Detection<br>
                        • Combined Threat Level
                    </p>
                </div>
            """)
        
        # Right Column - Results
        with gr.Column(scale=1):
            gr.HTML('<div class="section-header">📊 ANALYSIS RESULTS</div>')
            
            # Zone Analysis Section
            gr.HTML("""
                <div style="color: #60a5fa; font-size: 0.8rem; font-weight: 600; 
                            text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.5rem;">
                    ◆ Zone Risk Assessment
                </div>
            """)
            
            with gr.Row():
                zone_type = gr.Textbox(label="CLASSIFICATION", lines=1, interactive=False)
                zone_risk = gr.Textbox(label="RISK LEVEL", lines=1, interactive=False)
                zone_conf = gr.Textbox(label="CONFIDENCE", lines=1, interactive=False)
            
            gr.HTML("<div style='height: 1rem;'></div>")
            
            # Fire Detection Section
            gr.HTML("""
                <div style="color: #f97316; font-size: 0.8rem; font-weight: 600; 
                            text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.5rem;">
                    ◆ Fire Detection Status
                </div>
            """)
            
            with gr.Row():
                fire_status = gr.Textbox(label="STATUS", lines=1, interactive=False)
                fire_conf = gr.Textbox(label="CONFIDENCE", lines=1, interactive=False)
            
            gr.HTML("<div style='height: 1rem;'></div>")
            
            # Combined Alert Section
            gr.HTML("""
                <div style="color: #ef4444; font-size: 0.8rem; font-weight: 600; 
                            text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.5rem;">
                    ◆ Threat Assessment
                </div>
            """)
            
            alert_level = gr.Textbox(label="ALERT LEVEL", lines=1, interactive=False)
            alert_message = gr.Textbox(
                label="DETAILED ANALYSIS & RECOMMENDATIONS", 
                lines=10, 
                interactive=False
            )
    
    # Footer
    gr.HTML("""
        <div style="text-align: center; margin-top: 2rem; padding: 1.5rem; 
                    border-top: 1px solid rgba(148, 163, 184, 0.2);">
            <p style="color: #64748b; font-size: 0.85rem; margin: 0;">
                <strong style="color: #f97316;">FirePredict IA</strong> • 
                Union Euro-Arabe de Géomatique (UEAG)<br>
                International Congress Lyon 2026 • AI-Powered Wildfire Prevention
            </p>
            <p style="color: #475569; font-size: 0.75rem; margin-top: 0.5rem;">
                Deep Learning Model: EfficientNet-B0 • Dataset: 35,000+ Satellite Images
            </p>
        </div>
    """)
    
    # Connect button
    analyze_btn.click(
        fn=analyze_image,
        inputs=input_image,
        outputs=[
            zone_type, zone_risk, zone_conf,
            fire_status, fire_conf,
            alert_level, alert_message
        ]
    )

# ============================================
# LAUNCH
# ============================================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🔥 FIREPREDICT IA - Scientific Interface")
    print("="*50)
    print("\n📍 Open http://localhost:7860 in your browser\n")
    demo.launch(server_name="0.0.0.0", server_port=7860)
