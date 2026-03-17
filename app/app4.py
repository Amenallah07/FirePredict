# ============================================
# FIREPREDICT IA - Scientific Interface v2
# With Dynamic Colors & Visual Indicators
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
# HTML GENERATORS FOR COLORED OUTPUTS
# ============================================

def create_zone_html(zone_type, risk_level, confidence, is_wildfire):
    """Generate colored HTML for zone analysis"""
    
    if is_wildfire:
        zone_icon = "🌲"
        zone_color = "#f97316"
        if confidence >= 0.95:
            risk_color = "#ef4444"
            risk_bg = "rgba(239, 68, 68, 0.2)"
            risk_text = "CRITICAL"
        elif confidence >= 0.85:
            risk_color = "#f97316"
            risk_bg = "rgba(249, 115, 22, 0.2)"
            risk_text = "HIGH"
        elif confidence >= 0.70:
            risk_color = "#eab308"
            risk_bg = "rgba(234, 179, 8, 0.2)"
            risk_text = "MODERATE"
        else:
            risk_color = "#6b7280"
            risk_bg = "rgba(107, 114, 128, 0.2)"
            risk_text = "UNCERTAIN"
    else:
        zone_icon = "🏙️"
        zone_color = "#22c55e"
        risk_color = "#22c55e"
        risk_bg = "rgba(34, 197, 94, 0.2)"
        risk_text = "LOW"
    
    html = f"""
    <div style="background: rgba(15, 23, 42, 0.8); border-radius: 12px; padding: 1.5rem; 
                border: 1px solid rgba(148, 163, 184, 0.2);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
            <span style="color: #60a5fa; font-size: 0.75rem; font-weight: 600; 
                        text-transform: uppercase; letter-spacing: 0.1em;">
                ◆ Zone Risk Assessment
            </span>
        </div>
        
        <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem;">
            <!-- Classification -->
            <div style="text-align: center; padding: 1rem; background: rgba(15, 23, 42, 0.6); 
                        border-radius: 8px; border: 1px solid {zone_color}40;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">{zone_icon}</div>
                <div style="color: {zone_color}; font-size: 1rem; font-weight: 700;">
                    {zone_type}
                </div>
                <div style="color: #64748b; font-size: 0.7rem; text-transform: uppercase; 
                            letter-spacing: 0.05em; margin-top: 0.25rem;">Classification</div>
            </div>
            
            <!-- Risk Level -->
            <div style="text-align: center; padding: 1rem; background: {risk_bg}; 
                        border-radius: 8px; border: 1px solid {risk_color}60;">
                <div style="font-size: 1.8rem; margin-bottom: 0.5rem;">⚠️</div>
                <div style="color: {risk_color}; font-size: 1.1rem; font-weight: 800;">
                    {risk_text}
                </div>
                <div style="color: #64748b; font-size: 0.7rem; text-transform: uppercase; 
                            letter-spacing: 0.05em; margin-top: 0.25rem;">Risk Level</div>
            </div>
            
            <!-- Confidence -->
            <div style="text-align: center; padding: 1rem; background: rgba(15, 23, 42, 0.6); 
                        border-radius: 8px; border: 1px solid rgba(148, 163, 184, 0.3);">
                <div style="font-size: 1.5rem; font-weight: 800; color: #f8fafc; 
                            font-family: 'JetBrains Mono', monospace; margin-bottom: 0.5rem;">
                    {confidence*100:.1f}%
                </div>
                <div style="width: 100%; height: 6px; background: rgba(148, 163, 184, 0.3); 
                            border-radius: 3px; overflow: hidden;">
                    <div style="width: {confidence*100}%; height: 100%; 
                                background: linear-gradient(90deg, {zone_color}, {risk_color});
                                border-radius: 3px;"></div>
                </div>
                <div style="color: #64748b; font-size: 0.7rem; text-transform: uppercase; 
                            letter-spacing: 0.05em; margin-top: 0.5rem;">Confidence</div>
            </div>
        </div>
    </div>
    """
    return html


def create_fire_html(fire_status, confidence, is_fire):
    """Generate colored HTML for fire detection"""
    
    if is_fire:
        if confidence >= 0.90:
            status_icon = "🔥"
            status_text = "FIRE CONFIRMED"
            status_color = "#ef4444"
            status_bg = "rgba(239, 68, 68, 0.2)"
            pulse_animation = "animation: pulse 1.5s ease-in-out infinite;"
        elif confidence >= 0.75:
            status_icon = "🔥"
            status_text = "FIRE PROBABLE"
            status_color = "#f97316"
            status_bg = "rgba(249, 115, 22, 0.2)"
            pulse_animation = "animation: pulse 2s ease-in-out infinite;"
        else:
            status_icon = "⚠️"
            status_text = "FIRE POSSIBLE"
            status_color = "#eab308"
            status_bg = "rgba(234, 179, 8, 0.2)"
            pulse_animation = ""
    else:
        if confidence >= 0.90:
            status_icon = "✅"
            status_text = "NO FIRE"
            status_color = "#22c55e"
            status_bg = "rgba(34, 197, 94, 0.2)"
            pulse_animation = ""
        elif confidence >= 0.75:
            status_icon = "✅"
            status_text = "LIKELY CLEAR"
            status_color = "#22c55e"
            status_bg = "rgba(34, 197, 94, 0.15)"
            pulse_animation = ""
        else:
            status_icon = "❓"
            status_text = "UNCERTAIN"
            status_color = "#6b7280"
            status_bg = "rgba(107, 114, 128, 0.2)"
            pulse_animation = ""
    
    html = f"""
    <style>
        @keyframes pulse {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.8; transform: scale(1.05); }}
        }}
    </style>
    <div style="background: rgba(15, 23, 42, 0.8); border-radius: 12px; padding: 1.5rem; 
                border: 1px solid rgba(148, 163, 184, 0.2); margin-top: 1rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
            <span style="color: #f97316; font-size: 0.75rem; font-weight: 600; 
                        text-transform: uppercase; letter-spacing: 0.1em;">
                ◆ Fire Detection Status
            </span>
        </div>
        
        <div style="display: grid; grid-template-columns: 2fr 1fr; gap: 1rem;">
            <!-- Status -->
            <div style="text-align: center; padding: 1.5rem; background: {status_bg}; 
                        border-radius: 8px; border: 2px solid {status_color}; {pulse_animation}">
                <div style="font-size: 3rem; margin-bottom: 0.5rem;">{status_icon}</div>
                <div style="color: {status_color}; font-size: 1.3rem; font-weight: 800;">
                    {status_text}
                </div>
            </div>
            
            <!-- Confidence -->
            <div style="text-align: center; padding: 1.5rem; background: rgba(15, 23, 42, 0.6); 
                        border-radius: 8px; border: 1px solid rgba(148, 163, 184, 0.3);
                        display: flex; flex-direction: column; justify-content: center;">
                <div style="font-size: 2rem; font-weight: 800; color: {status_color}; 
                            font-family: 'JetBrains Mono', monospace;">
                    {confidence*100:.1f}%
                </div>
                <div style="color: #64748b; font-size: 0.75rem; text-transform: uppercase; 
                            letter-spacing: 0.05em; margin-top: 0.5rem;">Confidence</div>
                <div style="width: 100%; height: 8px; background: rgba(148, 163, 184, 0.3); 
                            border-radius: 4px; overflow: hidden; margin-top: 0.75rem;">
                    <div style="width: {confidence*100}%; height: 100%; 
                                background: {status_color}; border-radius: 4px;"></div>
                </div>
            </div>
        </div>
    </div>
    """
    return html


def create_alert_html(is_wildfire_zone, zone_conf, is_fire, fire_conf):
    """Generate colored HTML for combined alert"""
    
    if is_fire and is_wildfire_zone:
        alert_level = "CRITICAL"
        alert_icon = "🚨"
        alert_color = "#ef4444"
        alert_bg = "rgba(239, 68, 68, 0.15)"
        alert_border = "#ef4444"
        pulse = "animation: pulse 1s ease-in-out infinite;"
        message = """<strong>⚠️ ACTIVE WILDFIRE DETECTED IN HIGH-RISK ZONE</strong><br><br>
        Critical situation requiring immediate response.<br><br>
        <strong>RECOMMENDED ACTIONS:</strong><br>
        • Immediately alert fire response teams<br>
        • Initiate evacuation protocols<br>
        • Deploy aerial firefighting resources<br>
        • Monitor wind direction for spread prediction<br><br>
        <span style="color: #ef4444; font-weight: 700;">⚡ PRIORITY INTERVENTION REQUIRED</span>"""

    elif is_fire and not is_wildfire_zone:
        alert_level = "HIGH"
        alert_icon = "⚠️"
        alert_color = "#f97316"
        alert_bg = "rgba(249, 115, 22, 0.15)"
        alert_border = "#f97316"
        pulse = ""
        message = """<strong>🔥 FIRE DETECTED IN URBAN AREA</strong><br><br>
        Fire activity detected in built-up zone.<br><br>
        <strong>RECOMMENDED ACTIONS:</strong><br>
        • Alert local fire department<br>
        • Verify if controlled burn or industrial emission<br>
        • Assess risk to nearby structures"""

    elif not is_fire and is_wildfire_zone:
        alert_level = "MONITOR"
        alert_icon = "📡"
        alert_color = "#eab308"
        alert_bg = "rgba(234, 179, 8, 0.1)"
        alert_border = "#eab308"
        pulse = ""
        message = """<strong>📊 HIGH-RISK ZONE UNDER SURVEILLANCE</strong><br><br>
        No active fire detected. Zone requires monitoring.<br><br>
        <strong>RECOMMENDATIONS:</strong><br>
        • Maintain regular surveillance<br>
        • Check vegetation clearance status<br>
        • Ensure emergency access routes"""

    else:
        alert_level = "NORMAL"
        alert_icon = "✅"
        alert_color = "#22c55e"
        alert_bg = "rgba(34, 197, 94, 0.1)"
        alert_border = "#22c55e"
        pulse = ""
        message = """<strong>✅ NO IMMEDIATE THREAT DETECTED</strong><br><br>
        Area assessment complete.<br><br>
        <strong>STATUS:</strong><br>
        • Urban/developed area identified<br>
        • No signs of active fire<br>
        • Standard monitoring sufficient"""
    
    html = f"""
    <style>
        @keyframes pulse {{
            0%, 100% {{ box-shadow: 0 0 0 0 {alert_color}40; }}
            50% {{ box-shadow: 0 0 20px 10px {alert_color}20; }}
        }}
    </style>
    <div style="background: {alert_bg}; border-radius: 12px; padding: 1.5rem; 
                border: 2px solid {alert_border}; margin-top: 1rem; {pulse}">
        <div style="display: flex; align-items: center; gap: 1rem; margin-bottom: 1rem;">
            <div style="font-size: 2.5rem;">{alert_icon}</div>
            <div>
                <div style="color: #64748b; font-size: 0.7rem; text-transform: uppercase; 
                            letter-spacing: 0.1em;">Threat Level</div>
                <div style="color: {alert_color}; font-size: 1.8rem; font-weight: 800;">
                    {alert_level}
                </div>
            </div>
        </div>
        
        <div style="background: rgba(15, 23, 42, 0.6); border-radius: 8px; padding: 1rem;
                    border-left: 4px solid {alert_color};">
            <div style="color: #e2e8f0; font-size: 0.9rem; line-height: 1.6;">
                {message}
            </div>
        </div>
    </div>
    """
    return html


# ============================================
# MAIN PREDICTION FUNCTION
# ============================================
def analyze_image(image):
    if image is None:
        empty_html = """
        <div style="text-align: center; padding: 3rem; color: #64748b;">
            <div style="font-size: 3rem; margin-bottom: 1rem;">📡</div>
            <div>Upload a satellite image to begin analysis</div>
        </div>
        """
        return empty_html, empty_html, empty_html
    
    img_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    
    # Zone Analysis
    with torch.no_grad():
        outputs1 = model1(img_tensor)
        probs1 = F.softmax(outputs1, dim=1)
        conf1, pred1 = torch.max(probs1, 1)
    
    is_wildfire_zone = (pred1.item() == 1)
    zone_confidence = conf1.item()
    zone_type = "FOREST ZONE" if is_wildfire_zone else "URBAN ZONE"
    
    # Fire Detection
    with torch.no_grad():
        outputs2 = model2(img_tensor)
        probs2 = F.softmax(outputs2, dim=1)
        conf2, pred2 = torch.max(probs2, 1)
    
    is_fire = (pred2.item() == 0)
    fire_confidence = conf2.item()
    
    # Generate HTML outputs
    zone_html = create_zone_html(zone_type, "", zone_confidence, is_wildfire_zone)
    fire_html = create_fire_html("", fire_confidence, is_fire)
    alert_html = create_alert_html(is_wildfire_zone, zone_confidence, is_fire, fire_confidence)
    
    return zone_html, fire_html, alert_html


# ============================================
# CUSTOM CSS
# ============================================
custom_css = """
.gradio-container {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%) !important;
    min-height: 100vh;
}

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
                Powered by EfficientNet Deep Learning • Real-time Satellite Analysis
            </p>
        </div>
    """)
    
    with gr.Row():
        # Left Column - Image Upload
        with gr.Column(scale=2):
            gr.HTML('<div class="section-header">📡 SATELLITE INPUT</div>')
            
            input_image = gr.Image(
                type="pil", 
                label="Upload Satellite Image",
                height=400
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
                        <strong style="color: #f97316;">📋 ANALYSIS CAPABILITIES:</strong><br><br>
                        <span style="color: #60a5fa;">◆</span> Zone Classification (Forest/Urban)<br>
                        <span style="color: #f97316;">◆</span> Active Fire Detection<br>
                        <span style="color: #ef4444;">◆</span> Threat Level Assessment<br>
                        <span style="color: #22c55e;">◆</span> Action Recommendations
                    </p>
                </div>
            """)
        
        # Right Column - Results
        with gr.Column(scale=3):
            gr.HTML('<div class="section-header">📊 ANALYSIS RESULTS</div>')
            
            zone_output = gr.HTML(
                value="""
                <div style="text-align: center; padding: 2rem; color: #64748b; 
                            background: rgba(15, 23, 42, 0.5); border-radius: 12px;">
                    <div style="font-size: 2rem; margin-bottom: 0.5rem;">📡</div>
                    <div>Awaiting satellite image...</div>
                </div>
                """
            )
            
            fire_output = gr.HTML(
                value=""
            )
            
            alert_output = gr.HTML(
                value=""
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
                Model: EfficientNet-B0 • Training: 35,000+ Images • Accuracy: 99.4% / 90.5%
            </p>
        </div>
    """)
    
    # Connect button
    analyze_btn.click(
        fn=analyze_image,
        inputs=input_image,
        outputs=[zone_output, fire_output, alert_output]
    )

# ============================================
# LAUNCH
# ============================================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🔥 FIREPREDICT IA - Scientific Interface v2")
    print("   With Dynamic Colors & Visual Indicators")
    print("="*50)
    print("\n📍 Open http://localhost:7860 in your browser\n")
    demo.launch(server_name="0.0.0.0", server_port=7860)
