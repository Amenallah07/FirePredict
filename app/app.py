# ============================================
# FIREPREDICT IA - Interface de démonstration
# Module 1: Analyse des zones à risque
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
MODEL_PATH = os.path.expanduser("~/FirePredict_IA/models/firepredict_best.pth")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["nowildfire", "wildfire"]

# Niveaux de risque basés sur la confiance
def get_risk_level(confidence, is_wildfire):
    if not is_wildfire:
        return "🟢 FAIBLE", "Zone urbaine/construite - Risque minimal"
    else:
        if confidence >= 0.95:
            return "🔴 CRITIQUE", "Zone forestière très vulnérable - Surveillance prioritaire"
        elif confidence >= 0.85:
            return "🟠 ÉLEVÉ", "Zone forestière vulnérable - Surveillance recommandée"
        elif confidence >= 0.70:
            return "🟡 MODÉRÉ", "Zone mixte - Évaluation complémentaire conseillée"
        else:
            return "⚠️ INCERTAIN", "Confiance faible - Vérification humaine requise"

# ============================================
# CHARGEMENT DU MODÈLE
# ============================================
print(f"🔧 Chargement du modèle sur {DEVICE}...")

model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

print("✅ Modèle chargé avec succès!")

# ============================================
# PRÉTRAITEMENT
# ============================================
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================================
# FONCTION DE PRÉDICTION
# ============================================
def predict(image):
    if image is None:
        return None, "❌ Veuillez uploader une image", "", "", ""
    
    # Prétraitement
    img_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    
    # Prédiction
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    # Résultats
    pred_class = CLASSES[predicted.item()]
    conf_value = confidence.item()
    is_wildfire = pred_class == "wildfire"
    
    # Niveau de risque
    risk_level, risk_description = get_risk_level(conf_value, is_wildfire)
    
    # Formatage des résultats
    if is_wildfire:
        zone_type = "🌲 ZONE FORESTIÈRE"
        zone_detail = "Zone naturelle susceptible aux feux de forêt"
    else:
        zone_type = "🏙️ ZONE URBAINE"
        zone_detail = "Zone construite avec faible risque d'incendie forestier"
    
    confidence_text = f"{conf_value * 100:.1f}%"
    
    # Recommandation
    if conf_value < 0.70:
        recommendation = "⚠️ VÉRIFICATION REQUISE: La confiance est faible. Une analyse humaine est recommandée."
    elif is_wildfire and conf_value >= 0.85:
        recommendation = "📋 ACTION SUGGÉRÉE: Inclure cette zone dans le programme de surveillance prioritaire."
    else:
        recommendation = "✅ Analyse complète. Aucune action immédiate requise."
    
    return image, zone_type, risk_level, confidence_text, f"{zone_detail}\n\n{risk_description}\n\n{recommendation}"

# ============================================
# INTERFACE GRADIO
# ============================================
with gr.Blocks(title="FirePredict IA", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("""
    # 🔥 FirePredict IA
    ### Système intelligent de détection des zones à risque d'incendie
    
    **Module 1** : Analyse des zones vulnérables aux feux de forêt
    
    *Uploadez une image satellite pour analyser le niveau de risque de la zone.*
    
    ---
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="📤 Image satellite")
            analyze_btn = gr.Button("🔍 Analyser", variant="primary", size="lg")
            
            gr.Markdown("""
            ---
            **Instructions:**
            1. Uploadez une image satellite
            2. Cliquez sur "Analyser"
            3. Consultez les résultats
            
            *Formats acceptés: JPG, PNG*
            """)
        
        with gr.Column(scale=1):
            output_image = gr.Image(label="🖼️ Image analysée")
            
            with gr.Row():
                zone_output = gr.Textbox(label="📍 Type de zone", lines=1)
                risk_output = gr.Textbox(label="⚠️ Niveau de risque", lines=1)
            
            confidence_output = gr.Textbox(label="📊 Confiance", lines=1)
            details_output = gr.Textbox(label="📋 Détails et recommandations", lines=5)
    
    gr.Markdown("""
    ---
    ### Légende des niveaux de risque
    
    | Niveau | Signification |
    |--------|---------------|
    | 🟢 FAIBLE | Zone urbaine - Risque minimal |
    | 🟡 MODÉRÉ | Zone mixte - Surveillance standard |
    | 🟠 ÉLEVÉ | Zone forestière - Surveillance recommandée |
    | 🔴 CRITIQUE | Zone très vulnérable - Priorité haute |
    | ⚠️ INCERTAIN | Confiance faible - Vérification requise |
    
    ---
    *FirePredict IA - Union Euro-Arabe de Géomatique - Congrès Lyon 2026*
    """)
    
    analyze_btn.click(
        fn=predict,
        inputs=input_image,
        outputs=[output_image, zone_output, risk_output, confidence_output, details_output]
    )

# ============================================
# LANCEMENT
# ============================================
if __name__ == "__main__":
    print("\n🚀 Démarrage de FirePredict IA...")
    print("📍 Ouvrez http://localhost:7860 dans votre navigateur\n")
    demo.launch(server_name="0.0.0.0", server_port=7860)
