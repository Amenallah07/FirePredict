# ============================================
# FIREPREDICT IA - Interface Unifiée
# Module 1: Analyse des zones à risque
# Module 2: Détection feu actif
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

# Classes pour chaque module
CLASSES_MODULE1 = ["nowildfire", "wildfire"]  # 0: zone urbaine, 1: zone forestière
CLASSES_MODULE2 = ["fire", "nofire"]          # 0: feu, 1: pas de feu

print(f"🔧 Configuration:")
print(f"   Device: {DEVICE}")
print(f"   Module 1: {MODEL1_PATH}")
print(f"   Module 2: {MODEL2_PATH}")

# ============================================
# CHARGEMENT DES MODÈLES
# ============================================
print("\n📦 Chargement des modèles...")

# Module 1 - Analyse de zone
model1 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
model1.load_state_dict(torch.load(MODEL1_PATH, map_location=DEVICE))
model1 = model1.to(DEVICE)
model1.eval()
print("   ✅ Module 1 (Analyse de zone) chargé")

# Module 2 - Détection feu
model2 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
model2.load_state_dict(torch.load(MODEL2_PATH, map_location=DEVICE))
model2 = model2.to(DEVICE)
model2.eval()
print("   ✅ Module 2 (Détection feu) chargé")

print("\n🚀 Système prêt!")

# ============================================
# PRÉTRAITEMENT
# ============================================
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ============================================
# FONCTIONS D'ANALYSE
# ============================================

def get_zone_risk(confidence, is_wildfire_zone):
    """Détermine le niveau de risque de la zone"""
    if not is_wildfire_zone:
        return "🟢 FAIBLE", "Zone urbaine/construite"
    else:
        if confidence >= 0.95:
            return "🔴 CRITIQUE", "Zone forestière très vulnérable"
        elif confidence >= 0.85:
            return "🟠 ÉLEVÉ", "Zone forestière vulnérable"
        elif confidence >= 0.70:
            return "🟡 MODÉRÉ", "Zone mixte"
        else:
            return "⚠️ INCERTAIN", "Analyse incertaine"

def get_fire_status(confidence, is_fire):
    """Détermine le statut de détection de feu"""
    if is_fire:
        if confidence >= 0.90:
            return "🔥 FEU CONFIRMÉ", "Feu actif détecté avec haute confiance"
        elif confidence >= 0.75:
            return "🔥 FEU PROBABLE", "Signes de feu détectés"
        else:
            return "⚠️ FEU POSSIBLE", "Vérification recommandée"
    else:
        if confidence >= 0.90:
            return "✅ AUCUN FEU", "Aucune activité de feu détectée"
        elif confidence >= 0.75:
            return "✅ PROBABLEMENT SAIN", "Pas de signe évident de feu"
        else:
            return "⚠️ INCERTAIN", "Analyse incertaine"

def get_combined_alert(is_wildfire_zone, zone_conf, is_fire, fire_conf):
    """Génère l'alerte combinée basée sur les deux modules"""
    
    if is_fire and is_wildfire_zone:
        # CAS CRITIQUE: Feu dans zone forestière
        alert_level = "🚨 ALERTE CRITIQUE"
        alert_color = "#FF0000"
        message = """⚠️ FEU DE FORÊT DÉTECTÉ!

🔥 Un feu actif a été identifié dans une zone forestière à haut risque.

📋 ACTIONS IMMÉDIATES RECOMMANDÉES:
- Alerter immédiatement les services de pompiers
- Déclencher le protocole d'évacuation des zones habitées
- Mobiliser les moyens aériens (Canadair) si disponibles
- Surveiller la direction du vent pour anticiper la propagation

📍 Cette zone nécessite une intervention PRIORITAIRE."""

    elif is_fire and not is_wildfire_zone:
        # Feu en zone urbaine
        alert_level = "🟠 ALERTE HAUTE"
        alert_color = "#FF8C00"
        message = """⚠️ FEU DÉTECTÉ EN ZONE URBAINE

🔥 Un feu a été détecté dans une zone construite.

📋 ACTIONS RECOMMANDÉES:
- Alerter les pompiers locaux
- Vérifier s'il s'agit d'un feu contrôlé (industriel, incinération)
- Évaluer les risques de propagation aux structures voisines"""

    elif not is_fire and is_wildfire_zone:
        # Zone à risque sans feu actif
        alert_level = "🟡 SURVEILLANCE"
        alert_color = "#FFD700"
        message = """📊 ZONE À RISQUE - PAS DE FEU ACTIF

🌲 Cette zone forestière est vulnérable aux incendies.

📋 RECOMMANDATIONS PRÉVENTIVES:
- Maintenir cette zone sous surveillance régulière
- Vérifier l'état du débroussaillage
- Préparer les accès pour intervention rapide si nécessaire"""

    else:
        # Zone urbaine sans feu
        alert_level = "🟢 SITUATION NORMALE"
        alert_color = "#00AA00"
        message = """✅ AUCUNE MENACE DÉTECTÉE

Cette zone ne présente pas de risque immédiat.

📋 STATUT:
- Zone urbaine/construite
- Aucun signe de feu actif
- Surveillance standard suffisante"""

    return alert_level, message

# ============================================
# FONCTION DE PRÉDICTION PRINCIPALE
# ============================================
def analyze_image(image):
    if image is None:
        return None, "", "", "", "", "", "", ""
    
    # Prétraitement
    img_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    
    # ===== MODULE 1: Analyse de zone =====
    with torch.no_grad():
        outputs1 = model1(img_tensor)
        probs1 = F.softmax(outputs1, dim=1)
        conf1, pred1 = torch.max(probs1, 1)
    
    is_wildfire_zone = (pred1.item() == 1)  # 1 = wildfire zone
    zone_confidence = conf1.item()
    zone_risk, zone_description = get_zone_risk(zone_confidence, is_wildfire_zone)
    zone_type = "🌲 ZONE FORESTIÈRE" if is_wildfire_zone else "🏙️ ZONE URBAINE"
    
    # ===== MODULE 2: Détection feu =====
    with torch.no_grad():
        outputs2 = model2(img_tensor)
        probs2 = F.softmax(outputs2, dim=1)
        conf2, pred2 = torch.max(probs2, 1)
    
    is_fire = (pred2.item() == 0)  # 0 = fire
    fire_confidence = conf2.item()
    fire_status, fire_description = get_fire_status(fire_confidence, is_fire)
    
    # ===== ALERTE COMBINÉE =====
    alert_level, alert_message = get_combined_alert(
        is_wildfire_zone, zone_confidence,
        is_fire, fire_confidence
    )
    
    # Formatage des résultats
    zone_result = f"{zone_type}\n{zone_risk}\nConfiance: {zone_confidence*100:.1f}%"
    fire_result = f"{fire_status}\nConfiance: {fire_confidence*100:.1f}%"
    
    return (
        image,
        zone_type,
        zone_risk,
        f"{zone_confidence*100:.1f}%",
        fire_status,
        f"{fire_confidence*100:.1f}%",
        alert_level,
        alert_message
    )

# ============================================
# INTERFACE GRADIO
# ============================================
with gr.Blocks(title="FirePredict IA", theme=gr.themes.Soft()) as demo:
    
    # En-tête
    gr.Markdown("""
    # 🔥 FirePredict IA
    ### Système intelligent de détection et prévention des feux de forêt
    
    *Analyse combinée : Zone à risque + Détection de feu actif*
    
    ---
    """)
    
    with gr.Row():
        # Colonne gauche: Upload
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="📤 Image satellite")
            analyze_btn = gr.Button("🔍 Analyser l'image", variant="primary", size="lg")
            
            gr.Markdown("""
            ---
            **Comment utiliser:**
            1. Uploadez une image satellite
            2. Cliquez sur "Analyser"
            3. Consultez les résultats des 2 modules
            
            *Formats: JPG, PNG*
            """)
        
        # Colonne droite: Résultats
        with gr.Column(scale=2):
            output_image = gr.Image(label="🖼️ Image analysée")
            
            with gr.Row():
                # Module 1
                with gr.Column():
                    gr.Markdown("### 📊 Module 1: Analyse de Zone")
                    zone_type = gr.Textbox(label="Type de zone", lines=1)
                    zone_risk = gr.Textbox(label="Niveau de risque", lines=1)
                    zone_conf = gr.Textbox(label="Confiance", lines=1)
                
                # Module 2
                with gr.Column():
                    gr.Markdown("### 🔥 Module 2: Détection Feu")
                    fire_status = gr.Textbox(label="Statut", lines=1)
                    fire_conf = gr.Textbox(label="Confiance", lines=1)
            
            # Alerte combinée
            gr.Markdown("### 🚨 Alerte Combinée")
            alert_level = gr.Textbox(label="Niveau d'alerte", lines=1)
            alert_message = gr.Textbox(label="Détails et recommandations", lines=8)
    
    # Légende
    gr.Markdown("""
    ---
    ### 📋 Légende des alertes
    
    | Niveau | Signification |
    |--------|---------------|
    | 🟢 SITUATION NORMALE | Aucune menace détectée |
    | 🟡 SURVEILLANCE | Zone à risque, pas de feu actif |
    | 🟠 ALERTE HAUTE | Feu détecté, intervention recommandée |
    | 🚨 ALERTE CRITIQUE | Feu de forêt actif, action immédiate requise |
    
    ---
    *FirePredict IA - Union Euro-Arabe de Géomatique - Congrès International Lyon 2026*
    """)
    
    # Connexion du bouton
    analyze_btn.click(
        fn=analyze_image,
        inputs=input_image,
        outputs=[
            output_image,
            zone_type, zone_risk, zone_conf,
            fire_status, fire_conf,
            alert_level, alert_message
        ]
    )

# ============================================
# LANCEMENT
# ============================================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🔥 FIREPREDICT IA - Système unifié")
    print("="*50)
    print("\n📍 Ouvrez http://localhost:7860 dans votre navigateur\n")
    demo.launch(server_name="0.0.0.0", server_port=7860)
