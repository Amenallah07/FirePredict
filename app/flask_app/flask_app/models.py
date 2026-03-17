# ============================================
# FIREPREDICT IA - PyTorch Model Inference
# Module 1: Zone Risk Assessment
# Module 2: Fire Detection
# ============================================

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import timm
import os
from config import MODEL1_PATH, MODEL2_PATH, CLASSES_MODULE1, CLASSES_MODULE2


# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Image preprocessing (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Model instances (loaded once at startup)
model1 = None
model2 = None


def load_models():
    """Load both EfficientNet-B0 models at startup."""
    global model1, model2

    print(f"[Models] Loading on device: {DEVICE}")

    # Module 1 - Zone Risk Assessment
    if os.path.exists(MODEL1_PATH):
        model1 = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
        model1.load_state_dict(torch.load(MODEL1_PATH, map_location=DEVICE))
        model1 = model1.to(DEVICE)
        model1.eval()
        print(f"[Models] ✅ Module 1 (Zone Risk) loaded: {MODEL1_PATH}")
    else:
        print(f"[Models] ⚠️  Module 1 not found: {MODEL1_PATH}")

    # Module 2 - Fire Detection
    if os.path.exists(MODEL2_PATH):
        model2 = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
        model2.load_state_dict(torch.load(MODEL2_PATH, map_location=DEVICE))
        model2 = model2.to(DEVICE)
        model2.eval()
        print(f"[Models] ✅ Module 2 (Fire Detection) loaded: {MODEL2_PATH}")
    else:
        print(f"[Models] ⚠️  Module 2 not found: {MODEL2_PATH}")


def analyze_image(image_path):
    """
    Run both models on an uploaded image.
    
    Returns:
        Dict with results from both modules + combined threat assessment
    """
    try:
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)

        results = {}

        # Module 1 - Zone Risk Assessment
        if model1 is not None:
            with torch.no_grad():
                output1 = model1(input_tensor)
                probs1 = F.softmax(output1, dim=1)[0]
            
            pred_idx1 = torch.argmax(probs1).item()
            pred_class1 = CLASSES_MODULE1[pred_idx1]
            confidence1 = probs1[pred_idx1].item()

            is_wildfire_zone = pred_class1 == "wildfire"
            risk_level = get_zone_risk_level(confidence1, is_wildfire_zone)

            results["zone_risk"] = {
                "prediction": "Forest/Vegetation Zone" if is_wildfire_zone else "Urban/Built Zone",
                "confidence": round(confidence1 * 100, 1),
                "risk_level": risk_level["level"],
                "risk_color": risk_level["color"],
                "risk_description": risk_level["description"],
                "probabilities": {
                    CLASSES_MODULE1[i]: round(probs1[i].item() * 100, 1)
                    for i in range(len(CLASSES_MODULE1))
                },
            }
        else:
            results["zone_risk"] = {"error": "Model not loaded"}

        # Module 2 - Fire Detection
        if model2 is not None:
            with torch.no_grad():
                output2 = model2(input_tensor)
                probs2 = F.softmax(output2, dim=1)[0]

            pred_idx2 = torch.argmax(probs2).item()
            pred_class2 = CLASSES_MODULE2[pred_idx2]
            confidence2 = probs2[pred_idx2].item()

            fire_detected = pred_class2 == "fire"
            fire_status = get_fire_status(confidence2, fire_detected)

            results["fire_detection"] = {
                "prediction": "FIRE DETECTED" if fire_detected else "No Fire Detected",
                "fire_detected": fire_detected,
                "confidence": round(confidence2 * 100, 1),
                "status_color": fire_status["color"],
                "status_icon": fire_status["icon"],
                "probabilities": {
                    CLASSES_MODULE2[i]: round(probs2[i].item() * 100, 1)
                    for i in range(len(CLASSES_MODULE2))
                },
            }
        else:
            results["fire_detection"] = {"error": "Model not loaded"}

        # Combined Threat Assessment
        results["threat_assessment"] = compute_threat_assessment(results)

        return {"success": True, "results": results}

    except Exception as e:
        return {"success": False, "error": str(e)}


def get_zone_risk_level(confidence, is_wildfire_zone):
    """Determine zone risk level based on model output."""
    if not is_wildfire_zone:
        return {
            "level": "LOW",
            "color": "#4CAF50",
            "description": "Urban/built area — minimal wildfire risk",
        }
    
    if confidence >= 0.95:
        return {
            "level": "CRITICAL",
            "color": "#FF3333",
            "description": "Dense vegetation — very high wildfire vulnerability",
        }
    elif confidence >= 0.85:
        return {
            "level": "HIGH",
            "color": "#FF8C00",
            "description": "Forest zone — elevated wildfire risk",
        }
    elif confidence >= 0.70:
        return {
            "level": "MODERATE",
            "color": "#FFD700",
            "description": "Mixed zone — further assessment recommended",
        }
    else:
        return {
            "level": "UNCERTAIN",
            "color": "#9E9E9E",
            "description": "Low confidence — human verification required",
        }


def get_fire_status(confidence, fire_detected):
    """Determine fire detection status."""
    if fire_detected:
        if confidence >= 0.90:
            return {"color": "#FF3333", "icon": "🔥"}
        elif confidence >= 0.70:
            return {"color": "#FF8C00", "icon": "⚠️"}
        else:
            return {"color": "#FFD700", "icon": "❓"}
    else:
        if confidence >= 0.85:
            return {"color": "#4CAF50", "icon": "✅"}
        else:
            return {"color": "#9E9E9E", "icon": "❓"}


def compute_threat_assessment(results):
    """Combine both module results into a single threat assessment."""
    zone = results.get("zone_risk", {})
    fire = results.get("fire_detection", {})

    # Check for errors
    if "error" in zone or "error" in fire:
        return {
            "level": "UNKNOWN",
            "color": "#9E9E9E",
            "message": "Incomplete analysis — model(s) not available",
            "recommendations": [],
        }

    fire_detected = fire.get("fire_detected", False)
    fire_confidence = fire.get("confidence", 0)
    zone_risk = zone.get("risk_level", "LOW")
    zone_confidence = zone.get("confidence", 0)

    recommendations = []

    # Critical: fire detected in high-risk zone
    if fire_detected and zone_risk in ("CRITICAL", "HIGH"):
        level = "CRITICAL"
        color = "#FF3333"
        message = f"🔴 ACTIVE FIRE in high-risk vegetation zone (fire: {fire_confidence}%, zone: {zone_confidence}%)"
        recommendations = [
            "Immediate alert to fire services",
            "Activate evacuation protocols for nearby areas",
            "Deploy aerial firefighting resources",
            "Monitor wind conditions for propagation risk",
        ]

    # High: fire detected in any zone
    elif fire_detected:
        level = "HIGH"
        color = "#FF8C00"
        message = f"🟠 FIRE DETECTED — confidence {fire_confidence}%"
        recommendations = [
            "Alert local fire services",
            "Verify with additional satellite pass",
            "Check for false positive (industrial activity)",
            "Monitor area for spread",
        ]

    # Moderate: high-risk zone but no fire
    elif zone_risk in ("CRITICAL", "HIGH"):
        level = "MODERATE"
        color = "#FFD700"
        message = f"🟡 High-risk zone identified — no active fire ({zone_confidence}% confidence)"
        recommendations = [
            "Increase monitoring frequency",
            "Check weather conditions (wind, humidity)",
            "Ensure firebreaks are maintained",
            "Pre-position resources if conditions worsen",
        ]

    # Low: no fire, low-risk zone
    else:
        level = "LOW"
        color = "#4CAF50"
        message = f"🟢 No threat detected — area appears safe"
        recommendations = [
            "Continue routine monitoring",
        ]

    return {
        "level": level,
        "color": color,
        "message": message,
        "recommendations": recommendations,
    }
