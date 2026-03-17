# ============================================
# FIREPREDICT IA - Flask Server
# ============================================

from flask import Flask, render_template, request, jsonify
import os
from config import (
    FLASK_HOST, FLASK_PORT, FLASK_DEBUG,
    UPLOAD_FOLDER, MAX_CONTENT_LENGTH,
    REGIONS, FIRMS_SOURCES, FIRMS_DEFAULT_SOURCE,
)
from firms_api import fetch_hotspots, fetch_hotspots_by_country
from weather_api import fetch_weather
from models import load_models, analyze_image
from gibs_api import fetch_snapshot

# ============================================
# APP INIT
# ============================================
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Create upload folder
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================================
# PAGES
# ============================================

@app.route("/")
def index():
    """Main dashboard page."""
    return render_template(
        "index.html",
        regions=REGIONS,
        sources=FIRMS_SOURCES,
        default_source=FIRMS_DEFAULT_SOURCE,
    )

# ============================================
# API ROUTES - FIRMS
# ============================================

@app.route("/api/hotspots", methods=["GET"])
def api_hotspots():
    """
    Fetch FIRMS hotspots for a bounding box.
    
    Query params:
        region: Region key from config (e.g., "mediterranean", "tunisia")
        bbox: Custom bounding box "west,south,east,north" (overrides region)
        source: FIRMS source (default: VIIRS_SNPP_NRT)
        days: Day range 1-10 (default: 1)
    """
    region_key = request.args.get("region", "mediterranean")
    custom_bbox = request.args.get("bbox")
    source = request.args.get("source", FIRMS_DEFAULT_SOURCE)
    days = min(int(request.args.get("days", 1)), 10)

    # Determine bounding box
    if custom_bbox:
        bbox = custom_bbox
    elif region_key in REGIONS:
        bbox = REGIONS[region_key]["bbox"]
    else:
        bbox = REGIONS["mediterranean"]["bbox"]

    result = fetch_hotspots(bbox=bbox, source=source, day_range=days)
    return jsonify(result)


@app.route("/api/hotspots/country/<country_code>", methods=["GET"])
def api_hotspots_country(country_code):
    """
    Fetch FIRMS hotspots for a country.
    e.g., /api/hotspots/country/TUN
    """
    source = request.args.get("source", FIRMS_DEFAULT_SOURCE)
    days = min(int(request.args.get("days", 1)), 10)

    result = fetch_hotspots_by_country(
        country_code=country_code.upper(),
        source=source,
        day_range=days,
    )
    return jsonify(result)

# ============================================
# API ROUTES - WEATHER
# ============================================

@app.route("/api/weather", methods=["GET"])
def api_weather():
    """
    Fetch weather for a location.
    
    Query params:
        lat: Latitude
        lon: Longitude
    """
    lat = request.args.get("lat", type=float)
    lon = request.args.get("lon", type=float)

    if lat is None or lon is None:
        return jsonify({"success": False, "error": "lat and lon required"}), 400

    result = fetch_weather(lat, lon)
    return jsonify(result)

# ============================================
# API ROUTES - IMAGE ANALYSIS
# ============================================

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """
    Analyze an uploaded satellite image.
    
    Body: multipart/form-data with 'image' file
    """
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image file provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"success": False, "error": "Empty filename"}), 400

    # Check extension
    allowed = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        return jsonify({"success": False, "error": f"Unsupported format: {ext}"}), 400

    # Save temporarily
    filepath = os.path.join(UPLOAD_FOLDER, f"upload_{file.filename}")
    file.save(filepath)

    try:
        result = analyze_image(filepath)
        return jsonify(result)
    finally:
        # Clean up
        if os.path.exists(filepath):
            os.remove(filepath)

# ============================================
# API ROUTES - CONFIG
# ============================================

@app.route("/api/regions", methods=["GET"])
def api_regions():
    """Return available regions for the frontend."""
    return jsonify(REGIONS)


# ============================================
# API ROUTES - AI ANALYSIS ON HOTSPOT (GIBS)
# ============================================

@app.route("/api/analyze-hotspot", methods=["GET"])
def api_analyze_hotspot():
    """
    Fetch NASA Worldview satellite snapshot at hotspot location,
    then run AI models on it.

    Query params:
        lat: Latitude
        lon: Longitude
        date: Acquisition date YYYY-MM-DD (optional)
        layers: Layer set key (optional, default: true_color_with_fires)
        bbox_size: Bounding box size in degrees (optional, default: 2.0)
    """
    lat = request.args.get("lat", type=float)
    lon = request.args.get("lon", type=float)
    date = request.args.get("date", None)
    layer_set = request.args.get("layers", "true_color_with_fires")
    bbox_size = request.args.get("bbox_size", 2.0, type=float)

    if lat is None or lon is None:
        return jsonify({"success": False, "error": "lat and lon required"}), 400

    # Step 1: Fetch satellite snapshot from Worldview Snapshots API
    from gibs_api import fetch_snapshot
    image_result = fetch_snapshot(
        lat, lon, date=date,
        layer_set=layer_set,
        bbox_size=bbox_size,
        save_dir=UPLOAD_FOLDER,
    )

    if not image_result["success"]:
        return jsonify(image_result)

    image_path = image_result["image_path"]
    display_path = image_result.get("image_path_display", image_path)

    # Step 2: Run AI models on the image
    ai_result = analyze_image(image_path)

    if not ai_result["success"]:
        return jsonify(ai_result)

    # Return results + image URLs
    display_filename = os.path.basename(display_path)
    return jsonify({
        "success": True,
        "image_url": f"/api/satellite-image/{display_filename}",
        "results": ai_result["results"],
        "snapshot_info": {
            "lat": lat,
            "lon": lon,
            "date_used": image_result.get("date_used"),
            "layer_description": image_result.get("layer_description"),
            "bbox": image_result.get("bbox"),
        }
    })


# ============================================
# DEMO MODE - Fire scenario with training images
# ============================================

@app.route("/api/demo-analyze", methods=["POST"])
def api_demo_analyze():
    """
    Demo mode: analyze a pre-loaded fire image to show
    what the system looks like with proper high-res imagery.
    Used during workshop to demonstrate AI capabilities.

    Body: JSON with 'scenario' key (e.g., 'fire_kroumirie')
    Or: multipart/form-data with 'image' file
    """
    # If an image is provided, use it
    if "image" in request.files:
        file = request.files["image"]
        if file.filename != "":
            filepath = os.path.join(UPLOAD_FOLDER, f"demo_{file.filename}")
            file.save(filepath)
            try:
                result = analyze_image(filepath)
                return jsonify(result)
            finally:
                if os.path.exists(filepath):
                    os.remove(filepath)

    return jsonify({"success": False, "error": "No image provided"}), 400


@app.route("/api/satellite-image/<filename>")
def serve_satellite_image(filename):
    """Serve a cached satellite image."""
    from flask import send_from_directory
    return send_from_directory(UPLOAD_FOLDER, filename)

# ============================================
# MAIN
# ============================================

if __name__ == "__main__":
    print("=" * 50)
    print("  🔥 FIREPREDICT IA - Server Starting")
    print("=" * 50)

    # Load AI models
    load_models()

    print(f"\n[Server] Starting on http://{FLASK_HOST}:{FLASK_PORT}")
    print(f"[Server] Debug mode: {FLASK_DEBUG}")
    print("=" * 50)

    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
