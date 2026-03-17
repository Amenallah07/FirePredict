# ============================================
# FIREPREDICT IA - NASA Worldview Snapshots API
# Single request → satellite image + fire overlay
# Free, no API key required
# ============================================

import requests
import os
import math
from datetime import datetime, timedelta


# Worldview Snapshots API endpoint
WVS_API = "https://wvs.earthdata.nasa.gov/api/v1/snapshot"

# Layer combinations
LAYER_SETS = {
    "true_color_with_fires": {
        "layers": "VIIRS_SNPP_CorrectedReflectance_TrueColor,VIIRS_SNPP_Thermal_Anomalies_375m_All",
        "description": "True Color + Fire Detections (red dots)",
    },
    "false_color_with_fires": {
        "layers": "VIIRS_SNPP_CorrectedReflectance_BandsM11-I2-I1,VIIRS_SNPP_Thermal_Anomalies_375m_All",
        "description": "False Color (vegetation=green, burned=brown) + Fires",
    },
    "true_color_only": {
        "layers": "VIIRS_SNPP_CorrectedReflectance_TrueColor",
        "description": "True Color without overlay",
    },
}

DEFAULT_LAYER_SET = "true_color_with_fires"


def fetch_snapshot(lat, lon, date=None, layer_set=DEFAULT_LAYER_SET,
                   width=512, height=512, bbox_size=2.0, save_dir="/tmp"):
    """
    Fetch a satellite snapshot from NASA Worldview Snapshots API.
    One single HTTP request → one image with fire overlay.

    Args:
        lat: Center latitude
        lon: Center longitude
        date: Date string YYYY-MM-DD (None = yesterday)
        layer_set: Key from LAYER_SETS
        width: Image width in pixels
        height: Image height in pixels
        bbox_size: Size of bounding box in degrees (default 2.0°)
        save_dir: Directory to save downloaded image

    Returns:
        Dict with image paths and metadata
    """
    # Default to yesterday (GIBS ~1 day delay for NRT)
    if date is None:
        date = (datetime.utcnow() - timedelta(days=1)).strftime("%Y-%m-%d")

    # Build bounding box centered on lat/lon
    half = bbox_size / 2.0
    south = lat - half
    north = lat + half
    west = lon - half
    east = lon + half

    # Clamp to valid ranges
    south = max(south, -90)
    north = min(north, 90)
    west = max(west, -180)
    east = min(east, 180)

    bbox = f"{south},{west},{north},{east}"

    # Get layers
    layers_info = LAYER_SETS.get(layer_set, LAYER_SETS[DEFAULT_LAYER_SET])
    layers = layers_info["layers"]

    # Try multiple dates (GIBS may not have data for the exact date)
    dates_to_try = [date]
    base_date = datetime.strptime(date, "%Y-%m-%d")
    for i in range(1, 4):
        dates_to_try.append((base_date - timedelta(days=i)).strftime("%Y-%m-%d"))

    for try_date in dates_to_try:
        params = {
            "REQUEST": "GetSnapshot",
            "TIME": try_date,
            "BBOX": bbox,
            "CRS": "EPSG:4326",
            "LAYERS": layers,
            "FORMAT": "image/jpeg",
            "WIDTH": str(width),
            "HEIGHT": str(height),
            "AUTOSCALE": "TRUE",
        }

        try:
            print(f"[WVS] Fetching snapshot: {try_date} | {lat:.3f},{lon:.3f} | {layer_set}")
            response = requests.get(WVS_API, params=params, timeout=15)

            # Check if we got a valid image (not an error page)
            content_type = response.headers.get("Content-Type", "")
            if response.status_code == 200 and "image" in content_type and len(response.content) > 5000:
                # Save full resolution image (for display)
                filename_display = f"wvs_{lat:.4f}_{lon:.4f}_{try_date}.jpg"
                path_display = os.path.join(save_dir, filename_display)
                with open(path_display, "wb") as f:
                    f.write(response.content)

                # Save 224x224 version (for AI model)
                filename_model = f"wvs_{lat:.4f}_{lon:.4f}_{try_date}_224.jpg"
                path_model = os.path.join(save_dir, filename_model)
                try:
                    from PIL import Image
                    from io import BytesIO
                    img = Image.open(BytesIO(response.content))
                    img_resized = img.resize((224, 224), Image.LANCZOS)
                    img_resized.save(path_model, "JPEG", quality=90)
                except Exception as e:
                    print(f"[WVS] Resize failed, using full image: {e}")
                    path_model = path_display

                print(f"[WVS] ✅ Snapshot saved: {path_display} ({len(response.content)} bytes)")

                return {
                    "success": True,
                    "image_path": path_model,
                    "image_path_display": path_display,
                    "date_used": try_date,
                    "bbox": bbox,
                    "layer_set": layer_set,
                    "layer_description": layers_info["description"],
                    "width": width,
                    "height": height,
                }

            else:
                print(f"[WVS] Invalid response for {try_date}: status={response.status_code}, type={content_type}, size={len(response.content)}")

        except requests.exceptions.Timeout:
            print(f"[WVS] Timeout for {try_date}")
        except Exception as e:
            print(f"[WVS] Error for {try_date}: {e}")

    return {
        "success": False,
        "error": "Could not fetch satellite snapshot from NASA Worldview. No data available for this location/date.",
    }


def fetch_snapshot_for_display(lat, lon, date=None, bbox_size=2.0):
    """
    Quick helper to fetch a snapshot optimized for map display (smaller).
    """
    return fetch_snapshot(
        lat, lon, date=date,
        layer_set="true_color_with_fires",
        width=400, height=400,
        bbox_size=bbox_size,
    )
