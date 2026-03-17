# ============================================
# FIREPREDICT IA - Configuration
# ============================================

import os

# NASA FIRMS API
FIRMS_MAP_KEY = "00f8f5673ebab0ad11511a0a61484ca0"
FIRMS_BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api"

# Available FIRMS sources
FIRMS_SOURCES = {
    "VIIRS_SNPP_NRT": "VIIRS S-NPP (Near Real-Time)",
    "VIIRS_NOAA20_NRT": "VIIRS NOAA-20 (Near Real-Time)",
    "VIIRS_NOAA21_NRT": "VIIRS NOAA-21 (Near Real-Time)",
    "MODIS_NRT": "MODIS (Near Real-Time)",
}
FIRMS_DEFAULT_SOURCE = "VIIRS_SNPP_NRT"

# Mediterranean bounding box (west, south, east, north)
MEDITERRANEAN_BBOX = "-10,28,42,48"

# Sub-regions for quick filtering
REGIONS = {
    "mediterranean": {"bbox": "-10,28,42,48", "label": "Mediterranean (Full)"},
    "tunisia": {"bbox": "7,30,12,38", "label": "Tunisia"},
    "algeria": {"bbox": "-2,19,12,37", "label": "Algeria"},
    "morocco": {"bbox": "-13,27,-1,36", "label": "Morocco"},
    "greece": {"bbox": "19,34,30,42", "label": "Greece"},
    "spain": {"bbox": "-10,36,5,44", "label": "Spain"},
    "italy": {"bbox": "6,36,19,47", "label": "Italy"},
    "france_south": {"bbox": "-2,41,8,45", "label": "South France"},
    "turkey": {"bbox": "25,36,45,42", "label": "Turkey"},
    "middle_east": {"bbox": "34,29,40,34", "label": "Lebanon/Jordan"},
    "kroumirie": {"bbox": "8.2,36.5,9.2,37.1", "label": "Kroumirie (Pilot Zone)"},
}

# Open-Meteo API (free, no key needed)
WEATHER_BASE_URL = "https://api.open-meteo.com/v1/forecast"

# PyTorch Models
MODEL_DIR = os.path.expanduser("~/FirePredict_IA/models")
MODEL1_PATH = os.path.join(MODEL_DIR, "firepredict_best.pth")
MODEL2_PATH = os.path.join(MODEL_DIR, "firepredict_module2_best.pth")

# Model classes
CLASSES_MODULE1 = ["nowildfire", "wildfire"]
CLASSES_MODULE2 = ["fire", "nofire"]

# Flask
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = True
UPLOAD_FOLDER = "/tmp/firepredict_uploads"
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max upload

# Confidence levels for FIRMS data
CONFIDENCE_LEVELS = {
    "h": {"label": "High", "color": "#FF3333", "priority": 3},
    "n": {"label": "Nominal", "color": "#FF8C00", "priority": 2},
    "l": {"label": "Low", "color": "#FFD700", "priority": 1},
}
