# ============================================
# FIREPREDICT IA - NASA FIRMS API Client
# ============================================

import requests
import csv
import io
from datetime import datetime, timedelta
from config import FIRMS_MAP_KEY, FIRMS_BASE_URL, FIRMS_DEFAULT_SOURCE, CONFIDENCE_LEVELS


def fetch_hotspots(bbox, source=FIRMS_DEFAULT_SOURCE, day_range=1, date=None):
    """
    Fetch fire hotspots from NASA FIRMS API.
    
    Args:
        bbox: Bounding box string "west,south,east,north"
        source: FIRMS data source (e.g., VIIRS_SNPP_NRT)
        day_range: Number of days (1-10)
        date: Optional date string YYYY-MM-DD (None = most recent)
    
    Returns:
        List of hotspot dicts with parsed fields
    """
    # Build URL
    url = f"{FIRMS_BASE_URL}/area/csv/{FIRMS_MAP_KEY}/{source}/{bbox}/{day_range}"
    if date:
        url += f"/{date}"

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        # Parse CSV response
        hotspots = []
        reader = csv.DictReader(io.StringIO(response.text))
        
        for row in reader:
            hotspot = parse_hotspot(row)
            if hotspot:
                hotspots.append(hotspot)

        return {
            "success": True,
            "count": len(hotspots),
            "source": source,
            "bbox": bbox,
            "day_range": day_range,
            "hotspots": hotspots,
            "fetched_at": datetime.utcnow().isoformat() + "Z"
        }

    except requests.exceptions.Timeout:
        return {"success": False, "error": "NASA FIRMS API timeout (30s)", "hotspots": []}
    except requests.exceptions.HTTPError as e:
        return {"success": False, "error": f"NASA FIRMS API error: {e}", "hotspots": []}
    except Exception as e:
        return {"success": False, "error": str(e), "hotspots": []}


def parse_hotspot(row):
    """Parse a single CSV row into a structured hotspot dict."""
    try:
        lat = float(row.get("latitude", 0))
        lon = float(row.get("longitude", 0))
        
        # Temperature brightness
        bright_ti4 = float(row.get("bright_ti4", 0))
        bright_ti5 = float(row.get("bright_ti5", 0))
        
        # Fire Radiative Power
        frp = float(row.get("frp", 0))
        
        # Confidence level
        confidence_raw = row.get("confidence", "l").strip().lower()
        confidence_info = CONFIDENCE_LEVELS.get(confidence_raw, CONFIDENCE_LEVELS["l"])
        
        # Date & time
        acq_date = row.get("acq_date", "")
        acq_time = row.get("acq_time", "").strip().zfill(4)
        
        # Format time as HH:MM
        time_formatted = f"{acq_time[:2]}:{acq_time[2:]}" if len(acq_time) >= 4 else acq_time
        
        # Day or Night
        daynight = row.get("daynight", "D").strip()
        
        # Satellite info
        satellite = row.get("satellite", "N/A")
        instrument = row.get("instrument", "N/A")
        
        # Calculate risk score (0-100) based on available data
        risk_score = calculate_risk_score(bright_ti4, frp, confidence_raw)
        
        return {
            "lat": lat,
            "lon": lon,
            "bright_ti4": bright_ti4,
            "bright_ti5": bright_ti5,
            "frp": frp,
            "confidence": confidence_raw,
            "confidence_label": confidence_info["label"],
            "confidence_color": confidence_info["color"],
            "priority": confidence_info["priority"],
            "acq_date": acq_date,
            "acq_time": time_formatted,
            "daynight": "Day" if daynight == "D" else "Night",
            "satellite": satellite,
            "instrument": instrument,
            "risk_score": risk_score,
            "risk_level": get_risk_level(risk_score),
        }
    except (ValueError, KeyError) as e:
        return None


def calculate_risk_score(bright_ti4, frp, confidence):
    """
    Calculate a risk score (0-100) based on hotspot properties.
    
    Factors:
    - Temperature brightness (higher = more intense)
    - Fire Radiative Power (higher = bigger fire)
    - Confidence level (h > n > l)
    """
    score = 0
    
    # Temperature component (0-40 points)
    # Typical range: 295K (low) to 400K+ (intense fire)
    if bright_ti4 > 400:
        score += 40
    elif bright_ti4 > 360:
        score += 35
    elif bright_ti4 > 330:
        score += 25
    elif bright_ti4 > 310:
        score += 15
    else:
        score += 5
    
    # FRP component (0-40 points)
    # Typical range: 0.5 (small) to 100+ (major fire)
    if frp > 50:
        score += 40
    elif frp > 20:
        score += 30
    elif frp > 10:
        score += 20
    elif frp > 5:
        score += 15
    elif frp > 1:
        score += 8
    else:
        score += 3
    
    # Confidence component (0-20 points)
    confidence_scores = {"h": 20, "n": 12, "l": 5}
    score += confidence_scores.get(confidence, 5)
    
    return min(score, 100)


def get_risk_level(score):
    """Convert numeric risk score to risk level."""
    if score >= 75:
        return {"level": "CRITICAL", "color": "#FF3333", "icon": "🔴"}
    elif score >= 50:
        return {"level": "HIGH", "color": "#FF8C00", "icon": "🟠"}
    elif score >= 30:
        return {"level": "MODERATE", "color": "#FFD700", "icon": "🟡"}
    else:
        return {"level": "LOW", "color": "#4CAF50", "icon": "🟢"}


def fetch_hotspots_by_country(country_code, source=FIRMS_DEFAULT_SOURCE, day_range=1):
    """
    Fetch hotspots for a specific country.
    Country codes: TUN, DZA, MAR, GRC, ESP, ITA, FRA, TUR, etc.
    """
    url = f"{FIRMS_BASE_URL}/country/csv/{FIRMS_MAP_KEY}/{source}/{country_code}/{day_range}"

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        hotspots = []
        reader = csv.DictReader(io.StringIO(response.text))
        for row in reader:
            hotspot = parse_hotspot(row)
            if hotspot:
                hotspots.append(hotspot)

        return {
            "success": True,
            "count": len(hotspots),
            "country": country_code,
            "hotspots": hotspots,
            "fetched_at": datetime.utcnow().isoformat() + "Z"
        }

    except Exception as e:
        return {"success": False, "error": str(e), "hotspots": []}
