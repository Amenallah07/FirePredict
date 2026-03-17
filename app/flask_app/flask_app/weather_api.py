# ============================================
# FIREPREDICT IA - Weather API Client (Open-Meteo)
# Free, no API key required
# ============================================

import requests
from config import WEATHER_BASE_URL


def fetch_weather(lat, lon):
    """
    Fetch current weather data for a location.
    Used to add context to fire hotspots.
    
    Args:
        lat: Latitude
        lon: Longitude
    
    Returns:
        Dict with weather data and fire risk context
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "wind_direction_10m",
            "wind_gusts_10m",
            "precipitation",
        ]),
        "timezone": "auto",
    }

    try:
        response = requests.get(WEATHER_BASE_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        current = data.get("current", {})
        units = data.get("current_units", {})

        weather = {
            "temperature": current.get("temperature_2m"),
            "temperature_unit": units.get("temperature_2m", "°C"),
            "humidity": current.get("relative_humidity_2m"),
            "humidity_unit": units.get("relative_humidity_2m", "%"),
            "wind_speed": current.get("wind_speed_10m"),
            "wind_speed_unit": units.get("wind_speed_10m", "km/h"),
            "wind_direction": current.get("wind_direction_10m"),
            "wind_gusts": current.get("wind_gusts_10m"),
            "precipitation": current.get("precipitation"),
            "timezone": data.get("timezone", "UTC"),
        }

        # Calculate fire weather risk
        weather["fire_weather_risk"] = calculate_fire_weather_risk(weather)

        return {"success": True, "weather": weather}

    except requests.exceptions.Timeout:
        return {"success": False, "error": "Weather API timeout"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def calculate_fire_weather_risk(weather):
    """
    Calculate fire weather risk based on meteorological conditions.
    
    High risk conditions:
    - High temperature (>35°C)
    - Low humidity (<20%)
    - Strong wind (>30 km/h)
    - No precipitation
    """
    score = 0
    factors = []

    # Temperature factor (0-30 points)
    temp = weather.get("temperature")
    if temp is not None:
        if temp >= 40:
            score += 30
            factors.append(f"Extreme heat ({temp}°C)")
        elif temp >= 35:
            score += 25
            factors.append(f"Very hot ({temp}°C)")
        elif temp >= 30:
            score += 15
            factors.append(f"Hot ({temp}°C)")
        elif temp >= 25:
            score += 8
        else:
            score += 2

    # Humidity factor (0-30 points) - lower = worse
    humidity = weather.get("humidity")
    if humidity is not None:
        if humidity <= 10:
            score += 30
            factors.append(f"Extreme dryness ({humidity}%)")
        elif humidity <= 20:
            score += 25
            factors.append(f"Very dry ({humidity}%)")
        elif humidity <= 30:
            score += 18
            factors.append(f"Dry ({humidity}%)")
        elif humidity <= 40:
            score += 10
        else:
            score += 2

    # Wind factor (0-30 points)
    wind = weather.get("wind_speed")
    if wind is not None:
        if wind >= 50:
            score += 30
            factors.append(f"Dangerous wind ({wind} km/h)")
        elif wind >= 35:
            score += 25
            factors.append(f"Strong wind ({wind} km/h)")
        elif wind >= 25:
            score += 18
            factors.append(f"Moderate wind ({wind} km/h)")
        elif wind >= 15:
            score += 10
        else:
            score += 2

    # Precipitation factor (0-10 points) - rain reduces risk
    precip = weather.get("precipitation")
    if precip is not None:
        if precip == 0:
            score += 10
            factors.append("No precipitation")
        elif precip < 1:
            score += 5
        else:
            score += 0
            factors.append(f"Rain detected ({precip} mm)")

    # Determine risk level
    score = min(score, 100)
    
    if score >= 70:
        level = {"level": "EXTREME", "color": "#FF3333", "icon": "🔴"}
    elif score >= 50:
        level = {"level": "HIGH", "color": "#FF8C00", "icon": "🟠"}
    elif score >= 30:
        level = {"level": "MODERATE", "color": "#FFD700", "icon": "🟡"}
    else:
        level = {"level": "LOW", "color": "#4CAF50", "icon": "🟢"}

    return {
        "score": score,
        **level,
        "factors": factors,
    }
