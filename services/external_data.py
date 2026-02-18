"""
External Data Services
======================
Fetches real-time weather data from a free, keyless API:
- Weather: Open-Meteo (https://open-meteo.com) — no API key required

Returns prompt-ready strings for injection into LLM context.
"""

from datetime import datetime
from typing import Optional

import requests

from prompts import (
    WEATHER_DATA_TEMPLATE,
    FALLBACK_NO_EXTERNAL_DATA,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
REQUEST_TIMEOUT = 8

# WMO Weather interpretation codes → human-readable descriptions
# https://open-meteo.com/en/docs#weathervariables
WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "depositing rime fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain",
    71: "slight snow", 73: "moderate snow", 75: "heavy snow",
    77: "snow grains",
    80: "slight rain showers", 81: "moderate rain showers", 82: "violent rain showers",
    85: "slight snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with slight hail", 99: "thunderstorm with heavy hail",
}


# ---------------------------------------------------------------------------
# Weather (Open-Meteo — free, no key)
# ---------------------------------------------------------------------------

def get_weather(city: str) -> str:
    """
    Fetch current weather + 5-day forecast for a city.
    Uses Open-Meteo geocoding to resolve city name → coordinates,
    then fetches weather data.
    Returns a formatted prompt-ready string, or a fallback on failure.
    """
    # Step 1: Geocode city name → lat/lon
    coords = geocode_city(city)
    if not coords:
        return f"Could not find coordinates for '{city}'. {FALLBACK_NO_EXTERNAL_DATA}"

    lat, lon = coords["latitude"], coords["longitude"]
    resolved_name = coords.get("name", city)

    # Step 2: Fetch weather data
    weather_data = api_get(OPEN_METEO_FORECAST_URL, params={
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
        "daily": "temperature_2m_max,temperature_2m_min,weather_code",
        "timezone": "auto",
        "forecast_days": 5,
    })

    if not weather_data:
        return f"Weather fetch failed for '{city}'. {FALLBACK_NO_EXTERNAL_DATA}"

    # Step 3: Parse current conditions
    current = weather_data.get("current", {})
    weather_code = current.get("weather_code", -1)
    description = WMO_CODES.get(weather_code, "unknown conditions")

    # Step 4: Build forecast summary
    forecast_summary = build_forecast_summary(weather_data.get("daily", {}))

    return WEATHER_DATA_TEMPLATE.format(
        timestamp=datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        location=resolved_name,
        description=description,
        temp=current.get("temperature_2m", "N/A"),
        feels_like=current.get("apparent_temperature", "N/A"),
        humidity=current.get("relative_humidity_2m", "N/A"),
        wind_speed=current.get("wind_speed_10m", "N/A"),
        forecast_summary=forecast_summary,
    )


def geocode_city(city: str) -> Optional[dict]:
    """
    Resolve a city name to coordinates using Open-Meteo's free geocoding API.
    Returns dict with latitude, longitude, name — or None on failure.
    """
    data = api_get(OPEN_METEO_GEOCODING_URL, params={
        "name": city,
        "count": 1,
        "language": "en",
    })

    if not data:
        return None

    results = data.get("results", [])
    if not results:
        return None

    return results[0]


def build_forecast_summary(daily: dict) -> str:
    """
    Turn Open-Meteo daily forecast data into a short readable string.
    Example: "Mon Jan 15: 5-12°C, partly cloudy | Tue Jan 16: 3-10°C, rain"
    """
    dates = daily.get("time", [])
    maxs = daily.get("temperature_2m_max", [])
    mins = daily.get("temperature_2m_min", [])
    codes = daily.get("weather_code", [])

    if not dates:
        return "Forecast unavailable"

    parts = []
    for i in range(min(len(dates), 5)):
        try:
            day_label = datetime.strptime(dates[i], "%Y-%m-%d").strftime("%a %b %d")
        except ValueError:
            day_label = dates[i]

        desc = WMO_CODES.get(codes[i], "unknown") if i < len(codes) else "unknown"
        temp_min = mins[i] if i < len(mins) else "?"
        temp_max = maxs[i] if i < len(maxs) else "?"
        parts.append(f"{day_label}: {temp_min}-{temp_max}°C, {desc}")

    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def api_get(url: str, params: dict) -> Optional[dict]:
    """Generic GET request. Returns parsed JSON on success, None on failure."""
    try:
        resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None