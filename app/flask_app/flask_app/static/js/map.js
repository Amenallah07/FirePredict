// ============================================
// FIREPREDICT IA - Map Module (Leaflet)
// + NASA GIBS Satellite Imagery
// + AI Analysis on hotspot click
// ============================================

let map;
let hotspotsLayer;
let currentHotspots = [];

// Tile layers
let darkLayer;
let gibsLayer;
let currentBaseLayer = "dark";

// GIBS config
const GIBS_URL = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/" +
    "VIIRS_SNPP_CorrectedReflectance_TrueColor/default/{time}/" +
    "GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpg";

function getGIBSDate() {
    const d = new Date();
    d.setDate(d.getDate() - 1);
    return d.toISOString().split("T")[0];
}

// ============================================
// MAP INITIALIZATION
// ============================================

function initMap() {
    map = L.map("map", {
        center: [36.5, 15],
        zoom: 5,
        zoomControl: true,
        attributionControl: true,
    });

    // Layer 1: Dark (default)
    darkLayer = L.tileLayer(
        "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        {
            attribution: '&copy; <a href="https://carto.com/">CARTO</a>',
            subdomains: "abcd",
            maxZoom: 19,
        }
    );

    // Layer 2: NASA GIBS True Color Satellite
    gibsLayer = L.tileLayer(
        GIBS_URL.replace("{time}", getGIBSDate()),
        {
            attribution: '&copy; <a href="https://earthdata.nasa.gov">NASA GIBS</a>',
            maxZoom: 9,
            tileSize: 256,
            bounds: [[-85.05, -180], [85.05, 180]],
        }
    );

    darkLayer.addTo(map);
    hotspotsLayer = L.layerGroup().addTo(map);

    console.log("[Map] Initialized — GIBS date:", getGIBSDate());
}

// ============================================
// SATELLITE TOGGLE
// ============================================

function toggleSatelliteView() {
    const btn = document.getElementById("btn-satellite-toggle");

    if (currentBaseLayer === "dark") {
        map.removeLayer(darkLayer);
        gibsLayer.addTo(map);
        gibsLayer.bringToBack();
        currentBaseLayer = "satellite";
        btn.innerHTML = '🗺️ Dark Map';
        btn.classList.add("satellite-active");
    } else {
        map.removeLayer(gibsLayer);
        darkLayer.addTo(map);
        darkLayer.bringToBack();
        currentBaseLayer = "dark";
        btn.innerHTML = '🛰️ NASA Satellite';
        btn.classList.remove("satellite-active");
    }
}

// ============================================
// FETCH HOTSPOTS
// ============================================

async function fetchHotspots() {
    const region = document.getElementById("region-select").value;
    const source = document.getElementById("source-select").value;
    const days = document.getElementById("days-select").value;
    const confidenceFilter = document.getElementById("confidence-filter").value;

    const btn = document.getElementById("btn-fetch");
    const prevText = btn.innerHTML;
    btn.innerHTML = '<span class="btn-icon">⏳</span> Fetching...';
    btn.classList.add("loading");
    document.getElementById("map-loading").style.display = "flex";

    try {
        const response = await fetch(
            `/api/hotspots?region=${region}&source=${source}&days=${days}`
        );
        const data = await response.json();

        if (data.success) {
            let hotspots = data.hotspots;
            if (confidenceFilter === "h") {
                hotspots = hotspots.filter((h) => h.confidence === "h");
            } else if (confidenceFilter === "n") {
                hotspots = hotspots.filter(
                    (h) => h.confidence === "h" || h.confidence === "n"
                );
            }

            currentHotspots = hotspots;
            renderHotspots(hotspots);
            updateStats(hotspots, data.count);
            updateAlerts(hotspots);
            updateStatus("success", `${hotspots.length} hotspots loaded`);

            document.getElementById("last-update").textContent =
                `Last update: ${new Date().toLocaleTimeString()}`;
        } else {
            updateStatus("error", data.error || "Failed to fetch data");
        }
    } catch (err) {
        updateStatus("error", "Connection error");
        console.error("[FIRMS]", err);
    } finally {
        btn.innerHTML = prevText;
        btn.classList.remove("loading");
        document.getElementById("map-loading").style.display = "none";
    }
}

// ============================================
// RENDER HOTSPOTS
// ============================================

function renderHotspots(hotspots) {
    hotspotsLayer.clearLayers();
    if (hotspots.length === 0) return;

    const bounds = [];

    hotspots.forEach((h, index) => {
        const color = h.risk_level.color;
        const radius = getMarkerRadius(h.frp);

        const marker = L.circleMarker([h.lat, h.lon], {
            radius: radius,
            fillColor: color,
            color: color,
            weight: 1,
            opacity: 0.9,
            fillOpacity: 0.6,
        });

        const popupHTML = `
            <div class="popup-content">
                <h4>${h.risk_level.icon} ${h.risk_level.level} RISK</h4>
                <div class="popup-row">
                    <span class="popup-label">Location</span>
                    <span class="popup-value">${h.lat.toFixed(4)}°, ${h.lon.toFixed(4)}°</span>
                </div>
                <div class="popup-row">
                    <span class="popup-label">Temperature</span>
                    <span class="popup-value">${h.bright_ti4.toFixed(1)} K</span>
                </div>
                <div class="popup-row">
                    <span class="popup-label">FRP</span>
                    <span class="popup-value">${h.frp.toFixed(1)} MW</span>
                </div>
                <div class="popup-row">
                    <span class="popup-label">Confidence</span>
                    <span class="popup-value" style="color:${h.confidence_color}">${h.confidence_label}</span>
                </div>
                <button class="popup-btn" onclick="runAIAnalysis(${h.lat}, ${h.lon}, ${index})" style="background: #F97316;">
                    🔬 Run AI Analysis
                </button>
                <button class="popup-btn" onclick="loadWeather(${h.lat}, ${h.lon}, ${index})" style="margin-top: 4px;">
                    🌤️ Load Weather
                </button>
            </div>
        `;

        marker.bindPopup(popupHTML);
        marker.on("click", () => showHotspotDetail(h, index));

        hotspotsLayer.addLayer(marker);
        bounds.push([h.lat, h.lon]);
    });

    if (bounds.length > 0) {
        map.fitBounds(bounds, { padding: [30, 30], maxZoom: 10 });
    }
}

function getMarkerRadius(frp) {
    if (frp > 50) return 12;
    if (frp > 20) return 10;
    if (frp > 10) return 8;
    if (frp > 5) return 6;
    return 5;
}

// ============================================
// AI ANALYSIS ON HOTSPOT
// ============================================

async function runAIAnalysis(lat, lon, index) {
    const hotspot = currentHotspots[index];
    const aiPanel = document.getElementById("ai-analysis-panel");
    const aiContent = document.getElementById("ai-analysis-content");

    aiPanel.style.display = "block";
    aiContent.innerHTML = `
        <div style="text-align: center; padding: 20px;">
            <div class="spinner" style="margin: 0 auto 12px;"></div>
            <p style="color: var(--text-secondary); font-size: 13px;">
                Fetching NASA satellite image...<br>
                Running EfficientNet-B0 analysis...
            </p>
        </div>
    `;

    map.setView([lat, lon], 10);

    if (currentBaseLayer === "dark") {
        toggleSatelliteView();
    }

    try {
        const response = await fetch(
            `/api/analyze-hotspot?lat=${lat}&lon=${lon}&date=${hotspot.acq_date}`
        );
        const data = await response.json();

        if (data.success) {
            displayAIResults(data, hotspot);
            updateStatus("success", "AI analysis complete");
        } else {
            aiContent.innerHTML = `
                <div style="text-align: center; padding: 16px; color: #EF4444;">
                    <p>⚠️ ${data.error || "Analysis failed"}</p>
                    <p style="font-size: 11px; color: var(--text-muted); margin-top: 8px;">
                        Try uploading an image manually in Image Analysis mode
                    </p>
                </div>
            `;
        }
    } catch (err) {
        aiContent.innerHTML = `
            <div style="text-align: center; padding: 16px; color: #EF4444;">
                <p>⚠️ Connection error</p>
            </div>
        `;
        console.error("[AI]", err);
    }
}

function displayAIResults(data, hotspot) {
    const aiContent = document.getElementById("ai-analysis-content");
    const r = data.results;
    const zone = r.zone_risk || {};
    const fire = r.fire_detection || {};
    const threat = r.threat_assessment || {};

    aiContent.innerHTML = `
        <!-- Satellite Image -->
        <div class="ai-image-container">
            <img src="${data.image_url}" alt="Satellite capture" class="ai-satellite-image">
            <div class="ai-image-label">
                📡 NASA Worldview · ${data.snapshot_info ? data.snapshot_info.date_used : hotspot.acq_date} · ${hotspot.lat.toFixed(3)}°, ${hotspot.lon.toFixed(3)}°
            </div>
        </div>

        <!-- AI Verdict -->
        <div class="ai-verdict" style="background: ${threat.color}15; border: 1px solid ${threat.color}44;">
            <div style="font-size: 14px; font-weight: 700; color: ${threat.color}; margin-bottom: 4px;">
                ${threat.level} THREAT
            </div>
            <div style="font-size: 12px; color: var(--text-secondary);">
                ${threat.message}
            </div>
        </div>

        <!-- Zone Risk -->
        <div class="ai-result-row">
            <span class="ai-label">Zone Risk</span>
            <span class="ai-value" style="color: ${zone.risk_color || '#94a3b8'}">
                ${zone.risk_level || 'N/A'} · ${zone.confidence || 0}%
            </span>
        </div>
        <div class="ai-result-row">
            <span class="ai-label">Zone Type</span>
            <span class="ai-value">${zone.prediction || 'N/A'}</span>
        </div>

        <!-- Fire Detection -->
        <div class="ai-result-row" style="margin-top: 8px;">
            <span class="ai-label">Fire Status</span>
            <span class="ai-value" style="color: ${fire.status_color || '#94a3b8'}">
                ${fire.status_icon || ''} ${fire.prediction || 'N/A'} · ${fire.confidence || 0}%
            </span>
        </div>

        <!-- FIRMS vs AI Comparison -->
        <div style="margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border-color);">
            <div style="font-size: 11px; font-weight: 600; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px;">
                📊 FIRMS Data vs AI Analysis
            </div>
            <div class="ai-comparison-grid">
                <div class="ai-compare-item">
                    <span class="compare-source">FIRMS</span>
                    <span class="compare-label">Confidence</span>
                    <span class="compare-value" style="color: ${hotspot.confidence_color}">${hotspot.confidence_label}</span>
                </div>
                <div class="ai-compare-item">
                    <span class="compare-source">AI</span>
                    <span class="compare-label">Fire Conf.</span>
                    <span class="compare-value" style="color: ${fire.status_color || '#94a3b8'}">${fire.confidence || 0}%</span>
                </div>
                <div class="ai-compare-item">
                    <span class="compare-source">FIRMS</span>
                    <span class="compare-label">Temp</span>
                    <span class="compare-value">${hotspot.bright_ti4.toFixed(0)} K</span>
                </div>
                <div class="ai-compare-item">
                    <span class="compare-source">AI</span>
                    <span class="compare-label">Zone Risk</span>
                    <span class="compare-value" style="color: ${zone.risk_color || '#94a3b8'}">${zone.risk_level || 'N/A'}</span>
                </div>
            </div>
        </div>

        <!-- Recommendations -->
        ${threat.recommendations && threat.recommendations.length > 0 ? `
            <div style="margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--border-color);">
                <div style="font-size: 11px; font-weight: 600; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px;">
                    📋 Recommendations
                </div>
                ${threat.recommendations.map(rec => `
                    <div class="recommendation-item">${rec}</div>
                `).join("")}
            </div>
        ` : ""}
    `;
}

// ============================================
// HOTSPOT DETAIL PANEL
// ============================================

function showHotspotDetail(hotspot, index) {
    const panel = document.getElementById("hotspot-detail");

    panel.innerHTML = `
        <div style="margin-bottom: 12px;">
            <span class="result-badge" style="background:${hotspot.risk_level.color}22; color:${hotspot.risk_level.color}; border: 1px solid ${hotspot.risk_level.color}44;">
                ${hotspot.risk_level.icon} ${hotspot.risk_level.level} — Score ${hotspot.risk_score}/100
            </span>
        </div>

        <div class="result-row"><span class="label">Latitude</span><span class="value">${hotspot.lat.toFixed(5)}°</span></div>
        <div class="result-row"><span class="label">Longitude</span><span class="value">${hotspot.lon.toFixed(5)}°</span></div>
        <div class="result-row"><span class="label">Brightness (TI4)</span><span class="value">${hotspot.bright_ti4.toFixed(1)} K</span></div>
        <div class="result-row"><span class="label">Fire Rad. Power</span><span class="value">${hotspot.frp.toFixed(2)} MW</span></div>
        <div class="result-row"><span class="label">Confidence</span><span class="value" style="color:${hotspot.confidence_color}">${hotspot.confidence_label}</span></div>
        <div class="result-row"><span class="label">Acquisition</span><span class="value">${hotspot.acq_date} ${hotspot.acq_time}</span></div>
        <div class="result-row"><span class="label">Satellite</span><span class="value">${hotspot.satellite} / ${hotspot.instrument}</span></div>

        <button class="btn-primary btn-ai" style="margin-top: 12px;"
                onclick="runAIAnalysis(${hotspot.lat}, ${hotspot.lon}, ${index})">
            <span class="btn-icon">🔬</span> Run AI Analysis
        </button>

        <button class="btn-secondary" style="margin-top: 6px; width: 100%; text-align: center;"
                onclick="loadWeather(${hotspot.lat}, ${hotspot.lon}, ${index})">
            🌤️ Load Local Weather
        </button>
    `;
}

// ============================================
// WEATHER
// ============================================

async function loadWeather(lat, lon, index) {
    const weatherPanel = document.getElementById("weather-panel");
    const weatherContent = document.getElementById("weather-content");
    weatherPanel.style.display = "block";
    weatherContent.innerHTML = '<p class="placeholder-text">Loading weather...</p>';

    try {
        const response = await fetch(`/api/weather?lat=${lat}&lon=${lon}`);
        const data = await response.json();
        if (data.success) {
            const w = data.weather;
            const risk = w.fire_weather_risk;
            weatherContent.innerHTML = `
                <div class="weather-grid">
                    <div class="weather-item"><span class="w-value">${w.temperature}°C</span><span class="w-label">Temperature</span></div>
                    <div class="weather-item"><span class="w-value">${w.humidity}%</span><span class="w-label">Humidity</span></div>
                    <div class="weather-item"><span class="w-value">${w.wind_speed}</span><span class="w-label">Wind (km/h)</span></div>
                    <div class="weather-item"><span class="w-value">${w.wind_direction}°</span><span class="w-label">Wind Dir</span></div>
                </div>
                <div class="fire-weather-badge" style="background: ${risk.color}22; color: ${risk.color}; border: 1px solid ${risk.color}44;">
                    ${risk.icon} Fire Weather: ${risk.level} (${risk.score}/100)
                </div>
                ${risk.factors.length > 0 ? `<div style="margin-top: 8px;">${risk.factors.map(f => `<div class="recommendation-item">${f}</div>`).join("")}</div>` : ""}
            `;
        } else {
            weatherContent.innerHTML = `<p class="placeholder-text">Weather unavailable</p>`;
        }
    } catch (err) {
        weatherContent.innerHTML = `<p class="placeholder-text">Error loading weather</p>`;
    }
}

// ============================================
// STATS & ALERTS
// ============================================

function updateStats(hotspots) {
    document.getElementById("stat-total").textContent = hotspots.length;
    document.getElementById("stat-high").textContent = hotspots.filter(h => h.confidence === "h").length;
    document.getElementById("stat-critical").textContent = hotspots.filter(h => h.risk_score >= 75).length;
}

function updateAlerts(hotspots) {
    const critical = hotspots.filter(h => h.risk_score >= 50).sort((a, b) => b.risk_score - a.risk_score).slice(0, 10);
    const alertsTitle = document.getElementById("alerts-title");
    const alertsList = document.getElementById("alerts-list");
    if (critical.length > 0) {
        alertsTitle.style.display = "flex";
        alertsList.innerHTML = critical.map((h, i) => `
            <div class="alert-item" style="border-left-color: ${h.risk_level.color};" onclick="map.setView([${h.lat}, ${h.lon}], 10)">
                <div class="alert-header">
                    <span class="alert-title" style="color: ${h.risk_level.color}">${h.risk_level.icon} ${h.risk_level.level}</span>
                    <span class="alert-time">${h.acq_time}</span>
                </div>
                <div class="alert-meta">${h.lat.toFixed(3)}°, ${h.lon.toFixed(3)}° · FRP ${h.frp.toFixed(1)} MW</div>
            </div>
        `).join("");
    } else {
        alertsTitle.style.display = "none";
        alertsList.innerHTML = '<p class="placeholder-text">No active alerts</p>';
    }
}

function switchMode(mode) {
    document.querySelectorAll(".mode-btn").forEach(btn => btn.classList.toggle("active", btn.dataset.mode === mode));
    document.getElementById("live-controls").style.display = mode === "live" ? "flex" : "none";
    document.getElementById("analyze-controls").style.display = mode === "analyze" ? "flex" : "none";
    document.getElementById("right-panel-title").textContent = mode === "live" ? "Hotspot Details" : "Analysis Results";
}

function updateStatus(type, message) {
    const badge = document.getElementById("connection-status");
    const dot = badge.querySelector(".status-dot");
    const text = badge.querySelector(".status-text");
    text.textContent = message;
    dot.style.background = type === "success" ? "#22C55E" : type === "error" ? "#EF4444" : "#3B82F6";
    setTimeout(() => { text.textContent = "Ready"; dot.style.background = "#22C55E"; }, 5000);
}

document.addEventListener("DOMContentLoaded", () => {
    initMap();
    console.log("[App] FirePredict IA initialized");
});
