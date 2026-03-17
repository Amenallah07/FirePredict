// ============================================
// FIREPREDICT IA - Image Analysis Module
// ============================================

// ============================================
// FILE UPLOAD HANDLING
// ============================================

// File upload handling is initialized in the DOMContentLoaded block at the bottom

function handleFileSelect(file) {
    // Validate
    const allowed = ["image/jpeg", "image/png", "image/bmp", "image/tiff"];
    if (!allowed.includes(file.type) && !file.name.match(/\.(jpg|jpeg|png|bmp|tiff|tif)$/i)) {
        alert("Unsupported format. Use JPG, PNG, BMP, or TIFF.");
        return;
    }

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById("image-preview").src = e.target.result;
        document.getElementById("image-preview-container").style.display = "block";
        document.getElementById("upload-zone").style.display = "none";
        document.getElementById("btn-analyze").disabled = false;
    };
    reader.readAsDataURL(file);
}

function clearImage() {
    document.getElementById("image-preview-container").style.display = "none";
    document.getElementById("upload-zone").style.display = "block";
    document.getElementById("btn-analyze").disabled = true;
    document.getElementById("image-input").value = "";
    document.getElementById("analysis-results").style.display = "none";
}

// ============================================
// IMAGE ANALYSIS
// ============================================

async function analyzeImage() {
    const fileInput = document.getElementById("image-input");
    if (!fileInput.files || fileInput.files.length === 0) return;

    const btn = document.getElementById("btn-analyze");
    const prevText = btn.innerHTML;
    btn.innerHTML = '<span class="btn-icon">⏳</span> Analyzing...';
    btn.classList.add("loading");
    btn.disabled = true;

    const formData = new FormData();
    formData.append("image", fileInput.files[0]);

    try {
        const response = await fetch("/api/analyze", {
            method: "POST",
            body: formData,
        });
        const data = await response.json();

        if (data.success) {
            displayResults(data.results);
            updateStatus("success", "Analysis complete");
        } else {
            updateStatus("error", data.error || "Analysis failed");
            alert("Analysis failed: " + (data.error || "Unknown error"));
        }
    } catch (err) {
        updateStatus("error", "Connection error");
        console.error("[Analysis]", err);
    } finally {
        btn.innerHTML = prevText;
        btn.classList.remove("loading");
        btn.disabled = false;
    }
}

// ============================================
// DISPLAY RESULTS
// ============================================

function displayResults(results) {
    const container = document.getElementById("analysis-results");
    container.style.display = "block";

    // --- Zone Risk ---
    const zoneCard = document.getElementById("result-zone");
    const zone = results.zone_risk;

    if (zone && !zone.error) {
        zoneCard.style.borderLeftColor = zone.risk_color;
        document.getElementById("zone-risk-content").innerHTML = `
            <div style="margin-bottom: 8px;">
                <span class="result-badge" style="background:${zone.risk_color}22; color:${zone.risk_color}; border: 1px solid ${zone.risk_color}44;">
                    ${zone.risk_level} — ${zone.confidence}%
                </span>
            </div>
            <div class="result-row">
                <span class="label">Zone Type</span>
                <span class="value">${zone.prediction}</span>
            </div>
            <div class="result-row">
                <span class="label">Description</span>
                <span class="value" style="font-size: 11px; font-family: var(--font-main); font-weight: 400; color: var(--text-secondary);">
                    ${zone.risk_description}
                </span>
            </div>
            <div style="margin-top: 8px;">
                ${Object.entries(zone.probabilities).map(([cls, prob]) => `
                    <div class="result-row">
                        <span class="label">${cls}</span>
                        <div style="flex: 1; margin: 0 8px;">
                            <div style="background: var(--bg-input); border-radius: 4px; height: 6px; overflow: hidden;">
                                <div style="background: ${prob > 50 ? 'var(--accent-orange)' : 'var(--accent-blue)'}; width: ${prob}%; height: 100%; border-radius: 4px;"></div>
                            </div>
                        </div>
                        <span class="value">${prob}%</span>
                    </div>
                `).join("")}
            </div>
        `;
    } else {
        document.getElementById("zone-risk-content").innerHTML =
            '<p class="placeholder-text">Model not available</p>';
    }

    // --- Fire Detection ---
    const fireCard = document.getElementById("result-fire");
    const fire = results.fire_detection;

    if (fire && !fire.error) {
        fireCard.style.borderLeftColor = fire.status_color;
        document.getElementById("fire-detection-content").innerHTML = `
            <div style="margin-bottom: 8px;">
                <span class="result-badge" style="background:${fire.status_color}22; color:${fire.status_color}; border: 1px solid ${fire.status_color}44;">
                    ${fire.status_icon} ${fire.prediction} — ${fire.confidence}%
                </span>
            </div>
            <div style="margin-top: 8px;">
                ${Object.entries(fire.probabilities).map(([cls, prob]) => `
                    <div class="result-row">
                        <span class="label">${cls}</span>
                        <div style="flex: 1; margin: 0 8px;">
                            <div style="background: var(--bg-input); border-radius: 4px; height: 6px; overflow: hidden;">
                                <div style="background: ${cls === 'fire' ? 'var(--accent-red)' : 'var(--accent-green)'}; width: ${prob}%; height: 100%; border-radius: 4px;"></div>
                            </div>
                        </div>
                        <span class="value">${prob}%</span>
                    </div>
                `).join("")}
            </div>
        `;
    } else {
        document.getElementById("fire-detection-content").innerHTML =
            '<p class="placeholder-text">Model not available</p>';
    }

    // --- Threat Assessment ---
    const threatCard = document.getElementById("result-threat");
    const threat = results.threat_assessment;

    if (threat) {
        threatCard.style.borderLeftColor = threat.color;
        document.getElementById("threat-content").innerHTML = `
            <div style="margin-bottom: 8px;">
                <span class="result-badge" style="background:${threat.color}22; color:${threat.color}; border: 1px solid ${threat.color}44;">
                    ${threat.level}
                </span>
            </div>
            <p style="font-size: 13px; color: var(--text-primary); margin-bottom: 8px;">
                ${threat.message}
            </p>
            ${threat.recommendations.length > 0 ? `
                <div>
                    ${threat.recommendations.map(r => `
                        <div class="recommendation-item">${r}</div>
                    `).join("")}
                </div>
            ` : ""}
        `;
    }
}

// ============================================
// DEMO MODE - Workshop Fire Scenario
// ============================================

document.addEventListener("DOMContentLoaded", () => {
    const uploadZone = document.getElementById("upload-zone");
    const imageInput = document.getElementById("image-input");
    const demoInput = document.getElementById("demo-image-input");

    // Drag & Drop for main upload
    uploadZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        uploadZone.classList.add("dragover");
    });

    uploadZone.addEventListener("dragleave", () => {
        uploadZone.classList.remove("dragover");
    });

    uploadZone.addEventListener("drop", (e) => {
        e.preventDefault();
        uploadZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            imageInput.files = e.dataTransfer.files;
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });

    imageInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });

    // Demo image input
    demoInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleDemoFileSelect(e.target.files[0]);
        }
    });
});


function handleDemoFileSelect(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById("demo-preview-img").src = e.target.result;
        document.getElementById("demo-preview").style.display = "block";
    };
    reader.readAsDataURL(file);
}


async function runDemoAnalysis() {
    const fileInput = document.getElementById("demo-image-input");
    if (!fileInput.files || fileInput.files.length === 0) return;

    const demoResults = document.getElementById("demo-results");
    demoResults.innerHTML = `
        <div style="text-align: center; padding: 16px;">
            <div class="spinner" style="margin: 0 auto 12px;"></div>
            <p style="color: var(--text-secondary); font-size: 13px;">
                Running EfficientNet-B0...<br>
                Module 1: Zone Risk · Module 2: Fire Detection
            </p>
        </div>
    `;

    const formData = new FormData();
    formData.append("image", fileInput.files[0]);

    try {
        const response = await fetch("/api/demo-analyze", {
            method: "POST",
            body: formData,
        });
        const data = await response.json();

        if (data.success) {
            displayDemoResults(data.results);
            updateStatus("success", "Demo analysis complete");
        } else {
            demoResults.innerHTML = `
                <div style="text-align: center; padding: 12px; color: #EF4444;">
                    ⚠️ ${data.error || "Analysis failed"}
                </div>
            `;
        }
    } catch (err) {
        demoResults.innerHTML = `
            <div style="text-align: center; padding: 12px; color: #EF4444;">
                ⚠️ Connection error
            </div>
        `;
    }
}


function displayDemoResults(results) {
    const container = document.getElementById("demo-results");
    const zone = results.zone_risk || {};
    const fire = results.fire_detection || {};
    const threat = results.threat_assessment || {};

    container.innerHTML = `
        <!-- Threat verdict -->
        <div class="ai-verdict" style="background: ${threat.color}15; border: 1px solid ${threat.color}44;">
            <div style="font-size: 15px; font-weight: 700; color: ${threat.color}; margin-bottom: 4px;">
                ${threat.level} THREAT
            </div>
            <div style="font-size: 12px; color: var(--text-secondary);">
                ${threat.message}
            </div>
        </div>

        <!-- Results -->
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
        <div class="ai-result-row" style="margin-top: 6px;">
            <span class="ai-label">Fire Status</span>
            <span class="ai-value" style="color: ${fire.status_color || '#94a3b8'}">
                ${fire.status_icon || ''} ${fire.prediction || 'N/A'} · ${fire.confidence || 0}%
            </span>
        </div>

        <!-- Recommendations -->
        ${threat.recommendations && threat.recommendations.length > 0 ? `
            <div style="margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--border-color);">
                <div style="font-size: 11px; font-weight: 600; color: var(--text-secondary); text-transform: uppercase; margin-bottom: 6px;">
                    📋 AI Recommendations
                </div>
                ${threat.recommendations.map(r => `
                    <div class="recommendation-item">${r}</div>
                `).join("")}
            </div>
        ` : ""}

        <!-- POC Notice -->
        <div style="margin-top: 12px; padding: 10px; background: rgba(59,130,246,0.1); border: 1px solid rgba(59,130,246,0.3); border-radius: 8px;">
            <div style="font-size: 11px; font-weight: 600; color: var(--accent-blue); margin-bottom: 4px;">
                ℹ️ POC DEMONSTRATION
            </div>
            <div style="font-size: 11px; color: var(--text-secondary); line-height: 1.5;">
                This analysis uses high-resolution training imagery.
                Production system requires high-resolution satellite data partnerships 
                for real-time fire detection from space.
            </div>
        </div>
    `;
}
