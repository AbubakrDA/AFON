"""
AFON-Vision: Interactive HTML5 Canvas Architecture Renderer for Convolutional Neural Networks.

Renders authentic CNN topologies reflecting:
- Scenario A: Input (3x32x32) → Conv Stem (32x32x32) → External AFON Core (S, W, T, R) → ConvB1 → ConvB2 → ConvB3 → GAP → Classifier
- Scenario B: Input (3x32x32) → ConvB1 → ConvB2 → ConvB3 → Internal AFON Core (S, W, T, R) → GAP → Classifier
- Stacked 2D/3D feature-map volume slices with real dimensional labels
- Cyan forward activation pulses, Magenta backpropagation gradients, and Yellow AFON gate sparks.
"""

import json
from typing import Dict, Any, Optional
from visualizer.vision_engine import VisionTelemetryFrame


def generate_vision_canvas_html(
    frame: Optional[VisionTelemetryFrame] = None,
    scenario: str = "Scenario A (External AFON CNN)",
    height: int = 540,
    animation_speed: float = 1.0,
) -> str:
    """Generates self-contained HTML5 Canvas and JavaScript for CNN architecture visualization."""
    frame_dict = frame.to_dict() if frame else {
        "epoch": 0,
        "total_epochs": 10,
        "batch": 0,
        "total_batches": 20,
        "stage": "IDLE",
        "stage_label": "System Ready — Vision CNN Initialized",
        "model_scenario": scenario,
        "train_loss": 2.3025,
        "val_loss": 2.3025,
        "train_acc": 0.1000,
        "val_acc": 0.1000,
        "true_class_name": "frog",
        "pred_class_name": "frog",
        "pred_confidence": 0.8850,
        "active_channels_count": 32,
        "total_channels_count": 32,
        "effective_sparsity": 0.0,
        "estimated_macs": 6804160,
    }

    frame_json = json.dumps(frame_dict)
    is_scenario_a = "Scenario A" in scenario or "External" in scenario

    html_code = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <style>
            * {{
                box-sizing: border-box;
                margin: 0;
                padding: 0;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
            }}
            body, html {{
                width: 100%;
                height: 100%;
                background-color: #060913;
                overflow: hidden;
            }}
            #vision-container {{
                position: relative;
                width: 100%;
                height: {height}px;
                background: radial-gradient(circle at 50% 50%, #0d1527 0%, #060913 100%);
                border: 1px solid #1e293b;
                border-radius: 12px;
                box-shadow: 0 12px 36px rgba(0, 0, 0, 0.6);
                overflow: hidden;
            }}
            #vision-canvas {{
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                display: block;
            }}
            .hud-panel {{
                position: absolute;
                top: 12px;
                left: 14px;
                right: 14px;
                display: flex;
                justify-content: space-between;
                align-items: center;
                pointer-events: none;
                z-index: 10;
            }}
            .hud-badge {{
                background: rgba(15, 23, 42, 0.85);
                backdrop-filter: blur(8px);
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 6px 14px;
                color: #e2e8f0;
                font-size: 11px;
                font-weight: 600;
                display: flex;
                align-items: center;
                gap: 8px;
            }}
            .status-dot {{
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background-color: #00f5d4;
                box-shadow: 0 0 10px #00f5d4;
            }}
            .hud-metrics {{
                display: flex;
                gap: 8px;
            }}
            .metric-pill {{
                background: rgba(15, 23, 42, 0.85);
                backdrop-filter: blur(8px);
                border: 1px solid #1e293b;
                border-radius: 6px;
                padding: 4px 10px;
                color: #94a3b8;
                font-size: 10.5px;
                font-family: monospace;
            }}
            .metric-val {{
                color: #facc15;
                font-weight: 700;
            }}
        </style>
    </head>
    <body>
        <div id="vision-container">
            <div class="hud-panel">
                <div class="hud-badge">
                    <span class="status-dot"></span>
                    <span>CNN ARCHITECTURE: <strong style="color: #38bdf8;">{scenario}</strong></span>
                    <span style="color: #64748b;">|</span>
                    <span style="color: #00f5d4; font-family: monospace;" id="hud-stage">{frame_dict.get("stage_label", "IDLE")}</span>
                </div>
                <div class="hud-metrics">
                    <div class="metric-pill">SAMPLE: <span class="metric-val">{frame_dict.get("true_class_name", "N/A")}</span> → PRED: <span style="color:#00f5d4; font-weight:700;">{frame_dict.get("pred_class_name", "N/A")} ({frame_dict.get("pred_confidence", 0.0)*100:.1f}%)</span></div>
                    <div class="metric-pill">ACC: <span class="metric-val">{frame_dict.get("val_acc", 0.0)*100:.1f}%</span></div>
                    <div class="metric-pill">MACs: <span class="metric-val">{frame_dict.get("estimated_macs", 0):,}</span></div>
                </div>
            </div>
            <canvas id="vision-canvas"></canvas>
        </div>

        <script>
            (function() {{
                const canvas = document.getElementById("vision-canvas");
                const ctx = canvas.getContext("2d");
                const container = document.getElementById("vision-container");

                const telemetry = {frame_json};
                const IS_SCENARIO_A = {"true" if is_scenario_a else "false"};
                let speedMultiplier = {animation_speed};

                let dpr = window.devicePixelRatio || 1;
                let width = container.clientWidth;
                let height = container.clientHeight;

                function resize() {{
                    width = container.clientWidth;
                    height = container.clientHeight;
                    canvas.width = width * dpr;
                    canvas.height = height * dpr;
                    ctx.scale(dpr, dpr);
                }}
                window.addEventListener("resize", resize);
                resize();

                // Build CNN Stages
                function buildCNNStages() {{
                    const stages = [];
                    const cy = height * 0.54;

                    if (IS_SCENARIO_A) {{
                        // SCENARIO A: External Early AFON
                        // Input (3x32x32) -> Conv Stem (32x32x32) -> External AFON (32) -> Conv1 (16x16x32) -> Conv2 (8x8x64) -> Conv3 (8x8x128) -> GAP (128) -> Out (10)
                        stages.push({{ id: "input", label: "Input Image", dim: "3x32x32", x: width * 0.07, y: cy, w: 42, h: 42, color: "#38bdf8", type: "volume" }});
                        stages.push({{ id: "stem", label: "Conv Stem", dim: "32x32x32", x: width * 0.18, y: cy, w: 44, h: 44, color: "#06b6d4", type: "volume" }});
                        stages.push({{ id: "afon_ext", label: "External AFON", dim: "S·W·T·R (32)", x: width * 0.32, y: cy, w: 60, h: 84, color: "#facc15", isBox: true }});
                        stages.push({{ id: "conv1", label: "Conv Block 1", dim: "32x16x16", x: width * 0.46, y: cy, w: 38, h: 38, color: "#818cf8", type: "volume" }});
                        stages.push({{ id: "conv2", label: "Conv Block 2", dim: "64x8x8", x: width * 0.59, y: cy, w: 34, h: 34, color: "#a855f7", type: "volume" }});
                        stages.push({{ id: "conv3", label: "Conv Block 3", dim: "128x8x8", x: width * 0.72, y: cy, w: 32, h: 32, color: "#ec4899", type: "volume" }});
                        stages.push({{ id: "gap", label: "AvgPool (GAP)", dim: "128-dim", x: width * 0.83, y: cy, r: 16, color: "#00f5d4", type: "node" }});
                        stages.push({{ id: "head", label: "Classifier", dim: "10 Classes", x: width * 0.94, y: cy, r: 18, color: "#f43f5e", type: "output" }});
                    }} else {{
                        // SCENARIO B: Internal Deep AFON
                        // Input (3x32x32) -> Conv1 (16x16x32) -> Conv2 (8x8x64) -> Conv3 (8x8x128) -> Internal AFON (128) -> GAP (128) -> Out (10)
                        stages.push({{ id: "input", label: "Input Image", dim: "3x32x32", x: width * 0.08, y: cy, w: 44, h: 44, color: "#38bdf8", type: "volume" }});
                        stages.push({{ id: "conv1", label: "Conv Block 1", dim: "32x16x16", x: width * 0.22, y: cy, w: 40, h: 40, color: "#06b6d4", type: "volume" }});
                        stages.push({{ id: "conv2", label: "Conv Block 2", dim: "64x8x8", x: width * 0.37, y: cy, w: 36, h: 36, color: "#818cf8", type: "volume" }});
                        stages.push({{ id: "conv3", label: "Conv Block 3", dim: "128x8x8", x: width * 0.52, y: cy, w: 32, h: 32, color: "#a855f7", type: "volume" }});
                        stages.push({{ id: "afon_int", label: "Internal AFON", dim: "S·W·T·R (128)", x: width * 0.68, y: cy, w: 64, h: 90, color: "#facc15", isBox: true }});
                        stages.push({{ id: "gap", label: "AvgPool (GAP)", dim: "128-dim", x: width * 0.82, y: cy, r: 16, color: "#00f5d4", type: "node" }});
                        stages.push({{ id: "head", label: "Classifier", dim: "10 Classes", x: width * 0.94, y: cy, r: 18, color: "#f43f5e", type: "output" }});
                    }}

                    const links = [];
                    for (let i = 0; i < stages.length - 1; i++) {{
                        links.push({{ from: stages[i], to: stages[i + 1] }});
                    }}

                    return {{ stages, links }};
                }}

                const {{ stages, links }} = buildCNNStages();

                // Particle Flow
                const particles = [];
                links.forEach(l => {{
                    for (let k = 0; k < 3; k++) {{
                        particles.push({{
                            from: l.from,
                            to: l.to,
                            progress: Math.random(),
                            speed: (0.006 + Math.random() * 0.008) * speedMultiplier,
                            isAfon: l.to.isBox || l.from.isBox
                        }});
                    }}
                }});

                let time = 0;
                function draw() {{
                    time += 0.02;
                    ctx.clearRect(0, 0, width, height);

                    // Grid
                    ctx.save();
                    ctx.strokeStyle = "rgba(30, 41, 59, 0.25)";
                    ctx.lineWidth = 1;
                    for (let x = 0; x < width; x += 32) {{
                        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
                    }}
                    for (let y = 0; y < height; y += 32) {{
                        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
                    }}
                    ctx.restore();

                    // Connection Conduits
                    links.forEach(l => {{
                        ctx.save();
                        ctx.beginPath();
                        ctx.moveTo(l.from.x, l.from.y);
                        ctx.lineTo(l.to.x, l.to.y);
                        ctx.strokeStyle = l.to.isBox ? "rgba(250, 204, 21, 0.6)" : "rgba(0, 245, 212, 0.4)";
                        ctx.lineWidth = 2.5;
                        ctx.stroke();
                        ctx.restore();
                    }});

                    // Particles
                    particles.forEach(p => {{
                        p.progress += p.speed;
                        if (p.progress > 1) p.progress = 0;
                        const px = p.from.x + (p.to.x - p.from.x) * p.progress;
                        const py = p.from.y + (p.to.y - p.from.y) * p.progress;
                        ctx.save();
                        ctx.beginPath();
                        ctx.arc(px, py, 2.5, 0, Math.PI * 2);
                        ctx.fillStyle = p.isAfon ? "#facc15" : "#00f5d4";
                        ctx.shadowColor = ctx.fillStyle;
                        ctx.shadowBlur = 8;
                        ctx.fill();
                        ctx.restore();
                    }});

                    // Draw CNN Stages
                    stages.forEach(st => {{
                        ctx.save();
                        if (st.isBox) {{
                            // AFON Gating Core Box
                            const bx = st.x - st.w / 2;
                            const by = st.y - st.h / 2;
                            ctx.fillStyle = "rgba(15, 23, 42, 0.65)";
                            ctx.strokeStyle = st.color;
                            ctx.lineWidth = 2;
                            ctx.shadowColor = st.color;
                            ctx.shadowBlur = 12;
                            ctx.beginPath();
                            ctx.roundRect(bx, by, st.w, st.h, 8);
                            ctx.fill();
                            ctx.stroke();

                            // Sub-gates S, W, T, R
                            const gates = ["S", "W", "T", "R"];
                            const gColors = ["#00f5d4", "#06b6d4", "#a855f7", "#facc15"];
                            gates.forEach((g, idx) => {{
                                const gy = by + 16 + idx * 18;
                                ctx.beginPath();
                                ctx.arc(st.x - 14, gy, 5, 0, Math.PI * 2);
                                ctx.fillStyle = gColors[idx];
                                ctx.fill();
                                ctx.fillStyle = "#e2e8f0";
                                ctx.font = "bold 9px monospace";
                                ctx.textAlign = "left";
                                ctx.fillText(g + "-Gate", st.x - 4, gy + 3);
                            }});

                            // Labels
                            ctx.shadowBlur = 0;
                            ctx.fillStyle = st.color;
                            ctx.font = "bold 9.5px monospace";
                            ctx.textAlign = "center";
                            ctx.fillText(st.label.toUpperCase(), st.x, by - 8);
                            ctx.fillStyle = "#94a3b8";
                            ctx.font = "8.5px sans-serif";
                            ctx.fillText(st.dim, st.x, by + st.h + 14);

                        }} else if (st.type === "volume") {{
                            // Isometric stacked 2D feature map representation
                            const numSlices = 3;
                            for (let s = numSlices - 1; s >= 0; s--) {{
                                const ox = st.x - st.w / 2 + s * 4;
                                const oy = st.y - st.h / 2 - s * 4;
                                ctx.fillStyle = "rgba(15, 23, 42, 0.75)";
                                ctx.strokeStyle = st.color;
                                ctx.lineWidth = (s === 0) ? 2 : 1;
                                ctx.shadowColor = st.color;
                                ctx.shadowBlur = (s === 0) ? 10 : 0;
                                ctx.beginPath();
                                ctx.roundRect(ox, oy, st.w, st.h, 4);
                                ctx.fill();
                                ctx.stroke();
                            }}
                            ctx.shadowBlur = 0;
                            ctx.fillStyle = "#e2e8f0";
                            ctx.font = "bold 9.5px monospace";
                            ctx.textAlign = "center";
                            ctx.fillText(st.label, st.x, st.y - st.h / 2 - 14);
                            ctx.fillStyle = "#94a3b8";
                            ctx.font = "8.5px sans-serif";
                            ctx.fillText(st.dim, st.x, st.y + st.h / 2 + 14);

                        }} else {{
                            // Node (GAP or Classifier Head)
                            const pulse = 1.0 + Math.sin(time * 3) * 0.05;
                            const r = st.r * pulse;
                            ctx.beginPath();
                            ctx.arc(st.x, st.y, r, 0, Math.PI * 2);
                            ctx.fillStyle = "#090d16";
                            ctx.fill();
                            ctx.strokeStyle = st.color;
                            ctx.lineWidth = 2.5;
                            ctx.shadowColor = st.color;
                            ctx.shadowBlur = 10;
                            ctx.stroke();

                            ctx.beginPath();
                            ctx.arc(st.x, st.y, r * 0.5, 0, Math.PI * 2);
                            ctx.fillStyle = st.color;
                            ctx.fill();

                            ctx.shadowBlur = 0;
                            ctx.fillStyle = "#e2e8f0";
                            ctx.font = "bold 9px monospace";
                            ctx.textAlign = "center";
                            ctx.fillText(st.label, st.x, st.y - r - 8);
                            ctx.fillStyle = "#94a3b8";
                            ctx.font = "8.5px sans-serif";
                            ctx.fillText(st.dim, st.x, st.y + r + 14);
                        }}
                        ctx.restore();
                    }});

                    requestAnimationFrame(draw);
                }}
                draw();
            }})();
        </script>
    </body>
    </html>
    """
    return html_code

