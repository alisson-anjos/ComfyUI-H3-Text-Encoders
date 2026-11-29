import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/**
 * Adds a standalone "⚡ Generate Plato's Key" button + live metrics card directly
 * onto `PlatosKeyCalibrateCLIP` so users can generate a key without wiring
 * `patched_clip` or triggering downstream samplers/video nodes!
 */
function buildSubgraphPrompt(fullOutput, targetNodeId) {
    const keep = new Set();
    const stack = [String(targetNodeId)];
    while (stack.length > 0) {
        const id = stack.pop();
        if (keep.has(id) || !fullOutput[id]) continue;
        keep.add(id);
        const inputs = fullOutput[id].inputs || {};
        for (const val of Object.values(inputs)) {
            if (Array.isArray(val) && val.length >= 1) {
                stack.push(String(val[0]));
            }
        }
    }
    const sub = {};
    for (const id of keep) {
        sub[id] = fullOutput[id];
    }
    return sub;
}

app.registerExtension({
    name: "PlatosKey.CalibrateUI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "PlatosKeyCalibrateCLIP") return;

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
            const node = this;

            // Create clean reactive DOM panel inside the node (button + status/metrics box)
            const container = document.createElement("div");
            container.style.cssText = [
                "display:flex",
                "flex-direction:column",
                "gap:6px",
                "width:100%",
                "padding:4px 2px",
                "box-sizing:border-box",
                "font-family:system-ui,-apple-system,sans-serif",
            ].join(";");

            const btn = document.createElement("button");
            btn.textContent = "⚡ Generate Plato's Key (Run Only This Node)";
            btn.style.cssText = [
                "width:100%",
                "padding:8px 10px",
                "border:none",
                "border-radius:6px",
                "background:linear-gradient(135deg,#4f46e5,#06b6d4)",
                "color:#fff",
                "font-weight:600",
                "font-size:12px",
                "cursor:pointer",
                "transition:opacity 0.15s",
            ].join(";");

            const statusBox = document.createElement("pre");
            statusBox.textContent = "Ready — click Generate to calibrate & save .safetensors into models/clip_projections/ (no downstream nodes required).";
            statusBox.style.cssText = [
                "margin:0",
                "padding:6px 8px",
                "border-radius:6px",
                "background:rgba(0,0,0,0.35)",
                "border:1px solid rgba(255,255,255,0.12)",
                "color:#cbd5e1",
                "font-size:11px",
                "line-height:1.35",
                "white-space:pre-wrap",
                "word-break:break-word",
                "max-height:150px",
                "overflow-y:auto",
            ].join(";");

            btn.onclick = async () => {
                btn.disabled = true;
                btn.style.opacity = "0.65";
                btn.textContent = "⏳ Calibrating Plato's Key...";
                statusBox.style.color = "#fde68a";
                statusBox.textContent = "Queued calibration subgraph (only donor/target -> PlatosKeyCalibrateCLIP). Watch ComfyUI console for live progress...";
                try {
                    const p = await app.graphToPrompt();
                    const subOutput = buildSubgraphPrompt(p.output, node.id);
                    if (!subOutput[String(node.id)]) {
                        throw new Error("Could not find PlatosKeyCalibrateCLIP in graph.");
                    }
                    await api.queuePrompt(0, { output: subOutput, workflow: p.workflow });
                } catch (err) {
                    statusBox.style.color = "#fca5a5";
                    statusBox.textContent = `Error: ${err?.message || err}`;
                    btn.disabled = false;
                    btn.style.opacity = "1";
                    btn.textContent = "⚡ Generate Plato's Key (Run Only This Node)";
                }
            };

            container.appendChild(btn);
            container.appendChild(statusBox);

            node._pkBtn = btn;
            node._pkStatus = statusBox;
            node.addDOMWidget("pk_calibrate_panel", "div", container, {
                serialize: false,
                hideOnZoom: false,
            });
            node.setSize([Math.max(node.size[0], 430), Math.max(node.size[1], 560)]);
            return res;
        };

        const origOnExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            if (origOnExecuted) origOnExecuted.apply(this, arguments);
            if (this._pkBtn) {
                this._pkBtn.disabled = false;
                this._pkBtn.style.opacity = "1";
                this._pkBtn.textContent = "⚡ Generate Plato's Key (Run Only This Node)";
            }
            if (this._pkStatus && message?.report?.[0]) {
                this._pkStatus.style.color = "#86efac";
                this._pkStatus.textContent = message.report[0];
            }
        };
    },
});
