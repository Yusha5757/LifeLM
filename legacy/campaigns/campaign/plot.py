"""Reproducible figures from compact numeric evidence, without weights or GPUs."""
import html
import json
from pathlib import Path
import shutil
import subprocess

from .store import atomic, write_json


SERIES = {
    "architectures": ("Historical checkpoint parameter counts", "Model", "Parameters"),
    "historical_bpb": ("Historical bits per byte", "Checkpoint", "Bits per byte"),
    "search_sensitivity": ("Configuration sensitivity in evaluated candidates", "Configuration", "Utility"),
    "confirmation": ("Held-out confirmation utility change", "Configuration", "Paired utility difference"),
    "benchmark_accuracy": ("Standard benchmark accuracy", "Benchmark", "Accuracy"),
    "native_capabilities": ("Native capability utility by task", "Task", "Utility"),
    "repetition": ("Repeated four-grams by baseline", "Configuration", "Repeated four-gram fraction"),
    "context": ("Context retrieval by input length and evidence position", "Length and position", "Utility"),
    "performance": ("Fixed-workload generation throughput", "Precision and workload", "Tokens per second"),
    "heads": ("Attention head zero ablation", "Head / block", "Change in target NLL"),
    "blocks": ("Block ablation", "Block", "Change in target NLL"),
    "logit_lens": ("Target rank through Transformer blocks", "Block", "Target rank"),
    "representations": ("Representation similarity", "Checkpoint and block", "Linear CKA"),
    "tools": ("Deterministic tool accuracy", "Tool", "Accuracy"),
    "retrieval": ("False support on synthetic negative probes", "Lookup variant", "False support rate"),
    "reliability": ("Next-token probability calibration", "Mean confidence", "Accuracy"),
    "risk_coverage": ("Selective multiple-choice prediction", "Coverage", "Error rate"),
    "gpu_utilization": ("GPU utilization time series", "Elapsed seconds", "Utilization %"),
    "board_power": ("GPU board power time series", "Elapsed seconds", "Watts"),
    "gpu_energy": ("Sampled GPU board energy", "Device", "kWh"),
    "historical_updates": ("Documented historical optimizer updates", "Evidence source", "Updates"),
    "robustness": ("Perturbed prompt utility change", "Perturbation", "Paired utility delta"),
    "attention_entropy": ("Attention entropy by layer and head", "Layer and head", "Entropy (nats)"),
    "patching": ("Activation patching and controls", "Intervention and layer", "Change in target NLL"),
    "loss_position": ("Teacher-forced token loss by position", "Token position", "NLL (nats)"),
}

SERIES.update({
    "historical_expanded_bpb": ("Historical held-out text encoding cost", "Checkpoint", "Mean document bits per byte"),
    "historical_latency": ("Historical inference latency", "Checkpoint", "Mean seconds per generation"),
    "heads_mean": ("Attention head mean ablation", "Head / block", "Change in target NLL"),
    "head_interactions": ("Joint versus additive head effects", "Candidate pair", "Joint minus summed target NLL changes"),
    "induction_causal": ("Copy probes after clean head-output patching", "Checkpoint and probe", "Corrupted target NLL restored"),
    "weight_spectrum": ("Embedding weight-delta singular spectrum", "Component", "Singular value"),
    "weight_concentration": ("Weight change energy by component", "Checkpoint and component", "Share of squared change"),
    "assisted_accuracy": ("Matched tool access comparison", "Generation arm", "Exact answer accuracy"),
})



def svg_series(title, xlabel, ylabel, points):
    from math import isfinite
    rows = [p for p in points if p.get("y") is not None and isfinite(p["y"])]
    if not rows:
        return None
    rows = rows[:3000]
    labels = isinstance(rows[0]["x"], str)
    x_values = [i if labels else row["x"] for i, row in enumerate(rows)]
    low_x, high_x = min(x_values), max(x_values)
    lo = min(min(row.get("low", row["y"]), row["y"]) for row in rows)
    hi = max(max(row.get("high", row["y"]), row["y"]) for row in rows)
    low_y = min(0, lo)
    high_y = hi if hi > low_y else low_y + 1
    left, top, width, height = 89, 79, 787, 288
    x = lambda value: left + 14 + (width-28) * (value-low_x) / (high_x-low_x or 1)
    y = lambda value: top + height * (high_y-value)/(high_y-low_y)
    escape = html.escape
    color = {"final": "#175eaf", "s075": "#b54f28", "base": "#44755b"}
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="474" viewBox="0 0 920 474">',
             '<rect width="920" height="474" fill="#ffffff"/>',
             f'<text x="42" y="39" font-family="sans-serif" font-size="21" font-weight="600" fill="#172335">{escape(title)}</text>',
             f'<text x="{left}" y="65" font-family="sans-serif" font-size="12">{escape(ylabel)}</text>']
    for i in range(6):
        v = low_y + (high_y-low_y)*i/5
        lines.append(f'<path d="M {left} {y(v):.2f} h {width}" stroke="#dbe3ed" />')
        lines.append(f'<text x="{left-8}" y="{y(v)+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{v:.3g}</text>')
    lines.append(f'<text x="482" y="454" text-anchor="middle" font-family="sans-serif" font-size="13">{escape(xlabel)}</text>')
    names = sorted({str(row.get("group", "measurement")) for row in rows})
    for idx, name in enumerate(names[:8]):
        shade = color.get(name, ("#175eaf", "#b54f28", "#44755b", "#7a468e", "#a47c28")[idx % 5])
        group = [(x(v), y(row["y"])) for row, v in zip(rows, x_values) if str(row.get("group", "measurement")) == name]
        if not labels and len(group) > 1:
            lines.append(f'<polyline fill="none" stroke="{shade}" stroke-width="1.1" points="' + " ".join(f"{px:.2f},{py:.2f}" for px,py in group) + '"/>')
        for row, value in zip(rows, x_values):
            if str(row.get("group", "measurement")) != name:
                continue
            px, py = x(value), y(row["y"])
            if "low" in row and "high" in row:
                lines.append(f'<path d="M {px:.2f} {y(row["low"]):.2f} V {y(row["high"]):.2f}" stroke="{shade}"/>')
            lines.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3" fill="{shade}"><title>{escape(str(row["x"]))} · {row["y"]:.5g}</title></circle>')
        if len(names) > 1:
            lines.append(f'<text x="{left+idx*97}" y="426" fill="{shade}" font-family="sans-serif" font-size="10">{escape(name[:15])}</text>')
    tick_indices = sorted({int(i*(len(rows)-1)/min(8, max(1,len(rows)-1))) for i in range(min(8, max(1,len(rows)-1))+1)}) if labels else []
    ticks = [(x(x_values[i]), str(rows[i]["x"])[:16]) for i in tick_indices]
    if not labels:
        ticks = [(x(low_x+(high_x-low_x)*i/5), f'{low_x+(high_x-low_x)*i/5:.4g}') for i in range(6)]
    for px, label in ticks:
        lines.append(f'<text x="{px:.2f}" y="390" text-anchor="middle" font-family="sans-serif" font-size="10">{escape(label)}</text>')
    return "\n".join(lines + ["</svg>"])


def svg_heads(points, title="Attention head ablation · target NLL change"):
    if not points:
        return None
    values = {(int(r["x"].split("/")[0]), int(r["x"].split("/")[1])): r["y"] for r in points if r["y"] is not None}
    biggest = max((abs(v) for v in values.values()), default=0) or 1
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 550" width="780" height="550">',
             '<rect width="780" height="550" fill="white"/>',
             f'<text x="49" y="39" font-family="sans-serif" font-size="22" fill="#172335">{html.escape(title)}</text>']
    for layer in range(16):
        lines.append(f'<text x="48" y="{87+26*layer}" font-family="sans-serif" font-size="11">{layer}</text>')
        for head in range(10):
            value = values.get((layer, head))
            if value is None:
                shade = "#e5e8ed"
            else:
                t = abs(value)/biggest
                rgb = (238 - 193*t, 244 - 118*t, 251 - 52*t) if value >= 0 else (251 - 54*t, 244 - 123*t, 238 - 176*t)
                shade = "#" + "".join(f"{int(c):02x}" for c in rgb)
            label = "missing" if value is None else f"{value:+.4f}"
            lines.append(f'<rect x="{82+63*head}" y="{70+26*layer}" width="60" height="22" fill="{shade}"><title>Block {layer}, head {head}: {label}</title></rect>')
    for h in range(10):
        lines.append(f'<text x="{107+63*h}" y="510" font-family="sans-serif" font-size="11">{h}</text>')
    return "\n".join(lines + ['<text x="82" y="534" font-family="sans-serif" font-size="11">Blue increases loss, rust decreases loss, gray indicates missing cells.</text>', '</svg>'])


def render(root):
    root = Path(root)
    source = root / "statistics" / "figure_data.json"
    data = json.loads(source.read_text())
    directory = root / "figures"
    directory.mkdir(exist_ok=True)
    manifest = []
    for key, (title, xlabel, ylabel) in SERIES.items():
        points = data.get(key, [])
        content = svg_heads(points, title) if key in {"heads","heads_mean"} else svg_series(title, xlabel, ylabel, points)
        meta = {"id": key, "title": title, "source": f"statistics/figure_data.json#{key}",
                "metric": ylabel, "plotting_function": "svg_heads" if key in {"heads","heads_mean"} else "svg_series"}
        if content is None:
            manifest.append(meta | {"status": "unavailable", "reason": "No scored numerical observations"})
            continue
        svg = directory / f"{key}.svg"
        atomic(svg, content.encode())
        filenames = [str(svg.relative_to(root))]
        png = directory / f"{key}.png"
        try:
            if shutil.which("magick"):
                subprocess.run(["magick", "-background", "white", str(svg), str(png)], check=True,
                               capture_output=True, timeout=8)
            else:
                import cairosvg
                cairosvg.svg2png(bytestring=content.encode(), write_to=str(png))
            if png.is_file():
                filenames.append(str(png.relative_to(root)))
        except (ImportError, OSError, subprocess.SubprocessError):
            png.unlink(missing_ok=True)
        manifest.append(meta | {"status": "generated", "files": filenames})
    for missing in ("historical_training_validation_curves",
                    "carbon_and_financial_history", "energy_per_batch_cell", "human_review_scores"):
        manifest.append({"id": missing, "status": "unavailable", "reason": "No measured or independently validated data for this requested figure"})
    write_json(root / "FIGURE_MANIFEST.json", manifest)
    return manifest
