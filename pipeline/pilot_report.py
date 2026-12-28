"""Build an offline, review-only report from the first Kaggle CPU pilot."""
import base64, json
from pathlib import Path
import cv2
import openvino as ov
import numpy as np

root=Path("work/v1")
folder=root/"runs/cpu"
metrics=json.loads((folder/"metrics.json").read_text())
timings=json.loads((folder/"parity.json").read_text())
model=ov.Core().compile_model(str(folder/"vae.xml"),"CPU",{"INFERENCE_PRECISION_HINT":"f32"})
rows=[json.loads(line) for line in (root/"manifests/mvtec_ad-bottle.jsonl").read_text().splitlines()]
samples=[r for r in rows if r["role"]=="validation"]
assert len(samples)==metrics["config"]["validation"]
def image(bgr,alt):
    encoded=base64.b64encode(cv2.imencode(".png",bgr)[1]).decode()
    return f'<img src="data:image/png;base64,{encoded}" alt="{alt}">'

results=[]
for r in samples:
    original=cv2.imread(str(root/r["image"]))
    x=np.ascontiguousarray(original[:,:,::-1].transpose(2,0,1)[None],np.float32)/255
    recon=model([x])[0]
    delta=np.abs(recon-x).mean(axis=1)[0]
    pred=np.rint(recon[0].transpose(1,2,0)[:,:,::-1]*255).clip(0,255).astype(np.uint8)
    heat=cv2.applyColorMap((delta.clip(0,.5)*510).astype(np.uint8),cv2.COLORMAP_INFERNO)
    results.append((float(delta.mean()),r["raw"],original,pred,heat))
results.sort(key=lambda v:v[0],reverse=True)
epochs=metrics["epochs"]
html="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>InspectAI | Bottle pilot</title>
<style>
body{font:16px/1.5 system-ui;color:#162b36;background:#f3f6f6;margin:0 auto;max-width:880px;padding:4%}
h1{line-height:1.1;margin:.3em 0}h2{margin-top:1.5em}small{color:#106761;font-weight:650;letter-spacing:.08em}
article{padding:14px;background:white;border-radius:12px;margin:14px 0;break-inside:avoid}
summary{cursor:pointer}section{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;text-align:center}
img{width:100%;display:block;border-radius:6px}table{width:100%;border-collapse:collapse}
td,th{text-align:left;padding:8px;border-bottom:1px solid #ced8da;font-variant-numeric:tabular-nums}
@media(max-width:510px){body{font-size:14px}td,th{padding:4px}section{font-size:12px}}
</style>
<small>INSPECTAI &nbsp; / &nbsp; CONV-VAE &nbsp; / &nbsp; PILOT 01</small>
<h1>Bottle reconstruction</h1>
<p>Three epochs on Kaggle CPU using 146 normal training images and 21 normal validation images.
The model is learning the general bottle shape. The examples below show where reconstruction still fails on clean parts.
No defect detection thresholds have been fitted. All decisions remain with an operator.</p>
<table><tr><th>Epoch</th><th>Training loss</th><th>Validation loss</th><th>Elapsed</th></tr>"""
for e in epochs:
    html+=f'<tr><td>{e["epoch"]}</td><td>{e["fit"]:.4f}</td><td>{e["validation"]:.4f}</td><td>{e["seconds"]:.1f} s</td></tr>'
html+="""</table><p>Reconstruction loss combines mean absolute error and 0.35 × (1 − SSIM). Training also uses a separate KL penalty.</p>
<h2>Local OpenVINO speed</h2><table><tr><th>Device</th><th>Median</th><th>95th percentile</th><th>Max error vs PyTorch</th></tr>"""
for d,t in timings.items():
    label="Intel Iris Xe" if d=="GPU" else "Intel i5-1334U"
    html+=f'<tr><td>{label}</td><td>{t["warm_p50_ms"]:.2f} ms</td><td>{t["warm_p95_ms"]:.2f} ms</td><td>{t["max_abs_error"]:.2e}</td></tr>'
html+="""</table><p>20 warm FP32 forward passes per device cycling through three validation images at 256 × 256. Excludes file loading, routing and reporting.</p>
<h2>All 21 validation images</h2><p>Largest mean absolute error first. The same scale applies to all maps.
Dark regions have little error. Bright yellow represents an error of 0.5 or more on the 0–1 pixel scale.
Bright regions on these normal bottles show potential false alarms.</p>"""
for i,(err,name,a,b,c) in enumerate(results):
    html+=f'<article><details {"open" if i in (0,10,20) else ""}><summary>{Path(name).name} &nbsp; · &nbsp; Mean absolute error {err:.4f}</summary><section>'
    for label,arr in zip(["Original","Reconstruction","Absolute error"],[a,b,c]):
        html+=f"<div>{label}{image(arr,label)}</div>"
    html+="</section></details></article>"
html+="""<footer>Source images © 2019 MVTec Software GmbH. MVTec AD, Bergmann et al. (CVPR 2019).
Resized samples and derived comparisons for noncommercial research under
<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</footer></html>"""
(folder/"report.html").write_text(html,encoding="utf-8")
print(len(results),results[0][:2],results[-1][:2])
