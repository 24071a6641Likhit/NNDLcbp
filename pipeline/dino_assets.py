"""Package just the pinned model definitions and the available ViT-S/14 register weights."""
import hashlib, json, shutil, subprocess, zipfile
from pathlib import Path

root=Path("repos/Dinomaly")
revision=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
assert revision=="1f252be03a918789b19848f0ca37166e7c28dada"
assert not subprocess.check_output(["git","-C",str(root),"status","--porcelain","--untracked-files=no"])
dest=Path("work/v1/uploads/dino")
dest.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(dest/"dinomaly.pyz","w") as z:
    files=["LICENSE","dinov2/__init__.py","dinov2/models/__init__.py",
           "dinov2/models/vision_transformer.py","models/__init__.py","models/uad.py",
           "models/vision_transformer.py"]
    files += [p.relative_to(root).as_posix() for p in (root/"dinov2/layers").glob("*.py")]
    for name in files:
        z.write(root/name,name)
weight=Path("weights/dinov2_vits14_reg4_pretrain.pth")
digest=hashlib.sha256(weight.read_bytes()).hexdigest()
assert digest=="f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb"
shutil.copyfile(weight,dest/weight.name)
(dest/"attribution.txt").write_text(f"Dinomaly https://github.com/guojiajeremy/Dinomaly {revision}\n"
    f"DINOv2 https://github.com/facebookresearch/dinov2 ViT-S/14 reg4 SHA256 {digest}\n"
    +(root/"LICENSE").read_text(encoding="utf-8"),encoding="utf-8")
(dest/"dataset-metadata.json").write_text(json.dumps({"id":"likhitmora/inspectai-dino-assets-v1",
    "title":"InspectAI DINO Assets v1","licenses":[{"name":"other"}]}))
