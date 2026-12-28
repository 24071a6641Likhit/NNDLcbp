"""Stage a standalone, private GPU notebook for Kaggle CLI submission."""
import json, sys
from pathlib import Path

mode=sys.argv[1]
assert mode in ("bottle","known19","dino","cpu")
slug="inspectai-vae-"+mode+"-v1"
dest=Path("work/v1/kernels")/mode
dest.mkdir(parents=True,exist_ok=True)
meta={"id":"likhitmora/"+slug,"title":"InspectAI VAE "+mode+" v1",
      "code_file":"train.ipynb","language":"python","kernel_type":"notebook",
      "is_private":True,"enable_gpu":True,"enable_internet":False,
      "dataset_sources":["likhitmora/inspectai-"+mode+"-v1"],"competition_sources":[],"kernel_sources":[]}
if mode=="cpu":
    meta.update(enable_gpu=False,dataset_sources=["likhitmora/inspectai-bottle-v1"])
if mode=="dino":
    meta.update(id="likhitmora/inspectai-dinomaly-19-v1",title="InspectAI Dinomaly 19 v1",
                dataset_sources=["likhitmora/inspectai-known19-v1","likhitmora/inspectai-dino-assets-v1"])
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))
code=Path(__file__).with_name("dinomaly.py" if mode=="dino" else "train.py").read_text()
if mode=="cpu":
    code=code.replace("    run()", "    run(cpu_check=True)")
nb={"nbformat":4,"nbformat_minor":4,
    "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
    "cells":[{"cell_type":"code","source":code.splitlines(True),"outputs":[],"execution_count":None,"metadata":{}}]}
(dest/"train.ipynb").write_text(json.dumps(nb,indent=1))
