"""Make a private Kaggle input containing only normal fit/validation PNGs."""
import json, sys, hashlib, zipfile
from prepare import KNOWN, OUT, RAW

mode=sys.argv[1]
assert mode in ("bottle","known19")
slug="inspectai-"+mode+"-v1"
dest=OUT/"uploads"/mode
dest.mkdir(exist_ok=True,parents=True)
if mode=="known19":
    audit=json.loads((OUT/"audit.json").read_text())
    assert not audit["cross_role_duplicates"]
rows=[]
for src,cats in KNOWN.items():
    for cat in cats:
        if mode=="bottle" and cat!="bottle":
            continue
        file=OUT/"manifests"/f"{src}-{cat}.jsonl"
        records=[json.loads(s) for s in file.read_text().splitlines()]
        with zipfile.ZipFile(dest/(cat+".npz"),"w",compression=zipfile.ZIP_STORED) as archive:
            for x in records:
                if x["role"] not in ("fit","validation"):
                    continue
                assert x["official"]=="train" and not x["label"]
                buf=(OUT/x["image"]).read_bytes()
                archive.writestr(x["id"]+".png",buf)
                rows.append({**{k:x[k] for k in ("id","category","source","role","box","target")},
                             "digest":hashlib.sha256(buf).hexdigest()})
assert len({x["digest"] for x in rows})==len(rows)
manifest=json.dumps(rows,sort_keys=True)
(dest/"inspectai.json").write_text(manifest)
license_text=(RAW/"mvtec_ad/readme.txt").read_text(errors="replace")
license_text+="\nInspectAI research derivatives. Resized, padded PNG images.\n"+(RAW/"mvtec_ad/license.txt").read_text()
if mode=="known19":
    license_text+="\nMPDD, Jezek et al., https://github.com/stepanje/MPDD (CC BY-NC-SA 4.0)\n"
    license_text+="VisA, Zou et al., Amazon, https://github.com/amazon-science/spot-diff (CC BY 4.0)\n"
    license_text+=(RAW/"visa/LICENSE-DATASET").read_text()
(dest/"attribution.txt").write_text(license_text,encoding="utf-8")
(dest/"dataset-metadata.json").write_text(json.dumps({"title":"InspectAI "+mode+" v1",
    "id":"likhitmora/"+slug,"licenses":[{"name":"CC-BY-NC-SA-4.0" if mode=="bottle" else "other"}]}))
print(len(rows),sum(p.stat().st_size for p in dest.iterdir()),hashlib.sha256(manifest.encode()).hexdigest())
