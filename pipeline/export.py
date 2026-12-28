"""Local inference/export only. Check PyTorch and OpenVINO on validation images."""
import json, sys, time, hashlib, warnings
import openvino as ov
from train import torch, VAE
from prepare import cv2, np, OUT

def tensor(row):
    im=cv2.imread(str(OUT/row["image"]))
    im=cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(im[:,:,::-1].transpose(2,0,1)[None],np.float32)/255

def load_rows(mode,roles):
    cats={"bottle"} if mode in ("cpu","bottle") else None
    for path in sorted((OUT/"manifests").glob("*.jsonl")):
        for s in path.read_text().splitlines():
            x=json.loads(s)
            if x["role"] in roles and (cats is None or x["category"] in cats):
                yield x

@torch.inference_mode()
def export(mode):
    torch.set_num_threads(4)
    run=OUT/"runs"/mode
    checkpoint=torch.load(run/"best.pt",map_location="cpu",weights_only=True)
    manifest=OUT/"uploads"/("bottle" if mode=="cpu" else mode)/"inspectai.json"
    assert checkpoint["config"]["manifest"]==hashlib.sha256(manifest.read_bytes()).hexdigest()
    model=VAE().eval()
    model.load_state_dict(checkpoint["model"])
    samples={}
    for row in load_rows(mode,{"validation"}):
        bucket=samples.setdefault(row["category"],[])
        if len(bucket)<3:
            bucket.append(tensor(row))
    examples=[im for cls in samples.values() for im in cls]
    assert set(samples)==set(checkpoint["config"]["classes"])
    torch.onnx.export(model,torch.from_numpy(examples[0]),str(run/"vae.onnx"),
        input_names=["image"],output_names=["reconstruction"],opset_version=17,dynamo=False)
    core=ov.Core()
    ir=core.read_model(str(run/"vae.onnx"))
    ov.save_model(ir,str(run/"vae.xml"),compress_to_fp16=False)
    refs=[model(torch.from_numpy(x)).numpy() for x in examples]
    checks={}
    for device in ["CPU","GPU"]:
        if device not in core.available_devices:
            continue
        config={"PERFORMANCE_HINT":"LATENCY","INFERENCE_PRECISION_HINT":"f32"}
        if device=="GPU":
            config["CACHE_DIR"]="ov_cache"
        compiled=core.compile_model(str(run/"vae.xml"),device,config)
        compiled([examples[0]])
        errors=[]
        times=[]
        for i in range(max(20,len(examples))):
            idx=i%len(examples)
            start=time.perf_counter()
            pred=compiled([examples[idx]])[0]
            times.append((time.perf_counter()-start)*1000)
            errors.append(float(np.max(np.abs(pred-refs[idx]))))
        checks[device]={"n":len(times),"max_abs_error":max(errors),"warm_p50_ms":float(np.median(times)),
                        "warm_p95_ms":float(np.percentile(times,95))}
        print(device,checks[device],flush=True)
        (run/"parity.json").write_text(json.dumps(checks,indent=2))
        assert np.isfinite(errors).all() and max(errors)<.001
    assert "CPU" in checks

if __name__=="__main__":
    export(sys.argv[1])
