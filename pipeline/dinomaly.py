"""InspectAI multi-class Dinomaly pilot. Run training only on a Kaggle GPU."""
import os, sys, time, hashlib, json, random, zipfile
from functools import partial
from pathlib import Path
os.environ["XFORMERS_DISABLED"]="1"
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F

def build(assets):
    sys.path.insert(0,str(assets/"dinomaly.pyz"))
    from dinov2.models.vision_transformer import vit_small
    from models.vision_transformer import Block,bMlp,LinearAttention2
    from models.uad import ViTill
    weights=assets/"dinov2_vits14_reg4_pretrain.pth"
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=="f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb"
    encoder=vit_small(patch_size=14,img_size=518,block_chunks=0,init_values=1e-8,
                      num_register_tokens=4,interpolate_antialias=False,interpolate_offset=.1)
    encoder.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    encoder.requires_grad_(False).eval()
    bottleneck=nn.ModuleList([bMlp(384,1536,384,drop=.2)])
    decoder=nn.ModuleList([Block(dim=384,num_heads=6,mlp_ratio=4.,qkv_bias=True,
                           norm_layer=partial(nn.LayerNorm,eps=1e-8),attn=LinearAttention2) for _ in range(8)])
    layers=[[0,1,2,3],[4,5,6,7]]
    model=ViTill(encoder,bottleneck,decoder,target_layers=list(range(2,10)),
        fuse_layer_encoder=layers,fuse_layer_decoder=layers)
    for layer in nn.ModuleList([bottleneck,decoder]).modules():
        if isinstance(layer,nn.Linear):
            nn.init.trunc_normal_(layer.weight,std=.01,a=-.03,b=.03)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    return model

def objective(en,de,p=None):
    loss=0
    for a,b in zip(en,de):
        if p is not None:
            with torch.no_grad():
                distance=1-F.cosine_similarity(a,b,dim=1)
                k=max(1,int(distance.numel()*(1-p)))
                easy=distance<torch.topk(distance.flatten(),k).values[-1]
            b.register_hook(lambda grad,e=easy: grad.masked_fill(e[:,None],0)+.1*grad*e[:,None])
        loss=loss+(1-F.cosine_similarity(a.flatten(1),b.flatten(1),dim=1)).mean()
    return loss/len(en)

def load(root,size):
    manifest,=root.rglob("inspectai.json")
    rows=json.loads(manifest.read_bytes())
    classes=sorted({x["category"] for x in rows})
    assert len(classes)==19
    data={"fit":[],"validation":[]}
    for cat in classes:
        with zipfile.ZipFile(manifest.parent/(cat+".npz")) as z:
            for x in rows:
                if x["category"]!=cat:
                    continue
                buf=z.read(x["id"]+".png")
                assert hashlib.sha256(buf).hexdigest()==x["digest"]
                im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
                data[x["role"]].append(cv2.resize(im,(size,size),interpolation=cv2.INTER_AREA)[:,:,::-1])
    for key in data:
        data[key]=torch.from_numpy(np.stack(data[key])).permute(0,3,1,2).cuda()
    return data,classes,hashlib.sha256(manifest.read_bytes()).hexdigest()

def run():
    assert Path("/kaggle/working").exists() and torch.cuda.is_available(),"Kaggle GPU required"
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    root=Path("/kaggle/input")
    out=Path("/kaggle/working")
    assets,=root.rglob("dinomaly.pyz")
    net=build(assets.parent).cuda()
    params=[p for p in net.parameters() if p.requires_grad]
    size=252
    epochs=4
    batch=16
    data,classes,digest=load(root,size)
    assert len(data["fit"])==4868 and len(data["validation"])==696
    config=dict(epochs=epochs,seed=42,size=size,manifest=digest,classes=classes,batch=batch,
                device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                upstream="1f252be03a918789b19848f0ca37166e7c28dada",optimizer="AdamW")
    print(config,flush=True)
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.001,epochs=epochs,
        steps_per_epoch=(len(data["fit"])+batch-1)//batch,pct_start=.1,cycle_momentum=False)
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    best=float("inf")
    history=[]
    step=0
    start=time.time()
    for epoch in range(1,epochs+1):
        row={"epoch":epoch}
        for split,arr in data.items():
            train=split=="fit"
            net.train(train)
            net.encoder.eval()
            ids=torch.randperm(len(arr),device="cuda") if train else torch.arange(len(arr),device="cuda")
            total=0
            with torch.set_grad_enabled(train):
                for idx in ids.split(batch):
                    x=(arr[idx].float()/255-mean)/std
                    if train:
                        opt.zero_grad(set_to_none=True)
                    en,de=net(x)
                    loss=objective(en,de,min(.9,.9*step/1000) if train else None)
                    if train:
                        loss.backward()
                        nn.utils.clip_grad_norm_(params,.1,error_if_nonfinite=True)
                        opt.step()
                        sch.step()
                        step+=1
                        if step%100==0 or step==1:
                            print(step,loss.item(),round(time.time()-start,1),flush=True)
                    total+=loss.detach()*len(idx)
            row[split]=float(total/len(arr))
            assert np.isfinite(row[split])
        row["seconds"]=time.time()-start
        print(row,flush=True)
        history.append(row)
        checkpoint=dict(model={k:v for k,v in net.state_dict().items() if not k.startswith("encoder.")},
                        config=config,epoch=epoch)
        if row["validation"]<best:
            best=row["validation"]
            torch.save(checkpoint,out/"best.pt")
        torch.save(dict(**checkpoint,optimizer=opt.state_dict(),scheduler=sch.state_dict(),
                        gpu_rng=torch.cuda.get_rng_state(),cpu_rng=torch.get_rng_state()),out/"last.pt")
        (out/"metrics.json").write_text(json.dumps(dict(config=config,epochs=history),indent=2))

if __name__=="__main__":
    run()
