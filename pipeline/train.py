"""Kaggle GPU-only Conv-VAE training. The model definition is reusable for export."""
import hashlib, json, random, time, zipfile
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        enc,dec=[],[]
        ch=[3,24,48,80,128,160]
        for a,b in zip(ch,ch[1:]):
            enc.extend([nn.Conv2d(a,b,4,2,1),nn.GroupNorm(8,b),nn.SiLU()])
        self.enc=nn.Sequential(*enc,nn.Conv2d(ch[-1],32,1))
        for a,b in zip([16,128,80,48,24],[128,80,48,24,3]):
            dec.extend([nn.Upsample(scale_factor=2,mode="nearest"),nn.Conv2d(a,b,3,padding=1)])
            if b!=3:
                dec.extend([nn.GroupNorm(8,b),nn.SiLU()])
        self.dec=nn.Sequential(*dec,nn.Sigmoid())

    def forward(self,x):
        mu,lv=self.enc(x).chunk(2,dim=1)
        if not self.training:
            return self.dec(mu)
        lv=lv.clamp(-10,6)
        z=mu+torch.randn_like(mu)*(0.5*lv).exp()
        return self.dec(z),0.5*(mu.square()+lv.exp()-1-lv).mean()

def reconstruction(x,y,valid):
    # Local SSIM with a uniform 7x7 window, dynamic range 1.
    a,b,xx,yy,xy=F.avg_pool2d(torch.cat([x,y,x*x,y*y,x*y],1),7,1,3,
                               count_include_pad=False).chunk(5,1)
    ssim=((2*a*b+.0001)*(2*(xy-a*b)+.0009))/(
          (a*a+b*b+.0001)*(xx-a*a+yy-b*b+.0009))
    return (((x-y).abs()+.35*(1-ssim))*valid).sum()/(3*valid.sum())

def run(cpu_check=False):
    assert Path("/kaggle/working").is_dir() and Path("/kaggle/input").is_dir(), "Kaggle required"
    if cpu_check:
        torch.set_num_threads(3)
    else:
        assert torch.cuda.is_available(), "Kaggle GPU required"
    target="cpu" if cpu_check else "cuda"
    seed=42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setNumThreads(1)
    manifest,=Path("/kaggle/input").rglob("inspectai.json")
    rows=json.loads(manifest.read_bytes())
    out=Path("/kaggle/working")
    digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
    cats=sorted({x["category"] for x in rows})
    assert len(cats) in (1,19)
    pilot=len(cats)==1
    data={"fit":[],"validation":[]}
    for cat in cats:
        with zipfile.ZipFile(manifest.parent/(cat+".npz")) as src:
            for x in rows:
                if x["category"]!=cat:
                    continue
                buf=src.read(x["id"]+".png")
                assert hashlib.sha256(buf).hexdigest()==x["digest"]
                im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
                left,top,w,h=x["box"]
                mask=np.zeros(im.shape[:2],np.uint8)
                mask[top:top+h,left:left+w]=255
                # Uniform 256 baseline. PCB high resolution is a separate experiment.
                if im.shape[:2]!=(256,256):
                    im=cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA)
                    mask=cv2.resize(mask,(256,256),interpolation=cv2.INTER_NEAREST)
                data[x["role"]].append(np.dstack((im[:,:,::-1],mask)))
    for split in data:
        data[split]=torch.from_numpy(np.stack(data[split])).permute(0,3,1,2).to(target)
    device="Kaggle CPU" if cpu_check else torch.cuda.get_device_name()
    epochs=3 if cpu_check else (30 if pilot else 12)
    config=dict(seed=seed,epochs=epochs,classes=cats,manifest=digest,device=device,
                torch=str(torch.__version__),size=256,fit=len(data["fit"]),validation=len(data["validation"]))
    print(config,flush=True)
    model=VAE().to(device=target,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00005)
    best=float("inf")
    history=[]
    start=time.time()
    for epoch in range(1,epochs+1):
        row={"epoch":epoch}
        for split,arr in data.items():
            train=split=="fit"
            model.train(train)
            indices=torch.randperm(len(arr),device=target) if train else torch.arange(len(arr),device=target)
            total=0.
            with torch.set_grad_enabled(train):
                for idx in indices.split(32):
                    batch=arr[idx].float()/255.
                    x,mask=batch[:,:3],batch[:,3:]
                    if train:
                        opt.zero_grad(set_to_none=True)
                        pred,kl=model(x)
                    else:
                        pred,kl=model(x),0
                    rec=reconstruction(x,pred,mask)
                    if train:
                        loss=rec+.001*kl
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(),5.)
                        opt.step()
                    total+=rec.detach()*len(idx)
            row[split]=float(total/len(arr))
            assert np.isfinite(row[split]),row
        sched.step()
        row["seconds"]=round(time.time()-start,2)
        history.append(row)
        print(row,flush=True)
        if row["validation"]<best:
            best=row["validation"]
            torch.save({"model":model.state_dict(),"config":config,"epoch":epoch},out/"best.pt")
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                        scheduler=sched.state_dict(),gpu_rng=None if cpu_check else torch.cuda.get_rng_state(),
                        cpu_rng=torch.get_rng_state(),config=config),out/"last.pt")
        (out/"metrics.json").write_text(json.dumps(dict(config=config,epochs=history),indent=2))

if __name__=="__main__":
    run()
