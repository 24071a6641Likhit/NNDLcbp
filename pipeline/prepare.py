"""Build deterministic PNG caches and audit manifests. Run from project root."""
import argparse, csv, hashlib, json, os, random, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
import numpy as np
import cv2

RAW = Path("datasets_raw")
OUT = Path("work/v1")
SEED = 42
KNOWN = {
    "mvtec_ad": "bottle cable capsule metal_nut pill screw transistor zipper".split(),
    "visa": "pcb1 pcb2 pcb3 pcb4 capsules".split(),
    "MPDD": "bracket_black bracket_brown bracket_white connector metal_plate tubes".split(),
}
cv2.setNumThreads(1)

def groups():
    for src, root in [("mvtec_ad", RAW/"mvtec_ad"), ("MPDD", RAW/"MPDD/MPDD")]:
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            rows = []
            for p in sorted(d.glob("*/*/*.png")):
                split, tag = p.parts[-3:-1]
                if split not in ("train","test"):
                    continue
                mask = d/"ground_truth"/tag/(p.stem+"_mask.png") if tag != "good" else None
                rows.append((p, mask, split, tag))
            assert rows, d
            yield src,d.name,rows
    root = RAW/"visa"
    by = defaultdict(list)
    with (root/"split_csv/1cls.csv").open() as f:
        for x in csv.DictReader(f):
            by[x["object"]].append(x)
    for cat, items in sorted(by.items()):
        with (root/cat/"image_anno.csv").open() as f:
            tags = {x["image"]: x["label"] for x in csv.DictReader(f)}
        yield "visa",cat,[(root/x["image"],root/x["mask"] if x["mask"] else None,
                           x["split"], tags[x["image"]]) for x in items]
    root = RAW/"ksdd2"
    import pickletools
    images=[p for p in sorted(root.glob("*/*.png")) if p.stem.isdigit()]
    assert len(images)==3335
    for n in (0,16,53,126,246):
        ops=pickletools.genops((root/f"split_weakly_{n}.pyb").read_bytes())
        ids={v for op,v,_ in ops if op.name=="BININT2"}
        assert ids=={int(p.stem) for p in images}
    yield "ksdd2","commutator",[(p,p.with_name(p.stem+"_GT.png"),p.parent.name,"")
        for p in images]

def transform(im, width, height, mask=False):
    h,w = im.shape[:2]
    r = min(width/w, height/h)
    a,b = max(1,round(w*r)),max(1,round(h*r))
    x,y = (width-a)//2,(height-b)//2
    resized = cv2.resize(im,(a,b),interpolation=cv2.INTER_NEAREST if mask else
                         (cv2.INTER_AREA if r<1 else cv2.INTER_LINEAR))
    return cv2.copyMakeBorder(resized,y,height-b-y,x,width-a-x,
        cv2.BORDER_CONSTANT if mask else cv2.BORDER_REPLICATE), [x,y,a,b]

def write_png(p,im):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(p),im,[cv2.IMWRITE_PNG_COMPRESSION,2]):
        raise IOError(p)

def process(src,cat,entry):
    path,mask,split,tag=entry
    data=path.read_bytes()
    im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ValueError(path)
    h,w=im.shape[:2]
    dims=(232,640) if src=="ksdd2" else ((392,392) if cat.startswith("pcb") else (256,256))
    rgb,box=transform(im,*dims)
    key=path.relative_to(RAW).as_posix()
    ident=hashlib.sha256(key.encode()).hexdigest()[:20]
    parent=Path("cache")/src/cat
    image=parent/"images"/(ident+".png")
    write_png(OUT/image,rgb)
    outmask=""
    pos=area=0
    if mask:
        m=cv2.imread(str(mask),cv2.IMREAD_UNCHANGED)
        if m is None or m.shape[:2]!=(h,w):
            raise ValueError((path,mask,None if m is None else m.shape,(h,w)))
        if m.ndim==3:
            m=m[:,:,:3].max(2)
        m=(m>0).astype(np.uint8)*255
        pos=cv2.countNonZero(m)
        if src=="ksdd2":
            tag="defect" if pos else "good"
        elif not pos:
            raise ValueError(f"Empty source mask {mask}")
        resized,_=transform(m,*dims,mask=True)
        area=cv2.countNonZero(resized)
        outmask=(parent/"masks"/(ident+".png")).as_posix()
        write_png(OUT/outmask,resized)
    assert bool(pos)==(tag not in ("good","normal")), (path,tag)
    return dict(id=ident,source=src,category=cat,raw=key,raw_mask=mask.relative_to(RAW).as_posix() if mask else "",
        sha256=hashlib.sha256(data).hexdigest(),pixel_hash=hashlib.sha256(im).hexdigest(),
        official=split,tag=tag,label=int(pos>0),image=image.as_posix(),mask=outmask,
        width=w,height=h,box=box,target=dims,original_area=pos,mask_area=area)

def assign(src,cat,records):
    known=cat in KNOWN.get(src,[])
    for x in records:
        if src=="ksdd2":
            x["role"]="ksdd2_"+x["official"]
        elif not known:
            x["role"]="unseen_"+("support" if x["official"]=="train" else "test")
        else:
            x["role"]="test" if x["official"]=="test" else "fit"
    if known:
        test={x["pixel_hash"] for x in records if x["role"]=="test"}
        train={}
        for x in records:
            if x["role"]!="fit":
                continue
            assert not x["label"]
            if x["pixel_hash"] in test or x["pixel_hash"] in train:
                x["role"]="excluded_duplicate"
            else:
                train[x["pixel_hash"]]=x
        items=list(train.values())
        random.Random(f"{SEED}:{src}/{cat}").shuffle(items)
        n=len(items)
        assert n>=10
        for i,x in enumerate(items):
            x["role"]="calibration" if i<round(.2*n) else "validation" if i<round(.3*n) else "fit"

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--workers",type=int,default=6)
    args=ap.parse_args()
    (OUT/"manifests").mkdir(parents=True,exist_ok=True)
    start=time.time()
    allrows=[]
    with ThreadPoolExecutor(args.workers) as pool:
        for src,cat,rows in groups():
            if args.only and cat!=args.only:
                continue
            file=OUT/"manifests"/f"{src}-{cat}.jsonl"
            if file.exists():
                records=[json.loads(s) for s in file.read_text().splitlines()]
                assert len(records)==len(rows)
            else:
                records=list(pool.map(lambda item:process(src,cat,item),rows))
                assign(src,cat,records)
                temp=file.with_suffix(".tmp")
                temp.write_text("".join(json.dumps(x)+"\n" for x in records))
                temp.replace(file)
            allrows.extend(records)
            print(round(time.time()-start,1),src,cat,dict(Counter(x["role"] for x in records)),flush=True)
    assert allrows
    if not args.only:
        assert len(set(x["id"] for x in allrows))==len(allrows)
        assert len(set((x["source"],x["category"]) for x in allrows))==34
        by_hash=defaultdict(set)
        for x in allrows:
            if x["role"]!="excluded_duplicate":
                by_hash[x["pixel_hash"]].add(x["role"])
        report={"roles":dict(Counter(x["role"] for x in allrows)),
            "cross_role_duplicates":{k:sorted(v) for k,v in by_hash.items() if len(v)>1},
            "lost_masks":[x["raw"] for x in allrows if x["label"] and not x["mask_area"]]}
        (OUT/"audit.json").write_text(json.dumps(report,indent=2))
        print(report)
if __name__=="__main__":
    run()
