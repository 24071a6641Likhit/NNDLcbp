"""Re-read generated PNGs and validate their masks, splits and original pixel geometry."""
import json, hashlib, pickletools
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from prepare import RAW, OUT, KNOWN, cv2, np, transform, Path

rows=[json.loads(line) for f in (OUT/"manifests").glob("*.jsonl") for line in f.read_text().splitlines()]
def check(row):
    p=OUT/row["image"]
    image=cv2.imread(str(p))
    w,h=row["target"]
    assert image.shape==(h,w,3),p
    x,y,a,b=row["box"]
    assert 0<=x<x+a<=w and 0<=y<y+b<=h
    if row["mask"]:
        m=cv2.imread(str(OUT/row["mask"]),cv2.IMREAD_UNCHANGED)
        assert m.shape==(h,w) and m.dtype==np.uint8
        assert np.all((m==0)|(m==255))
        assert cv2.countNonZero(m)==row["mask_area"]
        assert int(m.any())==row["label"]
        assert cv2.countNonZero(m[y:y+b,x:x+a])==row["mask_area"]
    else:
        assert row["label"]==0
    known=row["category"] in KNOWN.get(row["source"],[])
    if row["role"] in ("fit","validation","calibration"):
        assert known and not row["label"] and row["official"]=="train"
    if row["official"]=="test":
        assert row["role"].endswith("test")
    if row["role"].startswith("unseen"):
        assert not known
    return hashlib.sha256(image).hexdigest(),p.stat().st_size+((OUT/row["mask"]).stat().st_size if row["mask"] else 0)

def verify_ksdd():
    labels={int(Path(x["raw"]).stem):x for x in rows if x["source"]=="ksdd2"}
    assert len(labels)==3335
    out=[]
    for n in (0,16,53,126,246):
        split=RAW/"ksdd2"/f"split_weakly_{n}.pyb"
        flags={}
        for op,v,_ in pickletools.genops(split.read_bytes()):
            if op.name=="BININT2":
                key=v
            elif op.name in ("NEWTRUE","NEWFALSE"):
                flags[key]=op.name=="NEWTRUE"
        assert flags.keys()==labels.keys()
        assert sum(flags[k] for k,x in labels.items() if x["label"] and x["official"]=="train")==n
        assert all(flags[k] for k,x in labels.items() if x["official"]=="test" or not x["label"])
        out.append(n)
    return out

def verify_boxes():
    for h,w in [(645,233),(233,645),(900,900)]:
        m=np.zeros((h,w),np.uint8)
        m[h//3:h//2,w//4:w//2]=255
        im,(x,y,a,b)=transform(m,256,256,True)
        restore=cv2.resize(im[y:y+b,x:x+a],(w,h),interpolation=cv2.INTER_NEAREST)
        assert np.count_nonzero(m&restore)/np.count_nonzero(m|restore)>.9

if __name__=="__main__":
    verify_boxes()
    summary={"ksdd2_segmented":verify_ksdd(),"images":len(rows),"positive":sum(x["label"] for x in rows),
             "masks":sum(bool(x["mask"]) for x in rows),"roles":Counter(x["role"] for x in rows)}
    assert sum(x["label"] for x in rows if x["source"]=="visa")==1200
    assert sum("missing" in x["tag"] for x in rows if x["category"].startswith("pcb"))==92
    seen={}
    size=0
    with ThreadPoolExecutor(6) as pool:
        for x,(key,length) in zip(rows,pool.map(check,rows)):
            size+=length
            assert seen.setdefault(key,x["role"])==x["role"],x["raw"]
    summary["png_bytes"]=size
    (OUT/"verified.json").write_text(json.dumps(summary,indent=2))
    print(summary)
