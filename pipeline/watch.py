"""Monitor this batch for up to 12 hours. At most one follow-on GPU submission."""
import datetime, json, re, subprocess, sys, time
from pathlib import Path

root=Path("work/v1")
jobs={"cpu":"vae-cpu","bottle":"vae-bottle","dino":"dinomaly-19","known19":"vae-known19"}
marker=root/"known19-submission.txt"
def cli(*args):
    try:
        r=subprocess.run(["kaggle","-W","kernels",*args],stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT,text=True,errors="replace",timeout=240)
        return r.stdout.strip()
    except subprocess.TimeoutExpired:
        return "timeout"

def status(slug):
    response=cli("status",slug)
    found=re.search(r"KernelWorkerStatus\.([A-Z_]+)",response)
    return found[1] if found else "UNKNOWN"

def collect(key,slug):
    folder=root/"runs"/key
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/"downloaded").exists():
        msg=cli("output",slug,"-p",str(folder),"-q","-o")
        if not all((folder/p).exists() for p in ["metrics.json","best.pt","last.pt"]):
            print(msg[-240:],flush=True)
            return False
        metrics=json.loads((folder/"metrics.json").read_text())
        if len(metrics["epochs"])!=metrics["config"]["epochs"]:
            return False
        (folder/"downloaded").touch()
    if key!="dino" and not (folder/"export.log").exists():
        with (folder/"export.log").open("w") as log:
            task=subprocess.run([sys.executable,"pipeline/export.py",key],stdout=log,stderr=subprocess.STDOUT)
        print(key,"export exit",task.returncode,flush=True)
    return True

def main():
    done={}
    deadline=time.monotonic()+43200
    while time.monotonic()<deadline:
        state=done.copy()
        for key,name in jobs.items():
            if key in done:
                continue
            slug="likhitmora/inspectai-"+name+"-v1"
            if key=="known19" and not marker.exists():
                state[key]="WAITING_FOR_GPU_SLOT"
                if "COMPLETE" not in [state["bottle"],state["dino"]] or state["cpu"]!="COMPLETE":
                    continue
                if status(slug)=="UNKNOWN":
                    marker.write_text("Attempting submission")
                    result=cli("push","-p",str(root/"kernels"/key),"--accelerator","NvidiaTeslaT4","--timeout","2700")
                    print(result,flush=True)
                    marker.write_text(result)
                    if "Maximum batch GPU session count" in result:
                        marker.unlink()
                        continue
                else:
                    marker.write_text("Already submitted")
            state[key]=status(slug)
            if state[key]=="COMPLETE" and collect(key,slug):
                done[key]="COMPLETE"
            if state[key] in ("ERROR","CANCELLED","CANCELED","FAILED"):
                (root/(key+"-failure.log")).write_text(cli("logs",slug),encoding="utf-8")
                done[key]=state[key]
        snapshot={"checked":datetime.datetime.now().isoformat(timespec="seconds"),"jobs":state}
        (root/"status.json").write_text(json.dumps(snapshot,indent=2))
        print(snapshot,flush=True)
        if len(done)==4 or (len(done)==3 and not marker.exists() and
            (done.get("cpu")!="COMPLETE" or "COMPLETE" not in (done.get("bottle"),done.get("dino")))):
            return
        time.sleep(60)
if __name__=="__main__":
    main()
