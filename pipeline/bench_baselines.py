"""CPU throughput probes on random inputs and weights. No training updates."""
import sys
from unittest.mock import patch
from .bench_local import torch,measure

def ssn():
    sys.path.insert(0,"repos/SuperSimpleNet")
    from model.supersimplenet import SuperSimpleNet
    import torchvision.models as models
    factory=models.wide_resnet50_2
    config=dict(noise=True,perlin=True,no_anomaly="empty",bad=True,overlap=False,
                perlin_thr=.6,adapt_cls_feat=False)
    with patch.object(models,"wide_resnet50_2",lambda weights:factory(weights=None)):
        net=SuperSimpleNet((640,232),config).train()
    x=torch.rand(1,3,640,232)
    def step(i):
        net.zero_grad(set_to_none=True)
        seg,cls,_,_=net(x,torch.zeros(1,1,net.fh,net.fw),torch.zeros(1))
        (seg.square().mean()+cls.square().mean()).backward()
    measure("SSN KSDD2 proxy loss",step,n=4,batch=1)

def efficient():
    from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel
    net=EfficientAdModel().train()
    x=torch.rand(1,3,256,256)
    other=torch.rand_like(x)
    def step(i):
        net.zero_grad(set_to_none=True)
        sum(net(x,other)).backward()
    measure("EfficientAD-S",step,n=6,batch=1)

def patchcore():
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    net=PatchcoreModel(layers=["layer2","layer3"],pre_trained=False).train()
    x=torch.rand(2,3,256,256)
    def step(i):
        net(x)
        net.embedding_store.clear()
    with torch.no_grad():
        measure("PatchCore extraction only",step,n=6,batch=2)

if __name__=="__main__":
    import traceback
    torch.set_num_threads(6)
    torch.manual_seed(42)
    for test in (ssn,efficient,patchcore):
        try:
            test()
        except Exception:
            traceback.print_exc()
