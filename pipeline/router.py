"""Build 19 product prototypes, then check closed-set routing on normal validation images."""

import torch
from torch.nn.functional import normalize

from .dinomaly import build
from .local_data import ASSETS, LOCAL, accelerate, images, records, stream, write


def run(device="auto"):
    torch.manual_seed(42)
    torch.set_num_threads(6)
    rows, digest = records()
    cats = sorted({r["category"] for r in rows})
    refs = []
    for c in cats:
        group = [r for r in rows if r["category"] == c and r["role"] == "fit"]
        refs.extend(group[i] for i in torch.randperm(len(group))[:10].tolist())
    val = [r for r in rows if r["role"] == "validation"]
    encoder = build(ASSETS).encoder.eval()
    infer, backend = accelerate(encoder, images(refs[:2], 252), device)

    def embed(group):
        return normalize(
            torch.cat(list(stream(group, 2, lambda part: infer(images(part, 252)))))
        )

    vectors = embed(refs)
    centers = normalize(vectors.reshape(len(cats), 10, -1).mean(1))
    scores = embed(val) @ centers.T
    labels = torch.tensor([cats.index(r["category"]) for r in val])
    pred = scores.argmax(1)
    confusion = torch.bincount(labels * 19 + pred, minlength=361).reshape(19, 19)
    out = LOCAL / "router"
    out.mkdir(exist_ok=True, parents=True)
    info = dict(
        manifest=digest,
        classes=cats,
        backend=backend,
        size=252,
        reference_ids=[r["id"] for r in refs],
        validation=len(val),
        correct=int((pred == labels).sum()),
        confusion=confusion.tolist(),
    )
    torch.save(dict(**info, centers=centers, vectors=vectors), out / "router.tmp")
    (out / "router.tmp").replace(out / "router.pt")
    write(out / "validation.json", info)
    print("Closed-set validation", info["correct"], "/", len(val))


if __name__ == "__main__":
    run()
