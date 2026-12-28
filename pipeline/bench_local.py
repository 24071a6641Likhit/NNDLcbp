"""Local timing only. No optimizer updates, checkpoints, or evaluation splits."""

import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .dinomaly import F, build, cv2, np, objective, torch
from .split_dino import Frozen, decode

root = Path("work/v1/uploads")


def samples(size):
    folder = root / "known19"
    rows = json.loads((folder / "inspectai.json").read_bytes())
    xs = []
    for cat in sorted({r["category"] for r in rows}):
        r = next(r for r in rows if r["category"] == cat and r["role"] == "fit")
        with zipfile.ZipFile(folder / (cat + ".npz")) as z:
            img = cv2.imdecode(np.frombuffer(z.read(r["id"] + ".png"), np.uint8), 1)
        xs.append(
            cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        )
    return (
        (
            (
                torch.tensor(np.stack(xs)).float() / 255
                - torch.tensor([0.485, 0.456, 0.406])
            )
            / torch.tensor([0.229, 0.224, 0.225])
        )
        .permute(0, 3, 1, 2)
        .contiguous()
    )


def measure(label, fn, n=8, batch=2):
    fn(0)
    t = time.perf_counter()
    for i in range(n):
        fn(i)
    print(
        label,
        round(1000 * (time.perf_counter() - t) / n / batch, 2),
        "ms/image",
        flush=True,
    )


def main(size, precision="f32"):
    from functools import partial

    import openvino as ov

    if size != 252:
        raise ValueError("Only 252 px is supported")
    timed = partial(measure, n=8)
    rounds = 12
    print("Dinomaly", size, precision, flush=True)
    torch.manual_seed(42)
    torch.set_num_threads(6)
    net = build(root / "dino").eval()
    enc = Frozen(net.encoder).eval()
    data = samples(size)

    def batch(i):
        return data[(2 * i) % 18 : (2 * i) % 18 + 2]

    x = batch(0)
    with torch.no_grad():
        ref = enc(x)
        torch.testing.assert_close(net(x), decode(net, ref))
        timed("router CPU", lambda i: net.encoder(batch(i)))
        timed("encoder CPU", lambda i: enc(batch(i)))
        timed("validation CPU", lambda i: objective(*net(batch(i))))
        timed("validation cached CPU", lambda i: objective(*decode(net, ref)))
    net.train()
    net.encoder.eval()

    def step(f=None, i=0):
        net.zero_grad(set_to_none=True)
        out = net(batch(i)) if f is None else decode(net, f)
        loss = objective(*out, p=0.5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1, error_if_nonfinite=True)

    timed("training CPU", lambda i: step(i=i))
    timed("training cached CPU", lambda i: step(ref))
    model = ov.convert_model(torch.export.export(enc, (x,)))
    gpu = ov.Core().compile_model(
        model,
        "GPU",
        {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": precision,
            "CACHE_DIR": "ov_cache",
        },
    )

    def extract(i):
        return torch.from_numpy(gpu(batch(i).numpy())[0])

    test = extract(0)
    print(
        "GPU",
        gpu.get_property("EXECUTION_DEVICES"),
        "min cosine",
        F.cosine_similarity(test.flatten(2), ref.flatten(2), dim=2).min().item(),
        "relative error",
        float((test - ref).norm() / ref.norm()),
        flush=True,
    )
    timed("encoder GPU", extract)
    with ThreadPoolExecutor(1) as pool:

        def overlap(n):
            future = pool.submit(extract, 0)
            for i in range(n):
                f = future.result()
                if i + 1 < n:
                    future = pool.submit(extract, i + 1)
                step(f)

        overlap(2)
        timed(
            "training GPU encoder + CPU decoder",
            lambda i: overlap(rounds),
            n=1,
            batch=2 * rounds,
        )
        timed("training CPU recheck", lambda i: step(i=i), n=rounds)
        timed("hybrid recheck", lambda i: overlap(rounds), n=1, batch=2 * rounds)


if __name__ == "__main__":
    import sys

    main(
        int(sys.argv[1]) if len(sys.argv) > 1 else 252,
        sys.argv[2] if len(sys.argv) > 2 else "f32",
    )
