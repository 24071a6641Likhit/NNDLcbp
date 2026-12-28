<#
.SYNOPSIS
    Verifies exported OpenVINO FP32 models on CPU and Intel Iris Xe GPU using synthetic dummy tensors.
.DESCRIPTION
    Compatible with Windows PowerShell 5.1 and PowerShell 7+.
    Never modifies models and never accesses reserved evaluation datasets.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$PyExe = Join-Path $ProjectRoot '.venv-desktop\Scripts\python.exe'

if (-not (Test-Path $PyExe)) {
    Write-Error "Missing .venv-desktop Python at $PyExe. Run setup_backend.ps1 first."
    exit 1
}

$pyCode = @"
import sys
from pathlib import Path
import numpy as np
import openvino as ov

root = Path(r'$ProjectRoot')
exports = root / 'work' / 'v1_exp' / 'results' / 'exports'
router_pt = root / 'work' / 'v1' / 'local' / 'router' / 'router.pt'

core = ov.Core()
print('OpenVINO:', ov.__version__)
print('Devices:', core.available_devices)
for d in core.available_devices:
    print(f'  {d}:', core.get_property(d, 'FULL_DEVICE_NAME'))

rng = np.random.default_rng(42)
dummy = rng.standard_normal((1, 3, 252, 252)).astype(np.float32)

ok_all = True
for name in ['full_E_2x128_s43', 'full_A_s42']:
    mdir = exports / name
    enc_xml, enc_bin = mdir / 'encoder_ov.xml', mdir / 'encoder_ov.bin'
    dec_xml, dec_bin = mdir / 'decoder_ov.xml', mdir / 'decoder_ov.bin'
    if not all(p.exists() for p in [enc_xml, enc_bin, dec_xml, dec_bin]):
        print(f'[FAIL] Missing XML/BIN for {name}')
        ok_all = False
        continue
    enc_m = core.read_model(str(enc_xml))
    dec_m = core.read_model(str(dec_xml))
    for dev in [d for d in ['CPU', 'GPU'] if d in core.available_devices]:
        cfg = {'INFERENCE_PRECISION_HINT': 'f32'}
        enc_c = core.compile_model(enc_m, dev, cfg)
        enc_out = next(iter(enc_c([dummy]).values()))
        dec_c = core.compile_model(dec_m, dev, cfg)
        dec_res = dec_c([enc_out])
        dec_outs = [dec_res[o] for o in dec_c.outputs]
        valid = (
            tuple(enc_out.shape) == (3, 1, 329, 384)
            and bool(np.isfinite(enc_out).all())
            and len(dec_outs) == 2
            and all(tuple(o.shape) == (1, 384, 18, 18) and bool(np.isfinite(o).all()) for o in dec_outs)
        )
        tag = 'PASS' if valid else 'FAIL'
        print(f'[{tag}] {name} on {dev}: enc={tuple(enc_out.shape)} dec={[tuple(o.shape) for o in dec_outs]}')
        ok_all = ok_all and valid

r_tag = 'PASS' if router_pt.exists() else 'FAIL'
print(f'[{r_tag}] router.pt exists: {router_pt.exists()}')
ok_all = ok_all and router_pt.exists()
sys.exit(0 if ok_all else 1)
"@

$tmp = [System.IO.Path]::Combine([System.IO.Path]::GetTempPath(), "inspectai_verify_models_$([guid]::NewGuid().ToString('N')).py")
try {
    Set-Content -Path $tmp -Value $pyCode -Encoding UTF8
    & $PyExe $tmp
    exit $LASTEXITCODE
} finally {
    if (Test-Path $tmp) { Remove-Item $tmp -Force }
}
