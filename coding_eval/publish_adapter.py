"""Publish a LoRA adapter + its evidence to the Hub, private by default.

The model card is GENERATED from the measured result JSONs rather than typed, so the
numbers on the Hub cannot drift away from the runs that produced them. If a result file
is missing, this refuses to publish rather than writing a card from memory.

  python coding_eval/publish_adapter.py --round 3                 # private
  python coding_eval/publish_adapter.py --round 3 --visibility public --confirm

The 2.5 GB tensor is hard-linked into the staging dir (same inode, no extra disk) and
verified by sha256 against the remote LFS oid after upload.
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"

# tag -> (result file glob, what it proves)
EVIDENCE = {
    "control": ("CONTROL-untrained-104-*.json", "the same pack with no adapter"),
    "student": ("*-mixed-4-8bit-r{r}-104.json", "this adapter, mlx_lm.server"),
    "engine": ("*-mixed-4-8bit-r{r}e-*.json", "the fused pack, Zig engine"),
    "teacher": ("donor-glm-merged.json", "the local teacher, for scale"),
}


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load(pattern):
    hits = sorted(RESULTS.glob(pattern))
    if not hits:
        raise SystemExit(f"refusing to publish: no result file matches {pattern}")
    return json.loads(hits[-1].read_text()), hits[-1].name


def card(r, cfg, ev, digest, repo, visibility):
    from problems import HOLDOUT_IDS  # noqa: E402  (coding_eval on sys.path)

    def score(key):
        d, _ = ev[key]
        return d["passed"], d["total"]

    c = cfg["lora_parameters"]
    ctl, stu, eng, tea = (score(k) for k in ("control", "student", "engine", "teacher"))
    ho = set(HOLDOUT_IDS)
    hod = {k: sum(1 for x in ev[k][0]["results"] if x["id"] in ho and x["ok"])
           for k in ev}
    tot_ho = sum(1 for x in ev["student"][0]["results"] if x["id"] in ho)
    return f"""---
base_model: teejer/Ling-3.2-air-mlx-mixed-4-8bit
base_model_relation: adapter
license: mit
tags:
- lora
- mlx
- moe
- code-generation
- distilled
language: en
---

# Ling-3.2-air coding LoRA — round {r}

An adapter for [teejer/Ling-3.2-air-mlx-mixed-4-8bit](https://huggingface.co/teejer/Ling-3.2-air-mlx-mixed-4-8bit)
(a 4/8-bit mixed quant of `inclusionAI/Ling-3.2-air`, MIT) trained on executor-verified
coding traces. **Status: {visibility}.**

## What it does

Measured on a 104-problem pure-Python coding suite, greedy decoding (temperature 0), the
same system prompt for every model, and each answer scored by *executing* the problem's
unit tests on this machine — no LLM judge, no partial credit.

| model | /{stu[1]} | held-out {tot_ho} |
|---|---|---|
| base pack, no adapter | {ctl[0]} | {hod['control']} |
| **this adapter (round {r})** | **{stu[0]}** | **{hod['student']}** |
| this adapter, fused, served by the Zig engine | {eng[0]} | {hod['engine']} |
| a much larger teacher (GLM-5.3-Flash), for scale | {tea[0]} | — |

+{stu[0] - ctl[0]} over the untrained pack on identical coverage, including
+{hod['student'] - hod['control']} on problems that were never in the training set.

## Recipe (the part that mattered)

| | |
|---|---|
| trainable | {cfg['num_layers']} last layers, `{c['rank']}`-rank LoRA, scale {c['scale']} |
| iters / lr / batch / seed | {cfg['iters']} / {cfg['learning_rate']} / {cfg['batch_size']} / {cfg['seed']} |
| data | ~300 traces, **the student's own samples kept only when they passed the tests** |
| framework | `mlx_lm.lora`, quantized pack trained as-served |

Two results shaped this. Raising capacity instead of data (rank 16, per-expert adapters
on early layers, 3.3 GB trainable) scored **worse than doing nothing** — 44/66 vs 54/66,
held-out 3/12 — so capacity is deliberately frozen here. And adding ~130 teacher traces
for problems the student *already passed* lost 4 points: no headroom, only interference
plus a style tax. Targeting beats volume.

## Use it

```bash
pip install "mlx-lm>=0.32"
mlx_lm.server --model teejer/Ling-3.2-air-mlx-mixed-4-8bit \\
              --adapter-path <this repo> --port 11250
# or fold it into the pack:
mlx_lm.fuse --model teejer/Ling-3.2-air-mlx-mixed-4-8bit --adapter-path <this repo> \\
            --save-path Ling-r{r}
```

Serving the fused pack with a custom engine needs one rename: `mlx_lm.fuse` writes the
MLA reparameterisation as `embed_q`/`unembed_out`, which is re-derivable as
`kv_b_proj = concat(swapaxes(embed_q), unembed_out)` — lossless, but an engine that
expects `kv_b_proj` will otherwise reject the fused pack.

## Provenance

- **Assistant targets** are the student's own generations (temperature 0.8) kept only if
  the extracted code passed that problem's tests locally. No third-party model output is
  in the training set for this round.
- **Problem statements** were authored with help from commercial assistants, then
  hand-repaired; the *solutions* of those assistants were never used, which is the line
  their consumer terms draw.
- **{tot_ho} problems** (`HOLDOUT_IDS` in the harness) were excluded from every training
  split, asserted in data prep, not assumed.

Evidence files in `eval/`, exact config in `adapter_config.json`, harness and negative
results in the git history of the project this came from.

`adapters.safetensors` sha256 `{digest}`
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--visibility", choices=["private", "public"], default="private")
    ap.add_argument("--confirm", action="store_true",
                    help="required, and only honoured, for --visibility public")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.visibility == "public" and not args.confirm:
        raise SystemExit("public publish needs --confirm (it is irreversible to readers "
                         "who have already downloaded it)")

    repo = args.repo or f"teejer/ling-3.2-air-coding-lora-r{args.round}"
    adir = ROOT / "adapters" / f"round{args.round}"
    if not (adir / "adapters.safetensors").exists():
        raise SystemExit(f"no adapter at {adir}")

    ev = {}
    for key, (pat, why) in EVIDENCE.items():
        ev[key] = load(pat.format(r=args.round) if "{r}" in pat else pat)
        print(f"  evidence {key:8s} {ev[key][1]:52s} {ev[key][0]['passed']}/{ev[key][0]['total']}  ({why})")

    cfg = json.loads((adir / "adapter_config.json").read_text())
    print("  hashing the adapter ...")
    digest = sha256(adir / "adapters.safetensors")
    print(f"  sha256 {digest}")

    # Stage ON THE SAME VOLUME so the 2.5 GB tensor can be hard-linked (same inode, no
    # second copy). /private/tmp is a different device, where os.link() cannot work.
    stage = ROOT / ".publish" / f"round{args.round}"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "eval").mkdir(parents=True)
    os.link(adir / "adapters.safetensors", stage / "adapters.safetensors")
    shutil.copy(adir / "adapter_config.json", stage)
    for key in ev:
        shutil.copy(HERE / "results" / ev[key][1], stage / "eval" / f"{key}-{ev[key][1]}")
    for f in (f"lora_round{args.round}.yaml", f"eval_round{args.round}_server.sh"):
        if (ROOT / "coding_eval" / f).exists() or (ROOT / f).exists():
            src = (ROOT / "coding_eval" / f) if (ROOT / "coding_eval" / f).exists() else (ROOT / f)
            shutil.copy(src, stage / "eval" / f)
    (stage / "README.md").write_text(card(args.round, cfg, ev, digest, repo, args.visibility))

    n = sum(f.stat().st_size for f in stage.rglob("*"))
    print(f"  staged {stage}  {n / 1e9:.2f} GB")
    if args.dry_run:
        print("  --dry-run: nothing uploaded")
        print((stage / "README.md").read_text())
        return

    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, private=args.visibility == "private", exist_ok=True)
    msg = f"round {args.round} adapter + eval evidence"
    if hasattr(api, "upload_large_folder"):     # newer hub: resumable, parallel
        api.upload_large_folder(repo_id=repo, folder_path=str(stage), repo_type="model",
                                commit_message=msg)
    else:                                       # this hub: single commit, LFS chunked
        api.upload_folder(repo_id=repo, folder_path=str(stage), repo_type="model",
                          commit_message=msg)

    info = api.model_info(repo, files_metadata=True)
    # The hub's tree API exposes the LFS oid, which IS the sha256; model_info's siblings
    # do not, so a size check alone would pass on a corrupted-but-same-length upload.
    import urllib.request
    from huggingface_hub.utils import build_hf_headers
    tree = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
    req = urllib.request.Request(tree, headers=build_hf_headers())
    remote = {f["path"]: f for f in json.load(urllib.request.urlopen(req))}
    rs = remote.get("adapters.safetensors", {})
    remote_sha = ((rs.get("lfs") or {}).get("oid") or "").lower()
    print(f"  uploaded to https://huggingface.co/{repo}")
    print(f"  visibility: {'private' if info.private else 'PUBLIC'}")
    print(f"  adapters.safetensors  remote {rs.get('size', 0) / 1e9:.2f} GB  sha256 {remote_sha}")
    if remote_sha == digest and rs.get("size") == (adir / "adapters.safetensors").stat().st_size:
        print("  VERIFY OK — the hub copy is byte-identical to the local champion")
    else:
        print(f"  VERIFY MISMATCH — local sha256 {digest}; re-run the upload")


if __name__ == "__main__":
    main()
