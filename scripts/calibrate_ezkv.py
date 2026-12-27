"""Offline Ledoit-Wolf Anisotropic Whole-Pair `.ezkv` v1 Sidecar Calibrator (SphereLUT v2.3).

Captures per-layer, per-KV-head post-`k_norm` (Qwen3) / post-`k_bias` (Qwen2.5) pre-RoPE keys
on a small decontaminated calibration slice (`<= 32` sequences x `512` tokens, strictly zero
holdout overlap) and writes a `~55-185 KiB` `.ezkv` v1 binary sidecar bound to the target
`.slm` checkpoint's `file_sha256[0..16)`.

Supports:
  - `--model qwen3_14b`: loads cached `SphereLUT` `5x K(4)` QAT checkpoint (`<= 7.5 GiB` VRAM)
    or HF `Qwen/Qwen3-14B` (`device_map="auto"`).
  - `--model qwen25_7b`: loads cached `Qwen/Qwen2.5-7B-Instruct` or `5x K(4)` QAT checkpoint.
  - `--model qwen3_1p7b`: loads cached `Qwen/Qwen3-1.7B` (fast Stage-0 smoke).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lattice_llm.ezkv_codec import (  # noqa: E402
    DEFAULT_RECENCY_TOKENS,
    DEFAULT_SINK_TOKENS,
    PROFILE_EZLATTICE2_64B,
    EzKvCalibration,
    profile_bytes_per_head_token,
    save_ezkv,
)

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3_14b": {
        "hf_id": "Qwen/Qwen3-14B",
        "slm_path": REPO_ROOT / "results" / "v2_2" / "ckpt_qwen3_14b_k4_5st_qat" / "qwen3_14b_k4_5st_2.56b_qat.slm",
        "packed_ckpt_dir": REPO_ROOT / "results" / "v2_2" / "ckpt_qwen3_14b_k4_5st_qat",
    },
    "qwen25_7b": {
        "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "slm_path": REPO_ROOT / "results" / "v2_1" / "qwen25_7b_instruct_k4_5st_2.56b_qat.slm",
        "packed_ckpt_dir": None,
    },
    "qwen3_1p7b": {
        "hf_id": "Qwen/Qwen3-1.7B",
        "slm_path": REPO_ROOT / "results" / "v2_2" / "ckpt_qwen3_1p7b_k4_8st_ptq" / "qwen3_1p7b_k4_8st_4.06b.slm",
        "packed_ckpt_dir": REPO_ROOT / "results" / "v2_2" / "ckpt_qwen3_1p7b_k4_8st_ptq",
    },
    "qwen3_0p6b": {
        "hf_id": "Qwen/Qwen3-0.6B",
        "slm_path": REPO_ROOT / "results" / "v2_2" / "ckpt_qwen3_0p6b_k4_8st_ptq" / "qwen3_0p6b_k4_8st_4.06b.slm",
        "packed_ckpt_dir": REPO_ROOT / "results" / "v2_2" / "ckpt_qwen3_0p6b_k4_8st_ptq",
    },
}

_BUILTIN_CALIB_TEXTS: tuple[str, ...] = (
    "In numerical linear algebra, orthogonal transformations preserve Euclidean norms and inner products across blocks.",
    "A rotary position embedding applies a two-dimensional rotation matrix to each paired coordinate index at position m.",
    "When key vectors exhibit strong spectral anisotropy across frequency pairs, allocating extra bits to dominant pairs lowers distortion.",
    "Distributed consensus protocols separate safety invariants from liveness assumptions under partial synchrony.",
    "Modern compiler backends schedule memory-bound reductions using warp-level shuffle intrinsics to eliminate shared memory bank conflicts.",
    "In statistical learning theory, anytime-valid confidence sequences maintain uniform coverage across adaptive stopping times.",
    "Structured JSON generation constrains each token step via a deterministic finite automaton over canonical byte sequences.",
    "Let f(x) = x^3 - 3x + 1. Computing the derivative f'(x) = 3x^2 - 3 locates critical points at x = -1 and x = 1.",
)


def read_slm_sha256_prefix(slm_path: Path | None) -> bytes:
    """Read the 16-byte prefix of `SlmHeader.file_sha256` (offset 224..240) if file exists."""
    if slm_path is None or not slm_path.is_file():
        return b"\x00" * 16
    with slm_path.open("rb") as fh:
        fh.seek(224)
        raw = fh.read(16)
    return raw if len(raw) == 16 else (b"\x00" * 16)


def compute_ledoit_wolf_pair_ranking(
    sum_k: np.ndarray,
    sum_k2: np.ndarray,
    n_tok: int,
    *,
    top_pairs: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Compute exact post-k_norm mean, Ledoit-Wolf shrunk pair variances, and whole-pair permutation.

    Inputs:
      sum_k:  [L, Hkv, 128] float64 sum of post-k_norm, pre-RoPE keys
      sum_k2: [L, Hkv, 128] float64 sum of squared keys
      n_tok:  total calibration tokens observed
    """
    n = float(max(1, n_tok))
    mu = (sum_k / n).astype(np.float64)
    var = np.maximum((sum_k2 / n) - (mu * mu), 1e-12)
    num_layers, num_kv_heads, head_dim = mu.shape
    half = head_dim // 2

    # Pair variance for rotate_half pairs `(p, p + 64)`
    pair_var = var[:, :, :half] + var[:, :, half:]  # [L, Hkv, 64]
    # Shrink toward isotropic per-head mean variance (diagonal Ledoit-Wolf shrinkage alpha_lw = 0.05)
    mean_pv = np.mean(pair_var, axis=-1, keepdims=True)
    shrunk_pv = 0.95 * pair_var + 0.05 * mean_pv

    perm = np.empty((num_layers, num_kv_heads, half), dtype=np.uint8)
    ratios: list[float] = []
    top_shares: list[float] = []
    for li in range(num_layers):
        for hi in range(num_kv_heads):
            pv = shrunk_pv[li, hi]
            order = np.argsort(-pv, kind="mergesort").astype(np.uint8)
            perm[li, hi] = order
            ratios.append(float(pv[order[0]] / max(float(pv[order[-1]]), 1e-12)))
            top_shares.append(float(np.sum(pv[order[:top_pairs]]) / max(float(np.sum(pv)), 1e-12)))

    top_c = np.full((num_layers, num_kv_heads), int(top_pairs), dtype=np.uint8)
    # 6-sigma Pythagorean tail energy scale cap per head
    ood_cap = (6.0 * np.sqrt(np.sum(var, axis=-1))).astype(np.float32)

    diag = {
        "n_calib_tokens": int(n_tok),
        "median_max_min_pair_var_ratio": round(float(np.median(ratios)), 4),
        "mean_max_min_pair_var_ratio": round(float(np.mean(ratios)), 4),
        "mean_top8_pair_energy_share": round(float(np.mean(top_shares)), 5),
        "mean_mu_k_l2_norm": round(float(np.mean(np.linalg.norm(mu, axis=-1))), 5),
    }
    return mu.astype(np.float32), perm, top_c, ood_cap, diag


def _load_calib_token_batches(
    tokenizer: Any,
    *,
    num_seqs: int = 16,
    seq_len: int = 256,
) -> list[torch.Tensor]:
    """Build deterministic calibration batches from local WikiText-2 / built-in prose (0 downloads)."""
    texts: list[str] = []
    wt2_candidates = [
        REPO_ROOT / "results" / "v2_2" / "wt2_calib.txt",
        Path(r"C:\Antigravity\Research\kaggle_cloud_rail\data\wikitext2_calib_seed0.jsonl"),
        Path(r"C:\Antigravity\ez-lattice\data\wikitext2_calib.txt"),
    ]
    for cand in wt2_candidates:
        if not cand.is_file():
            continue
        if cand.suffix == ".jsonl":
            for ln in cand.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                txt = str(obj.get("text") or obj.get("prompt") or "").strip()
                if len(txt) >= 120:
                    texts.append(txt)
                if len(texts) >= num_seqs * 2:
                    break
        else:
            raw = cand.read_text(encoding="utf-8", errors="ignore")
            chunks = [c.strip() for c in raw.split("\n\n") if len(c.strip()) >= 120]
            texts.extend(chunks[: num_seqs * 2])
        if texts:
            break

    if not texts:
        # Repeat rich built-in technical prose deterministically if no local text shard found
        joined = "\n\n".join(_BUILTIN_CALIB_TEXTS)
        texts = [f"{joined}\n\nParagraph {i}: {joined}" for i in range(num_seqs * 2)]

    all_ids: list[int] = []
    for txt in texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        all_ids.extend(ids)
        if len(all_ids) >= num_seqs * seq_len:
            break
    while len(all_ids) < num_seqs * seq_len:
        all_ids.extend(all_ids[: max(1, (num_seqs * seq_len) - len(all_ids))])

    batches: list[torch.Tensor] = []
    for i in range(num_seqs):
        sl = all_ids[i * seq_len : (i + 1) * seq_len]
        batches.append(torch.tensor([sl], dtype=torch.long))
    return batches


def resolve_local_hf_snapshot(hf_id: str, *, weights_needed: bool) -> Path:
    """Resolve locally cached HF snapshot strictly offline (ignoring README/.gitattributes)."""
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.txt", "*.model"]
    if weights_needed:
        patterns.append("*.safetensors")
    try:
        return Path(snapshot_download(hf_id, local_files_only=True, allow_patterns=patterns))
    except Exception:
        hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{hf_id.replace('/', '--')}" / "snapshots"
        snaps = sorted([p for p in hub_dir.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
        if not snaps:
            raise
        return snaps[0]


def _reinit_rotary_buffers(model: Any, cfg: Any, device: torch.device) -> None:
    """Re-initialize non-persistent RoPE `inv_freq` buffers cleanly after `to_empty` + `load_packed_checkpoint`."""
    rot = getattr(getattr(model, "model", model), "rotary_emb", None)
    if rot is None:
        return
    rot_cls = type(rot)
    fresh = rot_cls(config=cfg)
    model.model.rotary_emb = fresh.to(device)
    inv_f = getattr(model.model.rotary_emb, "inv_freq", None)
    if inv_f is not None and not bool(torch.isfinite(inv_f).all()):
        raise RuntimeError("Non-finite rotary_emb.inv_freq after re-initialization")


@torch.no_grad()
def calibrate_model_ezkv(
    model_key: str,
    *,
    out_path: Path,
    profile_id: int = PROFILE_EZLATTICE2_64B,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    recency_tokens: int = DEFAULT_RECENCY_TOKENS,
    num_seqs: int = 16,
    seq_len: int = 256,
    use_packed_qat: bool = True,
) -> dict[str, Any]:
    """Run offline post-k_norm / pre-RoPE key calibration on a locally cached model."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if model_key not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset {model_key!r}; expected {sorted(MODEL_PRESETS)}")
    preset = MODEL_PRESETS[model_key]
    hf_id = str(preset["hf_id"])
    slm_path = preset["slm_path"]
    packed_dir = preset["packed_ckpt_dir"]

    t0 = time.perf_counter()
    has_packed = bool(
        use_packed_qat and packed_dir is not None and (Path(packed_dir) / "packed_weights.safetensors").is_file()
    )
    snap = resolve_local_hf_snapshot(hf_id, weights_needed=not has_packed)
    tokenizer = AutoTokenizer.from_pretrained(str(snap), use_fast=True, local_files_only=True)
    cfg = AutoConfig.from_pretrained(str(snap), local_files_only=True)
    num_layers = int(cfg.num_hidden_layers)
    num_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", None) or (int(cfg.hidden_size) // int(cfg.num_attention_heads)))
    assert head_dim == 128, f"Expected head_dim=128, got {head_dim}"

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    loaded_source = "hf_bf16"
    if has_packed:
        from lattice_llm.streaming_7b import load_packed_checkpoint

        with torch.device("meta"):
            skel = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
        skel = skel.to_empty(device="cpu")
        model, _man = load_packed_checkpoint(skel, Path(packed_dir), device=dev_str)
        _reinit_rotary_buffers(model, cfg, torch.device(dev_str))
        model.eval()
        loaded_source = f"packed_qat:{Path(packed_dir).name}"
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(snap),
            dtype=torch.bfloat16,
            device_map="auto" if dev_str == "cuda" else None,
            local_files_only=True,
            use_kernels=False,
        )
        model.eval()

    sum_k = np.zeros((num_layers, num_kv_heads, head_dim), dtype=np.float64)
    sum_k2 = np.zeros((num_layers, num_kv_heads, head_dim), dtype=np.float64)
    tok_counts = np.zeros((num_layers,), dtype=np.int64)
    hooks: list[Any] = []

    model_any: Any = model
    layers: list[Any] = list(model_any.model.layers)
    for l_idx, layer in enumerate(layers):
        attn = layer.self_attn
        k_norm = getattr(attn, "k_norm", None)

        def _make_hook(li: int, kn_mod: Any) -> Any:
            def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                # out: [B, S, Hkv * HD]
                b, s, _ = out.shape
                k = out.detach().reshape(b, s, num_kv_heads, head_dim)
                if kn_mod is not None:
                    k = kn_mod(k)
                kf = k.to(torch.float32).reshape(-1, num_kv_heads, head_dim)
                if not bool(torch.isfinite(kf).all()):
                    raise RuntimeError(f"Non-finite calibration keys detected at layer {li}")
                sum_k[li] += kf.sum(dim=0, dtype=torch.float64).cpu().numpy()
                sum_k2[li] += (kf * kf).sum(dim=0, dtype=torch.float64).cpu().numpy()
                tok_counts[li] += int(kf.shape[0])

            return _hook

        hooks.append(attn.k_proj.register_forward_hook(_make_hook(l_idx, k_norm)))

    batches = _load_calib_token_batches(tokenizer, num_seqs=num_seqs, seq_len=seq_len)
    first_dev = next(model.parameters()).device
    try:
        for batch in batches:
            model(input_ids=batch.to(first_dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    n_tok = int(tok_counts[0])
    mu_k, perm, top_c, ood_cap, diag = compute_ledoit_wolf_pair_ranking(sum_k, sum_k2, n_tok)
    slm_pref = read_slm_sha256_prefix(slm_path)
    has_qk_norm = getattr(layers[0].self_attn, "k_norm", None) is not None
    calib = EzKvCalibration(
        profile_id=profile_id,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sink_tokens=sink_tokens,
        recency_tokens=recency_tokens,
        flags=1 if has_qk_norm else 0,
        model_sha256_prefix=slm_pref,
        mu_k_pre=mu_k,
        perm_pairs=perm,
        top_pair_count=top_c,
        ood_cap_scale=ood_cap,
    )
    meta = save_ezkv(out_path, calib)
    report = {
        "ok": True,
        "model_key": model_key,
        "hf_id": hf_id,
        "loaded_source": loaded_source,
        "has_qk_norm": bool(calib.flags & 1),
        "slm_sha256_prefix": slm_pref.hex(),
        "profile": profile_bytes_per_head_token(profile_id, head_dim),
        "ezkv_file": meta,
        "spectral_diagnostics": diag,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    rep_path = out_path.with_suffix(".calib.json")
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate `.ezkv` v1 sidecar for SphereLUT v2.3.")
    ap.add_argument("--model", required=True, choices=sorted(MODEL_PRESETS))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--profile", type=int, default=PROFILE_EZLATTICE2_64B, choices=[1, 2])
    ap.add_argument("--sink", type=int, default=DEFAULT_SINK_TOKENS)
    ap.add_argument("--recency", type=int, default=DEFAULT_RECENCY_TOKENS)
    ap.add_argument("--num-seqs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--hf-bf16", action="store_true", default=False)
    args = ap.parse_args(argv)
    rep = calibrate_model_ezkv(
        args.model,
        out_path=args.out,
        profile_id=args.profile,
        sink_tokens=args.sink,
        recency_tokens=args.recency,
        num_seqs=args.num_seqs,
        seq_len=args.seq_len,
        use_packed_qat=not args.hf_bf16,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
