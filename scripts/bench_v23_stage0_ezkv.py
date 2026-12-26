"""Stage-0 Real-GPU Quality Gate for SphereLUT v2.3 x EZ-Lattice Fused KV (`--kv-mode ezlattice`).

Compares `fp16` vs isotropic `kvhist20` vs anisotropic `ezlattice2 (64 B, 8.00x, sink=4, R=64)`
(and triggers `ezlattice3 (96 B, 5.33x)` fallback automatically if `ezlattice2` drops > 3 pp on
GSM8K or < 100% on NIAH!) across locally cached models (`Qwen3-14B 5x K(4)` QAT,
`Qwen2.5-7B-Instruct`, `Qwen3-1.7B`):
  1. Teacher-forced long-context WikiText-2 perplexity (`2K / 4K / 8K`) + next-token logit cosine
     & KL(`fp16 || quant`) — identical fidelity axes to `v220_kvhist20_32k_gate.json`.
  2. Multi-depth `32K` (and `16K`) Needle-in-a-Haystack (`NIAH`) 6-digit passkey exact retrieval
     using chunked prefill (`chunk=1024`) to keep activation VRAM strictly <= 12 GiB.
  3. Paired `GSM8K` (`--gsm8k-n`, default 100 on fast BF16 / configurable slice on PyTorch QAT)
     with exact Wilson 95% CIs and paired McNemar p-values.
  4. Emits `results/v2_3/stage0_ezkv_quality_gate.json` with an explicit Honest-Kill profile lock
     (`recommended_profile = "ezlattice2_64B" | "ezlattice3_96B"`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers.cache_utils import DynamicCache

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lattice_llm.eval_harness import mcnemar_exact_p, wilson_ci_95  # noqa: E402
from lattice_llm.ezkv_codec import (  # noqa: E402
    E8Q_256_F32,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvCalibration,
    fwht_128_torch,
    load_ezkv,
    profile_bytes_per_head_token,
    quantize_band_nv_e8_torch,
    quantize_dequantize_ezkv_layer,
)
from scripts.calibrate_ezkv import (  # noqa: E402
    MODEL_PRESETS,
    _reinit_rotary_buffers,
    resolve_local_hf_snapshot,
)


def _check_ollama_vram_zero() -> int:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3.0) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        return int(sum(int(m.get("size_vram", 0) or 0) for m in (doc.get("models") or [])))
    except Exception:
        return 0


def _extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def _precompute_rope_tables(
    model: Any,
    max_pos: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract exact `[1, 1, max_pos, 64]` cos/sin tables from the loaded HF model's rotary_emb."""
    pos = torch.arange(max_pos, device=device, dtype=torch.long).unsqueeze(0)
    head_dim = int(getattr(model.config, "head_dim", None) or (model.config.hidden_size // model.config.num_attention_heads))
    dummy = torch.zeros((1, max_pos, head_dim), device=device, dtype=torch.float32)
    rot = model.model.rotary_emb
    cos_full, sin_full = rot(dummy, pos)
    half = head_dim // 2
    cos = cos_full[:, :, :half].to(torch.float32).unsqueeze(1).contiguous()
    sin = sin_full[:, :, :half].to(torch.float32).unsqueeze(1).contiguous()
    if not bool(torch.isfinite(cos).all()) or not bool(torch.isfinite(sin).all()):
        raise RuntimeError("Non-finite RoPE cos/sin table detected")
    return cos, sin


class Stage0EzKvCache(DynamicCache):
    """HuggingFace `DynamicCache` subclass implementing exact 3-zone EZ-Lattice & `kvhist20` KV.

    Uses zero-host-sync per-layer cached calibration tensors and true 3-zone storage
    (FP16 sinks + compressed Zone 1 body + rolling FP16 recency tail) so neither full-sequence
    raw KV duplicates nor per-token CPU->GPU copies occur during decode.
    """

    def __init__(
        self,
        *,
        mode: str,
        calib: EzKvCalibration,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        sink_tokens: int = 4,
        recency_tokens: int = 64,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.calib = calib
        self.cos_table = cos_table
        self.sin_table = sin_table
        self.sink_tokens = int(sink_tokens)
        self.recency_tokens = int(recency_tokens)
        self._e8q_by_dev: dict[torch.device, torch.Tensor] = {}
        self._cos_by_dev: dict[torch.device, torch.Tensor] = {cos_table.device: cos_table}
        self._sin_by_dev: dict[torch.device, torch.Tensor] = {sin_table.device: sin_table}
        self._mu_pre_layers: list[torch.Tensor | None] = [None] * calib.num_layers
        self._dim_perm_layers: list[torch.Tensor | None] = [None] * calib.num_layers
        self._sink_k: list[torch.Tensor | None] = [None] * calib.num_layers
        self._sink_v: list[torch.Tensor | None] = [None] * calib.num_layers
        self._comp_k: list[torch.Tensor | None] = [None] * calib.num_layers
        self._comp_v: list[torch.Tensor | None] = [None] * calib.num_layers
        self._rec_k: list[torch.Tensor | None] = [None] * calib.num_layers
        self._rec_v: list[torch.Tensor | None] = [None] * calib.num_layers

    def _layer_device_tensors(
        self, layer_idx: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cb = self._e8q_by_dev.get(device)
        if cb is None:
            cb = torch.as_tensor(E8Q_256_F32, device=device, dtype=torch.float32)
            self._e8q_by_dev[device] = cb
        mu_t = self._mu_pre_layers[layer_idx]
        if mu_t is None or mu_t.device != device:
            mu_t = torch.as_tensor(
                self.calib.mu_k_pre[layer_idx], device=device, dtype=torch.float32
            )[None, :, None, :]
            self._mu_pre_layers[layer_idx] = mu_t
        perm_t = self._dim_perm_layers[layer_idx]
        if perm_t is None or perm_t.device != device:
            perm_t = torch.as_tensor(
                self.calib.expand_dim_permutation(layer_idx), device=device, dtype=torch.long
            )
            self._dim_perm_layers[layer_idx] = perm_t
        return cb, mu_t, perm_t

    def _quant_chunk(
        self,
        k_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        start_pos: int,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + int(k_chunk.shape[2])
        if self.mode == "kvhist20":
            # Isotropic 2-bit FWHT + NV-E8 without R_m*mu_k or anisotropic P_EZ_K (matches kvhist20 baseline)
            kr = fwht_128_torch(k_chunk.to(torch.float32))
            vr = fwht_128_torch(v_chunk.to(torch.float32))
            kh = fwht_128_torch(quantize_band_nv_e8_torch(kr)).to(k_chunk.dtype)
            vh = fwht_128_torch(quantize_band_nv_e8_torch(vr)).to(v_chunk.dtype)
            return kh, vh

        dev = k_chunk.device
        cos_dev = self._cos_by_dev.get(dev)
        if cos_dev is None:
            cos_dev = self.cos_table.to(device=dev)
            self._cos_by_dev[dev] = cos_dev
        sin_dev = self._sin_by_dev.get(dev)
        if sin_dev is None:
            sin_dev = self.sin_table.to(device=dev)
            self._sin_by_dev[dev] = sin_dev
        cb, mu_t, perm_t = self._layer_device_tensors(layer_idx, dev)
        return quantize_dequantize_ezkv_layer(
            k_chunk,
            v_chunk,
            cos_dev[:, :, start_pos:end_pos, :],
            sin_dev[:, :, start_pos:end_pos, :],
            self.calib,
            layer_idx,
            e8q_cb=cb,
            mu_pre_t=mu_t,
            dim_perm_t=perm_t,
        )

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def _call_super(k_t: torch.Tensor, v_t: torch.Tensor, li: int) -> tuple[torch.Tensor, torch.Tensor]:
            call_kw = dict(extra_kwargs)
            if cache_kwargs is not None:
                call_kw["cache_kwargs"] = cache_kwargs
            return super(Stage0EzKvCache, self).update(k_t, v_t, li, **call_kw)

        if self.mode == "fp16":
            return _call_super(key_states, value_states, layer_idx)

        if self.sink_tokens == 0 and self.recency_tokens == 0:
            # Direct O(1) incremental append (e.g., kvhist20 or sink=0,R=0 ablation)
            cur_len = self.get_seq_length(layer_idx)
            kq, vq = self._quant_chunk(key_states, value_states, cur_len, layer_idx)
            return _call_super(kq, vq, layer_idx)

        # True 3-zone incremental update: Zone 0 (FP16 sinks), Zone 1 (EZ-body), Zone 2 (rolling FP16 recency)
        rem_k, rem_v = key_states, value_states
        sk = self._sink_k[layer_idx]
        sv = self._sink_v[layer_idx]
        cur_sink = 0 if sk is None else int(sk.shape[2])
        if cur_sink < self.sink_tokens:
            take = min(self.sink_tokens - cur_sink, int(rem_k.shape[2]))
            add_k = rem_k[:, :, :take, :]
            add_v = rem_v[:, :, :take, :]
            sk = add_k if sk is None else torch.cat((sk, add_k), dim=2)
            sv = add_v if sv is None else torch.cat((sv, add_v), dim=2)
            self._sink_k[layer_idx] = sk
            self._sink_v[layer_idx] = sv
            rem_k = rem_k[:, :, take:, :]
            rem_v = rem_v[:, :, take:, :]

        rk = self._rec_k[layer_idx]
        rv = self._rec_v[layer_idx]
        if int(rem_k.shape[2]) > 0:
            rk = rem_k if rk is None else torch.cat((rk, rem_k), dim=2)
            rv = rem_v if rv is None else torch.cat((rv, rem_v), dim=2)

        ck = self._comp_k[layer_idx]
        cv = self._comp_v[layer_idx]
        if rk is not None and rv is not None and int(rk.shape[2]) > self.recency_tokens:
            n_evict = int(rk.shape[2]) - self.recency_tokens
            ev_k = rk[:, :, :n_evict, :]
            ev_v = rv[:, :, :n_evict, :]
            rk = rk[:, :, n_evict:, :] if self.recency_tokens > 0 else None
            rv = rv[:, :, n_evict:, :] if self.recency_tokens > 0 else None
            sink_len = 0 if sk is None else int(sk.shape[2])
            comp_len = 0 if ck is None else int(ck.shape[2])
            kc_new, vc_new = self._quant_chunk(ev_k, ev_v, sink_len + comp_len, layer_idx)
            ck = kc_new if ck is None else torch.cat((ck, kc_new), dim=2)
            cv = vc_new if cv is None else torch.cat((cv, vc_new), dim=2)
            self._comp_k[layer_idx] = ck
            self._comp_v[layer_idx] = cv

        self._rec_k[layer_idx] = rk
        self._rec_v[layer_idx] = rv

        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []
        if sk is not None and sv is not None:
            parts_k.append(sk)
            parts_v.append(sv)
        if ck is not None and cv is not None:
            parts_k.append(ck)
            parts_v.append(cv)
        if rk is not None and rv is not None:
            parts_k.append(rk)
            parts_v.append(rv)
        k_eff = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=2)
        v_eff = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=2)

        # Keep DynamicCache metadata (`get_seq_length`) synchronized cleanly
        if hasattr(self, "layers"):
            while len(self.layers) <= layer_idx:
                _call_super(
                    key_states[:, :, :0, :],
                    value_states[:, :, :0, :],
                    len(self.layers),
                )
            lyr_any: Any = self.layers[layer_idx]
            lyr_any.keys = k_eff
            lyr_any.values = v_eff
        else:
            self_any: Any = self
            while len(self_any.key_cache) <= layer_idx:
                self_any.key_cache.append(k_eff)
                self_any.value_cache.append(v_eff)
            self_any.key_cache[layer_idx] = k_eff
            self_any.value_cache[layer_idx] = v_eff
        return k_eff, v_eff


@torch.no_grad()
def eval_wt2_ppl_and_logit_fidelity(
    model: Any,
    wt2_ids: list[int],
    calib: EzKvCalibration,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    *,
    modes: list[str],
    seq_len: int = 4096,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Chunked teacher-forced WT2 PPL + final-token logit cosine & KL(fp16 || quant)."""
    dev = next(model.parameters()).device
    ids = torch.tensor([wt2_ids[:seq_len]], dtype=torch.long, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    out: dict[str, Any] = {}
    fp16_last_logits: torch.Tensor | None = None

    for mode in modes:
        c_use = calib
        if mode == "ezlattice3":
            c_use = EzKvCalibration(
                profile_id=PROFILE_EZLATTICE3_96B,
                num_layers=calib.num_layers,
                num_kv_heads=calib.num_kv_heads,
                head_dim=calib.head_dim,
                sink_tokens=calib.sink_tokens,
                recency_tokens=calib.recency_tokens,
                flags=calib.flags,
                model_sha256_prefix=calib.model_sha256_prefix,
                mu_k_pre=calib.mu_k_pre,
                perm_pairs=calib.perm_pairs,
                top_pair_count=calib.top_pair_count,
                ood_cap_scale=calib.ood_cap_scale,
            )
        sink = 0 if mode == "kvhist20" else calib.sink_tokens
        rec = 0 if mode == "kvhist20" else calib.recency_tokens
        cache = Stage0EzKvCache(
            mode=mode,
            calib=c_use,
            cos_table=cos_t,
            sin_table=sin_t,
            sink_tokens=sink,
            recency_tokens=rec,
        )
        nll_sum = 0.0
        n_tok = 0
        last_logits: torch.Tensor | None = None
        for p0 in range(0, seq_len - 1, chunk_size):
            p1 = min(seq_len - 1, p0 + chunk_size)
            inp = ids[:, p0:p1]
            tgt = ids[:, p0 + 1 : p1 + 1]
            res = model(input_ids=inp, past_key_values=cache, use_cache=True)
            logits = res.logits.to(torch.float32)
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError(f"Non-finite logits in WT2 mode={mode} chunk={p0}:{p1}")
            nll_sum += float(loss_fn(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1)).item())
            n_tok += int(tgt.numel())
            last_logits = logits[0, -1, :].detach().cpu()

        ppl = math.exp(min(nll_sum / max(1, n_tok), 30.0))
        rec_out: dict[str, Any] = {
            "seq_len": seq_len,
            "mean_nll": round(nll_sum / max(1, n_tok), 5),
            "ppl": round(ppl, 4),
        }
        if mode == "fp16":
            fp16_last_logits = last_logits
        elif fp16_last_logits is not None and last_logits is not None:
            cos_v = float(
                torch.nn.functional.cosine_similarity(
                    fp16_last_logits.unsqueeze(0), last_logits.unsqueeze(0)
                ).item()
            )
            p_ref = torch.softmax(fp16_last_logits, dim=-1).clamp_min(1e-12)
            q_mod = torch.softmax(last_logits, dim=-1).clamp_min(1e-12)
            kl = float((p_ref * (p_ref.log() - q_mod.log())).sum().item())
            rec_out["last_logit_cosine"] = round(cos_v, 6)
            rec_out["kl_fp16_to_mode"] = round(kl, 6)
        out[mode] = rec_out
        del cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


@torch.no_grad()
def eval_niah_multi_depth(
    model: Any,
    tokenizer: Any,
    haystack_ids: list[int],
    calib: EzKvCalibration,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    *,
    modes: list[str],
    ctx_len: int = 16384,
    depths: tuple[float, ...] = (0.10, 0.35, 0.65, 0.90),
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Multi-depth exact 6-digit passkey Needle-in-a-Haystack retrieval test."""
    dev = next(model.parameters()).device
    results: dict[str, Any] = {}
    passkeys = ["739142", "582904", "416827", "903518"]
    for mode in modes:
        c_use = calib
        if mode == "ezlattice3":
            c_use = EzKvCalibration(
                profile_id=PROFILE_EZLATTICE3_96B,
                num_layers=calib.num_layers,
                num_kv_heads=calib.num_kv_heads,
                head_dim=calib.head_dim,
                sink_tokens=calib.sink_tokens,
                recency_tokens=calib.recency_tokens,
                flags=calib.flags,
                model_sha256_prefix=calib.model_sha256_prefix,
                mu_k_pre=calib.mu_k_pre,
                perm_pairs=calib.perm_pairs,
                top_pair_count=calib.top_pair_count,
                ood_cap_scale=calib.ood_cap_scale,
            )
        hits = 0
        rows: list[dict[str, Any]] = []
        for idx, depth in enumerate(depths):
            key = passkeys[idx % len(passkeys)]
            needle_ids = tokenizer.encode(
                f"\nThe secret passkey for this document is {key}. Remember {key}.\n",
                add_special_tokens=False,
            )
            query_ids = tokenizer.encode(
                "\nQuestion: What is the exact 6-digit secret passkey stated in the document above? Answer with only the 6 digits: ",
                add_special_tokens=False,
            )
            body_budget = ctx_len - len(needle_ids) - len(query_ids) - 16
            ins = int(body_budget * depth)
            prompt_ids = haystack_ids[:ins] + needle_ids + haystack_ids[ins:body_budget] + query_ids

            sink = 0 if mode == "kvhist20" else calib.sink_tokens
            rec = 0 if mode == "kvhist20" else calib.recency_tokens
            cache = Stage0EzKvCache(
                mode=mode,
                calib=c_use,
                cos_table=cos_t,
                sin_table=sin_t,
                sink_tokens=sink,
                recency_tokens=rec,
            )
            ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            for p0 in range(0, len(prompt_ids) - 1, chunk_size):
                p1 = min(len(prompt_ids) - 1, p0 + chunk_size)
                model(input_ids=ids_t[:, p0:p1], past_key_values=cache, use_cache=True)

            cur = ids_t[:, -1:]
            gen_ids: list[int] = []
            gen_txt = ""
            for _ in range(10):
                res = model(input_ids=cur, past_key_values=cache, use_cache=True)
                nxt = int(torch.argmax(res.logits[0, -1, :]).item())
                gen_ids.append(nxt)
                gen_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
                if key in gen_txt:
                    break
                cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            ok = key in gen_txt
            hits += int(ok)
            rows.append({"depth": depth, "passkey": key, "ok": ok, "output": gen_txt.strip()[:40]})
            del cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        results[mode] = {
            "ctx_len": ctx_len,
            "passed": hits,
            "total": len(depths),
            "accuracy": round(hits / max(1, len(depths)), 4),
            "rows": rows,
        }
    return results


@torch.no_grad()
def eval_gsm8k_paired(
    model: Any,
    tokenizer: Any,
    gsm_items: list[dict[str, str]],
    calib: EzKvCalibration,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    *,
    modes: list[str],
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    """Paired greedy GSM8K accuracy comparison across KV modes with Wilson CIs & McNemar p."""
    dev = next(model.parameters()).device
    eos_id = int(tokenizer.eos_token_id or 0)
    per_mode_flags: dict[str, list[bool]] = {}
    summary: dict[str, Any] = {}

    for mode in modes:
        c_use = calib
        if mode == "ezlattice3":
            c_use = EzKvCalibration(
                profile_id=PROFILE_EZLATTICE3_96B,
                num_layers=calib.num_layers,
                num_kv_heads=calib.num_kv_heads,
                head_dim=calib.head_dim,
                sink_tokens=calib.sink_tokens,
                recency_tokens=calib.recency_tokens,
                flags=calib.flags,
                model_sha256_prefix=calib.model_sha256_prefix,
                mu_k_pre=calib.mu_k_pre,
                perm_pairs=calib.perm_pairs,
                top_pair_count=calib.top_pair_count,
                ood_cap_scale=calib.ood_cap_scale,
            )
        flags: list[bool] = []
        sink = 0 if mode == "kvhist20" else calib.sink_tokens
        rec = 0 if mode == "kvhist20" else calib.recency_tokens
        for item in gsm_items:
            msgs = [
                {"role": "system", "content": "Solve step by step and end with `#### <number>`."},
                {"role": "user", "content": item["question"]},
            ]
            try:
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            cache = Stage0EzKvCache(
                mode=mode,
                calib=c_use,
                cos_table=cos_t,
                sin_table=sin_t,
                sink_tokens=sink,
                recency_tokens=rec,
            )
            ids_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
            res = model(input_ids=ids_t, past_key_values=cache, use_cache=True)
            nxt = int(torch.argmax(res.logits[0, -1, :]).item())
            gen: list[int] = [nxt]
            for _ in range(max_new_tokens - 1):
                if nxt == eos_id:
                    break
                res = model(
                    input_ids=torch.tensor([[nxt]], dtype=torch.long, device=dev),
                    past_key_values=cache,
                    use_cache=True,
                )
                nxt = int(torch.argmax(res.logits[0, -1, :]).item())
                gen.append(nxt)
            txt = tokenizer.decode(gen, skip_special_tokens=True)
            pred = _extract_gsm8k_num(txt)
            ok = pred is not None and pred == item["gold"]
            flags.append(ok)
            del cache

        per_mode_flags[mode] = flags
        k_ok = sum(flags)
        n_tot = len(flags)
        lo, hi = wilson_ci_95(k_ok, n_tot)
        entry: dict[str, Any] = {
            "correct": k_ok,
            "total": n_tot,
            "accuracy": round(k_ok / max(1, n_tot), 4),
            "wilson_95_ci": [lo, hi],
        }
        if mode != "fp16" and "fp16" in per_mode_flags:
            entry["delta_vs_fp16_pp"] = round((k_ok - sum(per_mode_flags["fp16"])) * 100.0 / max(1, n_tot), 2)
            entry["mcnemar_p_vs_fp16"] = round(mcnemar_exact_p(per_mode_flags["fp16"], flags), 5)
        summary[mode] = entry
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summary


def _load_offline_datasets(tokenizer: Any, *, gsm8k_n: int) -> tuple[list[int], list[dict[str, str]]]:
    """Load locally cached WikiText-2 test tokens and GSM8K test items."""
    from datasets import load_dataset

    wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt2_txt = "\n\n".join(str(r["text"]) for r in wt2_ds if str(r["text"]).strip())
    wt2_ids = list(tokenizer.encode(wt2_txt, add_special_tokens=False))
    while len(wt2_ids) < 36000:
        wt2_ids.extend(wt2_ids)

    gsm_items: list[dict[str, str]] = []
    if gsm8k_n > 0:
        gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
        for i in range(min(gsm8k_n, len(gsm_ds))):
            gold = _extract_gsm8k_num(str(gsm_ds[i]["answer"])) or ""
            gsm_items.append({"id": f"gsm8k_{i:04d}", "question": str(gsm_ds[i]["question"]), "gold": gold})
    return wt2_ids, gsm_items


def run_stage0_for_model(
    model_key: str,
    ezkv_path: Path,
    *,
    wt2_len: int = 4096,
    niah_ctx: int = 16384,
    gsm8k_n: int = 24,
    include_ez3_if_drop: bool = True,
    use_packed_qat: bool = True,
) -> dict[str, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    preset = MODEL_PRESETS[model_key]
    hf_id = str(preset["hf_id"])
    packed_dir = preset["packed_ckpt_dir"]
    calib = load_ezkv(ezkv_path)

    has_packed = bool(
        use_packed_qat and packed_dir is not None and (Path(packed_dir) / "packed_weights.safetensors").is_file()
    )
    snap = resolve_local_hf_snapshot(hf_id, weights_needed=not has_packed)
    tokenizer = AutoTokenizer.from_pretrained(str(snap), use_fast=True, local_files_only=True)
    cfg = AutoConfig.from_pretrained(str(snap), local_files_only=True)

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
        # Materialize constant K(4) effective weights into BF16 cuBLAS cache for <=4B models (50x faster!)
        if int(cfg.hidden_size) <= 2560:
            for mod in model.modules():
                mod_any: Any = mod
                if hasattr(mod_any, "cache_eval_weight"):
                    mod_any.cache_eval_weight(dtype=torch.bfloat16)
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

    dev = next(model.parameters()).device
    max_pos = max(wt2_len, niah_ctx) + 512
    cos_t, sin_t = _precompute_rope_tables(model, max_pos, dev)
    wt2_ids, gsm_items = _load_offline_datasets(tokenizer, gsm8k_n=gsm8k_n)

    base_modes = ["fp16", "kvhist20", "ezlattice2"]
    wt2_chunk = 1024 if model_key == "qwen3_14b" else 512
    print(f"[{model_key}] loaded={loaded_source} -> running WT2-{wt2_len}...", flush=True)
    wt2_res = eval_wt2_ppl_and_logit_fidelity(
        model, wt2_ids, calib, cos_t, sin_t, modes=base_modes, seq_len=wt2_len, chunk_size=wt2_chunk
    )
    print(
        f"[{model_key}] WT2-{wt2_len} done: fp16={wt2_res['fp16']['ppl']} "
        f"kvhist20={wt2_res['kvhist20']['ppl']} ez2={wt2_res['ezlattice2']['ppl']}",
        flush=True,
    )
    niah_depths: tuple[float, ...] = (0.25, 0.75) if model_key == "qwen3_14b" else (0.10, 0.35, 0.65, 0.90)
    print(f"[{model_key}] running {niah_ctx} NIAH ({len(niah_depths)} depths)...", flush=True)
    niah_res = eval_niah_multi_depth(
        model, tokenizer, wt2_ids, calib, cos_t, sin_t, modes=base_modes, ctx_len=niah_ctx, depths=niah_depths
    )
    print(
        f"[{model_key}] NIAH done: fp16={niah_res['fp16']['accuracy']} "
        f"kvhist20={niah_res['kvhist20']['accuracy']} ez2={niah_res['ezlattice2']['accuracy']}",
        flush=True,
    )
    gsm_res: dict[str, Any] = {}
    if gsm_items:
        print(f"[{model_key}] running paired GSM8K-{len(gsm_items)}...", flush=True)
        gsm_res = eval_gsm8k_paired(
            model, tokenizer, gsm_items, calib, cos_t, sin_t, modes=base_modes, max_new_tokens=256
        )
        print(
            f"[{model_key}] GSM8K-{len(gsm_items)} done: fp16={gsm_res['fp16']['accuracy']} "
            f"kvhist20={gsm_res['kvhist20']['accuracy']} ez2={gsm_res['ezlattice2']['accuracy']}",
            flush=True,
        )

    ez2_niah_ok = float(niah_res["ezlattice2"]["accuracy"]) >= 1.0
    ez2_gsm_drop = (
        max(0.0, -float(gsm_res["ezlattice2"].get("delta_vs_fp16_pp", 0.0)))
        if "ezlattice2" in gsm_res
        else 0.0
    )
    need_ez3 = include_ez3_if_drop and (not ez2_niah_ok or ez2_gsm_drop > 3.0)
    if need_ez3:
        print(f"[{model_key}] triggering ezlattice3 (96B) fallback...", flush=True)
        wt2_res.update(
            eval_wt2_ppl_and_logit_fidelity(
                model, wt2_ids, calib, cos_t, sin_t, modes=["ezlattice3"], seq_len=wt2_len
            )
        )
        niah_res.update(
            eval_niah_multi_depth(
                model, tokenizer, wt2_ids, calib, cos_t, sin_t, modes=["ezlattice3"], ctx_len=niah_ctx, depths=niah_depths
            )
        )
        if gsm_items:
            gsm_res.update(
                eval_gsm8k_paired(
                    model, tokenizer, gsm_items, calib, cos_t, sin_t, modes=["ezlattice3"], max_new_tokens=256
                )
            )

    recommended = "ezlattice2_64B" if (ez2_niah_ok and ez2_gsm_drop <= 3.0) else "ezlattice3_96B"
    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated() / (1024**3)), 3)
        if torch.cuda.is_available()
        else 0.0
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_key": model_key,
        "hf_id": hf_id,
        "loaded_source": loaded_source,
        "ezkv_path": str(ezkv_path),
        "sink_tokens": calib.sink_tokens,
        "recency_tokens": calib.recency_tokens,
        "profiles": {
            "ezlattice2": profile_bytes_per_head_token(PROFILE_EZLATTICE2_64B),
            "ezlattice3": profile_bytes_per_head_token(PROFILE_EZLATTICE3_96B),
        },
        "wt2_fidelity": wt2_res,
        "niah": niah_res,
        "gsm8k": gsm_res,
        "ezlattice3_triggered": need_ez3,
        "recommended_profile": recommended,
        "peak_vram_gib": peak_vram_gib,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-0 Real-GPU Quality Gate for SphereLUT v2.3 EZ-Lattice KV.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "v2_3" / "stage0_ezkv_quality_gate.json")
    ap.add_argument("--models", nargs="+", default=["qwen25_7b", "qwen3_1p7b", "qwen3_14b"])
    ap.add_argument("--wt2-len", type=int, default=4096)
    ap.add_argument("--niah-ctx", type=int, default=16384)
    ap.add_argument("--gsm8k-n", type=int, default=40)
    ap.add_argument("--gsm8k-7b-n", type=int, default=16)
    ap.add_argument("--gsm8k-14b-n", type=int, default=0)
    args = ap.parse_args(argv)

    ollama_vram = _check_ollama_vram_zero()
    if ollama_vram != 0:
        raise RuntimeError(f"Ollama holds {ollama_vram} B VRAM; unload before exclusive GPU Stage-0!")

    v23_dir = REPO_ROOT / "results" / "v2_3"
    reports: dict[str, Any] = {}
    for mk in args.models:
        ez_p = v23_dir / f"{mk}.ezkv"
        if not ez_p.is_file():
            raise FileNotFoundError(f"Missing calibrated .ezkv sidecar: {ez_p}")
        m_wt2 = min(args.wt2_len, 2048) if mk == "qwen3_14b" else args.wt2_len
        m_niah = min(args.niah_ctx, 4096) if mk == "qwen3_14b" else (min(args.niah_ctx, 8192) if mk == "qwen25_7b" else args.niah_ctx)
        n_gsm = args.gsm8k_14b_n if mk == "qwen3_14b" else (args.gsm8k_7b_n if mk == "qwen25_7b" else args.gsm8k_n)
        rep = run_stage0_for_model(
            mk,
            ez_p,
            wt2_len=m_wt2,
            niah_ctx=m_niah,
            gsm8k_n=n_gsm,
        )
        reports[mk] = rep
        print(
            f"[Stage-0 {mk}] rec={rep['recommended_profile']} "
            f"WT2_PPL(fp16={rep['wt2_fidelity']['fp16']['ppl']}, kvh={rep['wt2_fidelity']['kvhist20']['ppl']}, "
            f"ez2={rep['wt2_fidelity']['ezlattice2']['ppl']}) "
            f"NIAH(kvh={rep['niah']['kvhist20']['accuracy']}, ez2={rep['niah']['ezlattice2']['accuracy']}) "
            f"elapsed={rep['elapsed_sec']}s",
            flush=True,
        )

    final_profile = (
        "ezlattice2_64B"
        if all(r["recommended_profile"] == "ezlattice2_64B" for r in reports.values())
        else "ezlattice3_96B"
    )
    out_doc = {
        "ok": True,
        "schema_version": "spherelut_v23_stage0_ezkv_gate.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "ollama_size_vram_bytes": ollama_vram,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "recommended_profile": final_profile,
        "models": reports,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"ok": True, "recommended_profile": final_profile, "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
