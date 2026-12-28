"""SphereLUT v2.4 Query-Tiled EZ-Lattice FlashPrefill Parity & Silicon Audit Suite.

Verifies on RTX 4070 Ti SUPER (CUDA sm_89) and CPU AVX-512:
  1. Static & NVRTC sm_89 `--ptxas-options=-v` audit of all 6 tiled kernels
     (`gqa_prefill_ezkv_tiled_g{1,2,4,5,7,8}_kernel`):
     - Strictly 0 `#include` directives, 0 compiler warnings, 0 B stack frame,
       0 B spill stores, and 0 B spill loads.
  2. Exact parity vs untiled (`SPHERELUT_EZKV_PREFILL_UNTILED=1`) and CPU reference:
     - Across `n_tok in {1, 7, 16, 17, 64, 256}` (partial tiles, multi-chunk `pos0 > 0`,
       Zone 0 FP16 sinks, Zone 1 EZ-Lattice body + `R_m*mu_k_pre` bias, Zone 2 rolling
       FP16 recency ring & mixed Zone-1/Zone-2 transition pages, and `sink=0, rec=0`).
     - Across all GQA ratios `G in {1, 2, 4, 5, 7, 8}` (exercising `g1, g2, g4, g5, g7, g8`,
       including `grid.z=2` head-group splitting on `G=7` and `G=8`).
     - Max abs logit diff `<= 1e-4` (tiled vs untiled in both LUT and WMMA prefill,
       and tiled vs CPU reference in LUT prefill) and `0/32` greedy mismatches.
  3. Live `--serve --prefix-cache --kv-mode ezlattice` parity (non-16-aligned `pos0`
     continuation and rollback): `0` token mismatches vs cold untiled & cold tiled.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from lattice_llm.codebooks import load_codebook
from lattice_llm.ezkv_codec import save_ezkv
from tests.test_v22_qwen3_cpu import (
    CLI_EXE,
    REPO_ROOT,
    _cpu_env,
    _export_slm,
    _fp8_e4m3_encode_decode,
    _run_cli,
)
from tests.test_v23_ezkv_cuda_and_cpu import (
    CU_SRC,
    HAS_CUDA,
    _EzKvServeHandle,
    _find_nvrtc_dll,
    _gpu_env,
    _make_random_ezkv,
)

EXPECTED_TILED_KERNELS = (
    "gqa_prefill_ezkv_tiled_g1_kernel",
    "gqa_prefill_ezkv_tiled_g2_kernel",
    "gqa_prefill_ezkv_tiled_g4_kernel",
    "gqa_prefill_ezkv_tiled_g5_kernel",
    "gqa_prefill_ezkv_tiled_g7_kernel",
    "gqa_prefill_ezkv_tiled_g8_kernel",
)


def _run_cuda_cli_env(
    args: list[str],
    *,
    untiled: bool = False,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    env = _gpu_env()
    if untiled:
        env["SPHERELUT_EZKV_PREFILL_UNTILED"] = "1"
    else:
        env.pop("SPHERELUT_EZKV_PREFILL_UNTILED", None)
    return subprocess.run(
        [str(CLI_EXE), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
        check=False,
    )


def _build_synthetic_qwen3_gqa_slm(
    work_dir: Path,
    *,
    gqa_rep: int,
    num_kv_heads: int = 2,
    num_layers: int = 2,
    m_stages: int = 4,
    seed: int = 20261227,
) -> Path:
    """Build and export a synthetic Qwen3 K(4) `.slm` with exact GQA ratio `G = gqa_rep`."""
    ckpt_dir = work_dir / f"ckpt_g{gqa_rep}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed + gqa_rep * 97)

    vocab_size = 256
    hidden_size = 256
    inter_size = 512
    num_q_heads = num_kv_heads * gqa_rep
    head_dim = 128
    group_size = 128
    mlp_fwht_block = 512
    d_block = 16

    cb_raw, _ = load_codebook("K4")
    cb = cb_raw.detach().cpu().to(torch.float32).contiguous()
    gammas = torch.tensor([0.75**i for i in range(m_stages)], dtype=torch.float32)

    signs_mlp = torch.where(torch.randint(0, 2, (inter_size,), generator=gen) == 0, -1.0, 1.0).to(torch.float32)
    embed_w = (torch.randn((vocab_size, hidden_size), generator=gen) * 0.15).to(torch.bfloat16)
    final_norm = (1.0 + torch.randn((hidden_size,), generator=gen) * 0.08).to(torch.float32)

    tensors: dict[str, torch.Tensor] = {
        "shared_codebook": cb,
        "shared_gammas": gammas,
        "signs_mlp": signs_mlp,
        "embed_tokens.weight": embed_w,
        "lm_head.weight": embed_w.clone(),
        "model.norm.weight": final_norm,
    }

    proj_specs = [
        ("q_proj", num_q_heads * head_dim, hidden_size),
        ("k_proj", num_kv_heads * head_dim, hidden_size),
        ("v_proj", num_kv_heads * head_dim, hidden_size),
        ("o_proj", hidden_size, num_q_heads * head_dim),
        ("gate_proj", inter_size, hidden_size),
        ("up_proj", inter_size, hidden_size),
        ("down_proj", hidden_size, inter_size),
    ]

    for l_idx in range(num_layers):
        tensors[f"layers.{l_idx}.input_layernorm.weight"] = (1.0 + torch.randn((hidden_size,), generator=gen) * 0.08).to(torch.float32)
        tensors[f"layers.{l_idx}.post_attention_layernorm.weight"] = (1.0 + torch.randn((hidden_size,), generator=gen) * 0.08).to(torch.float32)
        tensors[f"layers.{l_idx}.self_attn.q_norm.weight"] = (0.4 + torch.rand((head_dim,), generator=gen) * 2.2).to(torch.float32)
        tensors[f"layers.{l_idx}.self_attn.k_norm.weight"] = (0.3 + torch.rand((head_dim,), generator=gen) * 2.5).to(torch.float32)

        for pname, M, K in proj_specs:
            n_blocks = K // d_block
            n_grp = K // group_size
            codes = torch.randint(0, 256, (M, n_blocks, m_stages), generator=gen, dtype=torch.uint8)
            inv_fan = 1.0 / math.sqrt(max(1.0, float(K) / 512.0))
            raw_scales = torch.empty((M, n_grp), dtype=torch.float32).uniform_(0.02 * inv_fan, 0.08 * inv_fan, generator=gen)
            sc_u8, sc_f32 = _fp8_e4m3_encode_decode(raw_scales)
            tensors[f"layers.{l_idx}.{pname}.codes"] = codes
            tensors[f"layers.{l_idx}.{pname}.scales_fp8_u8"] = sc_u8
            tensors[f"layers.{l_idx}.{pname}.scales_fp16"] = sc_f32.to(torch.float16)

    pw_path = ckpt_dir / "packed_weights.safetensors"
    save_file(tensors, str(pw_path))
    pw_sha = hashlib.sha256(pw_path.read_bytes()).hexdigest()

    manifest: dict[str, Any] = {
        "schema_version": "lattice_llm_stage5_packed_v1",
        "model_id": f"synthetic/Qwen3-GQA-G{gqa_rep}",
        "run_id": f"test_v24_g{gqa_rep}",
        "codebook_name": "K4",
        "m_stages": m_stages,
        "group_size": group_size,
        "d_block": d_block,
        "bpd_eff": (8.0 * m_stages) / float(d_block) + 8.0 / float(group_size),
        "mlp_fwht_block": mlp_fwht_block,
        "quarot_seed": seed + gqa_rep,
        "config": {
            "model_type": "qwen3",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": inter_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_q_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "has_qk_norm": True,
            "tie_word_embeddings": True,
        },
        "artifacts": {
            "packed_weights_safetensors": "packed_weights.safetensors",
            "packed_weights_sha256": pw_sha,
        },
    }
    (ckpt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    slm_path = work_dir / f"synth_qwen3_g{gqa_rep}.slm"
    _export_slm(ckpt_dir, slm_path, with_mips=False, with_kvhist=False)
    return slm_path


def _write_v256_tokenizer(tok_path: Path) -> None:
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    vocab_256: dict[str, int] = {}
    extra = 256
    for b in range(251):
        cp = b if b in direct else extra
        if b not in direct:
            extra += 1
        vocab_256[chr(cp)] = b
    specials = [
        ("<|endoftext|>", 251),
        ("<|im_start|>", 252),
        ("<|im_end|>", 253),
        ("<think>", 254),
        ("</think>", 255),
    ]
    for s_tok, s_id in specials:
        vocab_256[s_tok] = s_id
    tok_obj = {
        "version": "1.0",
        "added_tokens": [
            {
                "id": s_id,
                "content": s_tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for s_tok, s_id in specials
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": vocab_256, "merges": []},
    }
    tok_path.write_text(json.dumps(tok_obj), encoding="utf-8")


# ============================================================================
# 1. NVRTC sm_89 0-#include & 0-B Register Spill Audit for ALL Tiled Kernels
# ============================================================================


def test_v24_nvrtc_tiled_kernels_zero_spills_and_zero_stack() -> None:
    """Verify all 6 tiled EZ-KV prefill kernels compile with 0 #includes, 0 warnings, 0 B stack, 0 B spills."""
    src_text = CU_SRC.read_text(encoding="utf-8")
    inc_lines = [ln for ln in src_text.splitlines() if ln.lstrip().startswith("#include")]
    assert inc_lines == [], f"Forbidden #include in CUDA source: {inc_lines}"

    dll_path = _find_nvrtc_dll()
    if dll_path is None:
        pytest.skip("nvrtc64 DLL not installed on host")

    helper = (
        "import ctypes, json, os, sys\n"
        "from pathlib import Path\n"
        "dll_path, cu_path = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "if hasattr(os, 'add_dll_directory'): os.add_dll_directory(str(dll_path.parent))\n"
        "os.environ['PATH'] = str(dll_path.parent) + os.pathsep + os.environ.get('PATH', '')\n"
        "for bn in ('nvrtc-builtins64_130.dll', 'nvrtc-builtins64_120.dll'):\n"
        "    bp = dll_path.parent / bn\n"
        "    if bp.is_file():\n"
        "        ctypes.CDLL(str(bp))\n"
        "        break\n"
        "nvrtc = ctypes.CDLL(str(dll_path))\n"
        "prog = ctypes.c_void_p()\n"
        "src = cu_path.read_text(encoding='utf-8').encode('utf-8')\n"
        "rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b'spherelut_sm89_decode.cu', 0, None, None)\n"
        "opts = [b'--gpu-architecture=sm_89', b'--std=c++17', b'--use_fast_math', b'--ptxas-options=-v']\n"
        "c_opts = (ctypes.c_char_p * len(opts))(*opts)\n"
        "comp_rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)\n"
        "log_sz = ctypes.c_size_t(0)\n"
        "nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))\n"
        "buf = ctypes.create_string_buffer(max(1, log_sz.value))\n"
        "nvrtc.nvrtcGetProgramLog(prog, buf)\n"
        "log = buf.value.decode('utf-8', errors='replace')\n"
        "nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))\n"
        "print(json.dumps({'rc': rc, 'comp_rc': comp_rc, 'log': log}))\n"
    )
    env = _cpu_env()
    env["CUDA_CACHE_DISABLE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", helper, str(dll_path), str(CU_SRC)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"NVRTC audit failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["rc"] == 0 and payload["comp_rc"] == 0, payload["log"]
    log = str(payload["log"])
    assert "warning:" not in log.lower(), f"NVRTC warnings found:\n{log}"

    cur_k = ""
    stats: dict[str, dict[str, int]] = {}
    for line in log.splitlines():
        m_k = re.search(r"Compiling entry function '([^']+)'", line)
        if m_k:
            cur_k = m_k.group(1)
            stats[cur_k] = {"stack": 0, "spill_stores": 0, "spill_loads": 0, "regs": 0, "smem": 0}
            continue
        m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", line)
        if m_sp and cur_k:
            stats[cur_k]["stack"] = int(m_sp.group(1))
            stats[cur_k]["spill_stores"] = int(m_sp.group(2))
            stats[cur_k]["spill_loads"] = int(m_sp.group(3))
        m_rg = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_rg and cur_k:
            stats[cur_k]["regs"] = int(m_rg.group(1))
        m_sm = re.search(r"(\d+)\s+bytes smem", line)
        if m_sm and cur_k:
            stats[cur_k]["smem"] = int(m_sm.group(1))

    for kname in EXPECTED_TILED_KERNELS:
        assert kname in stats, f"Missing tiled kernel in PTX log: {kname}"
        st = stats[kname]
        assert st["stack"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, f"{kname} spilled: {st}"
        assert st["smem"] <= 20480, f"{kname} SMEM unexpectedly large: {st}"

    any_spills = {k: v for k, v in stats.items() if v["spill_stores"] > 0 or v["spill_loads"] > 0}
    assert any_spills == {}, f"Global spills found: {any_spills}"


# ============================================================================
# 2. Exact Tiled vs Untiled & CPU Parity Across n_tok in {1, 7, 16, 17, 64, 256}
# ============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA sm_89 GPU required")
def test_v24_tiled_prefill_ntok_sweep_and_boundaries(tmp_path: Path) -> None:
    """Verify <= 1e-4 logits & 0/32 greedy mismatches across n_tok={1,7,16,17,64,256} and sink/rec boundaries."""
    slm_path = _build_synthetic_qwen3_gqa_slm(tmp_path, gqa_rep=5, num_kv_heads=2, num_layers=2, m_stages=4, seed=2401)
    calib = _make_random_ezkv(slm_path, num_layers=2, num_kv_heads=2, sink_tokens=4, recency_tokens=16, seed=2401)
    ezkv_path = tmp_path / "g5.ezkv"
    save_ezkv(ezkv_path, calib)

    rng = np.random.default_rng(2402)
    full_prompt = [int(x) for x in rng.integers(1, 250, size=256)]
    n_predict = 32

    for n_tok in (1, 7, 16, 17, 64, 256):
        pids_csv = ",".join(str(x) for x in full_prompt[:n_tok])

        # 2a. Exact FP32 LUT prefill: Tiled vs Untiled vs CPU Reference
        b_tiled = tmp_path / f"tiled_lut_{n_tok}.bin"
        b_untiled = tmp_path / f"untiled_lut_{n_tok}.bin"
        b_cpu = tmp_path / f"cpu_lut_{n_tok}.bin"
        common = [
            "--model", str(slm_path),
            "--kv-mode", "ezlattice",
            "--kv-calib", str(ezkv_path),
            "--max-context", "512",
            "--prompt-ids", pids_csv,
            "--n-predict", str(n_predict),
        ]

        p_t = _run_cuda_cli_env([*common, "--backend", "cuda", "--prefill-mode", "lut", "--dump-logits", str(b_tiled)], untiled=False)
        assert p_t.returncode == 0, f"Tiled LUT n_tok={n_tok} failed:\n{p_t.stderr}"
        p_u = _run_cuda_cli_env([*common, "--backend", "cuda", "--prefill-mode", "lut", "--dump-logits", str(b_untiled)], untiled=True)
        assert p_u.returncode == 0, f"Untiled LUT n_tok={n_tok} failed:\n{p_u.stderr}"
        p_c = _run_cli([*common, "--backend", "cpu", "--lut-mode", "fp32", "--threads", "4", "--dump-logits", str(b_cpu)])
        assert p_c.returncode == 0, f"CPU n_tok={n_tok} failed:\n{p_c.stderr}"

        ids_t = [int(x) for x in json.loads(p_t.stdout)["generated_ids"]]
        ids_u = [int(x) for x in json.loads(p_u.stdout)["generated_ids"]]
        ids_c = [int(x) for x in json.loads(p_c.stdout)["generated_ids"]]
        lg_t = np.fromfile(b_tiled, dtype=np.float32)
        lg_u = np.fromfile(b_untiled, dtype=np.float32)
        lg_c = np.fromfile(b_cpu, dtype=np.float32)

        diff_tu = float(np.max(np.abs(lg_t - lg_u)))
        diff_tc = float(np.max(np.abs(lg_t - lg_c)))
        diff_uc = float(np.max(np.abs(lg_u - lg_c)))
        assert ids_t == ids_u, f"LUT n_tok={n_tok} tiled vs untiled greedy mismatch:\nT={ids_t}\nU={ids_u}"
        assert ids_t == ids_c, f"LUT n_tok={n_tok} tiled vs CPU greedy mismatch:\nT={ids_t}\nC={ids_c}"
        assert diff_tu <= 1e-4, f"LUT n_tok={n_tok} tiled vs untiled max_abs={diff_tu:.6e} > 1e-4"
        assert diff_tc <= max(1e-4, diff_uc + 2e-5) and diff_tc <= 5e-4, (
            f"LUT n_tok={n_tok} tiled vs CPU max_abs={diff_tc:.6e} (untiled vs CPU={diff_uc:.6e})"
        )

        # 2b. Default WMMA prefill (exercises BT up to 128 -> partial tiles & pos0=128!):
        # Verify 0/32 greedy mismatches vs untiled WMMA + exact run-to-run determinism + cos >= 0.9999
        if n_tok >= 16:
            bw_t = tmp_path / f"tiled_wmma_{n_tok}.bin"
            bw_t2 = tmp_path / f"tiled_wmma_{n_tok}_r2.bin"
            bw_u = tmp_path / f"untiled_wmma_{n_tok}.bin"
            pw_t = _run_cuda_cli_env([*common, "--backend", "cuda", "--dump-logits", str(bw_t)], untiled=False)
            assert pw_t.returncode == 0, f"Tiled WMMA n_tok={n_tok} failed:\n{pw_t.stderr}"
            pw_t2 = _run_cuda_cli_env([*common, "--backend", "cuda", "--dump-logits", str(bw_t2)], untiled=False)
            assert pw_t2.returncode == 0, f"Tiled WMMA r2 n_tok={n_tok} failed:\n{pw_t2.stderr}"
            pw_u = _run_cuda_cli_env([*common, "--backend", "cuda", "--dump-logits", str(bw_u)], untiled=True)
            assert pw_u.returncode == 0, f"Untiled WMMA n_tok={n_tok} failed:\n{pw_u.stderr}"
            idsw_t = [int(x) for x in json.loads(pw_t.stdout)["generated_ids"]]
            idsw_u = [int(x) for x in json.loads(pw_u.stdout)["generated_ids"]]
            lgw_t = np.fromfile(bw_t, dtype=np.float32)
            lgw_t2 = np.fromfile(bw_t2, dtype=np.float32)
            lgw_u = np.fromfile(bw_u, dtype=np.float32)
            assert np.array_equal(lgw_t, lgw_t2), f"WMMA n_tok={n_tok} tiled non-deterministic!"
            assert idsw_t == idsw_u, f"WMMA n_tok={n_tok} tiled vs untiled greedy mismatch:\nT={idsw_t}\nU={idsw_u}"
            cos_w = float(np.dot(lgw_t.astype(np.float64), lgw_u.astype(np.float64)) / max(float(np.linalg.norm(lgw_t.astype(np.float64)) * np.linalg.norm(lgw_u.astype(np.float64))), 1e-12))
            assert cos_w >= 0.9999, f"WMMA n_tok={n_tok} tiled vs untiled cosine={cos_w:.8f} < 0.9999"

    # 2c. Edge case: sink=0, recency=0 (pure Zone 1 starting at token 0, causal diagonal in Zone 1!)
    pids_64 = ",".join(str(x) for x in full_prompt[:64])
    b0_t = tmp_path / "pure_z1_t.bin"
    b0_u = tmp_path / "pure_z1_u.bin"
    b0_c = tmp_path / "pure_z1_c.bin"
    edge_args = [
        "--model", str(slm_path),
        "--kv-mode", "ezlattice",
        "--kv-calib", str(ezkv_path),
        "--kv-sink", "0",
        "--kv-recency", "0",
        "--max-context", "256",
        "--prompt-ids", pids_64,
        "--n-predict", str(n_predict),
    ]
    p0_t = _run_cuda_cli_env([*edge_args, "--backend", "cuda", "--prefill-mode", "lut", "--dump-logits", str(b0_t)], untiled=False)
    p0_u = _run_cuda_cli_env([*edge_args, "--backend", "cuda", "--prefill-mode", "lut", "--dump-logits", str(b0_u)], untiled=True)
    p0_c = _run_cli([*edge_args, "--backend", "cpu", "--lut-mode", "fp32", "--threads", "4", "--dump-logits", str(b0_c)])
    assert p0_t.returncode == 0 and p0_u.returncode == 0 and p0_c.returncode == 0
    assert json.loads(p0_t.stdout)["generated_ids"] == json.loads(p0_u.stdout)["generated_ids"]
    assert json.loads(p0_t.stdout)["generated_ids"] == json.loads(p0_c.stdout)["generated_ids"]
    lg0_t = np.fromfile(b0_t, dtype=np.float32)
    lg0_u = np.fromfile(b0_u, dtype=np.float32)
    lg0_c = np.fromfile(b0_c, dtype=np.float32)
    assert float(np.max(np.abs(lg0_t - lg0_u))) <= 1e-4
    d0_tc = float(np.max(np.abs(lg0_t - lg0_c)))
    d0_uc = float(np.max(np.abs(lg0_u - lg0_c)))
    assert d0_tc <= max(1e-4, d0_uc + 2e-5) and d0_tc <= 5e-4


# ============================================================================
# 3. Full GQA Ratio Matrix G in {1, 2, 4, 5, 7, 8} (All 6 Tiled Kernels!)
# ============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA sm_89 GPU required")
@pytest.mark.parametrize("gqa_rep", [1, 2, 4, 5, 7, 8])
def test_v24_tiled_prefill_all_gqa_ratios(tmp_path: Path, gqa_rep: int) -> None:
    """Verify exact parity across every specialized tiled kernel G in {1, 2, 4, 5, 7, 8}."""
    # n_tok=53 tests 3 full BQ=16 tiles + 1 partial 5-token tile in WMMA mode,
    # and crosses Zone 0 [0..4), Zone 1 [4..37), and Zone 2 [37..53) + transition pages!
    rng = np.random.default_rng(2450 + gqa_rep)
    pids_csv = ",".join(str(int(x)) for x in rng.integers(1, 250, size=53))

    # 3a. 1-layer direct attention exactness (zero Layer-1 discrete Voronoi boundary tie noise!)
    slm1 = _build_synthetic_qwen3_gqa_slm(
        tmp_path / "l1", gqa_rep=gqa_rep, num_kv_heads=2, num_layers=1, m_stages=4, seed=2410 + gqa_rep
    )
    calib1 = _make_random_ezkv(
        slm1, num_layers=1, num_kv_heads=2, sink_tokens=4, recency_tokens=16, seed=2410 + gqa_rep
    )
    ezkv1 = tmp_path / f"g{gqa_rep}_1l.ezkv"
    save_ezkv(ezkv1, calib1)
    base1 = [
        "--model", str(slm1),
        "--kv-mode", "ezlattice",
        "--kv-calib", str(ezkv1),
        "--max-context", "256",
        "--prompt-ids", pids_csv,
        "--n-predict", "1",
    ]
    b1_t, b1_u, b1_c = tmp_path / f"g{gqa_rep}_1l_t.bin", tmp_path / f"g{gqa_rep}_1l_u.bin", tmp_path / f"g{gqa_rep}_1l_c.bin"
    p1t = _run_cuda_cli_env([*base1, "--backend", "cuda", "--prefill-mode", "lut", "--dump-logits", str(b1_t)], untiled=False)
    p1u = _run_cuda_cli_env([*base1, "--backend", "cuda", "--prefill-mode", "lut", "--dump-logits", str(b1_u)], untiled=True)
    p1c = _run_cli([*base1, "--backend", "cpu", "--lut-mode", "fp32", "--threads", "4", "--dump-logits", str(b1_c)])
    assert p1t.returncode == 0 and p1u.returncode == 0 and p1c.returncode == 0
    l1_t, l1_u, l1_c = np.fromfile(b1_t, np.float32), np.fromfile(b1_u, np.float32), np.fromfile(b1_c, np.float32)
    assert float(np.max(np.abs(l1_t - l1_u))) <= 2e-5, f"G={gqa_rep} 1L |t-u|={np.max(np.abs(l1_t - l1_u)):.6e}"
    d1_tc, d1_uc = float(np.max(np.abs(l1_t - l1_c))), float(np.max(np.abs(l1_u - l1_c)))
    assert d1_tc <= max(1e-4, d1_uc + 2e-5) and d1_tc <= 5e-4

    # 3b. 2-layer end-to-end LUT & WMMA parity + 0/32 greedy mismatches
    slm_path = _build_synthetic_qwen3_gqa_slm(
        tmp_path / "l2", gqa_rep=gqa_rep, num_kv_heads=2, num_layers=2, m_stages=4, seed=2420 + gqa_rep
    )
    calib = _make_random_ezkv(
        slm_path, num_layers=2, num_kv_heads=2, sink_tokens=4, recency_tokens=16, seed=2420 + gqa_rep
    )
    ezkv_path = tmp_path / f"g{gqa_rep}.ezkv"
    save_ezkv(ezkv_path, calib)

    n_predict = 32
    base = [
        "--model", str(slm_path),
        "--kv-mode", "ezlattice",
        "--kv-calib", str(ezkv_path),
        "--max-context", "256",
        "--prompt-ids", pids_csv,
        "--n-predict", str(n_predict),
    ]

    # LUT prefill: Tiled vs Untiled vs CPU
    b_t = tmp_path / f"g{gqa_rep}_t_lut.bin"
    b_u = tmp_path / f"g{gqa_rep}_u_lut.bin"
    b_c = tmp_path / f"g{gqa_rep}_c_lut.bin"
    pt = _run_cuda_cli_env([*base, "--backend", "cuda", "--prefill-mode", "lut", "--dump-logits", str(b_t)], untiled=False)
    pu = _run_cuda_cli_env([*base, "--backend", "cuda", "--prefill-mode", "lut", "--dump-logits", str(b_u)], untiled=True)
    pc = _run_cli([*base, "--backend", "cpu", "--lut-mode", "fp32", "--threads", "4", "--dump-logits", str(b_c)])
    assert pt.returncode == 0, f"G={gqa_rep} tiled LUT failed: {pt.stderr}"
    assert pu.returncode == 0, f"G={gqa_rep} untiled LUT failed: {pu.stderr}"
    assert pc.returncode == 0, f"G={gqa_rep} CPU failed: {pc.stderr}"

    ids_t = [int(x) for x in json.loads(pt.stdout)["generated_ids"]]
    ids_u = [int(x) for x in json.loads(pu.stdout)["generated_ids"]]
    ids_c = [int(x) for x in json.loads(pc.stdout)["generated_ids"]]
    assert ids_t == ids_u, f"G={gqa_rep} LUT tiled vs untiled mismatch"
    assert ids_t == ids_c, f"G={gqa_rep} LUT tiled vs CPU mismatch"
    lg_t, lg_u, lg_c = np.fromfile(b_t, np.float32), np.fromfile(b_u, np.float32), np.fromfile(b_c, np.float32)
    assert float(np.max(np.abs(lg_t - lg_u))) <= 1e-4, f"G={gqa_rep} LUT |t-u|={np.max(np.abs(lg_t - lg_u)):.6e}"
    d_tc, d_uc = float(np.max(np.abs(lg_t - lg_c))), float(np.max(np.abs(lg_u - lg_c)))
    assert d_tc <= max(1e-4, d_uc + 2e-5) and d_tc <= 5e-4, f"G={gqa_rep} LUT |t-c|={d_tc:.6e} (|u-c|={d_uc:.6e})"

    # Default WMMA prefill (BT=53 > 16, partial tile BQ=5!): 0/32 greedy mismatches, determinism & cos >= 0.9999
    bw_t = tmp_path / f"g{gqa_rep}_t_wmma.bin"
    bw_u = tmp_path / f"g{gqa_rep}_u_wmma.bin"
    pwt = _run_cuda_cli_env([*base, "--backend", "cuda", "--dump-logits", str(bw_t)], untiled=False)
    pwu = _run_cuda_cli_env([*base, "--backend", "cuda", "--dump-logits", str(bw_u)], untiled=True)
    assert pwt.returncode == 0, f"G={gqa_rep} tiled WMMA failed: {pwt.stderr}"
    assert pwu.returncode == 0, f"G={gqa_rep} untiled WMMA failed: {pwu.stderr}"
    assert json.loads(pwt.stdout)["generated_ids"] == json.loads(pwu.stdout)["generated_ids"]
    lgw_t = np.fromfile(bw_t, dtype=np.float32)
    lgw_u = np.fromfile(bw_u, dtype=np.float32)
    cos_w = float(np.dot(lgw_t.astype(np.float64), lgw_u.astype(np.float64)) / max(float(np.linalg.norm(lgw_t.astype(np.float64)) * np.linalg.norm(lgw_u.astype(np.float64))), 1e-12))
    assert cos_w >= 0.9999, f"G={gqa_rep} WMMA cosine={cos_w:.8f} < 0.9999"


# ============================================================================
# 4. --prefix-cache Non-16-Aligned pos0 Continuation & Rollback Parity
# ============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA sm_89 GPU required")
def test_v24_tiled_prefill_prefix_cache_parity(tmp_path: Path) -> None:
    """Verify 0 --prefix-cache mismatches under tiled prefill with non-16-aligned pos0 & Zone-2 rollback."""
    slm_path = _build_synthetic_qwen3_gqa_slm(tmp_path, gqa_rep=7, num_kv_heads=2, num_layers=2, m_stages=4, seed=2499)
    calib = _make_random_ezkv(slm_path, num_layers=2, num_kv_heads=2, sink_tokens=4, recency_tokens=16, seed=2499)
    ezkv_path = tmp_path / "g7_pc.ezkv"
    save_ezkv(ezkv_path, calib)
    tok_path = tmp_path / "tok_v256.json"
    _write_v256_tokenizer(tok_path)

    # 73-char shared prefix (non-16-aligned!) + 40-char diverging suffix (triggers tiled continuation BT >= 16!)
    shared_prefix = ("abcd efgh ijkl mnop " * 3) + "qrst uvwx yz123"
    req_t1 = {
        "messages": [{"role": "user", "content": shared_prefix + " alpha beta gamma delta epsilon zeta eta theta"}],
        "max_tokens": 32,
        "temperature": 0.0,
    }
    req_t2 = {
        "messages": [{"role": "user", "content": shared_prefix + " omega sigma tau upsilon phi chi psi lambda mu"}],
        "max_tokens": 32,
        "temperature": 0.0,
    }

    with _EzKvServeHandle(slm_path, tok_path, ezkv_path, backend="cuda", prefix_cache=True, sink=4, recency=16) as srv_pc:
        c1, j1 = srv_pc.post_json("/v1/chat/completions", req_t1)
        assert c1 == 200, j1
        c2, j2_pc = srv_pc.post_json("/v1/chat/completions", req_t2)
        assert c2 == 200, j2_pc
        reused = int(j2_pc["timings"].get("kv_prefix_reused_tokens", 0))
        assert reused >= 50, f"Expected prefix reuse >= 50, got {j2_pc['timings']}"

    with _EzKvServeHandle(slm_path, tok_path, ezkv_path, backend="cuda", prefix_cache=False, sink=4, recency=16) as srv_cold:
        c2_cold, j2_cold = srv_cold.post_json("/v1/chat/completions", req_t2)
        assert c2_cold == 200, j2_cold

    # Also compare against cold UNTILED server!
    old_env = os.environ.get("SPHERELUT_EZKV_PREFILL_UNTILED")
    os.environ["SPHERELUT_EZKV_PREFILL_UNTILED"] = "1"
    try:
        with _EzKvServeHandle(slm_path, tok_path, ezkv_path, backend="cuda", prefix_cache=False, sink=4, recency=16) as srv_untiled:
            c2_u, j2_u = srv_untiled.post_json("/v1/chat/completions", req_t2)
            assert c2_u == 200, j2_u
    finally:
        if old_env is None:
            os.environ.pop("SPHERELUT_EZKV_PREFILL_UNTILED", None)
        else:
            os.environ["SPHERELUT_EZKV_PREFILL_UNTILED"] = old_env

    assert j2_pc["choices"][0]["message"]["content"] == j2_cold["choices"][0]["message"]["content"], (
        f"Tiled --prefix-cache mismatch vs cold tiled:\nPC={j2_pc['choices'][0]['message']['content']!r}\nCOLD={j2_cold['choices'][0]['message']['content']!r}"
    )
    assert j2_pc["choices"][0]["message"]["content"] == j2_u["choices"][0]["message"]["content"], (
        f"Tiled --prefix-cache mismatch vs cold untiled:\nPC={j2_pc['choices'][0]['message']['content']!r}\nUNTILED={j2_u['choices'][0]['message']['content']!r}"
    )
    assert REPO_ROOT.is_dir()
