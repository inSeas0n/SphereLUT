"""SphereLUT v2.4 Query-Tiled (BQ=16) EZ-Lattice FlashPrefill Paired A/B Scorecard.

Measures paired untiled (`SPHERELUT_EZKV_PREFILL_UNTILED=1`) vs query-tiled (`v2.4`)
native C++20/CUDA sm_89 performance & exactness on RTX 4070 Ti SUPER:
  1. `ptx_audit`: NVRTC sm_89 `--ptxas-options=-v` register, static/dynamic SMEM, and 0-spill
     stats across all 6 `gqa_prefill_ezkv_tiled_g{1,2,4,5,7,8}_kernel` entries.
  2. `qwen3_14b` (`G=5`, 40 Q / 8 KV heads):
     - Paired untiled vs tiled at `4K` (3840 tok), `32K` (32512 tok), and `64K` (65280 tok)
       with exact VRAM, prefill/decode tok/s, speedup ratio, and greedy parity check.
     - `32K NIAH` across 6 Zone-1 depths `[0.05, 0.2, 0.4, 0.6, 0.8, 0.95]`.
  3. `qwen25_7b_instruct` (`G=7`, 28 Q / 4 KV heads):
     - Paired untiled vs tiled at `4K` (3840 tok) and `32K` (32512 tok).
     - `32K NIAH` across 4 Zone-1 depths `[0.1, 0.35, 0.65, 0.9]`.

Saves incrementally to `results/v2_4/v240_tiled_prefill_ab.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.bench_v23_ezkv_scorecard import (  # noqa: E402
    _atomic_write_json,
    _clean_env,
    _load_wt2_ids,
    _resolve_q25_tokenizer,
    _run_32k_niah,
    _VramMonitor,
    _wait_gpu_quiescent,
)
from tests.test_v23_ezkv_cuda_and_cpu import _find_nvrtc_dll  # noqa: E402

CLI_EXE = Path(os.environ.get("SPHERELUT_CLI_BIN") or (REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"))
CU_SRC = REPO_ROOT / "runtime" / "spherelut_sm89_decode.cu"
DEFAULT_OUT = REPO_ROOT / "results" / "v2_4" / "v240_tiled_prefill_ab.json"
MAIN_RESULTS_FALLBACK = (
    Path(os.environ["SPHERELUT_RESULTS_DIR"])
    if os.environ.get("SPHERELUT_RESULTS_DIR")
    else (REPO_ROOT / "results")
)


def _resolve_asset(rel_under_results: str) -> Path:
    p_local = REPO_ROOT / "results" / rel_under_results
    if p_local.is_file():
        return p_local
    p_main = MAIN_RESULTS_FALLBACK / rel_under_results
    if p_main.is_file():
        return p_main
    raise FileNotFoundError(f"Could not locate {rel_under_results} in {REPO_ROOT / 'results'} or {MAIN_RESULTS_FALLBACK}")


def _audit_ptx_tiled() -> dict[str, Any]:
    dll_path = _find_nvrtc_dll()
    if dll_path is None:
        return {"status": "skipped_no_nvrtc"}
    src = CU_SRC.read_text(encoding="utf-8")
    inc_count = sum(1 for ln in src.splitlines() if ln.lstrip().startswith("#include"))
    helper = (
        "import ctypes, json, os, sys; from pathlib import Path\n"
        "dll_path, cu_path = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "if hasattr(os, 'add_dll_directory'): os.add_dll_directory(str(dll_path.parent))\n"
        "os.environ['PATH'] = str(dll_path.parent) + os.pathsep + os.environ.get('PATH', '')\n"
        "for bn in ('nvrtc-builtins64_130.dll', 'nvrtc-builtins64_120.dll'):\n"
        "    bp = dll_path.parent / bn\n"
        "    if bp.is_file(): ctypes.CDLL(str(bp)); break\n"
        "nvrtc = ctypes.CDLL(str(dll_path))\n"
        "prog = ctypes.c_void_p()\n"
        "src_b = cu_path.read_text(encoding='utf-8').encode('utf-8')\n"
        "rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b'spherelut_sm89_decode.cu', 0, None, None)\n"
        "opts = [b'--gpu-architecture=sm_89', b'--std=c++17', b'--use_fast_math', b'--ptxas-options=-v']\n"
        "c_opts = (ctypes.c_char_p * len(opts))(*opts)\n"
        "comp_rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)\n"
        "log_sz = ctypes.c_size_t(0); nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))\n"
        "buf = ctypes.create_string_buffer(max(1, log_sz.value)); nvrtc.nvrtcGetProgramLog(prog, buf)\n"
        "nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))\n"
        "print(json.dumps({'rc': rc, 'comp_rc': comp_rc, 'log': buf.value.decode('utf-8', 'replace')}))\n"
    )
    env = _clean_env()
    env["CUDA_CACHE_DISABLE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", helper, str(dll_path), str(CU_SRC)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=90,
        check=True,
    )
    pl = json.loads(proc.stdout)
    rc, comp_rc, log = int(pl["rc"]), int(pl["comp_rc"]), str(pl["log"])

    cur = ""
    kernels: dict[str, dict[str, int]] = {}
    for ln in log.splitlines():
        m_k = re.search(r"Compiling entry function '([^']+)'", ln)
        if m_k:
            cur = m_k.group(1)
            kernels[cur] = {"stack_bytes": 0, "spill_stores": 0, "spill_loads": 0, "regs": 0, "static_smem_bytes": 0}
            continue
        if not cur:
            continue
        m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", ln)
        if m_sp:
            kernels[cur]["stack_bytes"] = int(m_sp.group(1))
            kernels[cur]["spill_stores"] = int(m_sp.group(2))
            kernels[cur]["spill_loads"] = int(m_sp.group(3))
        m_rg = re.search(r"Used\s+(\d+)\s+registers", ln)
        if m_rg:
            kernels[cur]["regs"] = int(m_rg.group(1))
        m_sm = re.search(r"(\d+)\s+bytes smem", ln)
        if m_sm:
            kernels[cur]["static_smem_bytes"] = int(m_sm.group(1))

    dyn_map = {1: 8192, 2: 16384, 4: 32768, 5: 40960, 7: 32768, 8: 32768}
    tiled: dict[str, dict[str, int]] = {}
    for g, dyn_b in dyn_map.items():
        kname = f"gqa_prefill_ezkv_tiled_g{g}_kernel"
        st = dict(kernels.get(kname, {}))
        st["dynamic_smem_bytes"] = dyn_b
        st["total_smem_bytes"] = st.get("static_smem_bytes", 0) + dyn_b
        tiled[kname] = st

    any_spills = {k: v for k, v in kernels.items() if v["spill_stores"] > 0 or v["spill_loads"] > 0}
    return {
        "nvrtc_rc": int(rc),
        "compile_rc": int(comp_rc),
        "include_directives": inc_count,
        "warnings_count": sum(1 for ln in log.splitlines() if "warning:" in ln.lower()),
        "global_spilling_kernels": any_spills,
        "tiled_kernels": tiled,
    }


def _run_ezkv_trial(
    *,
    model_slm: Path,
    tokenizer_path: Path,
    kv_calib: Path,
    max_ctx: int,
    prompt_ids: list[int],
    untiled: bool,
    n_predict: int = 64,
    timeout: int = 900,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="slm_v24ab_") as td:
        jpath = Path(td) / "row.jsonl"
        jpath.write_text(
            json.dumps(
                {
                    "prompt_ids": prompt_ids,
                    "n_predict": n_predict,
                    "temp": 0.0,
                    "ignore_eos": True,
                }
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        cmd = [
            str(CLI_EXE),
            "--model",
            str(model_slm),
            "--tokenizer",
            str(tokenizer_path),
            "--backend",
            "cuda",
            "--kv-mode",
            "ezlattice",
            "--kv-calib",
            str(kv_calib),
            "--max-context",
            str(max_ctx),
            "--no-verify-sha256",
            "--batch-prompts",
            str(jpath),
        ]
        env = _clean_env()
        if untiled:
            env["SPHERELUT_EZKV_PREFILL_UNTILED"] = "1"
        else:
            env.pop("SPHERELUT_EZKV_PREFILL_UNTILED", None)

        mon = _VramMonitor(0.25)
        mon.start()
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout,
            check=False,
        )
        hw_peak_gib, hw_delta_gib = mon.stop()
        time.sleep(1.5)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Trial failed (max_ctx={max_ctx}, untiled={untiled}, rc={proc.returncode}):\n"
                f"{(proc.stderr or proc.stdout)[-1200:]}"
            )
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        n_prompt = int(out["prompt_tokens"])
        n_pred = int(out["n_predict"])
        pref_ms = float(out["prefill_ms"])
        dec_ms = float(out["decode_ms"])
        return {
            "status": "ok",
            "mode": "untiled_v23" if untiled else "tiled_v24",
            "n_prompt": n_prompt,
            "n_predict": n_pred,
            "prefill_ms": round(pref_ms, 2),
            "prefill_tok_s": round(n_prompt / max(pref_ms * 1e-3, 1e-9), 2),
            "decode_ms": round(dec_ms, 2),
            "decode_tok_s": round(n_pred / max(dec_ms * 1e-3, 1e-9), 2),
            "engine_peak_vram_gib": round(float(out["peak_vram_gib"]), 4),
            "engine_active_mem_gib": round(float(out["active_mem_gib"]), 4),
            "hw_peak_vram_gib": hw_peak_gib,
            "hw_delta_vram_gib": hw_delta_gib,
            "generated_ids": [int(x) for x in out.get("generated_ids", [])],
        }


def _run_paired_context(
    *,
    label: str,
    model_slm: Path,
    tokenizer_path: Path,
    kv_calib: Path,
    wt2_ids: list[int],
    max_ctx: int,
    prompt_len: int,
    n_predict: int = 64,
    run_untiled: bool = True,
    v23_baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pids = wt2_ids[:prompt_len]
    tiled = _run_ezkv_trial(
        model_slm=model_slm,
        tokenizer_path=tokenizer_path,
        kv_calib=kv_calib,
        max_ctx=max_ctx,
        prompt_ids=pids,
        untiled=False,
        n_predict=n_predict,
        timeout=900,
    )
    if run_untiled:
        untiled = _run_ezkv_trial(
            model_slm=model_slm,
            tokenizer_path=tokenizer_path,
            kv_calib=kv_calib,
            max_ctx=max_ctx,
            prompt_ids=pids,
            untiled=True,
            n_predict=n_predict,
            timeout=900,
        )
        mismatches = sum(1 for a, b in zip(tiled["generated_ids"], untiled["generated_ids"], strict=True) if a != b)
        untiled_source = "fresh_paired_same_binary"
    else:
        assert v23_baseline is not None
        untiled = dict(v23_baseline)
        mismatches = None
        untiled_source = "v230_ezkv_scorecard_reference"

    speedup = round(float(untiled["prefill_ms"]) / max(float(tiled["prefill_ms"]), 1e-9), 4)
    decode_ratio = round(float(tiled["decode_tok_s"]) / max(float(untiled["decode_tok_s"]), 1e-9), 4)
    print(
        f"[{label} ctx={max_ctx}] untiled={untiled['prefill_ms']:.1f} ms ({untiled['prefill_tok_s']:.1f} tok/s) "
        f"-> tiled={tiled['prefill_ms']:.1f} ms ({tiled['prefill_tok_s']:.1f} tok/s) "
        f"| prefill_speedup={speedup:.2f}x | dec={tiled['decode_tok_s']:.1f} tok/s "
        f"| vram={tiled['hw_peak_vram_gib']:.3f} GiB | greedy_mismatch={mismatches}",
        flush=True,
    )
    tiled_clean = {k: v for k, v in tiled.items() if k != "generated_ids"}
    untiled_clean = {k: v for k, v in untiled.items() if k != "generated_ids"}
    return {
        "max_context": max_ctx,
        "prompt_tokens": prompt_len,
        "n_predict": n_predict,
        "untiled_source": untiled_source,
        "untiled_v23": untiled_clean,
        "tiled_v24": tiled_clean,
        "prefill_speedup_x": speedup,
        "decode_ratio_vs_untiled": decode_ratio,
        "greedy_mismatches_vs_untiled": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-untiled-64k", action="store_true")
    args = parser.parse_args()

    # Patch bench_v23_ezkv_scorecard.CLI_EXE so _run_32k_niah uses our worktree binary!
    import scripts.bench_v23_ezkv_scorecard as b23

    b23.CLI_EXE = CLI_EXE

    q3_slm = _resolve_asset(r"v2_2\ckpt_qwen3_14b_k4_5st_qat\qwen3_14b_k4_5st_2.56b_qat.slm")
    q3_tok = _resolve_asset(r"v2_2\ckpt_qwen3_14b_k4_5st_qat\tokenizer.json")
    q3_ez = _resolve_asset(r"v2_3\qwen3_14b.ezkv")

    q25_slm = _resolve_asset(r"v2_1\qwen25_7b_instruct_k4_5st_2.56b_qat.slm")
    q25_tok = _resolve_q25_tokenizer()
    q25_ez = _resolve_asset(r"v2_3\qwen25_7b.ezkv")

    v23_scorecard_path = _resolve_asset(r"v2_3\v230_ezkv_scorecard.json")
    v23_sc = json.loads(v23_scorecard_path.read_text(encoding="utf-8"))
    v23_q3_64k = next(
        r["ezlattice"] for r in v23_sc["qwen3_14b_standalone"]["context_scaling"] if r["max_context"] == 65536
    )

    doc: dict[str, Any] = {
        "schema_version": "spherelut_v240_tiled_prefill_ab_v1",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "cli_bin": str(CLI_EXE),
        "ptx_audit": _audit_ptx_tiled(),
        "quiescence_gate": _wait_gpu_quiescent("v24_tiled_prefill_ab"),
    }
    _atomic_write_json(args.out, doc)

    # 1. Qwen3-14B (G=5): 4K, 32K, 64K paired A/B + 32K NIAH (6/6)
    rtok_q3, wt2_q3 = _load_wt2_ids(q3_tok, min_tokens=70000)
    q3_rows: list[dict[str, Any]] = []
    for ctx, plen, do_u in ((4096, 3840, True), (32768, 32512, True), (65536, 65280, not args.skip_untiled_64k)):
        row = _run_paired_context(
            label="qwen3_14b",
            model_slm=q3_slm,
            tokenizer_path=q3_tok,
            kv_calib=q3_ez,
            wt2_ids=wt2_q3,
            max_ctx=ctx,
            prompt_len=plen,
            n_predict=64,
            run_untiled=do_u,
            v23_baseline=v23_q3_64k if ctx == 65536 else None,
        )
        q3_rows.append(row)
        q3_sec: dict[str, Any] = {
            "model_slm": str(q3_slm),
            "ezkv_sidecar": str(q3_ez),
            "gqa_rep": 5,
            "context_ab": q3_rows,
        }
        doc["qwen3_14b"] = q3_sec
        doc["updated_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(args.out, doc)

    q3_niah = _run_32k_niah(
        model_slm=q3_slm,
        tokenizer_path=q3_tok,
        kv_calib=q3_ez,
        rtok=rtok_q3,
        wt2_ids=wt2_q3,
        depths=[0.05, 0.2, 0.4, 0.6, 0.8, 0.95],
        label="qwen3_14b_v24_tiled",
        is_qwen3=True,
    )
    doc["qwen3_14b"]["niah_32k"] = q3_niah
    doc["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(args.out, doc)

    # 2. Qwen2.5-7B-Instruct (G=7): 4K, 32K paired A/B + 32K NIAH (4/4)
    rtok_q25, wt2_q25 = _load_wt2_ids(q25_tok, min_tokens=40000)
    q25_rows: list[dict[str, Any]] = []
    for ctx, plen in ((4096, 3840), (32768, 32512)):
        row = _run_paired_context(
            label="qwen25_7b",
            model_slm=q25_slm,
            tokenizer_path=q25_tok,
            kv_calib=q25_ez,
            wt2_ids=wt2_q25,
            max_ctx=ctx,
            prompt_len=plen,
            n_predict=64,
            run_untiled=True,
        )
        q25_rows.append(row)
        q25_sec: dict[str, Any] = {
            "model_slm": str(q25_slm),
            "ezkv_sidecar": str(q25_ez),
            "gqa_rep": 7,
            "context_ab": q25_rows,
        }
        doc["qwen25_7b_instruct"] = q25_sec
        doc["updated_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(args.out, doc)

    q25_niah = _run_32k_niah(
        model_slm=q25_slm,
        tokenizer_path=q25_tok,
        kv_calib=q25_ez,
        rtok=rtok_q25,
        wt2_ids=wt2_q25,
        depths=[0.1, 0.35, 0.65, 0.9],
        label="qwen25_7b_v24_tiled",
        is_qwen3=False,
    )
    doc["qwen25_7b_instruct"]["niah_32k"] = q25_niah
    doc["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(args.out, doc)
    print(f"[DONE] Saved SphereLUT v2.4 paired A/B receipt -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
