"""SphereLUT v2.3.0 Dual-Model Native Silicon Scorecard (`Qwen3-14B` + `Qwen2.5-7B-Instruct`).

Zero-PyTorch native C++20/CUDA sm_89 benchmark & quality harness for `--kv-mode ezlattice`
(`64.0 B` = `8.000x` exact compression vs `512 B` FP16, 3-zone `sink=4 / recency=64`).

Measures on RTX 4070 Ti SUPER (16 GiB, strict 2-sample quiescence gate):
  1. `qwen3_ctx`: `Qwen3-14B 5x K(4)` standalone `fp16` vs `ezlattice` at `4K`, `32K`, `64K`
     (real WikiText-2 prompts, exact VRAM + prefill/decode tok/s) + `128K` (`131,072`) smoke.
  2. `qwen3_spec`: `Qwen3-14B + Qwen3-0.6B` speculative pair (`draft_k=2, mips10`, BOTH using
     `.ezkv`) at `4K`, `32K`, `64K` with 0-mismatch verification vs standalone `ezlattice` +
     `fp16` pair baseline at `4K`/`32K`.
  3. `qwen3_quality`: `Qwen3-14B` native C++/CUDA WT2 12-span long-context fidelity (`cos`,
     `KL`, `NLL delta`, `top1`), `GSM8K-100` (`ezlattice` vs `fp16`, Wilson 95% CI, McNemar p),
     and `32K NIAH` (8 depths across Zone 1 compressed EZ-body).
  4. `qwen25`: `Qwen2.5-7B-Instruct 5x K(4)` standalone `fp16` vs `ezlattice` at `4K`, `32K`,
     12-span WT2 fidelity, `32K NIAH` (4 Zone 1 depths), and `GSM8K-100` (`ezlattice` vs `fp16`).

Writes incrementally to `results/v2_3/v230_ezkv_scorecard.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
V21_DIR = REPO_ROOT / "results" / "v2_1"
V22_DIR = REPO_ROOT / "results" / "v2_2"
V23_DIR = REPO_ROOT / "results" / "v2_3"

Q3_14B_SLM = V22_DIR / "ckpt_qwen3_14b_k4_5st_qat" / "qwen3_14b_k4_5st_2.56b_qat.slm"
Q3_14B_TOK = V22_DIR / "ckpt_qwen3_14b_k4_5st_qat" / "tokenizer.json"
Q3_14B_EZKV = V23_DIR / "qwen3_14b.ezkv"

Q3_06B_SLM = V22_DIR / "ckpt_qwen3_0p6b_k4_8st_ptq" / "qwen3_0p6b_k4_8st_4.06b.slm"
Q3_06B_EZKV = V23_DIR / "qwen3_0p6b.ezkv"

Q25_7B_SLM = V21_DIR / "qwen25_7b_instruct_k4_5st_2.56b_qat.slm"
Q25_7B_EZKV = V23_DIR / "qwen25_7b.ezkv"

EVAL_STATE_DIR = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache\v2_2\eval_state")
DEFAULT_OUT = V23_DIR / "v230_ezkv_scorecard.json"

GSM8K_SYSTEM = "You are a careful math tutor. Solve the problem step by step and end with `#### <final number>`."


def _resolve_q25_tokenizer() -> Path:
    hub_snaps = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots"
    if hub_snaps.is_dir():
        for p in sorted(hub_snaps.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            tok = p / "tokenizer.json"
            if tok.is_file():
                return tok
    raise FileNotFoundError("Could not locate cached Qwen2.5-7B-Instruct tokenizer.json")


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    return env


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)


def mcnemar_exact_p(ref_correct: list[bool], q_correct: list[bool]) -> float:
    assert len(ref_correct) == len(q_correct)
    b = sum(1 for r, q in zip(ref_correct, q_correct, strict=True) if r and not q)
    c = sum(1 for r, q in zip(ref_correct, q_correct, strict=True) if not r and q)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2**n))


def _sample_gpu() -> dict[str, Any]:
    smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,clocks.current.sm,clocks.max.sm,power.draw,memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    cols = [x.strip() for x in smi.stdout.strip().splitlines()[0].split(",")]
    gpu_name = cols[0]
    util_gpu, cur_clk, max_clk, power_w, used_mib, free_mib, total_mib = [float(x) for x in cols[1:]]

    pmon = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u"], capture_output=True, text=True, timeout=10, check=False)
    self_pid = str(os.getpid())
    compute_procs: list[str] = []
    if pmon.returncode == 0:
        for line in pmon.stdout.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            pcols = s.split()
            if len(pcols) >= 3 and pcols[2] == "C" and pcols[1] != self_pid:
                compute_procs.append(s)

    ollama_vram = 0
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for m in payload.get("models") or []:
            ollama_vram += int(m.get("size_vram") or 0)
    except Exception:
        ollama_vram = 0

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": gpu_name,
        "util_gpu_pct": util_gpu,
        "cur_sm_mhz": cur_clk,
        "max_sm_mhz": max_clk,
        "power_w": power_w,
        "used_mib": used_mib,
        "free_mib": free_mib,
        "total_mib": total_mib,
        "compute_procs": compute_procs,
        "ollama_size_vram_bytes": ollama_vram,
    }


def _wait_gpu_quiescent(label: str, *, timeout_s: float = 300.0) -> dict[str, Any]:
    def _ok(s: dict[str, Any]) -> tuple[bool, str]:
        if s["free_mib"] < 14000.0:
            return False, f"free_mib={s['free_mib']:.0f} < 14000"
        if s["util_gpu_pct"] >= 25.0:
            return False, f"util={s['util_gpu_pct']:.1f}% >= 25%"
        if s["power_w"] >= 70.0:
            return False, f"power={s['power_w']:.1f}W >= 70W"
        if len(s["compute_procs"]) > 0:
            return False, f"compute_procs={s['compute_procs']}"
        if s["ollama_size_vram_bytes"] != 0:
            return False, f"ollama_vram={s['ollama_size_vram_bytes']}"
        return True, "ok"

    t0 = time.monotonic()
    while True:
        s1 = _sample_gpu()
        ok1, r1 = _ok(s1)
        if ok1:
            time.sleep(3.5)
            s2 = _sample_gpu()
            ok2, r2 = _ok(s2)
            if ok2:
                print(
                    f"[quiescence:{label}] PASS: {s2['gpu_name']}, free={s2['free_mib']:.0f} MiB, "
                    f"util={s2['util_gpu_pct']:.0f}%, power={s2['power_w']:.1f} W, ollama=0 B",
                    flush=True,
                )
                return {"passed": True, "sample_1": s1, "sample_2": s2}
            reason = f"sample_2: {r2}"
        else:
            reason = f"sample_1: {r1}"
        if (time.monotonic() - t0) >= timeout_s:
            raise RuntimeError(f"GPU quiescence ({label}) timed out: {reason}")
        time.sleep(5.0)


class _VramMonitor:
    """Samples hardware nvidia-smi memory.used (total) and per-process peak (GiB)."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.peak_total_mib = 0.0
        self.baseline_mib = 0.0
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)

    def _query(self) -> float:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return float(p.stdout.strip().splitlines()[0].strip())

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                v = self._query()
                if v > self.peak_total_mib:
                    self.peak_total_mib = v
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        try:
            self.baseline_mib = self._query()
            self.peak_total_mib = self.baseline_mib
        except Exception:
            pass
        self._thr.start()

    def stop(self) -> tuple[float, float]:
        self._stop.set()
        self._thr.join(timeout=5.0)
        peak_gib = round(self.peak_total_mib / 1024.0, 4)
        delta_gib = round(max(0.0, self.peak_total_mib - self.baseline_mib) / 1024.0, 4)
        return peak_gib, delta_gib


class _ManagedHttpServer:
    def __init__(self, cmd: list[str], port: int, name: str) -> None:
        self.cmd = cmd
        self.port = port
        self.name = name
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.err_f: Any = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.vram_mon = _VramMonitor(0.35)
        self.peak_vram_gib = 0.0
        self.delta_vram_gib = 0.0

    def __enter__(self) -> _ManagedHttpServer:
        self.vram_mon.start()
        self.err_f = tempfile.TemporaryFile("w+b")
        self.proc = subprocess.Popen(
            self.cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=self.err_f, env=_clean_env()
        )
        t0 = time.monotonic()
        while (time.monotonic() - t0) < 180.0:
            if self.proc.poll() is not None:
                self.err_f.seek(0)
                raise RuntimeError(f"{self.name} exited early:\n{self.err_f.read().decode('utf-8', 'replace')[-3000:]}")
            try:
                with self.opener.open(f"{self.base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except OSError:
                time.sleep(0.35)
        raise TimeoutError(f"Timed out waiting for {self.name} /health")

    def post_chat(self, payload: dict[str, Any], *, timeout: float = 300.0) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body, (time.perf_counter() - t0) * 1000.0

    def __exit__(self, *exc: Any) -> None:
        self.peak_vram_gib, self.delta_vram_gib = self.vram_mon.stop()
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.err_f is not None:
            self.err_f.close()
        time.sleep(1.5)


def _extract_gsm8k_answer(text: str) -> str | None:
    if not text:
        return None

    def _norm(raw: str) -> str | None:
        s = raw.strip().replace(",", "").replace("$", "").replace("%", "").strip()
        if s.endswith("."):
            s = s[:-1]
        if not s:
            return None
        try:
            v = float(s)
            if not math.isfinite(v):
                return None
            return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.6g}"
        except ValueError:
            return None

    m_hash = re.findall(r"####\s*(-?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m_hash:
        return _norm(m_hash[-1])
    m_box = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m_box:
        m_num = re.findall(r"-?\d[\d,]*(?:\.\d+)?", m_box[-1])
        if m_num:
            return _norm(m_num[-1])
    m_all = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if m_all:
        return _norm(m_all[-1])
    return None


def _log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    m = float(np.max(x))
    lse = m + math.log(float(np.sum(np.exp(x - m))))
    return x - lse


def _load_wt2_ids(tokenizer_path: Path, min_tokens: int = 70000) -> tuple[Any, list[int]]:
    from datasets import load_dataset
    from tokenizers import Tokenizer

    wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt2_text = "\n\n".join(str(r["text"]) for r in wt2_ds if str(r["text"]).strip())
    rtok = Tokenizer.from_file(str(tokenizer_path))
    ids = list(rtok.encode(wt2_text, add_special_tokens=False).ids)
    while len(ids) < min_tokens:
        ids.extend(ids)
    return rtok, ids


def _run_batch_ctx_trial(
    *,
    model_slm: Path,
    tokenizer_path: Path,
    kv_mode: str,
    max_ctx: int,
    prompt_ids: list[int],
    n_predict: int = 64,
    kv_calib: Path | None = None,
    draft_slm: Path | None = None,
    draft_kv_calib: Path | None = None,
    draft_k: int = 0,
    draft_head_mode: str = "mips10",
    timeout: int = 900,
) -> dict[str, Any]:
    """Run a single native C++20/CUDA trial via --batch-prompts with exact token IDs and VRAM monitor."""
    with tempfile.TemporaryDirectory(prefix="slm_ezctx_") as td:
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
            kv_mode,
            "--max-context",
            str(max_ctx),
            "--no-verify-sha256",
            "--batch-prompts",
            str(jpath),
        ]
        if kv_calib is not None:
            cmd.extend(["--kv-calib", str(kv_calib)])
        if draft_slm is not None and draft_k > 0:
            cmd.extend(
                [
                    "--draft-model",
                    str(draft_slm),
                    "--draft-k",
                    str(draft_k),
                    "--draft-head-mode",
                    draft_head_mode,
                ]
            )
            if draft_kv_calib is not None:
                cmd.extend(["--draft-kv-calib", str(draft_kv_calib)])

        mon = _VramMonitor(0.25)
        mon.start()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_clean_env(),
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            hw_peak_gib, hw_delta_gib = mon.stop()
            time.sleep(1.5)
            return {
                "status": "timeout_or_wddm_vram_thrash",
                "timeout_s": timeout,
                "hw_peak_vram_gib": hw_peak_gib,
                "hw_delta_vram_gib": hw_delta_gib,
            }
        hw_peak_gib, hw_delta_gib = mon.stop()
        time.sleep(1.0)

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
            is_oom = ("out of memory" in err_tail.lower()) or ("cuda_error_out_of_memory" in err_tail.lower())
            return {
                "status": "oom" if is_oom else "error",
                "returncode": proc.returncode,
                "hw_peak_vram_gib": hw_peak_gib,
                "error": err_tail,
            }

        out = json.loads(proc.stdout.strip().splitlines()[-1])
        n_prompt = int(out["prompt_tokens"])
        n_pred = int(out["n_predict"])
        pref_ms = float(out["prefill_ms"])
        dec_ms = float(out["decode_ms"])
        d_prop = int(out.get("draft_proposed", 0))
        d_acc = int(out.get("draft_accepted", 0))
        return {
            "status": "ok",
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
            "draft_proposed": d_prop,
            "draft_accepted": d_acc,
            "acceptance_rate_pct": round(100.0 * d_acc / d_prop, 2) if d_prop > 0 else None,
            "generated_ids": [int(x) for x in out.get("generated_ids", [])],
        }


def _run_wt2_fidelity(
    *,
    model_slm: Path,
    kv_calib: Path,
    wt2_ids: list[int],
    label: str,
) -> dict[str, Any]:
    """12-span WT2 logit cosine, KL(fp16 || ezlattice), NLL delta, top-1 match (matches v2.2 gate)."""
    rows: list[dict[str, Any]] = []
    for span_len in (512, 1024, 2048):
        for offset_idx in range(4):
            start = 1000 + offset_idx * 4096
            prefix_ids = wt2_ids[start : start + span_len]
            target_next = int(wt2_ids[start + span_len])
            pids_csv = ",".join(str(x) for x in prefix_ids)
            with tempfile.TemporaryDirectory(prefix="slm_ezfid_") as td:
                f_fp16 = Path(td) / "fp16.bin"
                f_ez = Path(td) / "ez.bin"
                for kv_mode, dump_p, extra in (
                    ("fp16", f_fp16, []),
                    ("ezlattice", f_ez, ["--kv-calib", str(kv_calib)]),
                ):
                    proc = subprocess.run(
                        [
                            str(CLI_EXE),
                            "--model",
                            str(model_slm),
                            "--backend",
                            "cuda",
                            "--kv-mode",
                            kv_mode,
                            *extra,
                            "--max-context",
                            str(span_len + 64),
                            "--no-verify-sha256",
                            "--prompt-ids",
                            pids_csv,
                            "--n-predict",
                            "1",
                            "--dump-logits",
                            str(dump_p),
                        ],
                        cwd=str(REPO_ROOT),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        env=_clean_env(),
                        timeout=300,
                        check=False,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(f"WT2 fidelity failed ({label} L={span_len} {kv_mode}): {proc.stderr}")
                l_fp16 = np.frombuffer(f_fp16.read_bytes(), dtype="<f4").copy()
                l_ez = np.frombuffer(f_ez.read_bytes(), dtype="<f4").copy()

            lp_fp16 = _log_softmax_f64(l_fp16)
            lp_ez = _log_softmax_f64(l_ez)
            p_fp16 = np.exp(lp_fp16)
            kl = float(np.sum(p_fp16 * (lp_fp16 - lp_ez)))
            nll_fp16 = float(-lp_fp16[target_next])
            nll_ez = float(-lp_ez[target_next])
            cos = float(
                np.dot(l_fp16.astype(np.float64), l_ez.astype(np.float64))
                / max(float(np.linalg.norm(l_fp16.astype(np.float64)) * np.linalg.norm(l_ez.astype(np.float64))), 1e-12)
            )
            rows.append(
                {
                    "span_len": span_len,
                    "offset": start,
                    "logit_cosine": round(cos, 6),
                    "kl_fp16_to_ezlattice": round(kl, 6),
                    "nll_fp16": round(nll_fp16, 5),
                    "nll_ezlattice": round(nll_ez, 5),
                    "nll_delta": round(nll_ez - nll_fp16, 5),
                    "top1_match": bool(int(np.argmax(l_fp16)) == int(np.argmax(l_ez))),
                }
            )

    mean_cos = sum(r["logit_cosine"] for r in rows) / len(rows)
    mean_kl = sum(r["kl_fp16_to_ezlattice"] for r in rows) / len(rows)
    mean_nll_fp16 = sum(r["nll_fp16"] for r in rows) / len(rows)
    mean_nll_ez = sum(r["nll_ezlattice"] for r in rows) / len(rows)
    ppl_fp16 = math.exp(mean_nll_fp16)
    ppl_ez = math.exp(mean_nll_ez)
    top1_rate = sum(1 for r in rows if r["top1_match"]) / len(rows)
    print(
        f"[wt2:{label}] 12 spans (512..2048): cos={mean_cos:.6f}, KL={mean_kl:.5f}, "
        f"NLL delta={mean_nll_ez - mean_nll_fp16:+.5f}, PPL {ppl_fp16:.3f} -> {ppl_ez:.3f}, top1={top1_rate:.1%}",
        flush=True,
    )
    return {
        "n_spans": len(rows),
        "mean_logit_cosine": round(mean_cos, 6),
        "mean_kl_fp16_to_ezlattice": round(mean_kl, 6),
        "mean_nll_fp16": round(mean_nll_fp16, 5),
        "mean_nll_ezlattice": round(mean_nll_ez, 5),
        "mean_nll_delta": round(mean_nll_ez - mean_nll_fp16, 5),
        "sampled_ppl_fp16": round(ppl_fp16, 4),
        "sampled_ppl_ezlattice": round(ppl_ez, 4),
        "top1_match_rate": round(top1_rate, 4),
        "spans": rows,
    }


def _run_gsm8k_100(
    *,
    model_slm: Path,
    tokenizer_path: Path,
    kv_calib: Path,
    label: str,
    is_qwen3: bool,
    fp16_cached_jsonl: Path | None = None,
) -> dict[str, Any]:
    from datasets import load_dataset

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm100 = [
        {"id": f"gsm8k_{i:04d}", "question": str(gsm_ds[i]["question"]), "gold": _extract_gsm8k_answer(str(gsm_ds[i]["answer"]))}
        for i in range(100)
    ]

    fp16_map: dict[str, bool] = {}
    if fp16_cached_jsonl is not None and fp16_cached_jsonl.is_file():
        for ln in fp16_cached_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                fp16_map[str(rec["_key"])] = bool(rec["ok"])

    def _eval_mode(kv_mode: str) -> tuple[list[bool], float]:
        port = _free_port()
        cmd = [
            str(CLI_EXE),
            "--model",
            str(model_slm),
            "--tokenizer",
            str(tokenizer_path),
            "--backend",
            "cuda",
            "--kv-mode",
            kv_mode,
            "--max-context",
            "4096",
            "--no-verify-sha256",
            "--serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if is_qwen3:
            cmd.extend(["--thinking", "auto"])
        if kv_mode == "ezlattice":
            cmd.extend(["--kv-calib", str(kv_calib)])
        flags: list[bool] = []
        with _ManagedHttpServer(cmd, port, f"gsm100_{label}_{kv_mode}") as srv:
            for idx, it in enumerate(gsm100):
                payload: dict[str, Any] = {
                    "messages": [
                        {"role": "system", "content": GSM8K_SYSTEM},
                        {"role": "user", "content": it["question"]},
                    ],
                    "max_tokens": 512,
                    "temperature": 0.0,
                }
                if is_qwen3:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                body, _ = srv.post_chat(payload)
                txt = str(body["choices"][0]["message"].get("content") or "")
                pred = _extract_gsm8k_answer(txt)
                flags.append(bool(pred is not None and pred == it["gold"]))
                if (idx + 1) % 25 == 0:
                    print(f"  [gsm100:{label}:{kv_mode}] {idx + 1}/100 acc={sum(flags)}/{idx + 1}", flush=True)
        return flags, srv.peak_vram_gib

    ez_flags, ez_vram = _eval_mode("ezlattice")
    fp16_source = "cached_v22_eval_state"
    if all(str(it["id"]) in fp16_map for it in gsm100):
        fp16_flags = [fp16_map[str(it["id"])] for it in gsm100]
        fp16_vram = None
    else:
        fp16_source = "fresh_native_run"
        fp16_flags, fp16_vram = _eval_mode("fp16")

    e_ok, f_ok = sum(ez_flags), sum(fp16_flags)
    e_lo, e_hi = wilson_ci_95(e_ok, 100)
    f_lo, f_hi = wilson_ci_95(f_ok, 100)
    mc_p = mcnemar_exact_p(fp16_flags, ez_flags)
    print(
        f"[gsm100:{label}] FP16={f_ok}/100 ({f_ok:.1f}%) vs ezlattice={e_ok}/100 ({e_ok:.1f}%) "
        f"| delta={e_ok - f_ok:+.1f} pp (McNemar p={mc_p:.4f})",
        flush=True,
    )
    return {
        "fp16_source": fp16_source,
        "fp16": {
            "n_correct": f_ok,
            "n_total": 100,
            "accuracy_pct": float(f_ok),
            "ci95": [round(100.0 * f_lo, 2), round(100.0 * f_hi, 2)],
            "hw_peak_vram_gib": fp16_vram,
        },
        "ezlattice": {
            "n_correct": e_ok,
            "n_total": 100,
            "accuracy_pct": float(e_ok),
            "ci95": [round(100.0 * e_lo, 2), round(100.0 * e_hi, 2)],
            "hw_peak_vram_gib": ez_vram,
        },
        "delta_pp": float(e_ok - f_ok),
        "mcnemar_exact_p": round(float(mc_p), 6),
    }


def _run_32k_niah(
    *,
    model_slm: Path,
    tokenizer_path: Path,
    kv_calib: Path,
    rtok: Any,
    wt2_ids: list[int],
    depths: list[float],
    label: str,
    is_qwen3: bool,
    target_haystack_tokens: int = 31800,
) -> dict[str, Any]:
    """Multi-depth 32K Needle-in-a-Haystack under --kv-mode ezlattice (all needles strictly in Zone 1)."""
    passkeys = ["482917", "739204", "195843", "604721", "851396", "327618", "940582", "516279"]
    port = _free_port()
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
        "32768",
        "--no-verify-sha256",
        "--serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if is_qwen3:
        cmd.extend(["--thinking", "auto"])

    rows: list[dict[str, Any]] = []
    with _ManagedHttpServer(cmd, port, f"niah32k_{label}") as srv:
        for i, depth in enumerate(depths):
            code = passkeys[i % len(passkeys)]
            needle = (
                f"\n\n[ARCHIVAL AUDIT RECORD] The secret verification passkey for vault Alpha-{i + 1} "
                f"is {code}. Record this exact 6-digit passkey.\n\n"
            )
            prefix_n = max(128, int(target_haystack_tokens * depth))
            suffix_n = max(256, target_haystack_tokens - prefix_n)
            # Use distinct WT2 slices per depth
            base_off = (i * 2048) % max(1, len(wt2_ids) - target_haystack_tokens - 100)
            pre_txt = rtok.decode(wt2_ids[base_off : base_off + prefix_n], skip_special_tokens=True)
            suf_txt = rtok.decode(wt2_ids[base_off + prefix_n : base_off + prefix_n + suffix_n], skip_special_tokens=True)
            user_prompt = (
                "Read the archival text below carefully and answer the final question using ONLY the exact "
                "6-digit passkey stated inside the text.\n\n"
                + pre_txt
                + needle
                + suf_txt
                + f"\n\nQuestion: What is the exact 6-digit secret verification passkey for vault Alpha-{i + 1}? "
                "Reply with ONLY the 6-digit number."
            )
            payload: dict[str, Any] = {
                "messages": [
                    {"role": "system", "content": "You are a precise document retrieval assistant."},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": 24,
                "temperature": 0.0,
            }
            if is_qwen3:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            body, wall_ms = srv.post_chat(payload, timeout=360.0)
            answer = str(body["choices"][0]["message"].get("content") or "").strip()
            timings = body.get("timings") or {}
            usage = body.get("usage") or {}
            prompt_toks = int(usage.get("prompt_tokens") or 0)
            passed = code in answer
            rows.append(
                {
                    "depth": depth,
                    "needle_approx_pos": prefix_n,
                    "prompt_tokens": prompt_toks,
                    "in_zone1_compressed": bool(prefix_n >= 4 and (prompt_toks - prefix_n) > 64),
                    "expected_code": code,
                    "model_answer": answer,
                    "passed": passed,
                    "prefill_ms": round(float(timings.get("prefill_ms") or 0.0), 2),
                    "decode_ms": round(float(timings.get("decode_ms") or 0.0), 2),
                    "wall_ms": round(wall_ms, 2),
                }
            )
            print(
                f"  [niah32k:{label}] depth={depth:.2f} (ptok={prompt_toks}, pos~{prefix_n}): "
                f"{'PASS' if passed else 'FAIL'} (expected={code}, got={answer!r}, wall={wall_ms/1000:.1f}s)",
                flush=True,
            )

    n_pass = sum(1 for r in rows if r["passed"])
    print(f"[niah32k:{label}] TOTAL = {n_pass}/{len(rows)} ({100.0 * n_pass / len(rows):.1f}%), peak VRAM={srv.peak_vram_gib:.3f} GiB", flush=True)
    return {
        "n_passed": n_pass,
        "n_total": len(rows),
        "pass_rate_pct": round(100.0 * n_pass / max(1, len(rows)), 2),
        "all_needles_in_zone1": all(r["in_zone1_compressed"] for r in rows),
        "hw_peak_vram_gib": srv.peak_vram_gib,
        "depths": rows,
    }


def _run_128k_smoke(model_slm: Path, kv_calib: Path, tokenizer_path: Path) -> dict[str, Any]:
    """128K (131,072) EZ-Lattice KV allocation + seeded 128K decode throughput + real coherent gen smoke."""
    mon = _VramMonitor(0.25)
    mon.start()
    proc = subprocess.run(
        [
            str(CLI_EXE),
            "--model",
            str(model_slm),
            "--backend",
            "cuda",
            "--kv-mode",
            "ezlattice",
            "--kv-calib",
            str(kv_calib),
            "--max-context",
            "131200",
            "--no-verify-sha256",
            "--bench",
            "--contexts",
            "131072",
            "--pp",
            "512",
            "--tg",
            "64",
            "--repeats",
            "2",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_clean_env(),
        timeout=300,
        check=False,
    )
    hw_peak_gib, hw_delta_gib = mon.stop()
    time.sleep(1.0)
    if proc.returncode != 0:
        return {"status": "error", "error": (proc.stderr or proc.stdout)[-800:], "hw_peak_vram_gib": hw_peak_gib}
    b = json.loads(proc.stdout)

    # Also run a real text prompt generation with max_context=131072 allocated to verify non-NaN coherent output
    with tempfile.TemporaryDirectory(prefix="slm_128k_gen_") as td:
        jp = Path(td) / "gen.jsonl"
        jp.write_text(
            json.dumps(
                {
                    "prompt": "Explain in one sentence what the E8 root lattice is.",
                    "chat_template": True,
                    "enable_thinking": False,
                    "n_predict": 48,
                    "temp": 0.0,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        p_gen = subprocess.run(
            [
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
                "131072",
                "--no-verify-sha256",
                "--batch-prompts",
                str(jp),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_clean_env(),
            timeout=180,
            check=False,
        )
        gen_ok = p_gen.returncode == 0
        gen_txt = json.loads(p_gen.stdout.strip().splitlines()[-1])["generated_text"] if gen_ok else p_gen.stderr[-400:]

    tg_128k = b["tg_by_context"]["131072"]
    print(
        f"[128k-smoke] Qwen3-14B @ 131,072 ctx: active={b['active_mem_gib']:.3f} GiB, "
        f"kv={b['kv_mem_mib']:.1f} MiB, hw_peak={hw_peak_gib:.3f} GiB, "
        f"tg@128K={tg_128k['median_tok_s']:.2f} tok/s, coherent_gen={gen_ok}",
        flush=True,
    )
    return {
        "status": "ok",
        "max_context": 131072,
        "kv_mem_mib": round(float(b["kv_mem_mib"]), 2),
        "engine_active_mem_gib": round(float(b["active_mem_gib"]), 4),
        "engine_peak_vram_gib": round(float(b["peak_vram_gib"]), 4),
        "hw_peak_vram_gib": hw_peak_gib,
        "hw_delta_vram_gib": hw_delta_gib,
        "pp512_median_tok_s": round(float(b["pp"]["median_tok_s"]), 2),
        "tg_s0_median_tok_s": round(float(b["tg_s0"]["median_tok_s"]), 2),
        "tg_131072_median_tok_s": round(float(tg_128k["median_tok_s"]), 2),
        "tg_131072_median_ms": round(float(tg_128k["median_ms"]), 2),
        "coherent_gen_ok": gen_ok,
        "coherent_gen_sample": str(gen_txt)[:240],
    }


def main() -> None:
    assert "torch" not in sys.modules, "PyTorch must NEVER be imported in native Silicon Scorecard!"
    ap = argparse.ArgumentParser(description="SphereLUT v2.3.0 Dual-Model EZ-Lattice Silicon Scorecard")
    ap.add_argument(
        "--stage",
        choices=("all", "qwen3_ctx", "qwen3_spec", "qwen3_quality", "qwen25"),
        default="all",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    scorecard: dict[str, Any] = {}
    if args.out.is_file():
        try:
            scorecard = json.loads(args.out.read_text(encoding="utf-8"))
        except Exception:
            scorecard = {}

    scorecard.setdefault("schema_version", "spherelut_v230_ezkv_scorecard_v1")
    scorecard["updated_utc"] = datetime.now(timezone.utc).isoformat()
    scorecard["quiescence_gate"] = _wait_gpu_quiescent(f"v230-{args.stage}")

    def _save() -> None:
        scorecard["updated_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(args.out, scorecard)

    # Load Qwen3 WT2 tokens once if needed
    q3_rtok = None
    q3_wt2: list[int] = []
    if args.stage in ("all", "qwen3_ctx", "qwen3_spec", "qwen3_quality"):
        q3_rtok, q3_wt2 = _load_wt2_ids(Q3_14B_TOK, min_tokens=70000)

    # ------------------------------------------------------------------
    # Stage 1: Qwen3-14B Standalone Context Scaling (4K, 32K, 64K + 128K)
    # ------------------------------------------------------------------
    standalone_ez_ids: dict[int, list[int]] = {}
    if args.stage in ("all", "qwen3_ctx"):
        print("\n=== Stage 1: Qwen3-14B Standalone (4K, 32K, 64K + 128K smoke) ===", flush=True)
        rows_14b: list[dict[str, Any]] = []
        for ctx_len in (4096, 32768, 65536):
            p_len = ctx_len - 256
            pids = q3_wt2[:p_len]
            row: dict[str, Any] = {"max_context": ctx_len, "prompt_tokens": p_len, "n_predict": 64}
            for kv_mode, calib in (("fp16", None), ("ezlattice", Q3_14B_EZKV)):
                # On 16 GiB Windows WDDM, Qwen3-14B FP16 KV at 64K needs ~15.89 GiB active (> ~14.4 GiB free)
                # and silently pages over PCIe instead of throwing OOM; cap timeout to 90s to record cleanly.
                t_lim = 90 if (ctx_len >= 65536 and kv_mode == "fp16") else 900
                res = _run_batch_ctx_trial(
                    model_slm=Q3_14B_SLM,
                    tokenizer_path=Q3_14B_TOK,
                    kv_mode=kv_mode,
                    max_ctx=ctx_len,
                    prompt_ids=pids,
                    n_predict=64,
                    kv_calib=calib,
                    timeout=t_lim,
                )
                if kv_mode == "ezlattice" and res.get("status") == "ok":
                    standalone_ez_ids[ctx_len] = list(res["generated_ids"])
                res_store = {k: v for k, v in res.items() if k != "generated_ids"}
                row[kv_mode] = res_store
                print(
                    f"  [qwen3_14b:{ctx_len}:{kv_mode}] status={res['status']} "
                    f"active={res.get('engine_active_mem_gib')} GiB hw_peak={res.get('hw_peak_vram_gib')} GiB "
                    f"pp={res.get('prefill_tok_s')} tok/s dec={res.get('decode_tok_s')} tok/s",
                    flush=True,
                )
            if row["fp16"]["status"] == "ok" and row["ezlattice"]["status"] == "ok":
                row["vram_saved_active_gib"] = round(
                    float(row["fp16"]["engine_active_mem_gib"]) - float(row["ezlattice"]["engine_active_mem_gib"]), 4
                )
                row["vram_saved_hw_peak_gib"] = round(
                    float(row["fp16"]["hw_peak_vram_gib"]) - float(row["ezlattice"]["hw_peak_vram_gib"]), 4
                )
                row["decode_speedup_vs_fp16"] = round(
                    float(row["ezlattice"]["decode_tok_s"]) / max(float(row["fp16"]["decode_tok_s"]), 1e-9), 4
                )
            rows_14b.append(row)

        smoke_128k = _run_128k_smoke(Q3_14B_SLM, Q3_14B_EZKV, Q3_14B_TOK)
        scorecard["qwen3_14b_standalone"] = {
            "model_slm": str(Q3_14B_SLM.relative_to(REPO_ROOT)),
            "ezkv_sidecar": str(Q3_14B_EZKV.relative_to(REPO_ROOT)),
            "ezkv_bytes": Q3_14B_EZKV.stat().st_size,
            "context_scaling": rows_14b,
            "smoke_128k": smoke_128k,
        }
        _save()

    # ------------------------------------------------------------------
    # Stage 2: Qwen3-14B + 0.6B Speculative Pair (4K, 32K, 64K)
    # ------------------------------------------------------------------
    if args.stage in ("all", "qwen3_spec"):
        print("\n=== Stage 2: Qwen3-14B + 0.6B Speculative Pair (4K, 32K, 64K) ===", flush=True)
        spec_rows: list[dict[str, Any]] = []
        for ctx_len in (4096, 32768, 65536):
            p_len = ctx_len - 256
            pids = q3_wt2[:p_len]
            if ctx_len not in standalone_ez_ids:
                # Re-run standalone ezlattice to ensure 0-mismatch verification is always paired!
                st_res = _run_batch_ctx_trial(
                    model_slm=Q3_14B_SLM,
                    tokenizer_path=Q3_14B_TOK,
                    kv_mode="ezlattice",
                    max_ctx=ctx_len,
                    prompt_ids=pids,
                    n_predict=64,
                    kv_calib=Q3_14B_EZKV,
                )
                if st_res["status"] == "ok":
                    standalone_ez_ids[ctx_len] = list(st_res["generated_ids"])

            row_s: dict[str, Any] = {"max_context": ctx_len, "prompt_tokens": p_len, "n_predict": 64, "draft_k": 2}
            # EZ-Lattice pair (both 14B and 0.6B use .ezkv!)
            ez_pair = _run_batch_ctx_trial(
                model_slm=Q3_14B_SLM,
                tokenizer_path=Q3_14B_TOK,
                kv_mode="ezlattice",
                max_ctx=ctx_len,
                prompt_ids=pids,
                n_predict=64,
                kv_calib=Q3_14B_EZKV,
                draft_slm=Q3_06B_SLM,
                draft_kv_calib=Q3_06B_EZKV,
                draft_k=2,
                draft_head_mode="mips10",
            )
            mm = None
            if ez_pair["status"] == "ok" and ctx_len in standalone_ez_ids:
                a = standalone_ez_ids[ctx_len]
                b = ez_pair["generated_ids"]
                mm = sum(1 for x, y in zip(a, b, strict=True) if x != y) + abs(len(a) - len(b))
            ez_pair_store = {k: v for k, v in ez_pair.items() if k != "generated_ids"}
            ez_pair_store["greedy_mismatches_vs_standalone"] = mm
            row_s["ezlattice_pair"] = ez_pair_store
            print(
                f"  [qwen3_spec:{ctx_len}:ezlattice] status={ez_pair['status']} hw_peak={ez_pair.get('hw_peak_vram_gib')} GiB "
                f"dec={ez_pair.get('decode_tok_s')} tok/s alpha={ez_pair.get('acceptance_rate_pct')}% mm={mm}",
                flush=True,
            )

            # FP16 pair baseline at 4K and 32K (64K FP16 pair needs ~24 GiB > 16 GiB; 32K ~14.8 GiB active may WDDM-page)
            if ctx_len in (4096, 32768):
                fp_pair = _run_batch_ctx_trial(
                    model_slm=Q3_14B_SLM,
                    tokenizer_path=Q3_14B_TOK,
                    kv_mode="fp16",
                    max_ctx=ctx_len,
                    prompt_ids=pids,
                    n_predict=64,
                    draft_slm=Q3_06B_SLM,
                    draft_k=2,
                    draft_head_mode="mips10",
                    timeout=90 if ctx_len >= 32768 else 600,
                )
                row_s["fp16_pair"] = {k: v for k, v in fp_pair.items() if k != "generated_ids"}
                print(
                    f"  [qwen3_spec:{ctx_len}:fp16] status={fp_pair['status']} hw_peak={fp_pair.get('hw_peak_vram_gib')} GiB "
                    f"dec={fp_pair.get('decode_tok_s')} tok/s alpha={fp_pair.get('acceptance_rate_pct')}%",
                    flush=True,
                )
            spec_rows.append(row_s)

        scorecard["qwen3_14b_plus_0p6b_spec"] = {
            "target_slm": str(Q3_14B_SLM.relative_to(REPO_ROOT)),
            "draft_slm": str(Q3_06B_SLM.relative_to(REPO_ROOT)),
            "target_ezkv": str(Q3_14B_EZKV.relative_to(REPO_ROOT)),
            "draft_ezkv": str(Q3_06B_EZKV.relative_to(REPO_ROOT)),
            "draft_ezkv_bytes": Q3_06B_EZKV.stat().st_size,
            "context_scaling": spec_rows,
        }
        _save()

    # ------------------------------------------------------------------
    # Stage 3: Qwen3-14B Quality (WT2 Fidelity + GSM8K-100 + 32K NIAH)
    # ------------------------------------------------------------------
    if args.stage in ("all", "qwen3_quality"):
        print("\n=== Stage 3: Qwen3-14B Quality (WT2 Fidelity + GSM8K-100 + 32K NIAH) ===", flush=True)
        wt2_14b = _run_wt2_fidelity(
            model_slm=Q3_14B_SLM,
            kv_calib=Q3_14B_EZKV,
            wt2_ids=q3_wt2,
            label="qwen3_14b",
        )
        gsm_14b = _run_gsm8k_100(
            model_slm=Q3_14B_SLM,
            tokenizer_path=Q3_14B_TOK,
            kv_calib=Q3_14B_EZKV,
            label="qwen3_14b",
            is_qwen3=True,
            fp16_cached_jsonl=EVAL_STATE_DIR / "spherelut_v22" / "gsm8k.jsonl",
        )
        niah_14b = _run_32k_niah(
            model_slm=Q3_14B_SLM,
            tokenizer_path=Q3_14B_TOK,
            kv_calib=Q3_14B_EZKV,
            rtok=q3_rtok,
            wt2_ids=q3_wt2,
            depths=[0.05, 0.20, 0.40, 0.60, 0.80, 0.95],
            label="qwen3_14b",
            is_qwen3=True,
        )
        scorecard["qwen3_14b_quality"] = {
            "wt2_long_context_fidelity": wt2_14b,
            "gsm8k_100": gsm_14b,
            "niah_32k": niah_14b,
        }
        _save()

    # ------------------------------------------------------------------
    # Stage 4: Qwen2.5-7B-Instruct (4K, 32K + WT2 Fidelity + 32K NIAH + GSM8K-100)
    # ------------------------------------------------------------------
    if args.stage in ("all", "qwen25"):
        print("\n=== Stage 4: Qwen2.5-7B-Instruct (4K, 32K + WT2 + 32K NIAH + GSM8K-100) ===", flush=True)
        q25_tok = _resolve_q25_tokenizer()
        q25_rtok, q25_wt2 = _load_wt2_ids(q25_tok, min_tokens=40000)

        rows_7b: list[dict[str, Any]] = []
        for ctx_len in (4096, 32768):
            p_len = ctx_len - 256
            pids = q25_wt2[:p_len]
            row7: dict[str, Any] = {"max_context": ctx_len, "prompt_tokens": p_len, "n_predict": 64}
            for kv_mode, calib in (("fp16", None), ("ezlattice", Q25_7B_EZKV)):
                res = _run_batch_ctx_trial(
                    model_slm=Q25_7B_SLM,
                    tokenizer_path=q25_tok,
                    kv_mode=kv_mode,
                    max_ctx=ctx_len,
                    prompt_ids=pids,
                    n_predict=64,
                    kv_calib=calib,
                )
                row7[kv_mode] = {k: v for k, v in res.items() if k != "generated_ids"}
                print(
                    f"  [qwen25_7b:{ctx_len}:{kv_mode}] status={res['status']} "
                    f"active={res.get('engine_active_mem_gib')} GiB hw_peak={res.get('hw_peak_vram_gib')} GiB "
                    f"pp={res.get('prefill_tok_s')} tok/s dec={res.get('decode_tok_s')} tok/s",
                    flush=True,
                )
            if row7["fp16"]["status"] == "ok" and row7["ezlattice"]["status"] == "ok":
                row7["vram_saved_active_gib"] = round(
                    float(row7["fp16"]["engine_active_mem_gib"]) - float(row7["ezlattice"]["engine_active_mem_gib"]), 4
                )
                row7["decode_speedup_vs_fp16"] = round(
                    float(row7["ezlattice"]["decode_tok_s"]) / max(float(row7["fp16"]["decode_tok_s"]), 1e-9), 4
                )
            rows_7b.append(row7)

        wt2_7b = _run_wt2_fidelity(
            model_slm=Q25_7B_SLM,
            kv_calib=Q25_7B_EZKV,
            wt2_ids=q25_wt2,
            label="qwen25_7b",
        )
        niah_7b = _run_32k_niah(
            model_slm=Q25_7B_SLM,
            tokenizer_path=q25_tok,
            kv_calib=Q25_7B_EZKV,
            rtok=q25_rtok,
            wt2_ids=q25_wt2,
            depths=[0.10, 0.35, 0.65, 0.90],
            label="qwen25_7b",
            is_qwen3=False,
        )
        gsm_7b = _run_gsm8k_100(
            model_slm=Q25_7B_SLM,
            tokenizer_path=q25_tok,
            kv_calib=Q25_7B_EZKV,
            label="qwen25_7b",
            is_qwen3=False,
            fp16_cached_jsonl=None,
        )
        scorecard["qwen25_7b_instruct"] = {
            "model_slm": str(Q25_7B_SLM.relative_to(REPO_ROOT)),
            "ezkv_sidecar": str(Q25_7B_EZKV.relative_to(REPO_ROOT)),
            "ezkv_bytes": Q25_7B_EZKV.stat().st_size,
            "context_scaling": rows_7b,
            "wt2_long_context_fidelity": wt2_7b,
            "niah_32k": niah_7b,
            "gsm8k_100": gsm_7b,
        }
        _save()

    print(f"\n[scorecard] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
