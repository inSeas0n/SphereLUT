"""SphereLUT v2.3.0 EZ-Lattice KV-Cache 3-Way Parity, Silicon Spill & Security Suite.

Verifies on CPU AVX-512 and RTX 4070 Ti SUPER (CUDA sm_89):
  1. Static & NVRTC sm_89 PTX audit of `runtime/spherelut_sm89_decode.cu`:
     - Strictly 0 `#include` directives.
     - Strictly 0 compiler warnings and 0 B local-memory spills / stack frames
       across all 5 EZ-Lattice kernels (`rope_write_ezkv_{single,batch}_kernel`,
       `gqa_ezkv_{flash_split,flash_split_batch}_kernel`, `gqa_prefill_ezkv_kernel`)
       and every other kernel in the translation unit.
  2. 3-way bit-aligned parity: Python (`ezkv_codec.py`) <-> CPU (`--backend cpu`)
     <-> CUDA (`--backend cuda` Graphs ON & Graphs OFF) on synthetic Qwen3
     (decoupled q_dim=512 != H=256, non-uniform QK-RMSNorm, non-zero `mu_k_pre`,
     random bijective `perm_pairs`, 3-zone `sink=4, recency=16`, prompt=40 + 32 decode):
     - Max abs logit diff <= 1e-4 across all 3 implementations.
     - 0/32 greedy mismatches across all 3 implementations.
     - CUDA `--verify-gemm-parity` 0 argmax mismatches & <= 1e-4 max abs logit diff.
     - Embedded `kFlagHasEzKv` (`1 << 6`) `.slm` export round-trip matches sidecar without `--kv-calib`.
  3. Fail-closed `.ezkv` v1 security & v2.2 backward compatibility:
     - Rejects 1-byte tampered payload, wrong `model_sha256_prefix`, bad magic,
       unsupported `profile_id`, and missing calibration on v2.2 `.slm`.
     - Preserves `sizeof(SlmHeader) == 256` and 100% compatibility on v2.2 `.slm` (`--kv-mode fp16`).
  4. Speculative `K+1` verify (`--draft-model` + `--draft-kv-calib` and FP16 draft fallback)
     with 0/32 greedy mismatches, plus live `--serve --prefix-cache --kv-mode ezlattice`
     rollback parity (0 mismatches vs cold request, `kv_prefix_reused_tokens > 0`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers.cache_utils import DynamicCache

from lattice_llm.ezkv_codec import (
    EZKV_HEADER_SIZE,
    EZKV_HEADER_STRUCT,
    EZKV_MAGIC,
    EZKV_VERSION,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvCalibration,
    quantize_dequantize_ezkv_layer,
    save_ezkv,
)
from tests.test_v22_qwen3_cpu import (
    CLI_EXE,
    EXPORTER_PY,
    REPO_ROOT,
    _build_synthetic_qwen3_checkpoint,
    _cosine_f64,
    _cpu_env,
    _export_slm,
    _run_cli,
)

HAS_CUDA = torch.cuda.is_available()
CU_SRC = REPO_ROOT / "runtime" / "spherelut_sm89_decode.cu"
EXPECTED_EZKV_KERNELS = (
    "rope_write_ezkv_single_kernel",
    "rope_write_ezkv_batch_kernel",
    "gqa_ezkv_flash_split_kernel",
    "gqa_ezkv_flash_split_batch_kernel",
    "gqa_prefill_ezkv_kernel",
)


def _gpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    return env


def _run_cuda_cli(args: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(CLI_EXE), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_gpu_env(),
        timeout=timeout,
        check=False,
    )


def _read_slm_sha256_prefix(slm_path: Path) -> bytes:
    """Read SlmHeader::file_sha256[0..16) at offset 224 of the 256-byte header."""
    with slm_path.open("rb") as f:
        hdr = f.read(256)
    assert len(hdr) == 256
    assert hdr[:8] == b"SLM1\x00\x00\x00\x00"
    return hdr[224:240]


def _make_random_ezkv(
    slm_path: Path,
    *,
    num_layers: int = 2,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    sink_tokens: int = 4,
    recency_tokens: int = 16,
    seed: int = 20261226,
) -> EzKvCalibration:
    rng = np.random.default_rng(seed)
    mu_k = rng.normal(loc=0.0, scale=0.35, size=(num_layers, num_kv_heads, head_dim)).astype(np.float32)
    perm = np.empty((num_layers, num_kv_heads, head_dim // 2), dtype=np.uint8)
    for li in range(num_layers):
        for hi in range(num_kv_heads):
            perm[li, hi] = rng.permutation(head_dim // 2).astype(np.uint8)
    top_c = np.full((num_layers, num_kv_heads), 8, dtype=np.uint8)
    ood_cap = np.full((num_layers, num_kv_heads), 1e6, dtype=np.float32)
    return EzKvCalibration(
        profile_id=PROFILE_EZLATTICE2_64B,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sink_tokens=sink_tokens,
        recency_tokens=recency_tokens,
        flags=0,
        model_sha256_prefix=_read_slm_sha256_prefix(slm_path),
        mu_k_pre=mu_k,
        perm_pairs=perm,
        top_pair_count=top_c,
        ood_cap_scale=ood_cap,
    )


class _EzKvRefCache(DynamicCache):
    """Exact 3-zone EZ-Lattice KV reference cache for HuggingFace Qwen3ForCausalLM.

    Zone 0 (`0 <= pos < sink`): FP16 K & V.
    Zone 1 (`sink <= pos < tot - recency`): `quantize_dequantize_ezkv_layer` on FP32 K & V.
    Zone 2 (`max(sink, tot - recency) <= pos < tot`): FP16 K & V.
    """

    def __init__(self, calib: EzKvCalibration, *, rope_theta: float = 1000000.0) -> None:
        super().__init__()
        self.calib = calib
        self.rope_theta = rope_theta
        self._inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, calib.head_dim, 2, dtype=torch.float64) / float(calib.head_dim))
        )
        self._k_raw_f32: list[torch.Tensor | None] = [None] * calib.num_layers
        self._v_raw_f32: list[torch.Tensor | None] = [None] * calib.num_layers
        self._k_fp16: list[torch.Tensor | None] = [None] * calib.num_layers
        self._v_fp16: list[torch.Tensor | None] = [None] * calib.num_layers
        self._k_ez: list[torch.Tensor | None] = [None] * calib.num_layers
        self._v_ez: list[torch.Tensor | None] = [None] * calib.num_layers

    def _cos_sin_slice(self, start_pos: int, end_pos: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(start_pos, end_pos, dtype=torch.float64)
        freqs = pos[:, None] * self._inv_freq[None, :]
        cos = torch.cos(freqs).to(dtype=torch.float32, device=device)[None, None, :, :]
        sin = torch.sin(freqs).to(dtype=torch.float32, device=device)[None, None, :, :]
        return cos, sin

    def get_seq_length(self, layer_idx: int = 0) -> int:
        t = self._k_raw_f32[layer_idx]
        return 0 if t is None else int(t.shape[2])

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k32 = key_states.to(torch.float32)
        v32 = value_states.to(torch.float32)
        k16 = k32.to(torch.float16).to(torch.float32)
        v16 = v32.to(torch.float16).to(torch.float32)

        prev_k32 = self._k_raw_f32[layer_idx]
        start_pos = 0 if prev_k32 is None else int(prev_k32.shape[2])
        end_pos = start_pos + int(k32.shape[2])

        # Precompute Zone 1 EZ-Lattice quantized values for all positions >= sink immediately
        cos, sin = self._cos_sin_slice(start_pos, end_pos, k32.device)
        k_ez_new, v_ez_new = quantize_dequantize_ezkv_layer(
            k32, v32, cos, sin, self.calib, layer_idx
        )

        if prev_k32 is None:
            self._k_raw_f32[layer_idx] = k32
            self._v_raw_f32[layer_idx] = v32
            self._k_fp16[layer_idx] = k16
            self._v_fp16[layer_idx] = v16
            self._k_ez[layer_idx] = k_ez_new
            self._v_ez[layer_idx] = v_ez_new
        else:
            prev_v32 = self._v_raw_f32[layer_idx]
            prev_k16 = self._k_fp16[layer_idx]
            prev_v16 = self._v_fp16[layer_idx]
            prev_kez = self._k_ez[layer_idx]
            prev_vez = self._v_ez[layer_idx]
            assert prev_v32 is not None and prev_k16 is not None and prev_v16 is not None
            assert prev_kez is not None and prev_vez is not None
            self._k_raw_f32[layer_idx] = torch.cat((prev_k32, k32), dim=2)
            self._v_raw_f32[layer_idx] = torch.cat((prev_v32, v32), dim=2)
            self._k_fp16[layer_idx] = torch.cat((prev_k16, k16), dim=2)
            self._v_fp16[layer_idx] = torch.cat((prev_v16, v16), dim=2)
            self._k_ez[layer_idx] = torch.cat((prev_kez, k_ez_new), dim=2)
            self._v_ez[layer_idx] = torch.cat((prev_vez, v_ez_new), dim=2)

        tot = end_pos
        sink = min(self.calib.sink_tokens, tot)
        rec_start = max(sink, tot - self.calib.recency_tokens)

        kf16 = self._k_fp16[layer_idx]
        vf16 = self._v_fp16[layer_idx]
        kez = self._k_ez[layer_idx]
        vez = self._v_ez[layer_idx]
        assert kf16 is not None and vf16 is not None and kez is not None and vez is not None

        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []
        if sink > 0:
            parts_k.append(kf16[:, :, :sink, :])
            parts_v.append(vf16[:, :, :sink, :])
        if rec_start > sink:
            parts_k.append(kez[:, :, sink:rec_start, :])
            parts_v.append(vez[:, :, sink:rec_start, :])
        if rec_start < tot:
            parts_k.append(kf16[:, :, rec_start:tot, :])
            parts_v.append(vf16[:, :, rec_start:tot, :])
        return torch.cat(parts_k, dim=2).to(key_states.dtype), torch.cat(parts_v, dim=2).to(value_states.dtype)


def _find_nvrtc_dll() -> Path | None:
    candidates: list[Path] = []
    if env_dir := os.environ.get("CUDA_PATH"):
        candidates.append(Path(env_dir) / "bin" / "nvrtc64_130_0.dll")
        candidates.append(Path(env_dir) / "bin" / "nvrtc64_120_0.dll")
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        ollama_cuda = Path(local_app) / "Programs" / "Ollama" / "lib" / "ollama"
        for sub in ("cuda_v13", "cuda_v12"):
            for dll_name in ("nvrtc64_130_0.dll", "nvrtc64_120_0.dll"):
                candidates.append(ollama_cuda / sub / dll_name)
    for c in candidates:
        if c.is_file():
            return c
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _EzKvServeHandle:
    """Loopback HTTP server handle for --serve --kv-mode ezlattice tests."""

    def __init__(
        self,
        slm_path: Path,
        tok_path: Path,
        calib_path: Path,
        *,
        backend: str = "cuda",
        prefix_cache: bool = False,
        sink: int = 4,
        recency: int = 16,
    ) -> None:
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        cmd = [
            str(CLI_EXE),
            "--model",
            str(slm_path),
            "--tokenizer",
            str(tok_path),
            "--backend",
            backend,
            "--kv-mode",
            "ezlattice",
            "--kv-calib",
            str(calib_path),
            "--kv-sink",
            str(sink),
            "--kv-recency",
            str(recency),
            "--serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--thinking",
            "off",
        ]
        if prefix_cache:
            cmd.append("--prefix-cache")
        env = _gpu_env() if backend == "cuda" else _cpu_env()
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )

    def __enter__(self) -> _EzKvServeHandle:
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                out, err = self.proc.communicate(timeout=5)
                raise RuntimeError(f"Server exited early ({self.proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
            try:
                with self._opener.open(f"{self.base_url}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        return self
            except Exception:
                time.sleep(0.15)
        self.__exit__(None, None, None)
        raise TimeoutError("Timed out waiting for --serve /health")

    def post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=60.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"raw": raw}

    def __exit__(self, *_exc: Any) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)


# ============================================================================
# 1. NVRTC sm_89 0-#include & 0-B Register Spill Silicon Audit
# ============================================================================


def test_nvrtc_sm89_zero_includes_and_zero_register_spills() -> None:
    """Verify runtime/spherelut_sm89_decode.cu has 0 #includes, 0 warnings, and 0 B spills on sm_89."""
    src_text = CU_SRC.read_text(encoding="utf-8")
    inc_lines = [ln for ln in src_text.splitlines() if ln.lstrip().startswith("#include")]
    assert inc_lines == [], f"Forbidden #include directives in NVRTC kernel file: {inc_lines}"

    dll_path = _find_nvrtc_dll()
    if dll_path is None:
        pytest.skip("nvrtc64 DLL not installed on host")

    # Run NVRTC in an isolated subprocess with CUDA_CACHE_DISABLE=1 set BEFORE DLL init
    # so --ptxas-options=-v emits full per-kernel stack/spill/register stats deterministically.
    helper = (
        "import ctypes, json, os, sys\n"
        "from pathlib import Path\n"
        "dll_path = Path(sys.argv[1])\n"
        "cu_path = Path(sys.argv[2])\n"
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
    child_env = _cpu_env()
    child_env["CUDA_CACHE_DISABLE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", helper, str(dll_path), str(CU_SRC)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=child_env,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"NVRTC audit subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["rc"] == 0, payload
    log = str(payload["log"])
    assert payload["comp_rc"] == 0, f"NVRTC sm_89 compile failed (rc={payload['comp_rc']}):\n{log}"
    assert "warning:" not in log.lower(), f"NVRTC compiler warning detected:\n{log}"

    # Parse per-kernel ptxas -v blocks
    cur_kernel = ""
    kernel_stats: dict[str, dict[str, int]] = {}
    for line in log.splitlines():
        m_k = re.search(r"Compiling entry function '([^']+)'", line)
        if m_k:
            cur_kernel = m_k.group(1)
            kernel_stats[cur_kernel] = {"stack": 0, "spill_stores": 0, "spill_loads": 0, "regs": 0}
            continue
        m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", line)
        if m_sp and cur_kernel:
            kernel_stats[cur_kernel]["stack"] = int(m_sp.group(1))
            kernel_stats[cur_kernel]["spill_stores"] = int(m_sp.group(2))
            kernel_stats[cur_kernel]["spill_loads"] = int(m_sp.group(3))
        m_rg = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_rg and cur_kernel:
            kernel_stats[cur_kernel]["regs"] = int(m_rg.group(1))

    for kname in EXPECTED_EZKV_KERNELS:
        assert kname in kernel_stats, f"Missing expected EZ-KV kernel in PTX log: {kname}"
        st = kernel_stats[kname]
        assert st["stack"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, (
            f"EZ-KV kernel {kname} spilled local memory: {st}"
        )

    # Global 0 B spill guarantee across all kernels in spherelut_sm89_decode.cu
    any_spills = {
        k: v for k, v in kernel_stats.items() if v["spill_stores"] > 0 or v["spill_loads"] > 0
    }
    assert any_spills == {}, f"Non-zero register spills detected in sm_89 kernels: {any_spills}"


# ============================================================================
# 2. 3-Way Parity: Python <-> CPU <-> CUDA (Graphs ON & OFF) + Embedded .slm
# ============================================================================


def test_three_way_python_cpu_cuda_ezkv_parity_and_embedded_slm(tmp_path: Path) -> None:
    """Verify <= 1e-4 logit parity and 0/32 greedy mismatches across Python, CPU, CUDA Graphs ON/OFF, and embedded .slm."""
    ckpt_dir, ref_model = _build_synthetic_qwen3_checkpoint(
        tmp_path / "ckpt", m_stages=5, tied_embeddings=True, seed=20261226
    )
    slm_path = tmp_path / "tiny_qwen3_ezkv_sidecar.slm"
    _export_slm(ckpt_dir, slm_path, with_mips=True, with_kvhist=False)

    sink = 4
    recency = 16
    calib = _make_random_ezkv(slm_path, num_layers=2, num_kv_heads=2, sink_tokens=sink, recency_tokens=recency)
    ezkv_path = tmp_path / "tiny_qwen3.ezkv"
    save_ezkv(ezkv_path, calib)

    # Prompt of 40 tokens + 32 generated tokens = 72 total tokens -> exercises Zone 0 [0..4),
    # Zone 1 [4..24) during prefill -> [4..56) during decode, and rolling Zone 2 [tot-16..tot)!
    rng = np.random.default_rng(77)
    prompt_ids = [int(x) for x in rng.integers(1, 250, size=40)]
    n_predict = 32

    # 1. Python Reference (exact causal 3-zone FP16 + quantize_dequantize_ezkv_layer)
    # Step token-by-token through the prompt so each causal query position `pos` sees
    # exact causal recency `[max(sink, pos+1-recency) .. pos]` matching CPU & CUDA kernels!
    py_ids: list[int] = []
    py_prefill_logits: np.ndarray | None = None
    with torch.no_grad():
        past = _EzKvRefCache(calib, rope_theta=1000000.0)
        for tok in prompt_ids:
            out = ref_model(input_ids=torch.tensor([[tok]], dtype=torch.long), past_key_values=past, use_cache=True)
            py_prefill_logits = out.logits[0, -1].numpy().astype(np.float32)
        assert py_prefill_logits is not None
        nxt = int(np.argmax(py_prefill_logits))
        py_ids.append(nxt)
        for _ in range(1, n_predict):
            out = ref_model(input_ids=torch.tensor([[nxt]], dtype=torch.long), past_key_values=past, use_cache=True)
            nxt = int(torch.argmax(out.logits[0, -1]).item())
            py_ids.append(nxt)

    # 2. CPU Reference (--backend cpu --lut-mode fp32 --kv-mode ezlattice)
    cpu_logits_bin = tmp_path / "cpu_ezkv_logits.bin"
    p_cpu = _run_cli(
        [
            "--model",
            str(slm_path),
            "--backend",
            "cpu",
            "--lut-mode",
            "fp32",
            "--kv-mode",
            "ezlattice",
            "--kv-calib",
            str(ezkv_path),
            "--threads",
            "4",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
            "--n-predict",
            str(n_predict),
            "--dump-logits",
            str(cpu_logits_bin),
        ]
    )
    assert p_cpu.returncode == 0, f"CPU ezlattice failed:\nSTDOUT:\n{p_cpu.stdout}\nSTDERR:\n{p_cpu.stderr}"
    cpu_res = json.loads(p_cpu.stdout)
    cpu_ids = [int(x) for x in cpu_res["generated_ids"]]
    cpu_logits = np.fromfile(cpu_logits_bin, dtype=np.float32)

    cpu_py_max_diff = float(np.max(np.abs(cpu_logits - py_prefill_logits)))
    cpu_py_cos = _cosine_f64(cpu_logits, py_prefill_logits)
    assert cpu_ids == py_ids, f"CPU vs Python greedy mismatch:\nCPU={cpu_ids}\nPY ={py_ids}"
    assert cpu_py_max_diff <= 1e-4, f"CPU vs Python max abs logit diff={cpu_py_max_diff:.6e} > 1e-4 (cos={cpu_py_cos:.8f})"

    # 3. Embedded kFlagHasEzKv (1 << 6) export round-trip without --kv-calib
    slm_embedded = tmp_path / "tiny_qwen3_ezkv_embedded.slm"
    p_exp = subprocess.run(
        [
            sys.executable,
            str(EXPORTER_PY),
            "--ckpt",
            str(ckpt_dir),
            "--out",
            str(slm_embedded),
            "--device",
            "cpu",
            "--no-with-kvhist",
            "--ezkv",
            str(ezkv_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert p_exp.returncode == 0, f"Embedded ezkv export failed:\n{p_exp.stdout}\n{p_exp.stderr}"
    exp_meta = json.loads(p_exp.stdout)
    assert exp_meta["with_ezkv"] is True
    with slm_embedded.open("rb") as f:
        emb_hdr = f.read(256)
    _, emb_flags = struct.unpack_from("<II", emb_hdr, 8)
    assert (emb_flags & (1 << 6)) != 0, f"kFlagHasEzKv bit missing in header flags={emb_flags:#x}"

    emb_cpu_logits_bin = tmp_path / "emb_cpu_logits.bin"
    p_emb_cpu = _run_cli(
        [
            "--model",
            str(slm_embedded),
            "--backend",
            "cpu",
            "--lut-mode",
            "fp32",
            "--kv-mode",
            "ezlattice",
            "--threads",
            "4",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
            "--n-predict",
            str(n_predict),
            "--dump-logits",
            str(emb_cpu_logits_bin),
        ]
    )
    assert p_emb_cpu.returncode == 0, f"Embedded CPU ezlattice failed:\n{p_emb_cpu.stderr}"
    assert [int(x) for x in json.loads(p_emb_cpu.stdout)["generated_ids"]] == py_ids
    emb_cpu_logits = np.fromfile(emb_cpu_logits_bin, dtype=np.float32)
    assert float(np.max(np.abs(emb_cpu_logits - cpu_logits))) <= 1e-6

    if not HAS_CUDA:
        return

    # 4. CUDA sm_89 Graphs ON & Graphs OFF (sidecar .ezkv)
    # Test exact FP32 LUT prefill (`<= 1e-4` 3-way parity) AND default WMMA prefill (`0/32` greedy, `cos >= 0.999`).
    cuda_logits_by_tag: dict[str, np.ndarray] = {}
    for extra_flags, tag in (
        (["--prefill-mode", "lut"], "graphs_on"),
        (["--prefill-mode", "lut", "--no-cuda-graph"], "graphs_off"),
    ):
        lg_bin = tmp_path / f"cuda_ezkv_{tag}.bin"
        p_cu = _run_cuda_cli(
            [
                "--model",
                str(slm_path),
                "--backend",
                "cuda",
                "--kv-mode",
                "ezlattice",
                "--kv-calib",
                str(ezkv_path),
                "--prompt-ids",
                ",".join(str(x) for x in prompt_ids),
                "--n-predict",
                str(n_predict),
                "--dump-logits",
                str(lg_bin),
                *extra_flags,
            ]
        )
        assert p_cu.returncode == 0, f"CUDA ({tag}) ezlattice failed:\nSTDOUT:\n{p_cu.stdout}\nSTDERR:\n{p_cu.stderr}"
        cu_ids = [int(x) for x in json.loads(p_cu.stdout)["generated_ids"]]
        cu_logits = np.fromfile(lg_bin, dtype=np.float32)
        cuda_logits_by_tag[tag] = cu_logits

        cu_py_diff = float(np.max(np.abs(cu_logits - py_prefill_logits)))
        cu_cpu_diff = float(np.max(np.abs(cu_logits - cpu_logits)))
        assert cu_ids == py_ids, f"CUDA ({tag}) vs Python greedy mismatch:\nCU={cu_ids}\nPY={py_ids}"
        assert cu_py_diff <= 1e-4, f"CUDA ({tag}) vs Python max abs diff={cu_py_diff:.6e} > 1e-4"
        assert cu_cpu_diff <= 1e-4, f"CUDA ({tag}) vs CPU max abs diff={cu_cpu_diff:.6e} > 1e-4"

    # CUDA Graphs ON == CUDA Graphs OFF exact parity
    assert float(np.max(np.abs(cuda_logits_by_tag["graphs_on"] - cuda_logits_by_tag["graphs_off"]))) <= 1e-5

    # Default WMMA Tensor Core prefill smoke (BT=40 >= 32): 0/32 greedy mismatches, high cosine,
    # and strict 0.000000e+00 run-to-run determinism (guards against Zone-2 s_k_post warp races!)
    wmma_bin = tmp_path / "cuda_ezkv_wmma.bin"
    wmma_bin2 = tmp_path / "cuda_ezkv_wmma2.bin"
    for wb in (wmma_bin, wmma_bin2):
        p_wmma = _run_cuda_cli(
            [
                "--model",
                str(slm_path),
                "--backend",
                "cuda",
                "--kv-mode",
                "ezlattice",
                "--kv-calib",
                str(ezkv_path),
                "--prompt-ids",
                ",".join(str(x) for x in prompt_ids),
                "--n-predict",
                str(n_predict),
                "--dump-logits",
                str(wb),
            ]
        )
        assert p_wmma.returncode == 0, f"CUDA WMMA ezlattice failed:\n{p_wmma.stderr}"
        assert [int(x) for x in json.loads(p_wmma.stdout)["generated_ids"]] == py_ids
    wmma_l1 = np.fromfile(wmma_bin, dtype=np.float32)
    wmma_l2 = np.fromfile(wmma_bin2, dtype=np.float32)
    assert np.array_equal(wmma_l1, wmma_l2), f"Non-deterministic CUDA EZ-KV prefill: max_abs={float(np.max(np.abs(wmma_l1 - wmma_l2))):.6e}"
    assert _cosine_f64(wmma_l1, py_prefill_logits) >= 0.999

    # 5. CUDA embedded kFlagHasEzKv without --kv-calib
    emb_cu_bin = tmp_path / "emb_cuda_logits.bin"
    p_emb_cu = _run_cuda_cli(
        [
            "--model",
            str(slm_embedded),
            "--backend",
            "cuda",
            "--prefill-mode",
            "lut",
            "--kv-mode",
            "ezlattice",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
            "--n-predict",
            str(n_predict),
            "--dump-logits",
            str(emb_cu_bin),
        ]
    )
    assert p_emb_cu.returncode == 0, f"Embedded CUDA ezlattice failed:\n{p_emb_cu.stderr}"
    assert [int(x) for x in json.loads(p_emb_cu.stdout)["generated_ids"]] == py_ids
    assert float(np.max(np.abs(np.fromfile(emb_cu_bin, dtype=np.float32) - cuda_logits_by_tag["graphs_on"]))) <= 1e-5

    # 6. CUDA sequential GEMV vs batched verify GEMM parity under --kv-mode ezlattice
    p_gp = _run_cuda_cli(
        [
            "--model",
            str(slm_path),
            "--backend",
            "cuda",
            "--prefill-mode",
            "lut",
            "--kv-mode",
            "ezlattice",
            "--kv-calib",
            str(ezkv_path),
            "--verify-gemm-parity",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
        ]
    )
    assert p_gp.returncode == 0, f"CUDA --verify-gemm-parity (ezlattice) failed:\n{p_gp.stderr}"
    gp = json.loads(p_gp.stdout)
    assert gp["argmax_mismatches"] == 0, gp
    assert float(gp["max_abs_logit_diff"]) <= 1e-4, gp


# ============================================================================
# 3. Fail-Closed Security & v2.2 Backward Compatibility
# ============================================================================


def test_ezkv_fail_closed_security_and_v22_backcompat(tmp_path: Path) -> None:
    """Verify tampered/mismatched .ezkv rejection and 100% v2.2 .slm backward compatibility."""
    ckpt_dir, _ = _build_synthetic_qwen3_checkpoint(tmp_path / "ckpt_sec", m_stages=4, tied_embeddings=True, seed=4242)
    slm_path = tmp_path / "v22_no_ezkv.slm"
    _export_slm(ckpt_dir, slm_path, with_mips=False, with_kvhist=False)

    calib = _make_random_ezkv(slm_path, num_layers=2, num_kv_heads=2, sink_tokens=4, recency_tokens=16, seed=4242)
    good_ezkv = tmp_path / "good.ezkv"
    save_ezkv(good_ezkv, calib)
    raw = bytearray(good_ezkv.read_bytes())

    # 3a. 1-byte tampered payload (SHA-256 must fail closed)
    tampered = bytearray(raw)
    tampered[EZKV_HEADER_SIZE + 5] ^= 0x01
    tampered_path = tmp_path / "tampered.ezkv"
    tampered_path.write_bytes(bytes(tampered))
    p_tamp = _run_cli(
        [
            "--model", str(slm_path), "--backend", "cpu", "--kv-mode", "ezlattice",
            "--kv-calib", str(tampered_path), "--prompt-ids", "1,2,3,4", "--n-predict", "2",
        ]
    )
    assert p_tamp.returncode != 0
    assert "sha-256" in p_tamp.stderr.lower() or "integrity" in p_tamp.stderr.lower(), p_tamp.stderr

    # 3b. Valid SHA-256 but wrong model_sha256_prefix
    wrong_pref = EzKvCalibration(
        profile_id=calib.profile_id,
        num_layers=calib.num_layers,
        num_kv_heads=calib.num_kv_heads,
        head_dim=calib.head_dim,
        sink_tokens=calib.sink_tokens,
        recency_tokens=calib.recency_tokens,
        flags=0,
        model_sha256_prefix=bytes(b ^ 0xFF for b in calib.model_sha256_prefix),
        mu_k_pre=calib.mu_k_pre,
        perm_pairs=calib.perm_pairs,
        top_pair_count=calib.top_pair_count,
        ood_cap_scale=calib.ood_cap_scale,
    )
    wrong_pref_path = tmp_path / "wrong_prefix.ezkv"
    save_ezkv(wrong_pref_path, wrong_pref)
    p_wp = _run_cli(
        [
            "--model", str(slm_path), "--backend", "cpu", "--kv-mode", "ezlattice",
            "--kv-calib", str(wrong_pref_path), "--prompt-ids", "1,2,3,4", "--n-predict", "2",
        ]
    )
    assert p_wp.returncode != 0
    assert "binding" in p_wp.stderr.lower() or "prefix" in p_wp.stderr.lower() or "mismatch" in p_wp.stderr.lower(), p_wp.stderr

    # 3c. Bad magic (with recomputed valid SHA-256)
    bad_magic_body = bytearray(raw[:-32])
    bad_magic_body[0:8] = b"BADM1\x00\x00\x00"
    bad_magic_path = tmp_path / "bad_magic.ezkv"
    bad_magic_path.write_bytes(bytes(bad_magic_body) + hashlib.sha256(bytes(bad_magic_body)).digest())
    p_bm = _run_cli(
        [
            "--model", str(slm_path), "--backend", "cpu", "--kv-mode", "ezlattice",
            "--kv-calib", str(bad_magic_path), "--prompt-ids", "1,2,3,4", "--n-predict", "2",
        ]
    )
    assert p_bm.returncode != 0
    assert "magic" in p_bm.stderr.lower(), p_bm.stderr

    # 3d. Unsupported profile_id=2 (ezlattice3_96B rejected by runtime v2.3.0 64 B silicon profile)
    prof2_body = bytearray(raw[:-32])
    hdr_fields = list(EZKV_HEADER_STRUCT.unpack_from(prof2_body, 0))
    assert hdr_fields[0] == EZKV_MAGIC and hdr_fields[1] == EZKV_VERSION
    hdr_fields[2] = PROFILE_EZLATTICE3_96B
    EZKV_HEADER_STRUCT.pack_into(prof2_body, 0, *hdr_fields)
    prof2_path = tmp_path / "profile2.ezkv"
    prof2_path.write_bytes(bytes(prof2_body) + hashlib.sha256(bytes(prof2_body)).digest())
    p_p2 = _run_cli(
        [
            "--model", str(slm_path), "--backend", "cpu", "--kv-mode", "ezlattice",
            "--kv-calib", str(prof2_path), "--prompt-ids", "1,2,3,4", "--n-predict", "2",
        ]
    )
    assert p_p2.returncode != 0
    assert "profile" in p_p2.stderr.lower(), p_p2.stderr

    # 3e. Missing --kv-calib on v2.2 .slm without kFlagHasEzKv -> fail-closed
    p_miss = _run_cli(
        [
            "--model", str(slm_path), "--backend", "cpu", "--kv-mode", "ezlattice",
            "--prompt-ids", "1,2,3,4", "--n-predict", "2",
        ]
    )
    assert p_miss.returncode != 0

    # 3f. Backward compatibility: v2.2 .slm (no kFlagHasEzKv) runs cleanly under --kv-mode fp16
    p_fp16 = _run_cli(
        [
            "--model", str(slm_path), "--backend", "cpu", "--kv-mode", "fp16",
            "--prompt-ids", "1,2,3,4", "--n-predict", "4",
        ]
    )
    assert p_fp16.returncode == 0, p_fp16.stderr
    assert len(json.loads(p_fp16.stdout)["generated_ids"]) == 4

    # Real cached v2.2 .slm backcompat smoke (if present on workstation)
    real_v22 = REPO_ROOT / "results" / "v2_2" / "ckpt_qwen3_1p7b_k4_8st_ptq" / "qwen3_1p7b_k4_8st_4.06b.slm"
    if real_v22.is_file():
        p_real = _run_cli(
            [
                "--model", str(real_v22), "--backend", "cpu", "--kv-mode", "fp16",
                "--no-verify-sha256", "--max-context", "64", "--threads", "4",
                "--prompt-ids", "151644,872,198,9707,151645", "--n-predict", "4",
            ]
        )
        assert p_real.returncode == 0, f"v2.2 real Qwen3-1.7B backcompat failed:\n{p_real.stderr}"
        assert len(json.loads(p_real.stdout)["generated_ids"]) == 4


# ============================================================================
# 4. Speculative K+1 Verify & --prefix-cache Rollback Parity on CUDA sm_89
# ============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required for sm_89 speculative and prefix-cache tests")
def test_ezkv_cuda_speculative_kplus1_and_prefix_cache_rollback(tmp_path: Path) -> None:
    """Verify 0/32 speculative K+1 greedy mismatches and 0 --prefix-cache rollback mismatches."""
    t_dir, _ = _build_synthetic_qwen3_checkpoint(tmp_path / "t_ckpt", m_stages=5, tied_embeddings=False, seed=6101)
    d_dir, _ = _build_synthetic_qwen3_checkpoint(tmp_path / "d_ckpt", m_stages=4, tied_embeddings=True, seed=6102)
    t_slm = tmp_path / "ez_target.slm"
    d_slm = tmp_path / "ez_draft.slm"
    _export_slm(t_dir, t_slm, with_mips=False, with_kvhist=False)
    _export_slm(d_dir, d_slm, with_mips=False, with_kvhist=False)

    sink = 4
    recency = 16
    t_ezkv = tmp_path / "ez_target.ezkv"
    d_ezkv = tmp_path / "ez_draft.ezkv"
    save_ezkv(t_ezkv, _make_random_ezkv(t_slm, sink_tokens=sink, recency_tokens=recency, seed=6101))
    save_ezkv(d_ezkv, _make_random_ezkv(d_slm, sink_tokens=sink, recency_tokens=recency, seed=6102))

    rng = np.random.default_rng(6103)
    prompt_ids = [int(x) for x in rng.integers(1, 250, size=40)]
    n_predict = 32

    # Reference target-only ezlattice decode
    p_ref = _run_cuda_cli(
        [
            "--model", str(t_slm), "--backend", "cuda", "--kv-mode", "ezlattice",
            "--kv-calib", str(t_ezkv), "--prompt-ids", ",".join(str(x) for x in prompt_ids),
            "--n-predict", str(n_predict),
        ]
    )
    assert p_ref.returncode == 0, p_ref.stderr
    ref_ids = [int(x) for x in json.loads(p_ref.stdout)["generated_ids"]]

    # 4a. Speculative K+1 verify with BOTH target and draft in ezlattice mode
    p_spec_both = _run_cuda_cli(
        [
            "--model", str(t_slm), "--draft-model", str(d_slm), "--draft-k", "3",
            "--backend", "cuda", "--kv-mode", "ezlattice",
            "--kv-calib", str(t_ezkv), "--draft-kv-calib", str(d_ezkv),
            "--prompt-ids", ",".join(str(x) for x in prompt_ids),
            "--n-predict", str(n_predict),
        ]
    )
    assert p_spec_both.returncode == 0, f"Speculative ezlattice (both) failed:\n{p_spec_both.stderr}"
    spec_both_ids = [int(x) for x in json.loads(p_spec_both.stdout)["generated_ids"]]
    assert spec_both_ids == ref_ids, f"Speculative (both ezlattice) mismatch:\nSPEC={spec_both_ids}\nREF ={ref_ids}"

    # 4b. Speculative K+1 verify with draft falling back cleanly to fp16 (no --draft-kv-calib)
    p_spec_fb = _run_cuda_cli(
        [
            "--model", str(t_slm), "--draft-model", str(d_slm), "--draft-k", "3",
            "--backend", "cuda", "--kv-mode", "ezlattice",
            "--kv-calib", str(t_ezkv),
            "--prompt-ids", ",".join(str(x) for x in prompt_ids),
            "--n-predict", str(n_predict),
        ]
    )
    assert p_spec_fb.returncode == 0, f"Speculative ezlattice (draft fp16 fallback) failed:\n{p_spec_fb.stderr}"
    spec_fb_ids = [int(x) for x in json.loads(p_spec_fb.stdout)["generated_ids"]]
    assert spec_fb_ids == ref_ids, f"Speculative (draft fp16 fallback) mismatch:\nSPEC={spec_fb_ids}\nREF ={ref_ids}"

    # 4c. Live --serve --prefix-cache rollback parity across Zone 0 / Zone 1 / Zone 2
    # Use a compact vocab_size=256 byte-level BPE tokenizer matching t_slm's vocab_size=256.
    tok_path = tmp_path / "tokenizer_v256.json"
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
            {"id": s_id, "content": s_tok, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
            for s_tok, s_id in specials
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": vocab_256, "merges": []},
    }
    tok_path.write_text(json.dumps(tok_obj), encoding="utf-8")

    shared_prefix = "abc def ghi jkl " * 4  # 64 byte tokens (populates Zone 0 + Zone 1 + Zone 2)
    req_t1 = {
        "messages": [{"role": "user", "content": shared_prefix + "alpha beta gamma delta"}],
        "max_tokens": 24,
        "temperature": 0.0,
    }
    req_t2 = {
        "messages": [{"role": "user", "content": shared_prefix + "omega sigma tau upsilon"}],
        "max_tokens": 24,
        "temperature": 0.0,
    }

    with _EzKvServeHandle(t_slm, tok_path, t_ezkv, backend="cuda", prefix_cache=True, sink=sink, recency=recency) as srv_pc:
        c1, j1 = srv_pc.post_json("/v1/chat/completions", req_t1)
        assert c1 == 200, j1
        c2, j2_pc = srv_pc.post_json("/v1/chat/completions", req_t2)
        assert c2 == 200, j2_pc
        reused = int(j2_pc["timings"].get("kv_prefix_reused_tokens", 0))
        assert reused >= 20, f"Expected substantial prefix reuse (>= 20), got {j2_pc['timings']}"

    with _EzKvServeHandle(t_slm, tok_path, t_ezkv, backend="cuda", prefix_cache=False, sink=sink, recency=recency) as srv_cold:
        c2_cold, j2_cold = srv_cold.post_json("/v1/chat/completions", req_t2)
        assert c2_cold == 200, j2_cold

    assert j2_pc["choices"][0]["message"]["content"] == j2_cold["choices"][0]["message"]["content"], (
        f"--prefix-cache ezlattice rollback mismatch:\n"
        f"PC  ={j2_pc['choices'][0]['message']['content']!r}\n"
        f"COLD={j2_cold['choices'][0]['message']['content']!r}"
    )
