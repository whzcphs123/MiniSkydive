"""Fast ASR clients: Switchable local voice models (sherpa-onnx / faster-whisper / funasr), remote HTTP/WS, and Mock."""
from __future__ import annotations

import asyncio
import io
import json
import os
import re
import sys
import threading
import time
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Protocol, runtime_checkable
from urllib.parse import urlencode

import httpx
import numpy as np

from ..config import ASRConfig

DEFAULT_LOCAL_ASR_MODEL = "sensevoice-int8"

_HF_MIRRORS = (
    "https://hf-mirror.com",
    "https://huggingface.co",
)

LOCAL_ASR_MODELS: dict[str, dict[str, Any]] = {
    "sensevoice-int8": {
        "id": "sensevoice-int8",
        "label": "SenseVoice-Small int8",
        "backend": "sensevoice",
        "dir_name": "sensevoice",
        "repo": "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        "files": ("tokens.txt", "model.int8.onnx"),
        "languages": "zh/en/ja/ko/yue",
        "description": "Fast on-device multilingual ASR (default, ~228 MB).",
    },
    "paraformer-zh": {
        "id": "paraformer-zh",
        "label": "Paraformer-zh int8",
        "backend": "paraformer",
        "dir_name": "paraformer-zh",
        "repo": "csukuangfj/sherpa-onnx-paraformer-zh-2023-09-14",
        "files": ("tokens.txt", "model.int8.onnx"),
        "languages": "zh/en",
        "description": "High-accuracy Chinese/English offline ASR (~226 MB).",
    },
    "whisper-tiny": {
        "id": "whisper-tiny",
        "label": "Whisper Tiny int8",
        "backend": "whisper",
        "dir_name": "whisper-tiny",
        "repo": "csukuangfj/sherpa-onnx-whisper-tiny",
        "files": ("tiny-encoder.int8.onnx", "tiny-decoder.int8.onnx", "tiny-tokens.txt"),
        "languages": "multilingual",
        "description": "Compact multilingual Whisper model (~110 MB).",
    },
    "whisper-base": {
        "id": "whisper-base",
        "label": "Whisper Base int8",
        "backend": "whisper",
        "dir_name": "whisper-base",
        "repo": "csukuangfj/sherpa-onnx-whisper-base",
        "files": ("base-encoder.int8.onnx", "base-decoder.int8.onnx", "base-tokens.txt"),
        "languages": "multilingual",
        "description": "Balanced multilingual Whisper model (~190 MB).",
    },
    "whisper-small": {
        "id": "whisper-small",
        "label": "Whisper Small int8",
        "backend": "whisper",
        "dir_name": "whisper-small",
        "repo": "csukuangfj/sherpa-onnx-whisper-small",
        "files": ("small-encoder.int8.onnx", "small-decoder.int8.onnx", "small-tokens.txt"),
        "languages": "multilingual",
        "description": "Higher-accuracy multilingual Whisper model (~490 MB).",
    },
}

_SENSEVOICE_FILES = LOCAL_ASR_MODELS["sensevoice-int8"]["files"]
_SENSEVOICE_MIRRORS = tuple(
    f"{host}/{LOCAL_ASR_MODELS['sensevoice-int8']['repo']}/resolve/main" for host in _HF_MIRRORS
)


def normalize_local_model_id(raw: str | None) -> str:
    val = (raw or "").strip()
    if not val:
        return DEFAULT_LOCAL_ASR_MODEL
    low = val.lower()
    if low in ("sensevoice", "sensevoice-small", "sensevoice-small-int8", "funaudiollm/sensevoicesmall"):
        return "sensevoice-int8"
    if low in ("paraformer", "paraformer-zh-int8"):
        return "paraformer-zh"
    if low in ("whisper-tiny-int8",):
        return "whisper-tiny"
    if low in ("whisper-base-int8",):
        return "whisper-base"
    if low in ("whisper-small-int8",):
        return "whisper-small"
    if low in LOCAL_ASR_MODELS:
        return low
    return val


def pcm_to_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _models_root_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Skydive-Agent" / "models"
    if sys.platform == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA")
        base = Path(local_appdata) if local_appdata else (Path.home() / "AppData" / "Local")
        return base / "MiniSkydive" / "models"
    return Path.home() / ".cache" / "skydive-agent" / "models"


def default_local_asr_dir(model_id: str = DEFAULT_LOCAL_ASR_MODEL) -> Path:
    norm = normalize_local_model_id(model_id)
    spec = LOCAL_ASR_MODELS.get(norm)
    sub = spec["dir_name"] if spec else re.sub(r"[^A-Za-z0-9._-]+", "_", norm).strip("._-") or "custom"
    return _models_root_dir() / sub


def _has_model_files(model_dir: Path, model_id: str) -> bool:
    if not model_dir.is_dir():
        return False
    norm = normalize_local_model_id(model_id)
    spec = LOCAL_ASR_MODELS.get(norm)
    if spec:
        return all((model_dir / f).is_file() and (model_dir / f).stat().st_size > 0 for f in spec["files"])
    return _detect_sherpa_files(model_dir, norm) is not None


def _detect_sherpa_files(model_dir: Path, model_id: str = "") -> dict[str, Any] | None:
    """Auto-detect sherpa-onnx model architecture & file paths in a local directory."""
    if not model_dir.is_dir():
        return None
    norm = normalize_local_model_id(model_id)
    low_id = norm.lower()
    low_dir = model_dir.name.lower()

    # Whisper encoder/decoder/tokens layout
    enc_files = sorted(model_dir.glob("*encoder*.onnx"))
    dec_files = sorted(model_dir.glob("*decoder*.onnx"))
    tok_files = sorted(model_dir.glob("*tokens*.txt"))
    if enc_files and dec_files and tok_files:
        enc = next((p for p in enc_files if "int8" in p.name), enc_files[0])
        dec = next((p for p in dec_files if "int8" in p.name), dec_files[0])
        return {"backend": "whisper", "encoder": enc, "decoder": dec, "tokens": tok_files[0]}

    # Single-file ONNX layout (SenseVoice / Paraformer)
    tokens_path = model_dir / "tokens.txt"
    model_path = model_dir / "model.int8.onnx"
    if not model_path.is_file():
        model_path = model_dir / "model.onnx"
    if model_path.is_file() and tokens_path.is_file():
        backend = "paraformer" if ("paraformer" in low_id or "paraformer" in low_dir) else "sensevoice"
        return {"backend": backend, "model": model_path, "tokens": tokens_path}

    return None


def resolve_local_asr_dir(model_id: str = DEFAULT_LOCAL_ASR_MODEL, configured: str = "") -> Path:
    """Locate cached, configured, or bundled local ASR model directory."""
    norm = normalize_local_model_id(model_id)
    spec = LOCAL_ASR_MODELS.get(norm)
    sub = spec["dir_name"] if spec else re.sub(r"[^A-Za-z0-9._-]+", "_", norm).strip("._-") or "custom"
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    if env_dir := os.environ.get("SKYDIVE_LOCAL_ASR_DIR"):
        candidates.append(Path(env_dir).expanduser())
    # Bundled inside standalone macOS .app / Windows / Linux dir (`models/<sub_dir>`)
    try:
        cwd_models = Path.cwd() / "models" / sub
        if cwd_models.is_dir():
            candidates.append(cwd_models)
    except OSError:
        pass
    pkg_dir = Path(__file__).resolve()
    for parent in pkg_dir.parents:
        res_models = parent / "models" / sub
        if res_models.is_dir():
            candidates.append(res_models)
            break
    candidates.append(default_local_asr_dir(norm))
    for cand in candidates:
        if _has_model_files(cand, norm):
            return cand
    return candidates[0] if configured else default_local_asr_dir(norm)


def resolve_sensevoice_dir(configured: str = "") -> Path:
    """Locate cached or bundled SenseVoice-Small int8 model directory (compat wrapper)."""
    return resolve_local_asr_dir(DEFAULT_LOCAL_ASR_MODEL, configured)


def ensure_local_asr_model(model_id: str, model_dir: Path) -> Path:
    """Ensure preset local ASR model files exist locally, downloading on first run if needed."""
    norm = normalize_local_model_id(model_id)
    spec = LOCAL_ASR_MODELS.get(norm)
    if spec is None:
        if _detect_sherpa_files(model_dir, norm) is not None:
            return model_dir
        raise FileNotFoundError(f"Custom local ASR model files not found in {model_dir}")
    model_dir.mkdir(parents=True, exist_ok=True)
    missing = [f for f in spec["files"] if not (model_dir / f).is_file() or (model_dir / f).stat().st_size == 0]
    if not missing:
        return model_dir
    mirrors = tuple(f"{host}/{spec['repo']}/resolve/main" for host in _HF_MIRRORS)
    for fname in missing:
        dst = model_dir / fname
        tmp = model_dir / f".{fname}.part"
        last_err: Exception | None = None
        for base in mirrors:
            url = f"{base}/{fname}"
            try:
                print(f"[ASR] Downloading local model {spec['label']} ({fname}) -> {dst} ...", flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "MiniSkydive/0.2"})
                with urllib.request.urlopen(req, timeout=30) as resp, tmp.open("wb") as out:
                    while chunk := resp.read(256 * 1024):
                        out.write(chunk)
                tmp.replace(dst)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                tmp.unlink(missing_ok=True)
        if last_err is not None:
            raise RuntimeError(f"Failed to download local ASR model {norm} ({fname}): {last_err}") from last_err
    return model_dir


def ensure_sensevoice_model(model_dir: Path) -> Path:
    """Ensure `model.int8.onnx` and `tokens.txt` exist locally (compat wrapper)."""
    return ensure_local_asr_model(DEFAULT_LOCAL_ASR_MODEL, model_dir)


def list_local_asr_models(configured_dir: str = "") -> list[dict[str, Any]]:
    """Return available preset local voice models with local cache/installed status."""
    out: list[dict[str, Any]] = []
    for mid, spec in LOCAL_ASR_MODELS.items():
        resolved = resolve_local_asr_dir(mid, configured_dir if mid == DEFAULT_LOCAL_ASR_MODEL else "")
        out.append(
            {
                "id": mid,
                "label": spec["label"],
                "backend": spec["backend"],
                "languages": spec["languages"],
                "description": spec["description"],
                "installed": _has_model_files(resolved, mid),
                "path": str(resolved),
            }
        )
    if configured_dir:
        cdir = Path(configured_dir).expanduser()
        detected = _detect_sherpa_files(cdir, "custom")
        out.append(
            {
                "id": "custom",
                "label": f"Custom ({cdir.name})",
                "backend": detected["backend"] if detected else "unknown",
                "languages": "custom",
                "description": f"Local model directory: {cdir}",
                "installed": detected is not None,
                "path": str(cdir),
            }
        )
    return out


@dataclass(frozen=True)
class ASREvent:
    text: str
    is_final: bool = True
    elapsed_ms: float = 0.0


@runtime_checkable
class FastASR(Protocol):
    name: str

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent: ...


class LocalSpeechASR:
    """Switchable on-device ASR supporting sherpa-onnx (SenseVoice/Paraformer/Whisper), faster-whisper, and funasr."""

    def __init__(self, cfg: ASRConfig, *, auto_download: bool = True):
        self.cfg = cfg
        self.auto_download = auto_download
        self._model_id = normalize_local_model_id(getattr(cfg, "local_model", DEFAULT_LOCAL_ASR_MODEL))
        self._configured_dir = (cfg.local_model_dir or "").strip()
        self._language = (cfg.language or "").strip()
        self._recognizer: Any = None
        self._backend_kind: str = ""
        self._lock = threading.Lock()
        self._model_dir: Path | None = None

    @property
    def config_signature(self) -> tuple[str, str, str]:
        return (
            normalize_local_model_id(self._model_id),
            self._configured_dir,
            self._language,
        )

    @property
    def name(self) -> str:
        return f"local:{self._model_id}"

    def _ensure_loaded_sync(self) -> Any:
        if self._recognizer is not None:
            return self._recognizer
        with self._lock:
            if self._recognizer is not None:
                return self._recognizer
            t0 = time.perf_counter()
            mid = self._model_id
            low_mid = mid.lower()

            if low_mid.startswith("faster-whisper:"):
                fw_name = mid.split(":", 1)[1].strip() or self._configured_dir or "base"
                try:
                    from faster_whisper import WhisperModel
                except ImportError as exc:
                    raise RuntimeError(
                        "Local faster-whisper requires `faster-whisper` (install with `pip install faster-whisper`)."
                    ) from exc
                self._recognizer = WhisperModel(fw_name, device="cpu", compute_type="int8")
                self._backend_kind = "faster-whisper"
                print(
                    f"[ASR] Loaded faster-whisper ({fw_name}) in {(time.perf_counter() - t0) * 1000:.0f}ms",
                    flush=True,
                )
                return self._recognizer

            if low_mid.startswith("funasr:"):
                fun_name = mid.split(":", 1)[1].strip() or self._configured_dir or "paraformer-zh"
                try:
                    from funasr import AutoModel
                except ImportError as exc:
                    raise RuntimeError(
                        "Local FunASR requires `funasr` (install with `pip install funasr`)."
                    ) from exc
                self._recognizer = AutoModel(model=fun_name, device="cpu", disable_update=True)
                self._backend_kind = "funasr"
                print(
                    f"[ASR] Loaded FunASR ({fun_name}) in {(time.perf_counter() - t0) * 1000:.0f}ms",
                    flush=True,
                )
                return self._recognizer

            try:
                import sherpa_onnx
            except ImportError as exc:
                raise RuntimeError(
                    "Built-in local ASR requires `sherpa-onnx` (install with `pip install sherpa-onnx`)."
                ) from exc
            model_dir = resolve_local_asr_dir(mid, self._configured_dir)
            if self.auto_download and mid in LOCAL_ASR_MODELS:
                ensure_local_asr_model(mid, model_dir)
            info = _detect_sherpa_files(model_dir, mid)
            if info is None:
                raise FileNotFoundError(f"Local ASR model files for {mid!r} not found in {model_dir}")
            threads = max(2, min(4, os.cpu_count() or 4))
            kind = info["backend"]
            if kind == "whisper":
                self._recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
                    encoder=str(info["encoder"]),
                    decoder=str(info["decoder"]),
                    tokens=str(info["tokens"]),
                    language=self._language or "",
                    task="transcribe",
                    num_threads=threads,
                    debug=False,
                )
            elif kind == "paraformer":
                self._recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
                    paraformer=str(info["model"]),
                    tokens=str(info["tokens"]),
                    num_threads=threads,
                    debug=False,
                )
            else:
                self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(info["model"]),
                    tokens=str(info["tokens"]),
                    num_threads=threads,
                    language=self._language or "",
                    use_itn=True,
                    debug=False,
                )
            self._backend_kind = f"sherpa:{kind}"
            self._model_dir = model_dir
            print(
                f"[ASR] Loaded local {mid} ({kind}) in {(time.perf_counter() - t0) * 1000:.0f}ms ({model_dir})",
                flush=True,
            )
            return self._recognizer

    def _transcribe_sync(self, pcm: bytes, rate: int) -> str:
        if len(pcm) < 320:
            return ""
        rec = self._ensure_loaded_sync()
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        with self._lock:
            if self._backend_kind == "faster-whisper":
                segs, _ = rec.transcribe(samples, language=self._language or None, beam_size=1)
                return "".join(s.text for s in segs).strip()
            if self._backend_kind == "funasr":
                res = rec.generate(input=samples, fs=rate, language=self._language or "auto", use_itn=True)
                return re.sub(r"<\|[^|]+\|>", "", str(res[0].get("text", ""))).strip() if res else ""
            stream = rec.create_stream()
            stream.accept_waveform(rate, samples)
            rec.decode_stream(stream)
            return str(stream.result.text or "").strip()

    async def prewarm(self) -> None:
        await asyncio.to_thread(self._ensure_loaded_sync)

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        t0 = time.perf_counter()
        text = await asyncio.to_thread(self._transcribe_sync, pcm, rate)
        return ASREvent(text=text, is_final=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    async def aclose(self) -> None:
        with self._lock:
            self._recognizer = None


class LocalSenseVoiceASR(LocalSpeechASR):
    """Built-in on-device bilingual streaming ASR (compat alias for LocalSpeechASR)."""

    def __init__(self, cfg: ASRConfig, *, auto_download: bool = True):
        super().__init__(cfg, auto_download=auto_download)


class HttpFastASR:
    def __init__(self, cfg: ASRConfig, *, http_client: httpx.AsyncClient | None = None):
        self.cfg = cfg
        self.name = f"http:{cfg.model}"
        self._owns = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(cfg.timeout_s, connect=5.0))

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        t0 = time.perf_counter()
        headers = {}
        if key := self.cfg.api_key():
            headers["Authorization"] = f"Bearer {key}"
        data: dict[str, str] = {"model": self.cfg.model}
        if self.cfg.language:
            data["language"] = self.cfg.language
        resp = await self._client.post(
            self.cfg.endpoint,
            headers=headers,
            data=data,
            files={"file": ("utterance.wav", pcm_to_wav(pcm, rate), "audio/wav")},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise RuntimeError(f"ASR HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            payload = resp.json()
            text = str(payload.get("text") or "").strip() if isinstance(payload, dict) else str(payload).strip()
        except Exception:
            text = resp.text.strip()
        return ASREvent(text=text, is_final=True, elapsed_ms=elapsed_ms)

    async def aclose(self) -> None:
        if self._owns:
            await self._client.aclose()


async def _ws_connect(url: str, headers: dict[str, str]):
    import websockets

    return await websockets.connect(url, additional_headers=headers or None, open_timeout=10.0)


class WebSocketStreamingASR:
    def __init__(self, cfg: ASRConfig, *, connect: Callable[[str, dict[str, str]], Any] = _ws_connect):
        self.cfg = cfg
        self.name = f"ws:{cfg.model}"
        self._connect = connect

    def _ws_url(self, rate: int) -> str:
        url = self.cfg.endpoint
        if url.startswith("http://"):
            url = "ws://" + url[len("http://") :]
        elif url.startswith("https://"):
            url = "wss://" + url[len("https://") :]
        qs = urlencode({"model": self.cfg.model, "sample_rate": rate, "language": self.cfg.language})
        return f"{url}{'&' if '?' in url else '?'}{qs}"

    async def stream_utterance(self, pcm_chunks: AsyncIterator[bytes], rate: int) -> AsyncIterator[ASREvent]:
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {k}"} if (k := self.cfg.api_key()) else {}
        ws = await self._connect(self._ws_url(rate), headers)

        async def sender() -> None:
            async for chunk in pcm_chunks:
                if chunk:
                    await ws.send(chunk)
            await ws.send(json.dumps({"type": "eof"}))

        send_task = asyncio.create_task(sender())
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                text = (msg.get("final") or msg.get("text") or msg.get("transcript") or msg.get("partial") or "").strip()
                if not text:
                    continue
                is_final = bool(msg.get("is_final") or msg.get("final") or msg.get("type") == "final")
                yield ASREvent(text=text, is_final=is_final, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            await send_task
        finally:
            if not send_task.done():
                send_task.cancel()
                await asyncio.gather(send_task, return_exceptions=True)
            await ws.close()

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        t0 = time.perf_counter()

        async def one_shot() -> AsyncIterator[bytes]:
            step = max(2, int(rate * 0.1) * 2)
            for i in range(0, len(pcm), step):
                yield pcm[i : i + step]

        finals: list[str] = []
        last_partial = ""
        async for ev in self.stream_utterance(one_shot(), rate):
            if ev.is_final:
                finals.append(ev.text)
                last_partial = ""
            else:
                last_partial = ev.text
        text = " ".join([*finals, *([last_partial] if last_partial else [])]).strip()
        return ASREvent(text=text, is_final=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)


class DynamicASR:
    """Hot-swappable ASR dispatcher that follows live `ASRConfig` mode and local model updates without restart."""

    def __init__(
        self,
        cfg: ASRConfig,
        *,
        local_asr: LocalSpeechASR | None = None,
        local_factory: Callable[[ASRConfig], LocalSpeechASR] | None = None,
        http_asr: HttpFastASR | None = None,
        ws_asr: WebSocketStreamingASR | None = None,
    ):
        self.cfg = cfg
        self._local = local_asr
        self._local_factory = local_factory or (lambda c: LocalSpeechASR(c))
        self._http = http_asr
        self._ws = ws_asr

    def _effective_mode(self) -> str:
        mode = (self.cfg.mode or "local").strip().lower()
        if mode == "auto":
            return "http" if self.cfg.api_key() else "local"
        return mode

    def _local_signature(self) -> tuple[str, str, str]:
        return (
            normalize_local_model_id(getattr(self.cfg, "local_model", DEFAULT_LOCAL_ASR_MODEL)),
            (self.cfg.local_model_dir or "").strip(),
            (self.cfg.language or "").strip(),
        )

    def reset_local(self) -> None:
        self._local = None

    @property
    def name(self) -> str:
        m = self._effective_mode()
        if m == "local":
            return f"local:{normalize_local_model_id(getattr(self.cfg, 'local_model', DEFAULT_LOCAL_ASR_MODEL))}"
        if m == "ws":
            return f"ws:{self.cfg.model}"
        if m == "mock":
            return "mock"
        return f"http:{self.cfg.model}"

    def _active_backend(self) -> FastASR:
        m = self._effective_mode()
        if m == "local":
            sig = self._local_signature()
            if self._local is None or getattr(self._local, "config_signature", None) != sig:
                self._local = self._local_factory(self.cfg)
            return self._local
        if m == "ws":
            if self._ws is None:
                self._ws = WebSocketStreamingASR(self.cfg)
            return self._ws
        if m == "mock":
            return MockASR()
        if self._http is None:
            self._http = HttpFastASR(self.cfg)
        return self._http

    async def prewarm(self) -> None:
        if self._effective_mode() == "local":
            backend = self._active_backend()
            if hasattr(backend, "prewarm"):
                await backend.prewarm()  # type: ignore[attr-defined]

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        return await self._active_backend().transcribe(pcm, rate)

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
        if self._local is not None:
            await self._local.aclose()


class MockASR:
    def __init__(self, text: str = "Open the browser and search"):
        self.text = text
        self.name = "mock"
        self.calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> ASREvent:
        self.calls += 1
        return ASREvent(text=self.text, is_final=True, elapsed_ms=1.0)


def make_asr(cfg: ASRConfig) -> FastASR:
    mode = cfg.mode.strip().lower()
    if mode == "mock":
        return MockASR()
    if mode in ("local", "http", "ws", "auto"):
        return DynamicASR(cfg)
    raise ValueError(f"unknown ASR mode: {cfg.mode!r}")
