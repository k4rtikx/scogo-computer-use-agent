"""CPU speech recognition with sample-timed Silero VAD.

SenseVoice redecodes a growing waveform for captions. Paraformer uses an
online recognizer. Only an endpoint or an explicit flush can finish speech.
"""

from __future__ import annotations

from collections import deque
import importlib.util
import io
import logging
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import urllib.request
from typing import Any, Iterator
import wave

try:
    import numpy as np
except ImportError:  # Base installations can still use the gateway without local speech.
    np = None

from ..config import default_home

logger = logging.getLogger("openskydive.gateway.streaming_asr")

SAMPLE_RATE = 16000
VAD_WINDOW_SAMPLES = 512  # 32 ms @ 16 kHz (Silero VAD native frame)
DEFAULT_PARAFORMER_REPO = "csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en"
DEFAULT_SENSEVOICE_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
DEFAULT_SILERO_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)
DEFAULT_MODEL_SUBDIR = "streaming-paraformer-bilingual-zh-en"
DEFAULT_SENSEVOICE_SUBDIR = "sense-voice-zh-en-ja-ko-yue-int8"

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_FILLER_ONLY_SET = {
    "呃",
    "嗯",
    "啊",
    "哦",
    "噢",
    "额",
    "唔",
    "唉",
    "uh",
    "um",
    "ah",
    "er",
    "hm",
    "hmm",
    "he",
    "ha",
    "oh",
    "eh",
    "the",
    "a",
    "an",
    "to",
    "of",
    "it",
    "is",
    "in",
    "and",
    "or",
    "so",
    "but",
    "this",
    "that",
    "my",
    "you",
    "we",
}
_REPEATED_CHAR_HALLUCINATION_RE = re.compile(r"^(.)\1{2,}$")


def sherpa_onnx_installed() -> bool:
    return np is not None and importlib.util.find_spec("sherpa_onnx") is not None


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError("Local streaming speech requires NumPy. Install openskydive[asr].")


def default_sherpa_models_dir() -> Path:
    env = (os.environ.get("OPENSKYDIVE_SHERPA_DIR") or "").strip()
    if env:
        return Path(env).expanduser()
    return default_home() / "models" / "sherpa-onnx"


def _find_model_files(base_dir: Path) -> tuple[Path, Path, Path, Path] | None:
    """Return (encoder, decoder, tokens, silero_vad) if all exist and are non-empty."""
    candidates = [base_dir, base_dir / DEFAULT_MODEL_SUBDIR]
    for model_dir in candidates:
        tokens = model_dir / "tokens.txt"
        encoder = model_dir / "encoder.int8.onnx"
        if not encoder.exists():
            encoder = model_dir / "encoder.onnx"
        decoder = model_dir / "decoder.int8.onnx"
        if not decoder.exists():
            decoder = model_dir / "decoder.onnx"
        if tokens.exists() and encoder.exists() and decoder.exists():
            vad = base_dir / "silero_vad.onnx"
            if not vad.exists():
                vad = model_dir / "silero_vad.onnx"
            if vad.exists() and vad.stat().st_size > 0:
                return encoder, decoder, tokens, vad
    return None


def ensure_sherpa_models(base_dir: Path | None = None) -> tuple[Path, Path, Path, Path]:
    """Ensure Streaming Paraformer (bilingual ZH/EN int8) and Silero VAD ONNX files exist."""
    root = (base_dir or default_sherpa_models_dir()).expanduser()
    found = _find_model_files(root)
    if found is not None:
        return found

    para_dir = root / DEFAULT_MODEL_SUBDIR
    para_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "huggingface_hub is required to auto-download sherpa-onnx Streaming Paraformer weights"
        ) from exc

    for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt"):
        dest = para_dir / fname
        if not dest.exists() or dest.stat().st_size == 0:
            logger.info("Downloading %s/%s -> %s", DEFAULT_PARAFORMER_REPO, fname, dest)
            hf_hub_download(
                repo_id=DEFAULT_PARAFORMER_REPO,
                filename=fname,
                local_dir=str(para_dir),
            )

    vad_path = root / "silero_vad.onnx"
    if not vad_path.exists() or vad_path.stat().st_size == 0:
        logger.info("Downloading silero_vad.onnx -> %s", vad_path)
        urllib.request.urlretrieve(DEFAULT_SILERO_VAD_URL, str(vad_path))

    found = _find_model_files(root)
    if found is None:
        raise RuntimeError(f"Failed to locate downloaded sherpa-onnx models under {root}")
    return found


def pcm16_bytes_to_float32(pcm16: bytes) -> np.ndarray:
    """Convert raw 16 kHz mono PCM16LE bytes into a float32 numpy array in [-1, 1]."""
    _require_numpy()
    if len(pcm16) % 2:
        raise ValueError("Incomplete PCM16 sample")
    n = len(pcm16) // 2
    if n <= 0:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(pcm16[: n * 2], dtype="<i2").astype(np.float32) / 32768.0


def wav_bytes_to_float32_16k(audio_bytes: bytes) -> np.ndarray | None:
    """Decode PCM16 WAV bytes directly into a 16 kHz mono float32 numpy array."""
    if np is None or len(audio_bytes) < 44 or audio_bytes[:4] != b"RIFF":
        return None
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sampwidth != 2 or not frames:
            return None
        pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1)
        if rate != SAMPLE_RATE and len(pcm) > 1:
            new_len = max(1, int(round(len(pcm) * float(SAMPLE_RATE) / float(rate))))
            x_old = np.linspace(0.0, 1.0, num=len(pcm), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
        return pcm
    except Exception:  # noqa: BLE001
        return None


# Limit the stop homophone correction to a standalone order or an explicit
# score condition. The recognizer does not know the active shortcut policy.
_STOP_HOMOPHONE = re.compile(
    r"(?P<prefix>(?:(?:超过|达到|到)\s*\d+\s*分(?:的时候|时|后)?)?(?:先|快|就|再)*)"
    r"(?P<verb>[听请]下来|听下)(?P<tail>(?:就行了|吧|呀|啊)?[，,。.！!？?\s]*)$"
)


def _clean_transcript(text: str) -> str:
    """Remove speech tags and isolated noise without rewriting named targets or dictation."""
    cleaned = _SENSEVOICE_TAG_RE.sub("", text or "").strip()
    stripped_punc = cleaned.strip("，,。.！!？?、~… \t\n").lower()
    if not stripped_punc or stripped_punc in _FILLER_ONLY_SET:
        return ""
    if len(stripped_punc) == 1 and stripped_punc.isascii() and stripped_punc.isalpha():
        return ""
    if (_REPEATED_CHAR_HALLUCINATION_RE.match(stripped_punc)
            and not re.fullmatch(r"[上下左右]{1,12}|停+", stripped_punc)):
        return ""
    if stop := _STOP_HOMOPHONE.fullmatch(cleaned):
        return stop["prefix"] + "停" + stop["verb"][1:] + stop["tail"]
    if re.search(r"""["'“”「」『』]|输入|键入|写入|写下|\b(?:type|write|enter)\b""", cleaned, re.I):
        return cleaned
    return " ".join(cleaned.split())


def _find_sensevoice_files(base_dir: Path) -> tuple[Path, Path, Path] | None:
    """Return (model_onnx, tokens_txt, silero_vad_onnx) if all exist."""
    candidates = [base_dir / DEFAULT_SENSEVOICE_SUBDIR, base_dir]
    for model_dir in candidates:
        tokens = model_dir / "tokens.txt"
        model = model_dir / "model.int8.onnx"
        if not model.exists():
            model = model_dir / "model.onnx"
        if tokens.is_file() and tokens.stat().st_size and model.is_file() and model.stat().st_size:
            vad = base_dir / "silero_vad.onnx"
            if not vad.exists():
                vad = model_dir / "silero_vad.onnx"
            if vad.is_file() and vad.stat().st_size > 0:
                return model, tokens, vad
    return None


def cached_sensevoice_dir() -> Path | None:
    """A desktop profile may share the user's model files, never a different explicit override."""
    root = default_sherpa_models_dir()
    if _find_sensevoice_files(root):
        return root
    if not os.getenv("OPENSKYDIVE_SHERPA_DIR", "").strip():
        shared = Path.home() / ".openskydive" / "models" / "sherpa-onnx"
        if root != shared and _find_sensevoice_files(shared):
            return shared
    return None


def ensure_sensevoice_models(base_dir: Path | None = None) -> tuple[Path, Path, Path]:
    """Ensure SenseVoice-Small (ZH/EN/JA/KO/YUE int8) and Silero VAD ONNX files exist."""
    root = (base_dir or default_sherpa_models_dir()).expanduser()
    found = _find_sensevoice_files(root)
    if found is not None:
        return found
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise FileNotFoundError("SenseVoice and Silero VAD are not cached for offline use.")

    sv_dir = root / DEFAULT_SENSEVOICE_SUBDIR
    sv_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "huggingface_hub is required to auto-download sherpa-onnx SenseVoice-Small weights"
        ) from exc

    for fname in ("model.int8.onnx", "tokens.txt"):
        dest = sv_dir / fname
        if not dest.exists() or dest.stat().st_size == 0:
            logger.info("Downloading %s/%s -> %s", DEFAULT_SENSEVOICE_REPO, fname, dest)
            hf_hub_download(
                repo_id=DEFAULT_SENSEVOICE_REPO,
                filename=fname,
                local_dir=str(sv_dir),
            )

    vad_path = root / "silero_vad.onnx"
    if not vad_path.exists() or vad_path.stat().st_size == 0:
        logger.info("Downloading silero_vad.onnx -> %s", vad_path)
        # The client may stop the worker in mid-download. Never expose a
        # partial VAD as a completed model on the next launch.
        with tempfile.NamedTemporaryFile(dir=root, prefix="silero-", suffix=".part", delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            urllib.request.urlretrieve(DEFAULT_SILERO_VAD_URL, str(pending))
            if not pending.stat().st_size:
                raise RuntimeError("Downloaded Silero VAD file is empty.")
            pending.replace(vad_path)
        finally:
            pending.unlink(missing_ok=True)

    found = _find_sensevoice_files(root)
    if found is None:
        raise RuntimeError(f"Failed to locate downloaded SenseVoice models under {root}")
    return found


class _VadInput:
    """Use the media clock even if WebSocket delivery is bursty.

    Feed complete windows in order. Keep less than one window between packets.
    A saturated utterance is never split into independently actionable commands.
    """

    def __init__(self, vad: Any) -> None:
        self.vad = vad
        self.clear()

    def clear(self) -> None:
        self.tail = np.empty(0, dtype=np.float32)
        self.samples = 0
        self.failed = False

    def windows(self, samples: np.ndarray) -> Iterator[tuple[np.ndarray, float, bool]]:
        if self.failed:
            raise ValueError("Audio stream needs a reset after overflow")
        if self.tail.size:
            samples = np.concatenate((self.tail, samples))
        end = samples.size - samples.size % VAD_WINDOW_SAMPLES
        self.tail = samples[end:].copy()
        for start in range(0, end, VAD_WINDOW_SAMPLES):
            frame = samples[start:start + VAD_WINDOW_SAMPLES]
            self.samples += VAD_WINDOW_SAMPLES
            self.vad.accept_waveform(frame)
            speaking = bool(self.vad.is_speech_detected())
            while not self.vad.empty():
                self.vad.pop()
            yield frame, self.samples / SAMPLE_RATE, speaking

    def overflow(self) -> list[dict[str, Any]]:
        self.failed = True
        return [{"type": "vad", "speaking": False},
                {"type": "error", "error": "Speech is too long. Restart and repeat the command."}]


class SenseVoiceVadSession:
    """Per-connection Silero VAD with SenseVoice-Small captions and finals."""

    _STOP_WORDS = {
        "停", "停下", "停止", "别动", "停下吧", "停止吧",
        "stop", "cancel", "abort", "halt", "freeze",
    }

    def __init__(
        self,
        recognizer: Any,
        vad: Any,
        *,
        pre_roll_ms: int = 380,
        idle_silence_ms: int = 450,
        active_silence_ms: int = 330,
        max_utterance_s: float = 15.0,
        partial_interval_ms: int = 220,
        min_partial_speech_ms: int = 300,
        semantic_endpoint: bool = True,
    ) -> None:
        _require_numpy()
        self._recognizer = recognizer
        self._vad = vad
        self._lock = threading.Lock()
        self._input = _VadInput(vad)
        self._pre_roll_frames = max(1, int(round((pre_roll_ms / 1000.0) * SAMPLE_RATE / VAD_WINDOW_SAMPLES)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=self._pre_roll_frames)
        self._speech_frames: list[np.ndarray] = []
        self._in_speech = False
        self._speech_started_at = 0.0
        self._last_speech_at = 0.0
        self._idle_silence_s = max(0.30, float(idle_silence_ms) / 1000.0)
        self._active_silence_s = max(0.28, float(active_silence_ms) / 1000.0)
        self._max_utterance_s = max(3.0, float(max_utterance_s))
        self._agent_active = False
        self._tail_pad = np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32)
        self._partial_interval_s = max(0.0, float(partial_interval_ms) / 1000.0)
        self._min_partial_speech_s = max(0.0, float(min_partial_speech_ms) / 1000.0)
        self._semantic_endpoint = bool(semantic_endpoint)
        self._last_partial_text = ""
        self._last_partial_at = 0.0

    def set_agent_active(self, active: bool) -> None:
        with self._lock:
            self._agent_active = bool(active)

    def reset(self) -> None:
        with self._lock:
            self._vad.reset()
            self._input.clear()
            self._pre_roll.clear()
            self._speech_frames.clear()
            self._in_speech = False
            self._last_partial_text = ""
            self._last_partial_at = 0.0

    def _transcribe_samples(self, samples: np.ndarray) -> str:
        # Pad 250ms trailing silence so SenseVoice's conv/attention receptive field
        # never truncates trailing unvoiced consonants (e.g. "-ox" in "Firefox").
        padded = np.concatenate((samples, self._tail_pad))
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, padded)
        self._recognizer.decode_stream(stream)
        return _clean_transcript(getattr(stream.result, "text", ""))

    def _transcribe_partial(self, samples: np.ndarray) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._recognizer.decode_stream(stream)
        return _clean_transcript(getattr(stream.result, "text", ""))

    def _is_semantic_endpoint(self, text: str) -> bool:
        if not self._semantic_endpoint or not text:
            return False
        # Punctuation on a prefix is predicted. It cannot establish that a
        # command is complete, especially before a spoken correction.
        return text.strip().lower().rstrip("。！？!?.") in self._STOP_WORDS

    def _finalize_locked(self, reason: str = "silence") -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        was_speaking = self._in_speech
        frames = self._speech_frames
        self._speech_frames = []
        self._in_speech = False
        self._last_partial_text = ""
        self._last_partial_at = 0.0
        self._pre_roll.clear()
        while not self._vad.empty():
            self._vad.pop()
        self._vad.reset()

        if was_speaking:
            events.append({"type": "vad", "speaking": False})
        if not frames:
            return events

        audio = np.concatenate(frames) if len(frames) > 1 else frames[0]
        # Ignore ultra-short clicks/pops (< 300 ms total with pre-roll) or quiet ambient leakage.
        rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
        if audio.size < int(SAMPLE_RATE * 0.30) or rms < 0.010:
            return events

        t0 = time.monotonic()
        text = self._transcribe_samples(audio)
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        if text and (reason != "semantic" or self._is_semantic_endpoint(text)):
            events.append(
                {
                    "type": "final",
                    "text": text,
                    "reason": reason,
                    "latency_ms": latency_ms,
                }
            )
        return events

    def feed_pcm16(self, pcm16: bytes) -> list[dict[str, Any]]:
        samples = pcm16_bytes_to_float32(pcm16)
        if samples.size == 0:
            return []
        with self._lock:
            return self._feed_samples_locked(samples)

    def _feed_samples_locked(self, samples: np.ndarray) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for frame, now, speaking in self._input.windows(samples):
            if not self._in_speech:
                if not speaking:
                    self._pre_roll.append(frame)
                    continue
                self._in_speech = True
                self._speech_started_at = now
                self._last_partial_at = now
                self._speech_frames.extend(self._pre_roll)
                self._pre_roll.clear()
                events.append({"type": "vad", "speaking": True})
            self._speech_frames.append(frame)
            if speaking:
                self._last_speech_at = now
            target_silence = self._active_silence_s if self._agent_active else self._idle_silence_s
            silent_for = now - self._last_speech_at
            utt_len = now - self._speech_started_at
            if utt_len >= self._max_utterance_s:
                self._speech_frames.clear()
                self._in_speech = False
                return events + self._input.overflow()
            if not speaking and silent_for >= target_silence:
                events.extend(self._finalize_locked(reason="silence"))
                continue
            if (
                utt_len >= self._min_partial_speech_s
                and (now - self._last_partial_at) >= self._partial_interval_s
            ):
                self._last_partial_at = now
                try:
                    audio = np.concatenate(self._speech_frames) if len(self._speech_frames) > 1 else self._speech_frames[0]
                    partial = self._transcribe_partial(audio)
                except Exception:  # noqa: BLE001
                    partial = ""
                if partial and partial != self._last_partial_text:
                    self._last_partial_text = partial
                    events.append({"type": "partial", "text": partial})
            if silent_for >= 0.12 and self._is_semantic_endpoint(self._last_partial_text):
                events.extend(self._finalize_locked(reason="semantic"))
        return events

    def flush(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self._in_speech and not self._speech_frames:
                if not self._input.failed:
                    self._input.clear()
                    self._pre_roll.clear()
                    self._vad.reset()
                return []
            if self._input.tail.size:
                self._speech_frames.append(self._input.tail)
            self._input.clear()
            return self._finalize_locked(reason="flush")


class SenseVoiceVadASR:
    """Thread-safe factory for SenseVoice-Small (int8) + Silero VAD (~60-100ms CPU, 0 VRAM)."""

    def __init__(
        self,
        *,
        models_dir: str | Path | None = None,
        num_threads: int = 4,
        vad_threshold: float = 0.42,
        min_speech_duration: float = 0.18,
        idle_silence_ms: int = 450,
        active_silence_ms: int = 330,
        partial_interval_ms: int = 220,
    ) -> None:
        def _env_int(name: str, default: int) -> int:
            raw = (os.environ.get(name) or "").strip()
            try:
                return int(raw) if raw else default
            except ValueError:
                return default

        self.models_dir = Path(models_dir).expanduser() if models_dir else default_sherpa_models_dir()
        self.num_threads = max(1, int(num_threads))
        self.vad_threshold = float(vad_threshold)
        self.min_speech_duration = float(min_speech_duration)
        self.idle_silence_ms = _env_int("OPENSKYDIVE_STT_IDLE_SILENCE_MS", int(idle_silence_ms))
        self.active_silence_ms = _env_int("OPENSKYDIVE_STT_ACTIVE_SILENCE_MS", int(active_silence_ms))
        self.partial_interval_ms = _env_int("OPENSKYDIVE_STT_PARTIAL_INTERVAL_MS", int(partial_interval_ms))
        self.semantic_endpoint = (os.environ.get("OPENSKYDIVE_STT_SEMANTIC_ENDPOINT", "1").strip().lower() not in {"0", "false", "no", "off"})
        self._lock = threading.Lock()
        self._recognizer: Any = None
        self._vad_path: Path | None = None

    @property
    def backend_name(self) -> str:
        return "sherpa-onnx:sensevoice-small-int8+silero-vad(cpu)"

    def preload(self) -> bool:
        self._ensure_loaded()
        return True

    def _ensure_loaded(self) -> tuple[Any, Path]:
        if self._recognizer is not None and self._vad_path is not None:
            return self._recognizer, self._vad_path
        with self._lock:
            if self._recognizer is not None and self._vad_path is not None:
                return self._recognizer, self._vad_path
            import sherpa_onnx

            t0 = time.monotonic()
            model_path, tokens_path, vad_path = ensure_sensevoice_models(self.models_dir)
            logger.info("Loading sherpa-onnx SenseVoice-Small (%s) on CPU...", model_path.name)
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_path),
                tokens=str(tokens_path),
                num_threads=self.num_threads,
                sample_rate=SAMPLE_RATE,
                use_itn=True,
                language="auto",
                provider="cpu",
            )
            self._vad_path = vad_path
            logger.info(
                "Loaded sherpa-onnx SenseVoice-Small + Silero VAD in %d ms",
                int((time.monotonic() - t0) * 1000),
            )
            return self._recognizer, self._vad_path

    def create_session(self) -> SenseVoiceVadSession:
        import sherpa_onnx

        recognizer, vad_path = self._ensure_loaded()
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = str(vad_path)
        vad_cfg.silero_vad.threshold = self.vad_threshold
        vad_cfg.silero_vad.min_silence_duration = 0.35
        vad_cfg.silero_vad.min_speech_duration = self.min_speech_duration
        vad_cfg.sample_rate = SAMPLE_RATE
        vad_cfg.num_threads = 1
        vad_cfg.provider = "cpu"
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
        return SenseVoiceVadSession(
            recognizer,
            vad,
            pre_roll_ms=350,
            idle_silence_ms=self.idle_silence_ms,
            active_silence_ms=self.active_silence_ms,
            partial_interval_ms=self.partial_interval_ms,
            semantic_endpoint=self.semantic_endpoint,
        )

    def transcribe_wav_sync(self, audio_bytes: bytes) -> dict[str, Any]:
        """Ultra-fast (~60-100ms CPU) batch transcription of a PCM16 WAV clip via SenseVoice-Small."""
        t0 = time.monotonic()
        try:
            samples = wav_bytes_to_float32_16k(audio_bytes)
            if samples is None or samples.size == 0:
                return {
                    "ok": False,
                    "status": 400,
                    "latency_ms": 0,
                    "text": "",
                    "error": "SenseVoice expects 16-bit PCM WAV audio.",
                    "backend": self.backend_name,
                }
            recognizer, _ = self._ensure_loaded()
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            recognizer.decode_stream(stream)
            text = _clean_transcript(getattr(stream.result, "text", ""))
            ms = int(round((time.monotonic() - t0) * 1000))
            return {
                "ok": True,
                "status": 200,
                "latency_ms": ms,
                "text": text,
                "language": "auto",
                "backend": self.backend_name,
            }
        except Exception as exc:  # noqa: BLE001
            ms = int(round((time.monotonic() - t0) * 1000))
            logger.warning("SenseVoice transcription failed: %s", exc)
            return {
                "ok": False,
                "status": 500,
                "latency_ms": ms,
                "text": "",
                "error": f"SenseVoice STT failed: {type(exc).__name__}: {exc}",
                "backend": self.backend_name,
            }


class StreamingASRSession:
    """Per-WebSocket streaming ASR session combining Silero VAD + OnlineRecognizer."""

    def __init__(
        self,
        recognizer: Any,
        vad: Any | None,
        *,
        pre_roll_ms: int = 320,
        trailing_silence_ms: int = 450,
    ) -> None:
        _require_numpy()
        self._recognizer = recognizer
        self._vad = vad
        self._stream = recognizer.create_stream()
        self._lock = threading.Lock()

        self._input = _VadInput(vad)
        self._pre_roll_frames = max(1, int(round((pre_roll_ms / 1000.0) * SAMPLE_RATE / VAD_WINDOW_SAMPLES)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=self._pre_roll_frames)
        self._trailing_silence_s = max(0.2, float(trailing_silence_ms) / 1000.0)

        self._in_speech = False
        self._speech_started_at = 0.0
        self._last_speech_at = 0.0
        self._last_partial = ""
        self._tail_pad = np.zeros(int(SAMPLE_RATE * 0.4), dtype=np.float32)

    def reset(self) -> None:
        with self._lock:
            self._recognizer.reset(self._stream)
            if self._vad is not None:
                self._vad.reset()
            self._input.clear()
            self._pre_roll.clear()
            self._in_speech = False
            self._last_partial = ""

    def _decode_current(self) -> str:
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        return _clean_transcript(self._recognizer.get_result(self._stream))

    def _finalize_locked(self, reason: str = "endpoint") -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        t0 = time.monotonic()
        # Flush Paraformer encoder lookahead with short silence tail.
        self._stream.accept_waveform(SAMPLE_RATE, self._tail_pad)
        text = self._decode_current()
        self._recognizer.reset(self._stream)
        if self._vad is not None:
            while not self._vad.empty():
                self._vad.pop()
            self._vad.reset()
        was_speaking = self._in_speech
        self._in_speech = False
        self._last_partial = ""
        self._pre_roll.clear()
        if was_speaking:
            events.append({"type": "vad", "speaking": False})
        if text:
            events.append(
                {
                    "type": "final",
                    "text": text,
                    "reason": reason,
                    "latency_ms": int(round((time.monotonic() - t0) * 1000)),
                }
            )
        return events

    def feed_pcm16(self, pcm16: bytes) -> list[dict[str, Any]]:
        """Ingest a 16 kHz mono PCM16LE chunk and return incremental VAD/partial/final events."""
        samples = pcm16_bytes_to_float32(pcm16)
        if samples.size == 0:
            return []
        with self._lock:
            return self._feed_samples_locked(samples)

    def _feed_samples_locked(self, samples: np.ndarray) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if self._vad is None:
            # Pure recognizer endpointing without Silero VAD.
            self._stream.accept_waveform(SAMPLE_RATE, samples)
            text = self._decode_current()
            if text and not self._in_speech:
                self._in_speech = True
                events.append({"type": "vad", "speaking": True})
            if text and text != self._last_partial:
                self._last_partial = text
                events.append({"type": "partial", "text": text})
            if self._recognizer.is_endpoint(self._stream):
                events.extend(self._finalize_locked(reason="recognizer_endpoint"))
            return events

        for frame, now, speaking in self._input.windows(samples):
            if not self._in_speech:
                if not speaking:
                    self._pre_roll.append(frame)
                    continue
                self._in_speech = True
                self._speech_started_at = now
                for first in self._pre_roll:
                    self._stream.accept_waveform(SAMPLE_RATE, first)
                self._pre_roll.clear()
                events.append({"type": "vad", "speaking": True})
            if speaking:
                self._last_speech_at = now
            if now - self._speech_started_at >= 15:
                self._in_speech = False
                self._last_partial = ""
                self._recognizer.reset(self._stream)
                return events + self._input.overflow()

            self._stream.accept_waveform(SAMPLE_RATE, frame)
            text = self._decode_current()
            if text and text != self._last_partial:
                self._last_partial = text
                events.append({"type": "partial", "text": text})

            # Paraformer can report an endpoint during voiced audio. With
            # Silero active, require consecutive silent media samples instead.
            if not speaking and now - self._last_speech_at >= self._trailing_silence_s:
                events.extend(self._finalize_locked(reason="silence"))
        return events

    def flush(self) -> list[dict[str, Any]]:
        """Force-finalize any active utterance (e.g., when user turns off mic)."""
        with self._lock:
            if not self._in_speech and not self._last_partial:
                if not self._input.failed:
                    self._input.clear()
                    self._pre_roll.clear()
                    self._recognizer.reset(self._stream)
                    if self._vad is not None:
                        self._vad.reset()
                return []
            if self._input.tail.size:
                self._stream.accept_waveform(SAMPLE_RATE, self._input.tail)
            self._input.clear()
            return self._finalize_locked(reason="flush")


class SherpaStreamingASR:
    """Thread-safe factory for Streaming Paraformer + Silero VAD sessions & batch WAV fallback."""

    def __init__(
        self,
        *,
        models_dir: str | Path | None = None,
        num_threads: int = 4,
        vad_threshold: float = 0.45,
        min_silence_duration: float = 0.35,
        min_speech_duration: float = 0.12,
        rule2_trailing_silence: float = 0.55,
    ) -> None:
        self.models_dir = Path(models_dir).expanduser() if models_dir else default_sherpa_models_dir()
        self.num_threads = max(1, int(num_threads))
        self.vad_threshold = float(vad_threshold)
        self.min_silence_duration = float(min_silence_duration)
        self.min_speech_duration = float(min_speech_duration)
        self.rule2_trailing_silence = float(rule2_trailing_silence)
        self._lock = threading.Lock()
        self._recognizer: Any = None
        self._vad_path: Path | None = None

    @property
    def backend_name(self) -> str:
        return "sherpa-onnx:streaming-paraformer-zh-en+silero-vad(cpu/int8)"

    def preload(self) -> bool:
        self._ensure_loaded()
        return True

    def _ensure_loaded(self) -> tuple[Any, Path]:
        if self._recognizer is not None and self._vad_path is not None:
            return self._recognizer, self._vad_path
        with self._lock:
            if self._recognizer is not None and self._vad_path is not None:
                return self._recognizer, self._vad_path
            import sherpa_onnx

            t0 = time.monotonic()
            encoder, decoder, tokens, vad_path = ensure_sherpa_models(self.models_dir)
            logger.info("Loading sherpa-onnx Streaming Paraformer (%s) on CPU...", encoder.name)
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                num_threads=self.num_threads,
                sample_rate=SAMPLE_RATE,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=1.2,
                rule2_min_trailing_silence=self.rule2_trailing_silence,
                rule3_min_utterance_length=15.0,
                decoding_method="greedy_search",
                provider="cpu",
            )
            self._vad_path = vad_path
            logger.info(
                "Loaded sherpa-onnx Streaming Paraformer + Silero VAD in %d ms",
                int((time.monotonic() - t0) * 1000),
            )
            return self._recognizer, self._vad_path

    def create_session(self) -> StreamingASRSession:
        import sherpa_onnx

        recognizer, vad_path = self._ensure_loaded()
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = str(vad_path)
        vad_cfg.silero_vad.threshold = self.vad_threshold
        vad_cfg.silero_vad.min_silence_duration = self.min_silence_duration
        vad_cfg.silero_vad.min_speech_duration = self.min_speech_duration
        vad_cfg.sample_rate = SAMPLE_RATE
        vad_cfg.num_threads = 1
        vad_cfg.provider = "cpu"
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
        return StreamingASRSession(
            recognizer,
            vad,
            pre_roll_ms=320,
            trailing_silence_ms=int(round(self.min_silence_duration * 1000)) + 100,
        )

    def transcribe_wav_sync(self, audio_bytes: bytes) -> dict[str, Any]:
        """Fast batch transcription of a PCM16 WAV clip using the same Streaming Paraformer."""
        t0 = time.monotonic()
        try:
            samples = wav_bytes_to_float32_16k(audio_bytes)
            if samples is None or samples.size == 0:
                return {
                    "ok": False,
                    "status": 400,
                    "latency_ms": 0,
                    "text": "",
                    "error": "Sherpa-ONNX expects 16-bit PCM WAV audio.",
                    "backend": self.backend_name,
                }
            recognizer, _ = self._ensure_loaded()
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            stream.accept_waveform(SAMPLE_RATE, np.zeros(int(SAMPLE_RATE * 0.4), dtype=np.float32))
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
            text = _clean_transcript(recognizer.get_result(stream))
            ms = int(round((time.monotonic() - t0) * 1000))
            return {
                "ok": True,
                "status": 200,
                "latency_ms": ms,
                "text": text,
                "language": "zh-en",
                "backend": self.backend_name,
            }
        except Exception as exc:  # noqa: BLE001
            ms = int(round((time.monotonic() - t0) * 1000))
            logger.warning("Sherpa-ONNX transcription failed: %s", exc)
            return {
                "ok": False,
                "status": 500,
                "latency_ms": ms,
                "text": "",
                "error": f"Sherpa-ONNX STT failed: {type(exc).__name__}: {exc}",
                "backend": self.backend_name,
            }
