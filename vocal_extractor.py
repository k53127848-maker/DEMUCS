"""Core vocal separation backend built on Demucs 4.1+."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Callable, Optional

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import imageio_ffmpeg
import numpy as np
import sphn
import torch as th
from demucs.api import Separator, save_audio
from demucs.audio import convert_audio

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}
MODEL_LABELS = {
    "htdemucs": "标准模式（速度快，人声清晰，推荐）",
    "htdemucs_ft": "精细模式（细节更干净，耗时约4倍）",
}


class SeparationCancelledError(Exception):
    """Raised when the user cancels an active vocal separation task."""


def get_device_info() -> tuple[str, str]:
    """Return the preferred torch device and a user-friendly Chinese label."""
    if th.cuda.is_available():
        gpu_name = th.cuda.get_device_name(0)
        return "cuda", f"显卡加速已开启：{gpu_name}"
    return "cpu", "CPU 模式运行（未检测到可用 GPU，速度会较慢）"


def resolve_unique_output_path(output_dir: Path, input_stem: str, output_format: str) -> Path:
    """Build a non-colliding output file path like `<song>_纯人声.wav`."""
    ext = output_format.lower().lstrip(".")
    if ext not in {"wav", "mp3"}:
        raise ValueError(f"不支持的输出格式：{output_format}")

    base_name = f"{input_stem}_纯人声"
    candidate = output_dir / f"{base_name}.{ext}"
    index = 2
    while candidate.exists():
        candidate = output_dir / f"{base_name} ({index}).{ext}"
        index += 1
    return candidate


def _decode_with_ffmpeg(file_path: Path, target_samplerate: int, target_channels: int) -> th.Tensor:
    """Decode any audio file into a `[C, T]` float32 tensor using bundled ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(file_path),
        "-vn",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(target_samplerate),
        "-ac",
        str(target_channels),
        "-",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    result = subprocess.run(
        command,
        capture_output=True,
        check=False,
        creationflags=creationflags,
    )
    if result.returncode != 0 or not result.stdout:
        err_text = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"无法解析音频文件（ffmpeg 解码失败）：{err_text or '未知错误'}")

    pcm = np.frombuffer(result.stdout, dtype=np.float32)
    sample_count = len(pcm) // target_channels
    if sample_count == 0:
        raise RuntimeError("音频文件内容为空，没有检测到有效声音数据。")
    pcm = pcm[: sample_count * target_channels].reshape(sample_count, target_channels).T.copy()
    return th.from_numpy(pcm)


def load_audio_robust(file_path: Path, target_samplerate: int, target_channels: int) -> th.Tensor:
    """Load an audio file using sphn first, falling back to bundled ffmpeg."""
    if not file_path.is_file():
        raise FileNotFoundError(f"找不到音频文件：{file_path}")

    try:
        data, sr = sphn.read(str(file_path))
        wav = th.from_numpy(np.asarray(data, dtype=np.float32))
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.shape[1] == 0:
            raise RuntimeError("音频文件长度为 0。")
        return convert_audio(wav, int(sr), target_samplerate, target_channels)
    except Exception as exc:
        logger.warning("sphn.read failed for %s (%s); falling back to ffmpeg.", file_path, exc)
        return _decode_with_ffmpeg(file_path, target_samplerate, target_channels)


def _compute_progress_percent(info: dict, total_shifts: int) -> int:
    """Convert Demucs segment callback state into an integer percentage [0, 95]."""
    audio_length = max(int(info.get("audio_length") or 1), 1)
    total_models = max(int(info.get("models") or 1), 1)
    shifts = max(int(total_shifts or 1), 1)
    model_idx = int(info.get("model_idx_in_bag") or 0)
    shift_idx = int(info.get("shift_idx") or 0)
    segment_offset = int(info.get("segment_offset") or 0)
    state = info.get("state")

    total_passes = total_models * shifts
    current_pass = model_idx * shifts + shift_idx
    chunk_ratio = min(max(segment_offset / audio_length, 0.0), 1.0)
    if state == "end" and chunk_ratio == 0.0:
        chunk_ratio = 0.05
    overall_ratio = min(max((current_pass + chunk_ratio) / total_passes, 0.0), 1.0)
    return int(round(overall_ratio * 90)) + 5


class VocalExtractor:
    """Manages Demucs model caching and vocals-only audio extraction."""

    def __init__(self) -> None:
        self._separator: Optional[Separator] = None
        self._loaded_model: Optional[str] = None
        self._loaded_device: Optional[str] = None
        self._shifts: int = 1

    def _ensure_separator(
        self,
        model_name: str,
        device: str,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> Separator:
        if (
            self._separator is not None
            and self._loaded_model == model_name
            and self._loaded_device == device
        ):
            return self._separator

        if status_cb:
            status_cb("正在加载 Demucs AI 模型（首次使用会自动下载模型文件，请耐心等待）...")

        separator = Separator(
            model=model_name,
            device=device,
            shifts=self._shifts,
            overlap=0.25,
            split=True,
            progress=False,
        )
        self._separator = separator
        self._loaded_model = model_name
        self._loaded_device = device
        return separator

    def extract_vocals(
        self,
        input_path: Path,
        output_dir: Path,
        output_format: str = "wav",
        model_name: str = "htdemucs",
        progress_cb: Optional[Callable[[int], None]] = None,
        status_cb: Optional[Callable[[str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Path:
        """Separate vocals from `input_path` and save a vocals-only audio file."""
        input_path = Path(input_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        device, _ = get_device_info()
        if progress_cb:
            progress_cb(2)

        separator = self._ensure_separator(model_name, device, status_cb=status_cb)

        if cancel_check and cancel_check():
            raise SeparationCancelledError("已取消提取。")

        if status_cb:
            status_cb("正在读取并解析歌曲音频...")
        if progress_cb:
            progress_cb(5)

        wav = load_audio_robust(input_path, separator.samplerate, separator.audio_channels)

        def _on_chunk_progress(info: dict) -> None:
            if cancel_check and cancel_check():
                raise KeyboardInterrupt("User cancelled vocal extraction.")
            if progress_cb and info.get("state") in {"start", "end"}:
                progress_cb(_compute_progress_percent(info, self._shifts))

        separator.update_parameter(callback=_on_chunk_progress)

        if status_cb:
            accel = "显卡加速" if device == "cuda" else "CPU"
            status_cb(f"正在使用 {accel} 分离人声与伴奏，请稍候...")

        try:
            _, separated = separator.separate_tensor(wav, separator.samplerate)
        except KeyboardInterrupt as exc:
            raise SeparationCancelledError("已取消提取。") from exc
        except RuntimeError as exc:
            if device == "cuda" and "out of memory" in str(exc).lower():
                logger.warning("CUDA OOM encountered; retrying with CPU fallback.")
                th.cuda.empty_cache()
                if status_cb:
                    status_cb("显存不足，正在自动切换为 CPU 继续分离人声...")
                separator = self._ensure_separator(model_name, "cpu", status_cb=status_cb)
                separator.update_parameter(callback=_on_chunk_progress)
                try:
                    _, separated = separator.separate_tensor(wav, separator.samplerate)
                except KeyboardInterrupt as inner_exc:
                    raise SeparationCancelledError("已取消提取。") from inner_exc
            else:
                raise
        finally:
            separator.update_parameter(callback=None)

        if "vocals" not in separated:
            raise RuntimeError(f"当前模型输出不包含人声轨道：{list(separated.keys())}")

        if cancel_check and cancel_check():
            raise SeparationCancelledError("已取消提取。")

        if status_cb:
            status_cb("分离完成，正在保存纯人声音频文件...")
        if progress_cb:
            progress_cb(96)

        output_path = resolve_unique_output_path(output_dir, input_path.stem, output_format)
        save_audio(
            separated["vocals"],
            str(output_path),
            samplerate=separator.samplerate,
            bitrate=320,
            clip="rescale",
            bits_per_sample=16,
            preset=2,
        )

        if progress_cb:
            progress_cb(100)
        if status_cb:
            status_cb(f"提取完成！纯人声文件已保存：{output_path.name}")
        return output_path
