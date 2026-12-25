"""ffmpeg 封装：抽音频、抽帧、静音检测与媒体探测。

四种能力，都是"拼 ffmpeg / ffprobe 命令 → 跑 → 解析产物"：
  extract_audio   抽音频（单声道 16k 48kbps）
  extract_frames  按时间区间抽帧（间隔可配，3–5 秒）
  detect_silence  静音检测，返回可切分的时间点（每个静音区间的中点）
  probe_media     探测视频：验证格式、取时长与分辨率

不做什么：
  · 不做感知哈希去重与分组
  · 不做切片提交——这里只负责"找到能切的地方"
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ...errors import DataError, ParamError


@dataclass(frozen=True)
class SilenceSpan:
    """一段检测到的静音，单位毫秒。"""

    start_ms: int
    end_ms: int

    @property
    def midpoint_ms(self) -> int:
        return (self.start_ms + self.end_ms) // 2


@dataclass(frozen=True)
class MediaProbe:
    """探测结果：时长与分辨率。分辨率不落库，只用于验证"这是视频"。"""

    duration_ms: int
    width: int
    height: int


_SILENCE_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


def _ensure_file(path: Path) -> None:
    if not path.exists():
        raise ParamError(f"文件不存在：{path}", step="media", service="ffmpeg")


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError:
        raise DataError(
            "ffmpeg 未安装或不在 PATH 里（先跑 python -m studypilot 检查）",
            step="media",
            service="ffmpeg",
        )
    if proc.returncode != 0:
        raise DataError(
            f"ffmpeg 执行失败：{proc.stderr.strip()[:300]}",
            step="media",
            service="ffmpeg",
        )
    return proc


def extract_audio(video: str | Path, out: str | Path) -> Path:
    """抽音频：单声道、16kHz、48kbps。返回产物路径。"""
    video, out = Path(video), Path(out)
    _ensure_file(video)
    # 这里记录一下每个参数的含义
    # -y：覆盖输出文件，不询问
    # -i str(video)：-i表示输入，后面跟路径
    # -vn："no video"，禁用视频。因为我们只用输出音频
    # -ac 1：audio channels = 1，单声道。立体声压成单声道，数据量减半，而语音识别根本不需要左右声道。
    # -ar 16000：audio rate = 16000，采样率降到 16kHz。这是语音/ASR 的标准采样率，几乎所有语音识别模型都按 16kHz 训练或处理；降采样也进一步缩小文件。
    # -b:a 48k：-b:a 是"音频比特率"，48k 是 48 kbps。控制压缩率，比特率越低文件越小；语音在 48kbps 下已经足够清晰，再高只是浪费空间。
    # str(out)：输出文件路径
    _run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", str(out)])
    return out


def extract_audio_clip(
    audio: str | Path,
    out: str | Path,
    start_ms: int,
    end_ms: int,
) -> Path:
    """切出 [start_ms, end_ms) 的音频片段（快速 seek + 流复制）。返回产物路径。

    源是 extract_audio 的产物（单声道 16k 48kbps mp3），用 -c copy 不重新编码；
    切点落在静音处（由 detect_silence 给出），快速 seek 的少量偏移不影响 ASR。
    """
    audio, out = Path(audio), Path(out)
    _ensure_file(audio)
    if end_ms <= start_ms:
        raise ParamError("结束时间必须大于开始时间", step="media", service="ffmpeg")
    start_s = start_ms / 1000
    dur_s = (end_ms - start_ms) / 1000
    _run([
        "ffmpeg", "-y",
        "-ss", f"{start_s:.3f}", "-i", str(audio),
        "-t", f"{dur_s:.3f}",
        "-c", "copy",
        str(out),
    ])
    return out


def extract_frames(
    video: str | Path,
    out_dir: str | Path,
    start_ms: int,
    end_ms: int,
    interval_s: int = 4,
) -> list[Path]:
    """按区间 [start_ms, end_ms) 每 interval_s 秒抽一帧，输出 frame_%05d.png。

    仅返回本次生成的帧文件（按文件名排序），输入区间在 fps 转换前限制。
    时间标签由调用方按"start_ms + 序号 × interval_s"推算，非原画面精确时间。
    """
    video, out_dir = Path(video), Path(out_dir)
    _ensure_file(video)
    if end_ms <= start_ms:
        raise ParamError("结束时间必须大于开始时间", step="media", service="ffmpeg")
    if interval_s <= 0:
        raise ParamError("抽帧间隔必须大于 0 秒", step="media", service="ffmpeg")

    out_dir.mkdir(parents=True, exist_ok=True)
    start_s = start_ms / 1000
    dur_s = (end_ms - start_ms) / 1000
    # 独立输出避免旧缓存混入；ffmpeg 失败时不修改正式缓存。
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=out_dir) as staging:
        pattern = Path(staging) / "frame_%05d.png"
        _run([
            "ffmpeg", "-y",
            "-ss", f"{start_s:.3f}",
            "-t", f"{dur_s:.3f}", "-i", str(video),
            "-vf", f"fps=1/{interval_s}",
            str(pattern),
        ])
        paths = []
        for frame in sorted(Path(staging).glob("frame_*.png")):
            target = out_dir / frame.name
            frame.replace(target)
            paths.append(target)
        return paths


def detect_silence(
    audio: str | Path,
    *,
    noise_db: str = "-30dB",
    min_duration: float = 0.5,
) -> list[int]:
    """用 silencedetect 找静音，返回可切分时间点（每个静音区间的中点，单位 ms）。

    没有静音就返回空列表。切点天然落在静音区内（中点在区间内部）。
    """
    audio = Path(audio)
    _ensure_file(audio)
    cmd = [
        "ffmpeg", "-i", str(audio),
        "-af", f"silencedetect=noise={noise_db}:d={min_duration}",
        "-f", "null", "-",
    ]
    proc = _run(cmd)
    return [span.midpoint_ms for span in _parse_silence(proc.stderr)]


def probe_media(path: str | Path) -> MediaProbe:
    """探测视频：验证格式、取时长与分辨率。损坏 / 非视频会抛 DataError。"""
    path = Path(path)
    _ensure_file(path)
    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError:
        raise DataError(
            "ffprobe 未安装或不在 PATH 里（先跑 python -m studypilot 检查）",
            step="media",
            service="ffprobe",
        )
    if proc.returncode != 0:
        raise DataError(
            f"ffprobe 无法读取该文件（可能已损坏或不是视频）：{proc.stderr.strip()[:300]}",
            step="media",
            service="ffprobe",
        )
    try:
        info = json.loads(proc.stdout)
    except ValueError as exc:
        raise DataError("ffprobe 输出不是合法 JSON", step="media", service="ffprobe") from exc
    try:
        duration_s = float(info["format"]["duration"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DataError("ffprobe 输出缺少时长", step="media", service="ffprobe") from exc
    video_stream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        raise DataError("文件里没有视频流", step="media", service="ffprobe")
    return MediaProbe(
        duration_ms=int(duration_s * 1000),
        width=int(video_stream.get("width", 0) or 0),
        height=int(video_stream.get("height", 0) or 0),
    )


def _parse_silence(stderr: str) -> list[SilenceSpan]:
    """把 silencedetect 打到 stderr 的 start/end 行配对成静音区间。"""
    spans: list[SilenceSpan] = []
    start: float | None = None
    for line in stderr.splitlines():
        m = _SILENCE_START.search(line)
        if m:
            start = float(m.group(1))
            continue
        m = _SILENCE_END.search(line)
        if m and start is not None:
            end = float(m.group(1))
            spans.append(SilenceSpan(int(start * 1000), int(end * 1000)))
            start = None
    # 尾部未闭合的 silence_start（音频在静音中结束）直接忽略
    return spans
