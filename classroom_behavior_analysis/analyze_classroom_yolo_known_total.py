
import os
import re
import json
import base64
import shutil
import subprocess
import argparse
import gc
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

# Windows 优先中文字体配置；如果在其他系统运行，会自动回退到可用字体。
plt.rcParams['font.sans-serif'] = [
    'Microsoft YaHei',
    'SimHei',
    'Microsoft JhengHei',
    'DengXian',
    'Arial Unicode MS',
    'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False

# =========================
# 1. 基础配置
# =========================

load_dotenv()

ARK_API_KEY = os.getenv("ARK_API_KEY")
ARK_MODEL = os.getenv("ARK_MODEL")
ARK_BASE_URL = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")

if not ARK_API_KEY:
    raise ValueError("请先在 .env 文件中配置 ARK_API_KEY")
if not ARK_MODEL:
    raise ValueError("请先在 .env 文件中配置 ARK_MODEL")

client = OpenAI(api_key=ARK_API_KEY, base_url=ARK_BASE_URL)

# Windows 固定工作目录。可以通过 .env 覆盖：
# CLASSROOM_TOOL_ROOT=C:\classroom_behavior_analysis
# VIDEO_DIR=C:\classroom_behavior_analysis\videos
# OUTPUT_ROOT=C:\classroom_behavior_analysis\outputs
PROJECT_ROOT = Path(os.getenv("CLASSROOM_TOOL_ROOT", r"C:\classroom_behavior_analysis"))
VIDEO_DIR = Path(os.getenv("VIDEO_DIR", str(PROJECT_ROOT / "videos")))
OUTPUT_ROOT = Path(os.getenv("OUTPUT_ROOT", str(PROJECT_ROOT / "outputs")))

DEFAULT_VIDEO_PATH = Path(os.getenv("VIDEO_PATH", str(VIDEO_DIR / "test.mp4")))

# 输出目录会在 main() 中根据视频文件名重新设置为：
# OUTPUT_ROOT / "YYYY-MM-DD_视频文件名.mp4分析结果"
# 注意：这里仅初始化路径变量，不创建任何目录。
# 旧版本在模块加载时会先创建一个默认输出目录；
# 现在改为等 main() 调用 configure_output_dirs_for_video(video_path) 后再创建真实输出目录。
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(OUTPUT_ROOT)))
FRAME_DIR = OUTPUT_DIR / "frames"
ANNOTATED_DIR = OUTPUT_DIR / "annotated"
CHART_DIR = OUTPUT_DIR / "charts"
YOLO_DEBUG_DIR = OUTPUT_DIR / "yolo_debug"
AUDIO_DIR = OUTPUT_DIR / "audio"


def ensure_output_dirs() -> None:
    for d in [OUTPUT_DIR, FRAME_DIR, ANNOTATED_DIR, CHART_DIR, YOLO_DEBUG_DIR, AUDIO_DIR]:
        d.mkdir(parents=True, exist_ok=True)

# 当前版本改为每 10 秒抽取一帧，默认取每段中间时刻，即 5 秒、15 秒、25 秒……
# 为避免旧 .env 中还保留 SEGMENT_SECONDS=60，默认强制 10 秒抽帧。
FORCE_10_SECOND = os.getenv("FORCE_10_SECOND", "1").strip().lower() not in {"0", "false", "no", "off"}
if FORCE_10_SECOND:
    SEGMENT_SECONDS = 10
    FRAME_OFFSET_SECONDS = 5.0
else:
    SEGMENT_SECONDS = int(os.getenv("SEGMENT_SECONDS", "10"))
    FRAME_OFFSET_SECONDS = float(os.getenv("FRAME_OFFSET_SECONDS", str(SEGMENT_SECONDS / 2)))
# 避免截取短视频时在最后几毫秒抽帧失败；末尾不足该秒数的尾段直接跳过。
MIN_VALID_SEGMENT_SECONDS = float(os.getenv("MIN_VALID_SEGMENT_SECONDS", "1.0"))
# 精度优先版默认使用更高分辨率抽帧。
# 如果机器资源紧张，可在 .bat 或 .env 中把 FRAME_WIDTH 改回 640/480。
FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", "960"))

# YOLO 检测配置：精度优先版默认使用 yolov8s + 更大检测尺寸 + 更低置信度，减少远处学生漏检。
# 如需退回低资源模式，可设置 FORCE_YOLOV8N=1、YOLO_IMG_SIZE=416、FRAME_WIDTH=480。
FORCE_YOLOV8N = os.getenv("FORCE_YOLOV8N", "0").strip().lower() not in {"0", "false", "no", "off"}
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL", "yolov8s.pt")
if FORCE_YOLOV8N:
    YOLO_MODEL_PATH = "yolov8n.pt"
YOLO_CONF = float(os.getenv("YOLO_CONF", "0.18"))
YOLO_IOU = float(os.getenv("YOLO_IOU", "0.65"))
YOLO_IMG_SIZE = int(os.getenv("YOLO_IMG_SIZE", "960"))

# 可选：分块 YOLO。教室远景中学生较小、整图漏检严重时可开启。
# 分块会更慢，但能显著提升后排/边缘小目标学生的召回率。
ENABLE_TILED_YOLO = os.getenv("ENABLE_TILED_YOLO", "0").strip().lower() not in {"0", "false", "no", "off"}
YOLO_TILE_SIZE = int(os.getenv("YOLO_TILE_SIZE", "640"))
YOLO_TILE_OVERLAP = float(os.getenv("YOLO_TILE_OVERLAP", "0.20"))
YOLO_NMS_IOU = float(os.getenv("YOLO_NMS_IOU", "0.55"))

# 是否清理旧的视觉缓存结果。建议只在从低分辨率版本切换到精度版时使用一次；
# analyze_video_folder.py 会保证该开关只在第一次尝试时生效，自动重试时不会反复删除断点。
RESET_VISUAL_RESULTS = os.getenv("RESET_VISUAL_RESULTS", "0").strip().lower() not in {"0", "false", "no", "off"}

# 音频识别：使用 faster-whisper，本地转写 MP4 提取出的 wav。
ENABLE_AUDIO_QUESTION_DETECTION = os.getenv("ENABLE_AUDIO_QUESTION_DETECTION", "1").strip().lower() not in {"0", "false", "no", "off"}
ASR_MODEL_SIZE = os.getenv("ASR_MODEL_SIZE", "tiny")
ASR_LANGUAGE = os.getenv("ASR_LANGUAGE", "zh")
ASR_DEVICE = os.getenv("ASR_DEVICE", "cpu")
ASR_COMPUTE_TYPE = os.getenv("ASR_COMPUTE_TYPE", "int8")
ASR_BEAM_SIZE = int(os.getenv("ASR_BEAM_SIZE", "3"))
ENABLE_LLM_QUESTION_DETECTION = os.getenv("ENABLE_LLM_QUESTION_DETECTION", "1").strip().lower() not in {"0", "false", "no", "off"}
QUESTION_CONFIDENCE_THRESHOLD = float(os.getenv("QUESTION_CONFIDENCE_THRESHOLD", "0.55"))

_yolo_model = None


# =========================
# 2. 命令行参数
# =========================

def parse_args():
    parser = argparse.ArgumentParser(description="课堂视频行为分析工具：YOLO 精度优先定位 + 多模态识别 + 音频提问识别")
    parser.add_argument("--video", type=str, default=str(DEFAULT_VIDEO_PATH), help="要分析的课堂视频本地路径，例如 D:\\videos\\classroom.mp4。")
    parser.add_argument("--open-report", action="store_true", help="分析完成后自动打开 HTML 可视化报告")
    parser.add_argument("--expected-people", type=int, default=None, help="兼容旧版本参数：当前版本不再使用固定课堂总人数，传入后会被忽略。")
    return parser.parse_args()


# =========================
# 3. 通用工具函数
# =========================

def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("未检测到 ffmpeg，请先安装 ffmpeg 并加入环境变量。")
    if shutil.which("ffprobe") is None:
        raise RuntimeError("未检测到 ffprobe，请先安装 ffprobe 并加入环境变量。")


def get_video_duration(video_path: Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(video_path)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def extract_one_frame(video_path: Path, timestamp: float, output_path: Path) -> None:
    """抽取单帧。对接近视频尾部或关键帧不稳定的情况做一次降级重试。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def try_extract(cmd_list):
        # ffmpeg 8.x may return non-zero exit code due to warnings; check file instead
        subprocess.run(cmd_list, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if output_path.exists() and output_path.stat().st_size > 0:
            return True
        return False

    # Strategy 1: -ss before -i (fast seek)
    cmd1 = [
        "ffmpeg", "-y", "-ss", str(timestamp), "-i", str(video_path), "-frames:v", "1",
        "-vf", f"scale={FRAME_WIDTH}:-1", "-q:v", "2", str(output_path)
    ]
    if try_extract(cmd1):
        return

    # Strategy 2: -ss after -i (slower but more accurate for tail segments)
    cmd2 = [
        "ffmpeg", "-y", "-i", str(video_path), "-ss", str(max(0.0, float(timestamp))),
        "-frames:v", "1", "-vf", f"scale={FRAME_WIDTH}:-1", "-q:v", "2", str(output_path)
    ]
    if try_extract(cmd2):
        return

    # Strategy 3: use -update flag (ffmpeg >= 5.x)
    cmd3 = [
        "ffmpeg", "-y", "-ss", str(timestamp), "-i", str(video_path), "-frames:v", "1",
        "-vf", f"scale={FRAME_WIDTH}:-1", "-q:v", "2", "-update", "1", str(output_path)
    ]
    if try_extract(cmd3):
        return

    raise RuntimeError(f"Failed to extract frame at {timestamp}s from {video_path}")


def extract_segment_frames(video_path: Path, duration: Optional[float] = None) -> List[Dict[str, Any]]:
    """按 SEGMENT_SECONDS 抽取关键帧。

    如果 frames 文件夹已有图片，则跳过抽帧步骤。
    对于 1 分钟这类测试视频，末尾不足 1 秒的尾段会自动跳过，避免 ffmpeg 在视频结尾抽帧失败。
    """
    if duration is None:
        duration = get_video_duration(video_path)

    frames: List[Dict[str, Any]] = []
    segment_index = 0
    start = 0.0

    existing_frames = list(FRAME_DIR.glob("segment_*.jpg"))
    if existing_frames:
        print("frames 文件夹已存在图片，跳过抽帧步骤...")
        existing_frames.sort()
        for frame_path in existing_frames:
            match = re.search(r"segment_(\d+)\.jpg", frame_path.name)
            if match:
                seg_idx = int(match.group(1))
                start_sec = seg_idx * SEGMENT_SECONDS
                end_sec = min(start_sec + SEGMENT_SECONDS, duration)
                if end_sec - start_sec < MIN_VALID_SEGMENT_SECONDS:
                    continue
                frame_time = min(start_sec + FRAME_OFFSET_SECONDS, max(start_sec, duration - 0.25), max(start_sec, end_sec - 0.25))
                frames.append({
                    "segment_index": seg_idx,
                    "minute_index": seg_idx,
                    "start_second": round(start_sec, 2),
                    "end_second": round(end_sec, 2),
                    "frame_time_second": round(frame_time, 2),
                    "frame_path": frame_path,
                    "questions_before_this_frame": [],
                    "is_question_response_frame": False
                })
        return frames

    while start < duration:
        end = min(start + SEGMENT_SECONDS, duration)
        if end - start < MIN_VALID_SEGMENT_SECONDS:
            print(f"跳过末尾过短片段：{start:.2f}s - {end:.2f}s。")
            break

        frame_time = start + FRAME_OFFSET_SECONDS
        # 不要让抽帧时间卡在视频最后几毫秒或当前段末尾。
        safe_video_tail = max(start, duration - 0.25)
        safe_segment_tail = max(start, end - 0.25)
        frame_time = min(frame_time, safe_video_tail, safe_segment_tail)
        if frame_time < start:
            frame_time = start

        frame_path = FRAME_DIR / f"segment_{segment_index:03d}.jpg"
        try:
            extract_one_frame(video_path, frame_time, frame_path)
        except RuntimeError as e:
            print(f"警告：抽帧失败 segment_{segment_index:03d} ({frame_time:.2f}s)，跳过该片段。原因：{e}")
            segment_index += 1
            start += SEGMENT_SECONDS
            continue
        frames.append({
            "segment_index": segment_index,
            "minute_index": segment_index,
            "start_second": round(start, 2),
            "end_second": round(end, 2),
            "frame_time_second": round(frame_time, 2),
            "frame_path": frame_path,
            "questions_before_this_frame": [],
            "is_question_response_frame": False
        })
        segment_index += 1
        start += SEGMENT_SECONDS
    return frames


def image_to_base64_data_url(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def extract_json(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    code_block = re.search(r"```json\s*(.*?)\s*```", text, re.S)
    if code_block:
        text = code_block.group(1).strip()
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        text = text[first:last + 1]
    return json.loads(text)


def clamp(value: Any, min_value: float = 0.0, max_value: float = 1.0) -> float:
    try:
        value = float(value)
    except Exception:
        return min_value
    return max(min_value, min(max_value, value))


def safe_get_font(size: int = 18):
    candidates = ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/arial.ttf"]
    for font_path in candidates:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def output_relative_path(path: Optional[str]) -> str:
    if not path:
        return ""
    p = Path(path)
    try:
        return p.relative_to(OUTPUT_DIR).as_posix()
    except Exception:
        return p.as_posix()


def html_escape(text: Any) -> str:
    if text is None:
        return ""
    text = str(text)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def get_pair(value):
    return value if isinstance(value, list) and len(value) == 2 else [None, None]


def get_box(value):
    return value if isinstance(value, list) and len(value) == 4 else [None, None, None, None]


def safe_rate(numerator: Any, denominator: Any) -> float:
    try:
        denominator = float(denominator)
        if denominator <= 0:
            return 0.0
        return float(numerator) / denominator
    except Exception:
        return 0.0


def sanitize_windows_filename_part(name: str) -> str:
    """清理 Windows 文件夹名中不允许出现的字符，同时保留 .mp4 这类后缀信息。"""
    name = str(name or "video.mp4").strip()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name or "video.mp4"


def resolve_video_path(video_arg: str) -> Path:
    r"""支持三种输入：
    1. test              -> C:\classroom_behavior_analysis\videos\test.mp4
    2. test.mp4          -> C:\classroom_behavior_analysis\videos\test.mp4
    3. D:\xxx\test.mp4   -> 直接使用该完整路径
    """
    raw = str(video_arg or "").strip().strip('"').strip("'")
    if not raw:
        raw = str(DEFAULT_VIDEO_PATH)

    p = Path(raw).expanduser()
    if len(p.parts) == 1:
        p = VIDEO_DIR / (p.name if p.suffix else f"{p.name}.mp4")
    elif not p.suffix:
        p = p.with_suffix(".mp4")
    return p.resolve()


def configure_output_dirs_for_video(video_path: Path) -> None:
    """按视频区分输出目录：YYYY-MM-DD_test.mp4分析结果。"""
    global OUTPUT_DIR, FRAME_DIR, ANNOTATED_DIR, CHART_DIR, YOLO_DEBUG_DIR, AUDIO_DIR

    env_output_dir = os.getenv("OUTPUT_DIR")
    if env_output_dir:
        OUTPUT_DIR = Path(env_output_dir).expanduser()
    else:
        date_text = datetime.now().strftime("%Y-%m-%d")
        video_part = sanitize_windows_filename_part(video_path.name)
        OUTPUT_DIR = OUTPUT_ROOT / f"{date_text}_{video_part}分析结果"

    FRAME_DIR = OUTPUT_DIR / "frames"
    ANNOTATED_DIR = OUTPUT_DIR / "annotated"
    CHART_DIR = OUTPUT_DIR / "charts"
    YOLO_DEBUG_DIR = OUTPUT_DIR / "yolo_debug"
    AUDIO_DIR = OUTPUT_DIR / "audio"
    ensure_output_dirs()


def format_duration_cn(seconds: Any) -> str:
    try:
        total = int(round(float(seconds)))
    except Exception:
        total = 0
    if total < 0:
        total = 0
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    if hours > 0:
        return f"{hours}小时{minutes}分{secs}秒"
    if minutes > 0:
        return f"{minutes}分{secs}秒"
    return f"{secs}秒"


def format_datetime_cn(dt: Optional[datetime]) -> str:
    if not dt:
        return ""
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def get_video_analysis_model_name() -> str:
    return f"{YOLO_MODEL_PATH} + {ARK_MODEL}"


def get_audio_analysis_model_name() -> str:
    if not ENABLE_AUDIO_QUESTION_DETECTION:
        return "未启用音频分析"
    question_detector = ARK_MODEL if ENABLE_LLM_QUESTION_DETECTION else "规则关键词识别"
    return f"faster-whisper {ASR_MODEL_SIZE}（{ASR_DEVICE}/{ASR_COMPUTE_TYPE}） + {question_detector}"


# =========================
# 3.1 低资源与断点续跑工具
# =========================

def cleanup_memory() -> None:
    """尽量释放每帧分析后的临时内存。SIGKILL 无法捕获，但可以降低再次触发的概率。"""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def atomic_write_json(path: Path, data: Any) -> None:
    """先写临时文件，再原子替换，避免中途被杀导致正式 JSON 半截损坏。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def append_jsonl_result(path: Path, result: Dict[str, Any]) -> None:
    """一帧一行追加保存。即使最后一行被 SIGKILL 截断，前面的行仍可继续读取。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _result_segment_index(result: Dict[str, Any]) -> Optional[int]:
    try:
        return int(result.get("segment_index"))
    except Exception:
        return None


def load_resume_results(json_path: Path, partial_jsonl_path: Path) -> Dict[int, Dict[str, Any]]:
    """读取已有正式 JSON 和 partial.jsonl，按 segment_index 去重，后读到的结果覆盖前面的结果。"""
    results_by_segment: Dict[int, Dict[str, Any]] = {}

    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                existing_results = json.load(f)
            if isinstance(existing_results, list):
                for res in existing_results:
                    if not isinstance(res, dict):
                        continue
                    seg_idx = _result_segment_index(res)
                    if seg_idx is not None:
                        results_by_segment[seg_idx] = res
            print(f"发现已有 JSON 结果，已读取 {len(results_by_segment)} 帧。")
        except Exception as exc:
            print(f"警告：已有 JSON 结果无法读取，可能是上次被中断时写坏，将改用 partial.jsonl 继续：{exc}")

    if partial_jsonl_path.exists():
        loaded = 0
        bad_lines = 0
        with open(partial_jsonl_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    res = json.loads(line)
                except Exception:
                    bad_lines += 1
                    # 常见情况：最后一行被 SIGKILL 截断，直接跳过，不影响前面的断点。
                    continue
                if not isinstance(res, dict):
                    continue
                seg_idx = _result_segment_index(res)
                if seg_idx is None:
                    continue
                results_by_segment[seg_idx] = res
                loaded += 1
        print(f"发现 partial.jsonl 断点文件，读取 {loaded} 条记录，跳过损坏行 {bad_lines} 条。")

    return results_by_segment


def sorted_results_from_map(results_by_segment: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [results_by_segment[k] for k in sorted(results_by_segment.keys())]


def reset_visual_results_if_requested() -> None:
    """按需清理旧视觉缓存。保留 audio 与音频转写/老师提问 CSV，避免重复做 ASR。"""
    if not RESET_VISUAL_RESULTS:
        return

    print("已启用 RESET_VISUAL_RESULTS=1：将清理旧 frames/annotated/yolo_debug/charts 与视觉结果文件，保留 audio 和转写结果。")
    for folder in [FRAME_DIR, ANNOTATED_DIR, YOLO_DEBUG_DIR, CHART_DIR]:
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)

    visual_files = [
        "classroom_behavior_result.json",
        "classroom_behavior_result.json.tmp",
        "classroom_behavior_result.partial.jsonl",
        "classroom_behavior_student_detail.csv",
        "classroom_behavior_segment_summary.csv",
        "classroom_behavior_minute_summary.csv",
        "classroom_yolo_detection_detail.csv",
        "classroom_video_summary.csv",
        "classroom_behavior_result.xlsx",
        "classroom_dashboard.html",
        "batch.html",
    ]
    for name in visual_files:
        path = OUTPUT_DIR / name
        if path.exists():
            try:
                path.unlink()
            except Exception as exc:
                print(f"警告：无法删除旧视觉结果文件 {path}: {exc}")


# =========================
# 4. 音频转写与老师提问识别
# =========================

def extract_audio_wav(video_path: Path) -> Path:
    audio_path = AUDIO_DIR / f"{video_path.stem}_audio_16k.wav"
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
        "-acodec", "pcm_s16le", str(audio_path)
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return audio_path


def transcribe_audio(audio_path: Path) -> List[Dict[str, Any]]:
    """使用 faster-whisper 转写音频，返回带起止时间的片段。"""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError("未安装 faster-whisper。请先执行：python -m pip install -r requirements.txt") from exc

    model = WhisperModel(ASR_MODEL_SIZE, device=ASR_DEVICE, compute_type=ASR_COMPUTE_TYPE)
    segments, info = model.transcribe(str(audio_path), language=ASR_LANGUAGE, beam_size=ASR_BEAM_SIZE, vad_filter=True)

    rows = []
    for idx, seg in enumerate(segments):
        text = (seg.text or "").strip()
        if not text:
            continue
        rows.append({
            "segment_id": idx,
            "start_second": round(float(seg.start), 2),
            "end_second": round(float(seg.end), 2),
            "text": text
        })
    return rows


QUESTION_PATTERNS = [
    r"吗", r"呢", r"什么", r"为什么", r"怎么", r"怎样", r"如何", r"哪个", r"哪位", r"哪里", r"谁",
    r"有没有", r"能不能", r"是不是", r"对不对", r"会不会", r"可不可以", r"能否", r"是否",
    r"请.*回答", r"谁来", r"哪位同学", r"同学.*回答", r"大家.*觉得", r"你们.*知道",
    r"这个问题", r"有问题吗", r"听懂了吗", r"明白了吗", r"回答一下", r"看一下.*怎么"
]


def heuristic_question_score(text: str) -> Tuple[bool, float, str]:
    text = (text or "").strip()
    if not text:
        return False, 0.0, "empty"
    score = 0.0
    reasons = []
    if "?" in text or "？" in text:
        score += 0.35
        reasons.append("包含问号")
    for pat in QUESTION_PATTERNS:
        if re.search(pat, text):
            score += 0.22
            reasons.append(f"命中关键词/{pat}")
            if score >= 0.8:
                break
    # 避免把“是不是”这类普通陈述全部误判得太高，限制分数。
    score = min(score, 0.95)
    return score >= QUESTION_CONFIDENCE_THRESHOLD, score, "；".join(reasons) if reasons else "未命中明显提问特征"


def detect_questions_by_heuristic(transcript: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    questions = []
    for seg in transcript:
        is_q, conf, reason = heuristic_question_score(seg.get("text", ""))
        if is_q:
            questions.append({
                "question_id": f"Q{len(questions) + 1:03d}",
                "start_second": seg.get("start_second"),
                "end_second": seg.get("end_second"),
                "question_time_second": seg.get("end_second"),
                "question_text": seg.get("text", ""),
                "confidence": round(conf, 3),
                "source": "heuristic",
                "reason": reason
            })
    return questions


def detect_questions_by_llm(transcript: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """使用方舟文本模型从转写片段中识别疑似老师提问，失败时由调用方回退到规则法。"""
    if not transcript:
        return []

    all_questions = []
    chunk_size = 80
    for chunk_start in range(0, len(transcript), chunk_size):
        chunk = transcript[chunk_start:chunk_start + chunk_size]
        compact = [
            {
                "segment_id": seg["segment_id"],
                "start_second": seg["start_second"],
                "end_second": seg["end_second"],
                "text": seg["text"]
            }
            for seg in chunk
        ]
        prompt = f"""
你是课堂音频分析助手。下面是 MP4 课堂视频音频转写片段，每个片段有起止时间。
请识别其中“疑似老师向学生提出问题”的时间点。

判断要求：
- 只保留明显像老师对全班或某个学生发起的提问。
- 可以包括“谁来回答”“这个怎么做”“为什么”“有没有同学”等课堂提问。
- 不要把普通陈述句、学生闲聊、无意义语气词误判为提问。
- 如果不确定，confidence 低于 0.55。
- question_time_second 建议取该提问片段的 end_second，用于后续映射到提问后的 30 秒画面。

转写片段：
{json.dumps(compact, ensure_ascii=False, indent=2)}

请严格输出 JSON，不要输出解释性文字：
{{
  "questions": [
    {{
      "segment_id": 12,
      "start_second": 34.20,
      "end_second": 36.10,
      "question_time_second": 36.10,
      "question_text": "这个问题谁来回答一下？",
      "confidence": 0.86,
      "reason": "包含课堂提问意图"
    }}
  ]
}}
"""
        response = client.chat.completions.create(
            model=ARK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.05,
        )
        content = response.choices[0].message.content
        parsed = extract_json(content)
        qs = parsed.get("questions", [])
        if not isinstance(qs, list):
            continue
        for q in qs:
            if not isinstance(q, dict):
                continue
            conf = clamp(q.get("confidence", 0.0))
            if conf < QUESTION_CONFIDENCE_THRESHOLD:
                continue
            all_questions.append({
                "question_id": f"Q{len(all_questions) + 1:03d}",
                "segment_id": q.get("segment_id"),
                "start_second": round(float(q.get("start_second", 0.0)), 2),
                "end_second": round(float(q.get("end_second", q.get("question_time_second", 0.0))), 2),
                "question_time_second": round(float(q.get("question_time_second", q.get("end_second", 0.0))), 2),
                "question_text": q.get("question_text", ""),
                "confidence": round(conf, 3),
                "source": "llm",
                "reason": q.get("reason", "")
            })

    # 去重：同一时间附近的提问只保留置信度最高的一条。
    all_questions.sort(key=lambda x: (float(x.get("question_time_second") or 0), -float(x.get("confidence") or 0)))
    deduped = []
    for q in all_questions:
        t = float(q.get("question_time_second") or 0)
        if deduped and abs(t - float(deduped[-1].get("question_time_second") or 0)) <= 2.0:
            if float(q.get("confidence") or 0) > float(deduped[-1].get("confidence") or 0):
                deduped[-1] = q
        else:
            deduped.append(q)
    for idx, q in enumerate(deduped, start=1):
        q["question_id"] = f"Q{idx:03d}"
    return deduped


def map_questions_to_frames(questions: List[Dict[str, Any]], frame_infos: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """把老师提问时间点映射到提问之后的下一个 30 秒段。"""
    by_index = {int(f["segment_index"]): f for f in frame_infos}
    mapping: Dict[int, List[Dict[str, Any]]] = {int(f["segment_index"]): [] for f in frame_infos}
    max_index = max(mapping.keys()) if mapping else -1

    for q in questions:
        q_time = float(q.get("question_time_second") or q.get("end_second") or 0.0)
        response_idx = int(q_time // SEGMENT_SECONDS) + 1
        if response_idx > max_index:
            response_idx = max_index
        if response_idx < 0 or response_idx not in by_index:
            continue
        q = dict(q)
        q["response_segment_index"] = response_idx
        q["response_frame_time_second"] = by_index[response_idx]["frame_time_second"]
        mapping[response_idx].append(q)

    for idx, qs in mapping.items():
        if qs:
            by_index[idx]["questions_before_this_frame"] = qs
            by_index[idx]["is_question_response_frame"] = True
    return mapping


def filter_frames_by_question_strategy(frame_infos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """根据提问策略筛选帧：
    1. 每个提问后连续 6 帧保留（60 秒精细分析区）
    2. 其他区域每 3 帧保留 1 帧（降为 30 秒间隔）
    """
    if not frame_infos:
        return []
    
    max_index = max(f["segment_index"] for f in frame_infos)
    keep_flags = {}
    
    # 第一步：标记所有提问响应区域的帧
    for f in frame_infos:
        seg_idx = f["segment_index"]
        # 如果是提问响应帧，标记接下来的 6 帧都保留
        if f.get("is_question_response_frame", False):
            for i in range(6):
                keep_idx = seg_idx + i
                if keep_idx <= max_index:
                    keep_flags[keep_idx] = True
                    if keep_idx >= seg_idx:
                        # 标记这些帧属于提问分析区
                        for ff in frame_infos:
                            if ff["segment_index"] == keep_idx:
                                ff["is_question_response_frame"] = True
                                break
    
    # 第二步：非提问区域，每 3 帧保留 1 帧
    for f in frame_infos:
        seg_idx = f["segment_index"]
        if keep_flags.get(seg_idx, False):
            continue  # 已在提问区域，跳过
        if seg_idx % 3 == 0:  # 每 3 帧保留第 0 帧
            keep_flags[seg_idx] = True
    
    # 筛选并返回
    result = [f for f in frame_infos if keep_flags.get(f["segment_index"], False)]
    print(f"帧筛选：原始 {len(frame_infos)} 帧 → 保留 {len(result)} 帧")
    print(f"  - 提问精细分析区：{sum(1 for f in result if f.get('is_question_response_frame', False))} 帧")
    print(f"  - 普通统计区：{sum(1 for f in result if not f.get('is_question_response_frame', False))} 帧")
    return result


def analyze_audio_questions(video_path: Path, frame_infos: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    if not ENABLE_AUDIO_QUESTION_DETECTION:
        return [], [], "音频提问识别已关闭。"

    # 检查音频文件和转写结果是否已存在
    audio_path = AUDIO_DIR / f"{video_path.stem}_audio_16k.wav"
    transcript_csv_path = OUTPUT_DIR / "classroom_audio_transcript.csv"
    questions_csv_path = OUTPUT_DIR / "classroom_teacher_questions.csv"
    
    if audio_path.exists() and transcript_csv_path.exists() and questions_csv_path.exists():
        print("音频文件和转写结果已存在，跳过音频处理步骤...")
        transcript_df = pd.read_csv(transcript_csv_path)
        questions_df = pd.read_csv(questions_csv_path)
        transcript = transcript_df.to_dict('records')
        questions = questions_df.to_dict('records')
        map_questions_to_frames(questions, frame_infos)
        return transcript, questions, "音频处理已完成（从已存在文件读取）"

    print("开始提取 MP4 音频...")
    audio_path = extract_audio_wav(video_path)
    print(f"音频已提取：{audio_path}")

    print(f"开始使用 faster-whisper 转写音频：model={ASR_MODEL_SIZE}, device={ASR_DEVICE}, compute_type={ASR_COMPUTE_TYPE}")
    transcript = transcribe_audio(audio_path)
    print(f"音频转写完成，共得到 {len(transcript)} 个文本片段。")

    if not transcript:
        return transcript, [], "未识别到有效语音文本。"

    questions = []
    llm_error = ""
    if ENABLE_LLM_QUESTION_DETECTION:
        try:
            print("开始识别老师提问时间点...")
            questions = detect_questions_by_llm(transcript)
        except Exception as exc:
            llm_error = f"LLM 提问识别失败，已回退到规则识别：{exc}"
            print(llm_error)

    if not questions:
        questions = detect_questions_by_heuristic(transcript)
        if questions:
            print(f"规则识别得到 {len(questions)} 个疑似老师提问。")

    map_questions_to_frames(questions, frame_infos)
    status = f"识别到 {len(questions)} 个疑似老师提问，并映射到提问后的 30 秒画面。"
    if llm_error:
        status += " " + llm_error
    return transcript, questions, status


# =========================
# 5. YOLOv8s 人体检测
# =========================

def get_yolo_model():
    global _yolo_model
    if _yolo_model is not None:
        return _yolo_model
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("未安装 ultralytics。请先执行：python -m pip install -r requirements.txt") from exc
    _yolo_model = YOLO(YOLO_MODEL_PATH)
    return _yolo_model


def _box_iou_xyxy(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter_area
    return inter_area / denom if denom > 0 else 0.0


def _nms_person_detections(detections: List[Dict[str, Any]], iou_threshold: float) -> List[Dict[str, Any]]:
    """对整图检测与分块检测结果做简单 NMS 去重。"""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: float(d.get("yolo_confidence", 0.0)), reverse=True)
    kept: List[Dict[str, Any]] = []
    for det in ordered:
        bbox = det.get("bbox_px", [])
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        if any(_box_iou_xyxy(bbox, k.get("bbox_px", [0, 0, 0, 0])) > iou_threshold for k in kept):
            continue
        kept.append(det)
    return kept


def _run_yolo_on_pil(image: Image.Image, full_width: int, full_height: int, offset_x: int = 0, offset_y: int = 0, source: str = "full") -> List[Dict[str, Any]]:
    """在 PIL 图像或裁剪块上运行 YOLO，并把裁剪块坐标映射回整图坐标。"""
    model = get_yolo_model()
    results = model(image, conf=YOLO_CONF, iou=YOLO_IOU, imgsz=YOLO_IMG_SIZE, verbose=False)
    if not results:
        return []
    result = results[0]
    if result.boxes is None:
        return []
    names = result.names or {}
    detections: List[Dict[str, Any]] = []
    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        cls_name = str(names.get(cls_id, cls_id)).lower()
        if cls_name != "person" and cls_id != 0:
            continue
        conf = float(box.conf[0].item())
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
        x1 = max(0.0, min(float(x1) + offset_x, float(full_width)))
        y1 = max(0.0, min(float(y1) + offset_y, float(full_height)))
        x2 = max(0.0, min(float(x2) + offset_x, float(full_width)))
        y2 = max(0.0, min(float(y2) + offset_y, float(full_height)))
        if x2 <= x1 or y2 <= y1:
            continue
        bbox_px = [int(x1), int(y1), int(x2), int(y2)]
        center_px = [int((x1 + x2) / 2), int((y1 + y2) / 2)]
        bbox_norm = [x1 / full_width, y1 / full_height, x2 / full_width, y2 / full_height]
        center_norm = [((x1 + x2) / 2) / full_width, ((y1 + y2) / 2) / full_height]
        detections.append({
            "bbox_norm": [round(v, 4) for v in bbox_norm],
            "center_norm": [round(v, 4) for v in center_norm],
            "bbox_px": bbox_px,
            "center_px": center_px,
            "yolo_confidence": round(conf, 4),
            "class_name": cls_name,
            "class_id": cls_id,
            "detect_source": source,
        })
    return detections


def _iter_tiles(width: int, height: int, tile_size: int, overlap: float) -> List[Tuple[int, int, int, int]]:
    """生成带重叠的裁剪块坐标。"""
    if tile_size <= 0 or tile_size >= max(width, height):
        return [(0, 0, width, height)]
    step = max(1, int(tile_size * (1.0 - max(0.0, min(overlap, 0.8)))))
    xs = list(range(0, max(1, width - tile_size + 1), step))
    ys = list(range(0, max(1, height - tile_size + 1), step))
    if not xs or xs[-1] != max(0, width - tile_size):
        xs.append(max(0, width - tile_size))
    if not ys or ys[-1] != max(0, height - tile_size):
        ys.append(max(0, height - tile_size))
    tiles = []
    for y in ys:
        for x in xs:
            tiles.append((x, y, min(width, x + tile_size), min(height, y + tile_size)))
    return tiles


def detect_persons_yolo(image_path: Path) -> List[Dict[str, Any]]:
    """YOLO person 检测。精度模式下支持整图 + 可选分块检测，提高远处学生召回率。"""
    with Image.open(image_path) as img:
        image = img.convert("RGB")
    width, height = image.size

    raw_detections: List[Dict[str, Any]] = []
    # 先跑整图，保证大目标和主体区域稳定。
    raw_detections.extend(_run_yolo_on_pil(image, width, height, source="full"))

    # 可选分块：远景课堂中后排学生很小，整图检测容易漏检。
    if ENABLE_TILED_YOLO:
        for tile_idx, (x1, y1, x2, y2) in enumerate(_iter_tiles(width, height, YOLO_TILE_SIZE, YOLO_TILE_OVERLAP), start=1):
            if x1 == 0 and y1 == 0 and x2 == width and y2 == height:
                continue
            crop = image.crop((x1, y1, x2, y2))
            raw_detections.extend(_run_yolo_on_pil(crop, width, height, offset_x=x1, offset_y=y1, source=f"tile_{tile_idx}"))
            try:
                crop.close()
            except Exception:
                pass

    raw_detections = _nms_person_detections(raw_detections, YOLO_NMS_IOU)
    raw_detections.sort(key=lambda d: (d["center_norm"][1], d["center_norm"][0]))
    detections = []
    for idx, det in enumerate(raw_detections, start=1):
        det["det_id"] = f"P{idx:02d}"
        detections.append(det)
    return detections


def draw_yolo_debug_frame(frame_info: Dict[str, Any], detections: List[Dict[str, Any]]) -> str:
    image_path = Path(frame_info["frame_path"])
    with Image.open(image_path) as img:
        image = img.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = safe_get_font(16)
    for det in detections:
        x1, y1, x2, y2 = det["bbox_px"]
        draw.rectangle([(x1, y1), (x2, y2)], outline=(234, 88, 12), width=3)
        label = f"{det['det_id']} person {det['yolo_confidence']:.2f}"
        text_bbox = draw.textbbox((x1, max(0, y1 - 22)), label, font=font)
        draw.rectangle(text_bbox, fill=(255, 247, 237))
        draw.text((x1, max(0, y1 - 22)), label, fill=(154, 52, 18), font=font)
    output_path = YOLO_DEBUG_DIR / f"segment_{frame_info['segment_index']:03d}_yolo.jpg"
    image.save(output_path, quality=95)
    return str(output_path)


# =========================
# 6. 多模态模型判断课堂行为与张嘴情况
# =========================

ALLOWED_BEHAVIORS = {"raise_hand", "look_up", "look_down", "talk", "standing_or_leaving", "unclear"}


def recompute_behavior_counts(students: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"raise_hand": 0, "look_up": 0, "look_down": 0, "talk": 0, "standing_or_leaving": 0, "unclear": 0}
    for stu in students:
        behavior = stu.get("behavior", "unclear")
        if behavior not in counts:
            behavior = "unclear"
        counts[behavior] += 1
    return counts


def analyze_frame(frame_info: Dict[str, Any]) -> Dict[str, Any]:
    image_path = Path(frame_info["frame_path"])
    with Image.open(image_path) as img:
        width, height = img.size

    yolo_detections = detect_persons_yolo(image_path)
    yolo_debug_path = draw_yolo_debug_frame(frame_info, yolo_detections)

    question_list = frame_info.get("questions_before_this_frame", []) or []
    is_question_response_frame = bool(frame_info.get("is_question_response_frame", False))
    question_text = "；".join([q.get("question_text", "") for q in question_list]) if question_list else "无"

    if not yolo_detections:
        students: List[Dict[str, Any]] = []
        return {
            "segment_index": frame_info["segment_index"],
            "minute_index": frame_info["minute_index"],
            "start_second": frame_info["start_second"],
            "end_second": frame_info["end_second"],
            "frame_time_second": frame_info["frame_time_second"],
            "frame_path": str(frame_info["frame_path"]),
            "image_width": width,
            "image_height": height,
            "coordinate_system": "origin_top_left_x_right_y_down_normalized",
            "yolo_person_count": 0,
            "detected_student_count": 0,
            "yolo_detections": [],
            "yolo_debug_path": yolo_debug_path,
            "student_count": 0,
            "students": students,
            "excluded_persons": [],
            "behavior_counts": recompute_behavior_counts(students),
            "mouth_open_count": 0,
            "mouth_open_rate": 0.0,
            "is_question_response_frame": is_question_response_frame,
            "questions_before_this_frame": question_list,
            "question_text_before_this_frame": question_text,
            "class_state": "未检测到明显学生",
            "summary": "本段 YOLO 未检测到明显 person 候选框，因此学生人数按 0 人统计。",
            "overall_confidence": 0.0
        }

    image_data_url = image_to_base64_data_url(image_path)
    candidate_persons = [
        {
            "det_id": det["det_id"],
            "bbox_norm": det["bbox_norm"],
            "center_norm": det["center_norm"],
            "yolo_confidence": det["yolo_confidence"],
            "detect_source": det.get("detect_source", "full")
        }
        for det in yolo_detections
    ]
    detections_text = json.dumps(candidate_persons, ensure_ascii=False, indent=2)

    prompt = f"""
你是课堂行为分析助手。请分析这一张课堂视频截图。

该截图代表视频中的一个 30 秒时间段：
- 半分钟段编号：{frame_info['segment_index']}
- 时间段：{frame_info['start_second']} 秒 到 {frame_info['end_second']} 秒
- 截图时刻：第 {frame_info['frame_time_second']} 秒
- 该截图是否为“老师提问后的半分钟响应帧”：{is_question_response_frame}
- 对应的老师提问文本：{question_text}

YOLO 已经检测出画面中的 person 候选框。请注意：
- 坐标由 YOLO 提供，你不要重新生成坐标，也不要修改坐标。
- 你只需要分析 YOLO 已经检测出来的候选框。
- 当前版本不分析 daze/发呆，不允许输出 daze。
- 你需要判断每个明显可见学生的主要行为，并额外判断该学生此刻是否明显张嘴 mouth_open。
- 如果嘴部被遮挡、太远、模糊或无法确认张嘴，mouth_open=false。
- 如果学生明显张嘴，可能是在回答、朗读、讨论或说话，mouth_open=true。

重要人数统计规则：
- 除非某个 YOLO person 候选框明显是老师、讲台人员、路人、屏幕中的人物、海报/投影中的人物或明显误检，否则默认把该 person 作为学生计入 students。
- 不要因为距离远、脸部看不清、身体被遮挡、坐姿不完整就把学生排除；这类情况应保留为学生，并将 behavior 设为 unclear。
- excluded_persons 只允许放入“明显不是学生”的候选框。
- 如果某个候选框像坐在座位上的课堂成员，但行为无法判断，请放入 students，behavior=unclear，mouth_open=false。

隐私与安全要求：
- 不要识别学生身份。
- 不要做人脸识别。
- 不要推测姓名、性别、年龄、成绩、性格等隐私。
- 学生编号只按本帧中的学生顺序临时编号，例如 S01、S02、S03。

YOLO 候选 person 框如下：
{detections_text}

每个学生的 behavior 只能从下面选择一个：
1. raise_hand：举手
2. look_up：抬头听讲、看老师、看黑板、看屏幕
3. look_down：低头、写字、看书、看桌面、疑似看手机
4. talk：与旁边同学交谈、明显侧头交流、正在说话
5. standing_or_leaving：站立、走动、离座、进出教室
6. unclear：无法判断

请严格输出 JSON，不要输出任何解释性文字。输出格式如下：
{{
  "segment_index": {frame_info['segment_index']},
  "start_second": {frame_info['start_second']},
  "end_second": {frame_info['end_second']},
  "frame_time_second": {frame_info['frame_time_second']},
  "student_count": 0,
  "students": [
    {{
      "det_id": "P01",
      "student_id": "S01",
      "is_student": true,
      "behavior": "look_up",
      "mouth_open": false,
      "confidence": 0.80,
      "evidence": "该候选框中的人物面向讲台方向，头部抬起，嘴部未明显张开"
    }}
  ],
  "excluded_persons": [
    {{"det_id": "P05", "reason": "疑似教师或非学生"}}
  ],
  "behavior_counts": {{
    "raise_hand": 0,
    "look_up": 0,
    "look_down": 0,
    "talk": 0,
    "standing_or_leaving": 0,
    "unclear": 0
  }},
  "mouth_open_count": 0,
  "class_state": "听讲为主",
  "summary": "本半分钟课堂整体状态的简短描述",
  "overall_confidence": 0.0
}}

注意：
- students 中只能使用 YOLO 候选框中已有的 det_id，不要虚构新的 det_id。
- 不要输出 bbox_norm、center_norm，因为坐标由 YOLO 提供，程序会自动补充。
- student_count 必须等于 students 数组长度。
- 不要把老师计入 student_count。
"""

    response = client.chat.completions.create(
        model=ARK_MODEL,
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_data_url}}, {"type": "text", "text": prompt}]}],
        temperature=0.1,
    )
    result = extract_json(response.choices[0].message.content)

    det_map = {det["det_id"]: det for det in yolo_detections}
    students_from_model = result.get("students", []) if isinstance(result.get("students", []), list) else []
    cleaned_students = []
    used_det_ids = set()
    for stu in students_from_model:
        if not isinstance(stu, dict):
            continue
        det_id = stu.get("det_id")
        if det_id not in det_map or det_id in used_det_ids:
            continue
        used_det_ids.add(det_id)
        det = det_map[det_id]
        behavior = stu.get("behavior", "unclear")
        if behavior not in ALLOWED_BEHAVIORS:
            behavior = "unclear"
        cleaned_students.append({
            "student_id": f"S{len(cleaned_students) + 1:02d}",
            "det_id": det_id,
            "bbox_norm": det["bbox_norm"],
            "center_norm": det["center_norm"],
            "bbox_px": det["bbox_px"],
            "center_px": det["center_px"],
            "behavior": behavior,
            "mouth_open": bool(stu.get("mouth_open", False)),
            "confidence": clamp(stu.get("confidence", 0.0)),
            "yolo_confidence": det["yolo_confidence"],
            "is_detected": True,
            "evidence": stu.get("evidence", "")
        })

    excluded_persons = result.get("excluded_persons", []) if isinstance(result.get("excluded_persons", []), list) else []
    cleaned_excluded = []
    for item in excluded_persons:
        if isinstance(item, dict) and item.get("det_id") in det_map:
            cleaned_excluded.append({"det_id": item.get("det_id"), "reason": item.get("reason", "未说明")})

    # 召回率兜底：YOLO 已检测到但方舟没有明确排除的人，默认按学生计入，行为设为 unclear。
    # 这样可以避免“模型不确定就不返回”导致学生人数严重偏少。
    excluded_det_ids = {item.get("det_id") for item in cleaned_excluded}
    for det_id, det in det_map.items():
        if det_id in used_det_ids or det_id in excluded_det_ids:
            continue
        cleaned_students.append({
            "student_id": f"S{len(cleaned_students) + 1:02d}",
            "det_id": det_id,
            "bbox_norm": det["bbox_norm"],
            "center_norm": det["center_norm"],
            "bbox_px": det["bbox_px"],
            "center_px": det["center_px"],
            "behavior": "unclear",
            "mouth_open": False,
            "confidence": 0.35,
            "yolo_confidence": det["yolo_confidence"],
            "is_detected": True,
            "evidence": "YOLO检测到person，但多模态模型未明确给出学生行为且未明确排除；为避免人数漏计，按学生计入，行为记为unclear。"
        })

    behavior_counts = recompute_behavior_counts(cleaned_students)
    detected_student_count = len(cleaned_students)
    mouth_open_count = sum(1 for s in cleaned_students if s.get("mouth_open"))
    mouth_open_rate = safe_rate(mouth_open_count, detected_student_count)

    question_note = ""
    if is_question_response_frame:
        question_note = f" 本段对应老师提问后的半分钟，张嘴人数 {mouth_open_count}/{detected_student_count}，张嘴率 {mouth_open_rate:.2%}。"

    base_summary = result.get("summary", "")
    summary = (
        f"{base_summary} 本段共检测并判断为学生 {detected_student_count} 人；"
        f"各比例均以这 {detected_student_count} 人为分母计算。{question_note}"
    )

    return {
        "segment_index": frame_info["segment_index"],
        "minute_index": frame_info["minute_index"],
        "start_second": frame_info["start_second"],
        "end_second": frame_info["end_second"],
        "frame_time_second": frame_info["frame_time_second"],
        "frame_path": str(frame_info["frame_path"]),
        "image_width": width,
        "image_height": height,
        "coordinate_system": "origin_top_left_x_right_y_down_normalized",
        "yolo_person_count": len(yolo_detections),
        "detected_student_count": detected_student_count,
        "yolo_detections": yolo_detections,
        "yolo_debug_path": yolo_debug_path,
        "student_count": detected_student_count,
        "students": cleaned_students,
        "excluded_persons": cleaned_excluded,
        "behavior_counts": behavior_counts,
        "mouth_open_count": mouth_open_count,
        "mouth_open_rate": round(mouth_open_rate, 4),
        "is_question_response_frame": is_question_response_frame,
        "questions_before_this_frame": question_list,
        "question_text_before_this_frame": question_text,
        "class_state": result.get("class_state", "无法判断"),
        "summary": summary,
        "overall_confidence": clamp(result.get("overall_confidence", 0.0))
    }


# =========================
# 7. 图片标注
# =========================

def behavior_color(behavior: str):
    mapping = {
        "raise_hand": (255, 80, 80),
        "look_up": (68, 164, 91),
        "look_down": (80, 120, 255),
        "talk": (249, 115, 22),
        "standing_or_leaving": (180, 80, 255),
        "unclear": (160, 160, 160),
    }
    return mapping.get(behavior, (160, 160, 160))


def annotate_frame(result: Dict[str, Any]) -> str:
    image_path = Path(result["frame_path"])
    with Image.open(image_path) as img:
        image = img.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = safe_get_font(18)
    small_font = safe_get_font(14)
    width, height = image.size

    # 顶部状态条
    header = (
        f"Segment {result['segment_index']} | {result['start_second']}s-{result['end_second']}s | "
        f"Students: {result.get('student_count', 0)} | Mouth-open: {result.get('mouth_open_count', 0)} | "
        f"Question-response: {'YES' if result.get('is_question_response_frame') else 'NO'}"
    )
    draw.rectangle([(0, 0), (width, 42)], fill=(255, 247, 237))
    draw.text((10, 10), header, fill=(124, 45, 18), font=font)

    excluded_det_ids = {item.get("det_id") for item in result.get("excluded_persons", [])}
    student_det_ids = {stu.get("det_id") for stu in result.get("students", [])}
    for det in result.get("yolo_detections", []):
        det_id = det.get("det_id")
        if det_id in student_det_ids:
            continue
        x1, y1, x2, y2 = det["bbox_px"]
        color = (180, 180, 180)
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=2)
        label = f"{det_id} excluded" if det_id in excluded_det_ids else f"{det_id} yolo-only"
        text_bbox = draw.textbbox((x1, max(42, y1 - 22)), label, font=small_font)
        draw.rectangle(text_bbox, fill=(255, 255, 255))
        draw.text((x1, max(42, y1 - 22)), label, fill=color, font=small_font)

    for stu in result.get("students", []):
        bbox = stu.get("bbox_px")
        center = stu.get("center_px")
        if not isinstance(bbox, list) or len(bbox) != 4 or not isinstance(center, list) or len(center) != 2:
            continue
        behavior = stu.get("behavior", "unclear")
        color = behavior_color(behavior)
        x1, y1, x2, y2 = bbox
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=3)
        cx, cy = center
        draw.ellipse([(cx - 5, cy - 5), (cx + 5, cy + 5)], fill=color)
        mouth_tag = "mouth_open" if stu.get("mouth_open") else "mouth_closed"
        label = f"{stu['student_id']} {stu.get('det_id','')} {behavior} {mouth_tag}"
        label_x = max(0, x1)
        label_y = max(42, y1 - 24)
        text_bbox = draw.textbbox((label_x, label_y), label, font=small_font)
        draw.rectangle(text_bbox, fill=(255, 255, 255))
        draw.text((label_x, label_y), label, fill=color, font=small_font)

    output_path = ANNOTATED_DIR / f"segment_{result['segment_index']:03d}_annotated.jpg"
    image.save(output_path, quality=95)
    return str(output_path)


# =========================
# 8. 结果整理、评分和图表
# =========================

def flatten_results(results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in results:
        students = res.get("students", [])
        if not students:
            rows.append({
                "segment_index": res.get("segment_index"),
                "start_second": res.get("start_second"),
                "end_second": res.get("end_second"),
                "frame_time_second": res.get("frame_time_second"),
                "student_id": None,
                "det_id": None,
                "student_count_this_segment": res.get("student_count", 0),
                "yolo_person_count_this_segment": res.get("yolo_person_count", 0),
                "center_x_norm": None,
                "center_y_norm": None,
                "behavior": None,
                "mouth_open": None,
                "behavior_confidence": None,
                "yolo_confidence": None,
                "is_question_response_frame": res.get("is_question_response_frame"),
                "question_text_before_this_frame": res.get("question_text_before_this_frame"),
                "evidence": None,
                "class_state": res.get("class_state"),
                "summary": res.get("summary"),
                "frame_path": res.get("frame_path"),
                "annotated_path": res.get("annotated_path"),
                "yolo_debug_path": res.get("yolo_debug_path"),
            })
            continue
        for stu in students:
            center_norm = get_pair(stu.get("center_norm"))
            rows.append({
                "segment_index": res.get("segment_index"),
                "start_second": res.get("start_second"),
                "end_second": res.get("end_second"),
                "frame_time_second": res.get("frame_time_second"),
                "student_id": stu.get("student_id"),
                "det_id": stu.get("det_id"),
                "student_count_this_segment": res.get("student_count", 0),
                "yolo_person_count_this_segment": res.get("yolo_person_count", 0),
                "center_x_norm": center_norm[0],
                "center_y_norm": center_norm[1],
                "behavior": stu.get("behavior"),
                "mouth_open": stu.get("mouth_open"),
                "behavior_confidence": stu.get("confidence"),
                "yolo_confidence": stu.get("yolo_confidence"),
                "is_question_response_frame": res.get("is_question_response_frame"),
                "question_text_before_this_frame": res.get("question_text_before_this_frame"),
                "evidence": stu.get("evidence"),
                "class_state": res.get("class_state"),
                "summary": res.get("summary"),
                "frame_path": res.get("frame_path"),
                "annotated_path": res.get("annotated_path"),
                "yolo_debug_path": res.get("yolo_debug_path"),
            })
    return pd.DataFrame(rows)


def compute_classroom_score_from_rates(
    look_up_rate: float,
    raise_hand_rate: float,
    look_down_rate: float,
    talk_rate: float,
    standing_or_leaving_rate: float,
    unclear_rate: float,
    participation_rate: float,
    student_count: int
) -> float:
    """
    新评分公式，满分 100 分。

    active_rate = look_up_rate + raise_hand_rate
    participation_rate = 如果该段对应老师提问后的半分钟，则取 mouth_open_rate；否则取 active_rate。
    score = 100 * clamp(
        0.50 * active_rate
        + 0.20 * participation_rate
        + 0.15 * (1 - look_down_rate)
        + 0.10 * (1 - talk_rate)
        + 0.05 * (1 - standing_or_leaving_rate)
        - 0.15 * unclear_rate,
        0, 1
    )
    """
    if student_count <= 0:
        return 0.0
    active_rate = look_up_rate + raise_hand_rate
    raw_score = (
        0.50 * active_rate
        + 0.20 * participation_rate
        + 0.15 * (1 - look_down_rate)
        + 0.10 * (1 - talk_rate)
        + 0.05 * (1 - standing_or_leaving_rate)
        - 0.15 * unclear_rate
    )
    return round(clamp(raw_score, 0.0, 1.0) * 100, 2)


def score_level(score: float) -> str:
    if score >= 85:
        return "优秀"
    if score >= 70:
        return "良好"
    if score >= 55:
        return "一般"
    if score > 0:
        return "需关注"
    return "无有效检测"


def build_segment_summary(results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in results:
        bc = res.get("behavior_counts", {})
        student_count = int(res.get("student_count", 0) or 0)
        raise_hand = int(bc.get("raise_hand", 0) or 0)
        look_up = int(bc.get("look_up", 0) or 0)
        look_down = int(bc.get("look_down", 0) or 0)
        talk = int(bc.get("talk", 0) or 0)
        standing = int(bc.get("standing_or_leaving", 0) or 0)
        unclear = int(bc.get("unclear", 0) or 0)
        mouth_open = int(res.get("mouth_open_count", 0) or 0)

        raise_hand_rate = safe_rate(raise_hand, student_count)
        look_up_rate = safe_rate(look_up, student_count)
        look_down_rate = safe_rate(look_down, student_count)
        talk_rate = safe_rate(talk, student_count)
        standing_rate = safe_rate(standing, student_count)
        unclear_rate = safe_rate(unclear, student_count)
        mouth_open_rate = safe_rate(mouth_open, student_count)
        active_rate = look_up_rate + raise_hand_rate
        is_q_response = bool(res.get("is_question_response_frame"))
        participation_rate = mouth_open_rate if is_q_response else active_rate

        classroom_score = compute_classroom_score_from_rates(
            look_up_rate=look_up_rate,
            raise_hand_rate=raise_hand_rate,
            look_down_rate=look_down_rate,
            talk_rate=talk_rate,
            standing_or_leaving_rate=standing_rate,
            unclear_rate=unclear_rate,
            participation_rate=participation_rate,
            student_count=student_count
        )

        rows.append({
            "segment_index": res.get("segment_index"),
            "start_second": res.get("start_second"),
            "end_second": res.get("end_second"),
            "frame_time_second": res.get("frame_time_second"),
            "yolo_person_count": res.get("yolo_person_count", 0),
            "student_count": student_count,
            "raise_hand": raise_hand,
            "look_up": look_up,
            "look_down": look_down,
            "talk": talk,
            "standing_or_leaving": standing,
            "unclear": unclear,
            "mouth_open": mouth_open,
            "raise_hand_rate": round(raise_hand_rate, 4),
            "look_up_rate": round(look_up_rate, 4),
            "look_down_rate": round(look_down_rate, 4),
            "talk_rate": round(talk_rate, 4),
            "standing_or_leaving_rate": round(standing_rate, 4),
            "unclear_rate": round(unclear_rate, 4),
            "mouth_open_rate": round(mouth_open_rate, 4),
            "active_rate": round(active_rate, 4),
            "is_question_response_frame": is_q_response,
            "question_count_before_this_frame": len(res.get("questions_before_this_frame", []) or []),
            "question_text_before_this_frame": res.get("question_text_before_this_frame", ""),
            "participation_rate_for_score": round(participation_rate, 4),
            "classroom_score": classroom_score,
            "score_level": score_level(classroom_score),
            "class_state": res.get("class_state"),
            "summary": res.get("summary"),
            "overall_confidence": res.get("overall_confidence", 0),
            "frame_path": res.get("frame_path"),
            "annotated_path": res.get("annotated_path"),
            "yolo_debug_path": res.get("yolo_debug_path"),
        })
    return pd.DataFrame(rows)


def build_video_summary(summary_df: pd.DataFrame, questions: List[Dict[str, Any]], audio_status: str) -> Dict[str, Any]:
    if summary_df.empty:
        return {
            "total_segments": 0,
            "total_student_observations": 0,
            "avg_student_count": 0.0,
            "teacher_question_count": len(questions),
            "question_response_segment_count": 0,
            "overall_score": 0.0,
            "score_level": "无有效检测",
            "summary_text": "未得到有效课堂检测结果。",
            "audio_status": audio_status
        }

    total_students = int(summary_df["student_count"].sum())
    total_segments = int(len(summary_df))
    avg_student_count = round(float(summary_df["student_count"].mean()), 2)
    totals = {}
    for col in ["raise_hand", "look_up", "look_down", "talk", "standing_or_leaving", "unclear", "mouth_open"]:
        totals[col] = int(summary_df[col].sum()) if col in summary_df.columns else 0

    rates = {
        "raise_hand_rate": safe_rate(totals["raise_hand"], total_students),
        "look_up_rate": safe_rate(totals["look_up"], total_students),
        "look_down_rate": safe_rate(totals["look_down"], total_students),
        "talk_rate": safe_rate(totals["talk"], total_students),
        "standing_or_leaving_rate": safe_rate(totals["standing_or_leaving"], total_students),
        "unclear_rate": safe_rate(totals["unclear"], total_students),
        "mouth_open_rate": safe_rate(totals["mouth_open"], total_students),
    }
    rates["active_rate"] = rates["look_up_rate"] + rates["raise_hand_rate"]

    q_df = summary_df[summary_df.get("is_question_response_frame", False) == True]
    question_response_segments = int(len(q_df))
    if question_response_segments > 0:
        q_students = int(q_df["student_count"].sum())
        q_mouth_open = int(q_df["mouth_open"].sum())
        question_response_mouth_open_rate = safe_rate(q_mouth_open, q_students)
        participation_rate = question_response_mouth_open_rate
    else:
        question_response_mouth_open_rate = 0.0
        participation_rate = rates["active_rate"]

    overall_score = compute_classroom_score_from_rates(
        look_up_rate=rates["look_up_rate"],
        raise_hand_rate=rates["raise_hand_rate"],
        look_down_rate=rates["look_down_rate"],
        talk_rate=rates["talk_rate"],
        standing_or_leaving_rate=rates["standing_or_leaving_rate"],
        unclear_rate=rates["unclear_rate"],
        participation_rate=participation_rate,
        student_count=total_students
    )
    level = score_level(overall_score)

    summary_text = (
        f"本视频共分析 {total_segments} 个 30 秒时间段，累计检测学生观察值 {total_students} 人次，"
        f"平均每段检测学生 {avg_student_count} 人。"
        f"音频部分共识别出疑似老师提问 {len(questions)} 次，其中映射到提问后响应帧 {question_response_segments} 段。"
        f"提问后响应帧的学生张嘴率为 {question_response_mouth_open_rate:.2%}。"
        f"综合课堂分值为 {overall_score:.2f} 分，等级为“{level}”。"
    )

    return {
        "total_segments": total_segments,
        "segment_seconds": SEGMENT_SECONDS,
        "total_student_observations": total_students,
        "avg_student_count": avg_student_count,
        "teacher_question_count": len(questions),
        "question_response_segment_count": question_response_segments,
        "question_response_mouth_open_rate": round(question_response_mouth_open_rate, 4),
        "overall_score": overall_score,
        "score_level": level,
        "summary_text": summary_text,
        "audio_status": audio_status,
        **totals,
        **{k: round(v, 4) for k, v in rates.items()},
        "participation_rate_for_score": round(participation_rate, 4),
        "score_formula": "score = 100 * clamp(0.50*(look_up_rate+raise_hand_rate) + 0.20*participation_rate + 0.15*(1-look_down_rate) + 0.10*(1-talk_rate) + 0.05*(1-standing_or_leaving_rate) - 0.15*unclear_rate, 0, 1); participation_rate = question_response_mouth_open_rate if teacher questions exist else active_rate"
    }


def build_yolo_detection_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in results:
        student_det_ids = {stu.get("det_id") for stu in res.get("students", [])}
        excluded_reason_map = {item.get("det_id"): item.get("reason", "") for item in res.get("excluded_persons", [])}
        for det in res.get("yolo_detections", []):
            center_norm = det.get("center_norm", [None, None])
            bbox_norm = det.get("bbox_norm", [None, None, None, None])
            bbox_px = det.get("bbox_px", [None, None, None, None])
            det_id = det.get("det_id")
            final_status = "student" if det_id in student_det_ids else ("excluded" if det_id in excluded_reason_map else "unused_by_model")
            rows.append({
                "segment_index": res.get("segment_index"),
                "start_second": res.get("start_second"),
                "end_second": res.get("end_second"),
                "det_id": det_id,
                "final_status": final_status,
                "excluded_reason": excluded_reason_map.get(det_id, ""),
                "yolo_confidence": det.get("yolo_confidence"),
                "center_x_norm": center_norm[0],
                "center_y_norm": center_norm[1],
                "bbox_x1_norm": bbox_norm[0],
                "bbox_y1_norm": bbox_norm[1],
                "bbox_x2_norm": bbox_norm[2],
                "bbox_y2_norm": bbox_norm[3],
                "bbox_x1_px": bbox_px[0],
                "bbox_y1_px": bbox_px[1],
                "bbox_x2_px": bbox_px[2],
                "bbox_y2_px": bbox_px[3],
                "frame_path": res.get("frame_path"),
                "yolo_debug_path": res.get("yolo_debug_path"),
            })
    return pd.DataFrame(rows)


def plot_behavior_timeline(summary_df: pd.DataFrame) -> str:
    """生成6张独立的行为趋势折线图，合并在一张图中。
    只使用提问响应帧(is_question_response_frame=True)，横轴为提问次数编号。
    注意：只统计每个提问对应的第一帧，不包含提问后扩展的帧。
    """
    output_path = CHART_DIR / "behavior_timeline.png"
    
    # 只筛选有提问且questions_before_this_frame不为空的帧（真正的提问起始帧）
    question_frames = summary_df[
        (summary_df["is_question_response_frame"] == True) & 
        (summary_df["question_count_before_this_frame"] > 0)
    ].copy()
    
    if question_frames.empty:
        # 没有提问时，降级显示所有帧
        x = summary_df["segment_index"]
        data_df = summary_df
        x_label = "帧编号（无提问）"
    else:
        # 横轴为提问次数编号（1, 2, 3...）
        question_frames["question_number"] = range(1, len(question_frames) + 1)
        x = question_frames["question_number"]
        data_df = question_frames
        x_label = "提问次数编号"
    
    behaviors = [
        ("raise_hand", "举手人数", "#e74c3c"),     # 红色
        ("look_up", "抬头人数", "#2ecc71"),       # 绿色
        ("look_down", "低头人数", "#3498db"),       # 蓝色
        ("talk", "交谈人数", "#f39c12"),           # 橙色
        ("standing_or_leaving", "站立/离开人数", "#9b59b6"),  # 紫色
        ("mouth_open", "张嘴人数", "#1abc9c"),      # 青色
    ]
    
    fig, axes = plt.subplots(3, 2, figsize=(21, 10))
    axes = axes.flatten()
    
    for idx, (col, label_cn, color) in enumerate(behaviors):
        ax = axes[idx]
        if col in data_df.columns:
            ax.plot(x, data_df[col], marker="o", linewidth=2, markersize=6, color=color)
            ax.set_xlabel(x_label)
            ax.set_ylabel("人数")
            ax.set_title(f"{label_cn}变化趋势（提问后）")
            ax.grid(True, alpha=0.3)
            # 设置x轴为整数
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return str(output_path)


def plot_question_timeline(questions: List[Dict[str, Any]], max_seconds: float) -> Optional[str]:
    """生成提问时间分布条形图：横轴分钟，纵轴1表示有提问。"""
    if not questions:
        return None
    
    output_path = CHART_DIR / "question_timeline.png"
    max_minutes = int(max_seconds / 60) + 2
    
    plt.figure(figsize=(14, 4))
    
    q_times_min = []
    for q in questions:
        t_sec = float(q.get("question_time_second") or q.get("end_second") or 0.0)
        q_times_min.append(t_sec / 60)
    
    plt.bar(q_times_min, [1] * len(q_times_min), width=0.3, color="#ff6b6b", alpha=0.8)
    plt.xlabel("时间（分钟）")
    plt.ylabel("提问标记")
    plt.title("老师提问时间分布")
    plt.ylim(0, 1.5)
    plt.yticks([0, 1], ["无提问", "有提问"])
    plt.xlim(0, max_minutes)
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return str(output_path)


def plot_student_position_map(student_df: pd.DataFrame) -> Optional[str]:
    if student_df.empty or "center_x_norm" not in student_df.columns:
        return None
    valid_df = student_df.dropna(subset=["center_x_norm", "center_y_norm"])
    if valid_df.empty:
        return None
    output_path = CHART_DIR / "student_position_map.png"
    plt.figure(figsize=(8, 6))
    for behavior in ["raise_hand", "look_up", "look_down", "talk", "standing_or_leaving", "unclear"]:
        part = valid_df[valid_df["behavior"] == behavior]
        if not part.empty:
            plt.scatter(part["center_x_norm"], part["center_y_norm"], label=behavior, alpha=0.75)
    plt.xlim(0, 1)
    plt.ylim(1, 0)
    plt.xlabel("x normalized, origin at top-left")
    plt.ylabel("y normalized, origin at top-left")
    plt.title("Student Position Map From YOLO Boxes")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return str(output_path)


# =========================
# 9. HTML 可视化报告
# =========================

def generate_dashboard(results: List[Dict[str, Any]], summary_df: pd.DataFrame, video_summary: Dict[str, Any], behavior_chart_path: str, question_timeline_chart_path: Optional[str], questions: List[Dict[str, Any]], transcript: List[Dict[str, Any]]) -> str:
    """生成更专业的 HTML 数据看板：固定侧边导航 + 分区锚点 + 筛选控件 + 暖色高级视觉。"""
    output_path = OUTPUT_DIR / "classroom_dashboard.html"

    def pct(value: Any) -> str:
        try:
            return f"{float(value) * 100:.2f}%"
        except Exception:
            return "0.00%"

    def fmt(value: Any, default: str = "") -> str:
        if value is None:
            return default
        try:
            if pd.isna(value):
                return default
        except Exception:
            pass
        return html_escape(value)

    behavior_chart_rel = output_relative_path(behavior_chart_path)
    question_timeline_chart_rel = output_relative_path(question_timeline_chart_path) if question_timeline_chart_path else ""

    # 秒转 分:秒 格式
    def sec_to_ms(sec: Any) -> str:
        try:
            s = float(sec)
            return f"{int(s // 60)}:{int(s % 60):02d}"
        except:
            return ""

    question_rows = ""
    for q in questions:
        t_sec = float(q.get("question_time_second") or q.get("end_second") or 0.0)
        time_str = sec_to_ms(t_sec)
        # 获取该提问对应的响应帧数据
        response_idx = int(t_sec // SEGMENT_SECONDS) + 1
        metrics_html = '<span class="muted">—</span>'
        response_row = summary_df[summary_df["segment_index"] == response_idx]
        if not response_row.empty:
            row = response_row.iloc[0]
            metrics_html = f"""
            <div class="metrics-cell">
              <span class="metric-tag">举手:{row.get('raise_hand',0)}</span>
              <span class="metric-tag">抬头:{row.get('look_up',0)}</span>
              <span class="metric-tag">低头:{row.get('look_down',0)}</span>
              <span class="metric-tag">交谈:{row.get('talk',0)}</span>
              <span class="metric-tag">站立:{row.get('standing_or_leaving',0)}</span>
              <span class="metric-tag">张嘴:{row.get('mouth_open',0)}</span>
            </div>
            """
        question_rows += f"""
        <tr>
          <td>{time_str}</td>
          <td class="text-cell">{fmt(q.get('question_text',''))}</td>
          <td>{metrics_html}</td>
        </tr>
        """
    if not question_rows:
        question_rows = '<tr><td colspan="2" class="empty-cell">未识别到明显老师提问。可以检查音频质量、ASR_MODEL_SIZE 或提问判定阈值。</td></tr>'

    summary_rows = ""
    for _, row in summary_df.iterrows():
        is_q = bool(row.get("is_question_response_frame"))
        has_question = int(row.get("question_count_before_this_frame", 0)) > 0
        q_badge = '<span class="pill pill-hot">提问响应帧</span>' if is_q else '<span class="pill">普通帧</span>'
        # 只有真正有提问的帧（question_count_before_this_frame > 0）显示6个指标数值
        if has_question:
            metrics_html = f"""
            <div class="metrics-cell">
              <span class="metric-tag">举手:{row.get('raise_hand',0)}</span>
              <span class="metric-tag">抬头:{row.get('look_up',0)}</span>
              <span class="metric-tag">低头:{row.get('look_down',0)}</span>
              <span class="metric-tag">交谈:{row.get('talk',0)}</span>
              <span class="metric-tag">站立:{row.get('standing_or_leaving',0)}</span>
              <span class="metric-tag">张嘴:{row.get('mouth_open',0)}</span>
            </div>
            """
        else:
            metrics_html = '<span class="muted">—</span>'
        summary_rows += f"""
        <tr data-q="{'1' if is_q else '0'}" data-segment="{row.get('segment_index','')}">
          <td>{row.get('segment_index','')}</td>
          <td>{row.get('start_second','')} - {row.get('end_second','')}</td>
          <td>{row.get('student_count',0)}</td>
          <td>{row.get('raise_hand',0)}</td>
          <td>{row.get('look_up',0)}</td>
          <td>{row.get('look_down',0)}</td>
          <td>{row.get('talk',0)}</td>
          <td>{row.get('standing_or_leaving',0)}</td>
          <td>{row.get('mouth_open',0)}</td>
          <td>{pct(row.get('mouth_open_rate',0))}</td>
          <td>{q_badge}</td>
          <td>{metrics_html}</td>
          <td><b>{row.get('classroom_score',0)}</b></td>
          <td>{fmt(row.get('score_level',''))}</td>
          <td class="summary-cell">{fmt(row.get('summary',''))}</td>
        </tr>
        """

    cards_html = f"""
    <div class="kpi-grid">
      <article class="kpi-card kpi-primary">
        <span class="kpi-label">综合课堂分</span>
        <strong>{video_summary.get('overall_score', 0):.2f}</strong>
        <small>{fmt(video_summary.get('score_level', ''))}</small>
      </article>
      <article class="kpi-card">
        <span class="kpi-label">30 秒分析段</span>
        <strong>{video_summary.get('total_segments', 0)}</strong>
        <small>segments</small>
      </article>
      <article class="kpi-card">
        <span class="kpi-label">老师提问次数</span>
        <strong>{video_summary.get('teacher_question_count', 0)}</strong>
        <small>questions</small>
      </article>
      <article class="kpi-card kpi-hot">
        <span class="kpi-label">提问后张嘴率</span>
        <strong>{pct(video_summary.get('question_response_mouth_open_rate', 0))}</strong>
        <small>response engagement</small>
      </article>
      <article class="kpi-card">
        <span class="kpi-label">整体抬头率</span>
        <strong>{pct(video_summary.get('look_up_rate', 0))}</strong>
        <small>attention</small>
      </article>
      <article class="kpi-card">
        <span class="kpi-label">整体张嘴率</span>
        <strong>{pct(video_summary.get('mouth_open_rate', 0))}</strong>
        <small>mouth-open</small>
      </article>
    </div>
    """

    frame_rows_html = ""
    for res in results:
        annotated_path = output_relative_path(res.get("annotated_path", ""))
        yolo_debug_path = output_relative_path(res.get("yolo_debug_path", ""))
        is_q = bool(res.get("is_question_response_frame"))
        q_badge = '<span class="pill pill-hot">提问响应帧</span>' if is_q else '<span class="pill">普通帧</span>'
        bc = res.get("behavior_counts", {})
        row_match = summary_df[summary_df["segment_index"] == res.get("segment_index")]
        classroom_score = row_match.iloc[0].get("classroom_score", "") if not row_match.empty else ""
        score_level_value = row_match.iloc[0].get("score_level", "") if not row_match.empty else ""

        students_html = ""
        for stu in res.get("students", []):
            center = stu.get("center_norm") if isinstance(stu.get("center_norm"), list) else [None, None]
            try:
                center_text = f"({float(center[0]):.3f}, {float(center[1]):.3f})" if center[0] is not None else "无"
            except Exception:
                center_text = "无"
            mouth_badge = '<span class="pill pill-hot">是</span>' if stu.get("mouth_open") else '<span class="pill">否</span>'
            students_html += f"""
            <tr>
              <td>{fmt(stu.get('student_id',''))}</td>
              <td>{fmt(stu.get('det_id',''))}</td>
              <td>{fmt(stu.get('behavior',''))}</td>
              <td>{mouth_badge}</td>
              <td>{center_text}</td>
              <td class="evidence-cell">{fmt(stu.get('evidence',''))}</td>
            </tr>
            """
        if not students_html:
            students_html = '<tr><td colspan="6" class="empty-cell">本段无学生明细。</td></tr>'

        annotated_button = (
            f'<button class="view-btn compact-view-btn" data-img="{annotated_path}" '
            f'data-title="第 {res.get("segment_index","")} 个 30 秒段标注图">查看标注图</button>'
            if annotated_path else '<span class="muted-action">无标注图</span>'
        )
        yolo_button = (
            f'<button class="view-btn compact-view-btn secondary-view-btn" data-img="{yolo_debug_path}" '
            f'data-title="第 {res.get("segment_index","")} 个 30 秒段 YOLO 检测图">查看YOLO图</button>'
            if yolo_debug_path else ''
        )

        frame_rows_html += f"""
        <tr class="frame-row" data-segment="{res.get('segment_index','')}" data-q="{'1' if is_q else '0'}">
          <td>{res.get('segment_index','')}</td>
          <td>{res.get('start_second','')} - {res.get('end_second','')}</td>
          <td>{res.get('frame_time_second','')}</td>
          <td>{q_badge}</td>
          <td>{res.get('student_count',0)}</td>
          <td>{bc.get('raise_hand',0)}</td>
          <td>{bc.get('look_up',0)}</td>
          <td>{bc.get('look_down',0)}</td>
          <td>{bc.get('talk',0)}</td>
          <td>{bc.get('standing_or_leaving',0)}</td>
          <td>{res.get('mouth_open_count',0)}</td>
          <td>{pct(res.get('mouth_open_rate',0))}</td>
          <td><b>{classroom_score}</b></td>
          <td>{fmt(score_level_value)}</td>
          <td class="frame-summary-cell">{fmt(res.get('summary',''))}</td>
          <td class="action-cell">
            <div class="frame-actions">{annotated_button}{yolo_button}</div>
            <details class="student-detail-details">
              <summary>学生明细</summary>
              <div class="detail-table-wrap compact-detail-table-wrap">
                <table>
                  <thead><tr><th>编号</th><th>检测框</th><th>行为</th><th>张嘴</th><th>中心坐标</th><th>依据</th></tr></thead>
                  <tbody>{students_html}</tbody>
                </table>
              </div>
            </details>
          </td>
        </tr>
        """
    # if not frame_rows_html:
    #     frame_rows_html = '<tr><td colspan="16" class="empty-cell">暂无逐帧截图记录。</td></tr>'

    html = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>课堂行为分析可视化报告</title>
  <style>
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    :root {{
      --bg0:#fff7ed; --bg1:#fffbeb; --bg2:#ffe4d5;
      --card:rgba(255,255,255,.82); --card-strong:rgba(255,255,255,.94);
      --line:rgba(251,146,60,.24); --line-strong:rgba(249,115,22,.36);
      --text:#2f1b0c; --muted:#8a5a34; --hot:#ea580c; --hot2:#f97316; --rose:#fb7185; --gold:#f59e0b;
      --shadow:0 18px 50px rgba(154,52,18,.16); --shadow-soft:0 10px 30px rgba(154,52,18,.10);
      --radius:24px;
    }}
    body {{
      font-family:"Microsoft YaHei", Arial, sans-serif; margin:0; color:var(--text);
      background:radial-gradient(circle at 8% 2%,rgba(251,146,60,.34),transparent 30%), radial-gradient(circle at 92% 6%,rgba(244,63,94,.18),transparent 28%), linear-gradient(135deg,var(--bg0) 0%,var(--bg1) 46%,var(--bg2) 100%);
      min-height:100vh;
    }}
    body::before {{ content:""; position:fixed; inset:0; pointer-events:none; background-image:linear-gradient(rgba(255,255,255,.38) 1px, transparent 1px), linear-gradient(90deg,rgba(255,255,255,.38) 1px, transparent 1px); background-size:42px 42px; mask-image:linear-gradient(to bottom,rgba(0,0,0,.62),transparent 76%); }}
    a {{ color:inherit; text-decoration:none; }}
    .layout {{ width:min(1560px, calc(100% - 32px)); margin:0 auto; display:grid; grid-template-columns:260px minmax(0,1fr); gap:22px; padding:22px 0 42px; position:relative; }}
    .side-nav {{ position:sticky; top:18px; height:calc(100vh - 36px); align-self:start; padding:18px; border:1px solid var(--line); border-radius:28px; background:rgba(255,247,237,.72); backdrop-filter:blur(18px); box-shadow:var(--shadow-soft); overflow:auto; }}
    .brand {{ padding:8px 8px 16px; border-bottom:1px solid var(--line); margin-bottom:14px; }}
    .brand h1 {{ margin:0; font-size:21px; line-height:1.25; }}
    .brand p {{ margin:8px 0 0; color:var(--muted); font-size:13px; line-height:1.6; }}
    .nav-group-title {{ margin:16px 8px 8px; color:var(--muted); font-size:12px; letter-spacing:.12em; font-weight:900; }}
    .nav-link {{ display:flex; align-items:center; gap:10px; padding:11px 12px; border-radius:16px; color:#5b3418; font-weight:800; margin:4px 0; transition:.18s ease; }}
    .nav-link:hover, .nav-link.active {{ background:linear-gradient(135deg,#fed7aa,#fff7ed); color:#7c2d12; transform:translateX(2px); }}
    .nav-dot {{ width:9px; height:9px; border-radius:99px; background:linear-gradient(135deg,var(--hot2),var(--rose)); box-shadow:0 0 0 4px rgba(249,115,22,.11); }}
    .main {{ min-width:0; }}
    .top-ribbon {{ position:sticky; top:0; z-index:30; display:flex; justify-content:space-between; gap:12px; align-items:center; padding:12px 14px; margin-bottom:16px; border:1px solid var(--line); border-radius:22px; background:rgba(255,247,237,.78); backdrop-filter:blur(18px); box-shadow:var(--shadow-soft); }}
    .top-ribbon strong {{ color:#7c2d12; }}
    .quick-links {{ display:flex; gap:8px; flex-wrap:wrap; }}
    .quick-links a, .small-btn {{ border:1px solid var(--line); background:rgba(255,255,255,.66); padding:8px 11px; border-radius:999px; color:#7c2d12; font-size:13px; font-weight:800; cursor:pointer; }}
    .hero {{ position:relative; overflow:hidden; border:1px solid var(--line-strong); border-radius:32px; background:linear-gradient(135deg,rgba(255,237,213,.96),rgba(255,255,255,.78)); padding:30px; box-shadow:var(--shadow); }}
    .hero::after {{ content:""; position:absolute; right:-70px; top:-90px; width:260px; height:260px; border-radius:50%; background:radial-gradient(circle,rgba(249,115,22,.28),transparent 68%); }}
    .hero-grid {{ display:grid; grid-template-columns:minmax(0,1fr) 190px; gap:24px; align-items:center; position:relative; z-index:1; }}
    .eyebrow {{ display:inline-flex; align-items:center; gap:8px; color:var(--hot); font-size:12px; font-weight:900; letter-spacing:.16em; text-transform:uppercase; }}
    .hero h2 {{ margin:10px 0 10px; font-size:38px; letter-spacing:-.03em; }}
    .summary-text {{ color:#553018; line-height:1.9; margin:0; }}
    .score-ring {{ width:170px; height:170px; border-radius:999px; background:conic-gradient(from 220deg,#fb7185,#f97316,#facc15,#fb7185); color:white; display:flex; flex-direction:column; align-items:center; justify-content:center; border:7px solid rgba(255,255,255,.76); box-shadow:0 20px 42px rgba(234,88,12,.34); }}
    .score-ring span {{ font-size:44px; font-weight:1000; text-shadow:0 2px 10px rgba(124,45,18,.22); }}
    .score-ring small {{ opacity:.92; }}
    .kpi-grid {{ display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:14px; margin:18px 0; }}
    .kpi-card, .panel, .segment-card {{ background:var(--card); border:1px solid var(--line); border-radius:var(--radius); box-shadow:var(--shadow-soft); backdrop-filter:blur(12px); }}
    .kpi-card {{ padding:18px; min-height:116px; transition:.18s ease; }}
    .kpi-card:hover, .panel:hover, .segment-card:hover {{ transform:translateY(-2px); box-shadow:0 18px 46px rgba(154,52,18,.15); }}
    .kpi-primary {{ background:linear-gradient(135deg,#fed7aa,#fff7ed); }} .kpi-hot {{ background:linear-gradient(135deg,#ffe4e6,#fff7ed); }}
    .kpi-label {{ color:var(--muted); font-size:14px; display:block; margin-bottom:8px; }}
    .kpi-card strong {{ color:#7c2d12; font-size:30px; line-height:1; display:block; }}
    .kpi-card small {{ color:var(--muted); display:block; margin-top:10px; }}
    .section {{ scroll-margin-top:86px; margin-top:20px; }}
    .panel {{ padding:22px; margin-bottom:20px; }}
    .panel-title {{ display:flex; justify-content:space-between; gap:18px; align-items:flex-start; margin-bottom:14px; }}
    .panel-title h2 {{ margin:6px 0 0; font-size:24px; }}
    .panel-title p, .hint {{ color:var(--muted); line-height:1.7; margin:0; }}
    .grid-2 {{ display:grid; grid-template-columns:1fr 1fr; gap:20px; }}
    .chart {{ width:100%; max-height:420px; object-fit:contain; display:block; border-radius:18px; background:white; border:1px solid var(--line); }}
    .table-toolbar {{ display:flex; justify-content:space-between; gap:12px; align-items:center; flex-wrap:wrap; margin:12px 0 14px; }}
    .toolbar-left {{ display:flex; gap:10px; flex-wrap:wrap; align-items:center; }}
    input[type="text"] {{ width:280px; padding:11px 14px; border:1px solid rgba(251,146,60,.32); border-radius:999px; background:rgba(255,255,255,.88); outline:none; color:var(--text); }}
    input[type="text"]:focus {{ box-shadow:0 0 0 4px rgba(249,115,22,.12); }}
    label.check {{ display:flex; align-items:center; gap:7px; color:#7c2d12; font-weight:800; font-size:13px; padding:8px 10px; border-radius:999px; background:#ffedd5; border:1px solid var(--line); }}
    .table-wrap, .detail-table-wrap {{ overflow:auto; border:1px solid var(--line); border-radius:18px; background:rgba(255,255,255,.68); }}
    .table-wrap {{ max-height:520px; }} .detail-table-wrap {{ max-height:260px; margin-top:10px; }}
    .table-wrap.no-scroll {{ max-height:none; }}
    table {{ border-collapse:collapse; width:100%; font-size:14px; }}
    th,td {{ border-bottom:1px solid rgba(251,146,60,.18); padding:10px 11px; text-align:left; vertical-align:top; white-space:nowrap; }}
    th {{ position:sticky; top:0; z-index:5; background:#fff1e6; color:#7c2d12; font-weight:900; }}
    tbody tr:hover {{ background:rgba(255,237,213,.56); }}
    .summary-cell,.evidence-cell,.text-cell {{ white-space:normal; min-width:280px; line-height:1.7; }}
    .empty-cell {{ color:var(--muted); line-height:1.7; padding:18px !important; }}
    .pill, .badge {{ display:inline-flex; align-items:center; justify-content:center; border-radius:999px; padding:5px 9px; font-size:12px; font-weight:900; background:#ffedd5; color:#7c2d12; border:1px solid var(--line); white-space:nowrap; }}
    .pill-hot, .badge-hot {{ background:linear-gradient(135deg,#f97316,#fb7185); color:white; border-color:transparent; box-shadow:0 8px 18px rgba(249,115,22,.20); }}
    .metric-tag {{ display:inline-block; background:rgba(249,115,22,.08); color:#9a3412; padding:2px 6px; border-radius:8px; font-size:11px; font-weight:800; margin:2px; }}
    .metrics-cell {{ line-height:1.6; min-width:220px; }}
    .question-table-wide th:nth-child(1) {{ width:80px; min-width:80px; }}
    .question-table-wide th:nth-child(2) {{ width:auto; min-width:200px; }}
    .question-table-wide th:nth-child(3) {{ width:240px; min-width:240px; }}
    .view-btn {{ border:0; background:linear-gradient(135deg,#f97316,#fb7185); color:white; padding:9px 13px; border-radius:999px; cursor:pointer; font-weight:900; box-shadow:0 10px 22px rgba(249,115,22,.24); white-space:nowrap; }}
    .view-btn:hover, .small-btn:hover, .quick-links a:hover {{ filter:brightness(1.04); transform:translateY(-1px); }}
    .compact-view-btn {{ padding:7px 10px; font-size:12px; box-shadow:0 8px 16px rgba(249,115,22,.18); }}
    .secondary-view-btn {{ background:linear-gradient(135deg,#7c2d12,#ea580c); }}
    .frame-table-wrap {{ max-height:620px; }}
    .frame-row {{ scroll-margin-top:90px; }}
    .frame-summary-cell {{ white-space:normal; min-width:320px; max-width:560px; line-height:1.7; color:#553018; }}
    .action-cell {{ min-width:190px; white-space:normal; }}
    .frame-actions {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:8px; }}
    .muted-action {{ color:var(--muted); font-size:12px; }}
    .student-detail-details {{ margin-top:6px; }}
    details summary {{ cursor:pointer; font-weight:900; color:var(--hot); }}
    .compact-detail-table-wrap {{ max-height:240px; min-width:640px; }}
    .formula {{ font-family:Consolas, 'Courier New', monospace; background:#fff7ed; border:1px dashed var(--line-strong); border-radius:16px; padding:14px; color:#7c2d12; line-height:1.7; overflow:auto; }}
    .modal {{ display:none; position:fixed; z-index:100; inset:0; background:rgba(67,20,7,.82); padding:24px; backdrop-filter:blur(8px); }}
    .modal-content {{ max-width:96vw; max-height:88vh; margin:48px auto 0; display:block; background:white; border-radius:18px; box-shadow:0 24px 70px rgba(0,0,0,.28); }}
    .modal-title {{ color:white; text-align:center; font-size:18px; margin-top:0; }}
    .modal-close {{ position:fixed; right:28px; top:20px; color:white; font-size:38px; cursor:pointer; font-weight:1000; }}
    .back-top {{ position:fixed; right:22px; bottom:22px; z-index:40; border:0; border-radius:999px; width:48px; height:48px; background:linear-gradient(135deg,#f97316,#fb7185); color:white; font-weight:1000; box-shadow:0 16px 34px rgba(154,52,18,.24); cursor:pointer; }}
    @media (max-width:1240px) {{ .layout {{ grid-template-columns:1fr; }} .side-nav {{ position:relative; top:0; height:auto; display:block; }} .nav-links {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:6px; }} .kpi-grid {{ grid-template-columns:repeat(3,1fr); }} .grid-2 {{ grid-template-columns:1fr; }} }}
    @media (max-width:760px) {{ .layout {{ width:calc(100% - 20px); padding-top:10px; }} .top-ribbon {{ position:relative; flex-direction:column; align-items:flex-start; }} .hero-grid {{ grid-template-columns:1fr; }} .hero h2 {{ font-size:30px; }} .kpi-grid {{ grid-template-columns:repeat(2,1fr); }} .nav-links {{ grid-template-columns:1fr 1fr; }} input[type="text"] {{ width:100%; }} .panel-title {{ flex-direction:column; }} }}
  </style>
</head>
<body>
  <div class="layout">
    <aside class="side-nav">
      <div class="brand">
        <h1>课堂行为分析报告</h1>
        # <p>30 秒抽帧 · YOLO精度优先 · 音频提问识别 · 提问后张嘴率</p>
      </div>
      <div class="nav-group-title">REPORT NAVIGATION</div>
      <nav class="nav-links" id="sideNav">
        <a class="nav-link active" href="#overview"><span class="nav-dot"></span>总览概况</a>
        <a class="nav-link" href="#charts"><span class="nav-dot"></span>图表分析</a>
        <a class="nav-link" href="#questions"><span class="nav-dot"></span>老师提问</a>
        <!--
        <a class="nav-link" href="#summary"><span class="nav-dot"></span>30秒汇总</a>
        <a class="nav-link" href="#frames"><span class="nav-dot"></span>逐帧截图</a>
        <a class="nav-link" href="#formula"><span class="nav-dot"></span>评分公式</a>
        -->
      </nav>
    </aside>

    <main class="main">
      <div class="top-ribbon">
        <div><strong>课堂行为数据看板</strong> · 音频状态：{fmt(video_summary.get('audio_status',''))}</div>
        <div class="quick-links">
          <a href="#questions">查看提问</a><a href="#summary">查看汇总表</a><a href="#frames">查看截图</a>
        </div>
      </div>

      <section id="overview" class="hero section">
        <div class="hero-grid">
          <div>
            <span class="eyebrow">CLASSROOM INSIGHT DASHBOARD</span>
            <h2>综合课堂分值：{video_summary.get('overall_score', 0):.2f} 分</h2>
            <p class="summary-text">{fmt(video_summary.get('summary_text', ''))}</p>
          </div>
          <div class="score-ring"><span>{video_summary.get('overall_score',0):.1f}</span><small>/ 100 · {fmt(video_summary.get('score_level',''))}</small></div>
        </div>
      </section>

      {cards_html}

      <section id="charts" class="section">
        <div class="panel chart-panel">
          <div class="panel-title"><div><span class="eyebrow">QUESTION TIMELINE</span><h2>提问时间分布</h2></div><p>横轴为视频时间（分钟），纵轴标记提问发生位置。</p></div>
          <img class="chart" src="{question_timeline_chart_rel}" alt="提问时间分布图">
        </div>
        <div class="panel chart-panel">
          <div class="panel-title"><div><span class="eyebrow">BEHAVIOR TIMELINE</span><h2>课堂行为趋势</h2></div><p>展示各类课堂行为在各帧中的变化趋势。</p></div>
          <img class="chart" src="{behavior_chart_rel}" alt="课堂行为趋势图">
        </div>
      </section>

      <section id="questions" class="section panel">
        <div class="panel-title">
          <div><span class="eyebrow">AUDIO QUESTION DETECTION</span><h2>老师提问时间点</h2></div>
          <p>将音频识别出的老师提问映射到“提问后的下一个分析帧”，用于计算该响应帧的学生张嘴率。</p>
        </div>
        <div class="table-toolbar"><div class="toolbar-left"><input id="questionSearch" type="text" placeholder="搜索提问文本或时间点"></div></div>
        <div class="table-wrap no-scroll">
          <table id="questionTable" class="question-table-wide">
            <thead><tr><th>时间点</th><th>提问内容</th><th>指标</th></tr></thead>
            <tbody>{question_rows}</tbody>
          </table>
        </div>
      </section>

      <!-- 30秒汇总看板已注释
      <section id="summary" class="section panel">
        ... 30秒汇总 ...
      </section>
      -->

      <section id="frames" class="section panel">
        ... 逐帧截图 ...
      </section>

      <section id="formula" class="section panel">
        ... 评分公式 ...
      </section>
    </main>
  </div>

  <button class="back-top" id="backTop" title="返回顶部">↑</button>

  <div id="imageModal" class="modal">
    <span class="modal-close" id="modalClose">&times;</span>
    <p class="modal-title" id="modalTitle"></p>
    <img class="modal-content" id="modalImage">
  </div>

  <script>
    const modal = document.getElementById("imageModal");
    const modalImage = document.getElementById("modalImage");
    const modalTitle = document.getElementById("modalTitle");
    const modalClose = document.getElementById("modalClose");
    document.querySelectorAll(".view-btn").forEach(function(btn) {{
      btn.addEventListener("click", function() {{
        const img = this.getAttribute("data-img");
        const title = this.getAttribute("data-title");
        if (!img) {{ alert("该段没有可查看的标注图片。"); return; }}
        modal.style.display = "block"; modalImage.src = img; modalTitle.textContent = title || "";
      }});
    }});
    modalClose.onclick = function() {{ modal.style.display = "none"; modalImage.src = ""; }};
    modal.onclick = function(event) {{ if (event.target === modal) {{ modal.style.display = "none"; modalImage.src = ""; }} }};
    document.getElementById("backTop").onclick = function() {{ window.scrollTo({{ top: 0, behavior: "smooth" }}); }};

    function filterCards() {{
      const keyword = (document.getElementById("segmentSearch").value || "").trim().toLowerCase();
      const onlyQ = document.getElementById("onlyQuestionCards").checked;
      document.querySelectorAll("#frameTable tbody .frame-row").forEach(function(row) {{
        const segment = row.getAttribute("data-segment") || "";
        const isQ = row.getAttribute("data-q") === "1";
        const text = row.innerText.toLowerCase();
        const visible = (!keyword || segment.includes(keyword) || text.includes(keyword)) && (!onlyQ || isQ);
        row.style.display = visible ? "" : "none";
      }});
    }}
    document.getElementById("segmentSearch").addEventListener("input", filterCards);
    document.getElementById("onlyQuestionCards").addEventListener("change", filterCards);
    document.getElementById("clearCardFilter").addEventListener("click", function() {{ document.getElementById("segmentSearch").value=""; document.getElementById("onlyQuestionCards").checked=false; filterCards(); }});

    function filterSummary() {{
      const keyword = (document.getElementById("summarySearch").value || "").trim().toLowerCase();
      const onlyQ = document.getElementById("onlyQuestionSummary").checked;
      document.querySelectorAll("#summaryTable tbody tr").forEach(function(row) {{
        const isQ = row.getAttribute("data-q") === "1";
        const text = row.innerText.toLowerCase();
        row.style.display = ((!keyword || text.includes(keyword)) && (!onlyQ || isQ)) ? "" : "none";
      }});
    }}
    document.getElementById("summarySearch").addEventListener("input", filterSummary);
    document.getElementById("onlyQuestionSummary").addEventListener("change", filterSummary);
    document.getElementById("clearSummaryFilter").addEventListener("click", function() {{ document.getElementById("summarySearch").value=""; document.getElementById("onlyQuestionSummary").checked=false; filterSummary(); }});

    document.getElementById("questionSearch").addEventListener("input", function() {{
      const keyword = this.value.trim().toLowerCase();
      document.querySelectorAll("#questionTable tbody tr").forEach(function(row) {{ row.style.display = (!keyword || row.innerText.toLowerCase().includes(keyword)) ? "" : "none"; }});
    }});

    const sections = Array.from(document.querySelectorAll(".section"));
    const navLinks = Array.from(document.querySelectorAll(".nav-link"));
    const observer = new IntersectionObserver(function(entries) {{
      entries.forEach(function(entry) {{
        if (entry.isIntersecting) {{
          navLinks.forEach(function(a) {{ a.classList.toggle("active", a.getAttribute("href") === "#" + entry.target.id); }});
        }}
      }});
    }}, {{ rootMargin: "-35% 0px -55% 0px", threshold: 0 }});
    sections.forEach(function(section) {{ observer.observe(section); }});
  </script>
</body>
</html>
"""

    output_path.write_text(html, encoding="utf-8")
    return str(output_path)


def generate_batch_entry_html(
    video_path: Path,
    video_duration: float,
    analysis_started_at: datetime,
    analysis_finished_at: datetime,
    dashboard_path: str,
    xlsx_path: Path,
    summary_csv_path: Path,
    questions_csv_path: Path,
    transcript_csv_path: Path,
    video_summary_csv_path: Path,
    student_csv_path: Path,
    yolo_csv_path: Path,
    video_summary: Dict[str, Any],
) -> str:
    """生成 batch.html 入口页。

    batch.html 只保留基础信息和结果入口，不展示完整 dashboard 的具体看板内容。
    classroom_dashboard.html 仍保持完整可视化报告。
    """
    output_path = OUTPUT_DIR / "batch.html"

    def rel(path_value: Any) -> str:
        return html_escape(output_relative_path(str(path_value)))

    def abs_text(path_value: Any) -> str:
        return html_escape(str(Path(path_value)))

    def link(path_value: Any, label: str) -> str:
        href = rel(path_value)
        return f'<a class="link" href="{href}">{html_escape(label)}</a>'

    elapsed_seconds = max(0.0, (analysis_finished_at - analysis_started_at).total_seconds())
    generated_at = format_datetime_cn(datetime.now())
    version_text = (
        f"每 {SEGMENT_SECONDS} 秒抽取 1 帧；"
        f"识别老师提问时间点，并统计提问后响应帧的学生张嘴率。"
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>课堂视频批量分析结果</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      font-family: "Microsoft YaHei", "SimHei", Arial, sans-serif;
      color: #3b1f12;
      background:
        radial-gradient(circle at 8% 4%, rgba(251,146,60,.34), transparent 26%),
        radial-gradient(circle at 92% 0%, rgba(251,113,133,.18), transparent 30%),
        linear-gradient(135deg, #fff7ed 0%, #fffbeb 48%, #fff1e6 100%);
    }}
    body::before {{
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      background-image:
        linear-gradient(rgba(255,255,255,.42) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,.42) 1px, transparent 1px);
      background-size: 42px 42px;
      opacity: .65;
    }}
    .wrap {{
      position: relative;
      width: min(1680px, calc(100% - 64px));
      margin: 30px auto;
      padding: 34px 28px 28px;
      background: rgba(255,255,255,.88);
      border: 1px solid rgba(251,146,60,.22);
      border-radius: 30px;
      box-shadow: 0 24px 70px rgba(154,52,18,.14);
      backdrop-filter: blur(12px);
    }}
    h1 {{ margin: 0 0 24px; font-size: 34px; letter-spacing: -0.03em; color: #2f160b; }}
    .notice {{
      border-left: 7px solid #f97316;
      background: #fff7ed;
      border-radius: 10px;
      padding: 16px 20px;
      margin-bottom: 22px;
      line-height: 1.8;
      font-size: 17px;
    }}
    .info-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 22px;
    }}
    .info-card {{
      border: 1px solid rgba(251,146,60,.26);
      background: rgba(255,251,235,.72);
      border-radius: 16px;
      padding: 14px 16px;
      min-height: 82px;
      overflow-wrap: anywhere;
    }}
    .info-card b {{ display: block; color: #7c2d12; margin-bottom: 8px; font-size: 14px; }}
    .info-card span {{ display: block; color: #442315; line-height: 1.45; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: rgba(255,255,255,.78);
      border: 1px solid #fed7aa;
      border-radius: 14px;
      overflow: hidden;
    }}
    th, td {{
      border: 1px solid #fed7aa;
      padding: 13px 12px;
      text-align: left;
      vertical-align: top;
      line-height: 1.55;
    }}
    th {{ background: #ffedd5; color: #7c2d12; font-weight: 900; text-align: center; white-space: nowrap; }}
    td {{ color: #3b1f12; overflow-wrap: anywhere; }}
    .status {{ font-weight: 900; color: #166534; }}
    .link {{ color: #ea580c; font-weight: 900; text-decoration: none; }}
    .link:hover {{ text-decoration: underline; }}
    .path-cell {{ min-width: 360px; }}
    .footer {{ margin-top: 18px; color: #8a5a34; font-size: 13px; line-height: 1.8; }}
    @media (max-width: 1100px) {{
      .info-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .wrap {{ width: calc(100% - 24px); padding: 24px 16px; }}
      table {{ font-size: 14px; }}
    }}
    @media (max-width: 760px) {{
      .info-grid {{ grid-template-columns: 1fr; }}
      h1 {{ font-size: 28px; }}
      th, td {{ padding: 10px 8px; }}
    }}
  </style>
</head>
<body>
  <main class="wrap">
    <h1>课堂视频批量分析结果</h1>

    <div class="notice">
      <div>生成时间：{html_escape(generated_at)}</div>
      <div>当前版本：{html_escape(version_text)}</div>
    </div>

    <section class="info-grid" aria-label="基础分析信息">
      <div class="info-card"><b>大模型名称</b><span>{html_escape(ARK_MODEL)}</span></div>
      <div class="info-card"><b>视频分析模型名称</b><span>{html_escape(get_video_analysis_model_name())}</span></div>
      <div class="info-card"><b>音频分析模型名称</b><span>{html_escape(get_audio_analysis_model_name())}</span></div>
      <div class="info-card"><b>模型接口</b><span>{html_escape(ARK_BASE_URL)}</span></div>
      <div class="info-card"><b>开始时间</b><span>{html_escape(format_datetime_cn(analysis_started_at))}</span></div>
      <div class="info-card"><b>结束时间</b><span>{html_escape(format_datetime_cn(analysis_finished_at))}</span></div>
      <div class="info-card"><b>持续时间</b><span>{html_escape(format_duration_cn(elapsed_seconds))}</span></div>
      <div class="info-card"><b>视频时长</b><span>{html_escape(format_duration_cn(video_duration))}</span></div>
    </section>

    <table>
      <thead>
        <tr>
          <th>序号</th>
          <th>视频路径</th>
          <th>状态</th>
          <th>输出目录</th>
          <th>HTML报告</th>
          <th>Excel</th>
          <th>30秒汇总</th>
          <th>老师提问</th>
          <th>音频转写</th>
          <th>视频总结</th>
          <th>学生明细</th>
          <th>YOLO明细</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>1</td>
          <td class="path-cell">{abs_text(video_path)}</td>
          <td class="status">成功</td>
          <td class="path-cell">{abs_text(OUTPUT_DIR)}</td>
          <td>{link(dashboard_path, "打开 HTML 报告")}</td>
          <td>{link(xlsx_path, "打开 Excel")}</td>
          <td>{link(summary_csv_path, "30秒汇总 CSV")}</td>
          <td>{link(questions_csv_path, "老师提问 CSV")}</td>
          <td>{link(transcript_csv_path, "音频转写 CSV")}</td>
          <td>{link(video_summary_csv_path, "视频总结 CSV")}</td>
          <td>{link(student_csv_path, "学生明细 CSV")}</td>
          <td>{link(yolo_csv_path, "YOLO明细 CSV")}</td>
        </tr>
      </tbody>
    </table>

    <div class="footer">
      batch.html 仅作为结果入口页；完整可视化内容请点击“打开 HTML 报告”进入 classroom_dashboard.html。
    </div>
  </main>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return str(output_path)


# =========================
# 10. 主流程
# =========================

def main():
    args = parse_args()
    check_ffmpeg()

    video_path = resolve_video_path(args.video)
    configure_output_dirs_for_video(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"未找到视频文件：{video_path}")
    if video_path.suffix.lower() not in {".mp4", ".ts", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".m4v"}:
        print(f"提示：当前输入文件后缀为 {video_path.suffix}，可能不支持，但会继续尝试处理。")

    reset_visual_results_if_requested()
    analysis_started_at = datetime.now()

    print(f"当前方舟模型：{ARK_MODEL}")
    print(f"当前 YOLO 模型：{YOLO_MODEL_PATH}")
    print(f"YOLO_CONF={YOLO_CONF}, YOLO_IOU={YOLO_IOU}, YOLO_IMG_SIZE={YOLO_IMG_SIZE}, FRAME_WIDTH={FRAME_WIDTH}")
    print(f"分块检测：ENABLE_TILED_YOLO={ENABLE_TILED_YOLO}, YOLO_TILE_SIZE={YOLO_TILE_SIZE}, YOLO_TILE_OVERLAP={YOLO_TILE_OVERLAP}, YOLO_NMS_IOU={YOLO_NMS_IOU}")
    print(f"抽帧策略：每 {SEGMENT_SECONDS} 秒抽取 1 帧，默认取每段第 {FRAME_OFFSET_SECONDS} 秒附近。")
    print(f"音频识别：ENABLE_AUDIO_QUESTION_DETECTION={ENABLE_AUDIO_QUESTION_DETECTION}, ASR_MODEL_SIZE={ASR_MODEL_SIZE}")
    print("统计策略：不使用固定课堂人数；不再分析发呆 daze；根据老师提问后的半分钟帧张嘴率体现课堂参与度。")
    print(f"当前视频：{video_path}")
    print(f"当前输出目录：{OUTPUT_DIR}")

    video_duration = get_video_duration(video_path)

    print(f"开始每 {SEGMENT_SECONDS} 秒抽取一帧...")
    frame_infos = extract_segment_frames(video_path, duration=video_duration)
    print(f"共抽取 {len(frame_infos)} 帧（原始高密度）。")

    try:
        transcript, questions, audio_status = analyze_audio_questions(video_path, frame_infos)
    except Exception as exc:
        transcript, questions, audio_status = [], [], f"音频提问识别失败：{exc}"
        print(audio_status)

    print()
    print("应用提问帧筛选策略...")
    frame_infos = filter_frames_by_question_strategy(frame_infos)

    transcript_df = pd.DataFrame(transcript)
    questions_df = pd.DataFrame(questions)
    transcript_csv_path = OUTPUT_DIR / "classroom_audio_transcript.csv"
    questions_csv_path = OUTPUT_DIR / "classroom_teacher_questions.csv"
    transcript_df.to_csv(transcript_csv_path, index=False, encoding="utf-8-sig")
    questions_df.to_csv(questions_csv_path, index=False, encoding="utf-8-sig")

    json_path = OUTPUT_DIR / "classroom_behavior_result.json"
    partial_jsonl_path = OUTPUT_DIR / "classroom_behavior_result.partial.jsonl"
    results_by_segment = load_resume_results(json_path=json_path, partial_jsonl_path=partial_jsonl_path)
    completed_segments = set(results_by_segment.keys())

    if completed_segments:
        print(f"已完成 {len(completed_segments)} / {len(frame_infos)} 帧，将跳过已完成帧并继续断点续跑。")
    else:
        print("未发现可用断点，将从第 1 帧开始分析。")

    print(f"开始执行 YOLO 检测并调用方舟模型分析（共 {len(frame_infos)} 帧，提问后连续 6 帧精细分析 + 其余每 3 帧保留 1 帧）...")
    for frame_info in tqdm(frame_infos):
        seg_idx = int(frame_info["segment_index"])
        if seg_idx in completed_segments:
            continue

        result = None
        try:
            result = analyze_frame(frame_info)
            result["annotated_path"] = annotate_frame(result)
            results_by_segment[seg_idx] = result
            completed_segments.add(seg_idx)
            append_jsonl_result(partial_jsonl_path, result)
            print(f"已保存断点：segment {seg_idx}，当前完成 {len(completed_segments)} / {len(frame_infos)} 帧。")
        except Exception as e:
            print(f"第 {frame_info['segment_index']} 个 30 秒段分析失败：{e}")
            failed_result = {
                "segment_index": frame_info["segment_index"],
                "minute_index": frame_info["minute_index"],
                "start_second": frame_info["start_second"],
                "end_second": frame_info["end_second"],
                "frame_time_second": frame_info["frame_time_second"],
                "frame_path": str(frame_info["frame_path"]),
                "annotated_path": "",
                "image_width": None,
                "image_height": None,
                "coordinate_system": "origin_top_left_x_right_y_down_normalized",
                "yolo_person_count": 0,
                "detected_student_count": 0,
                "yolo_detections": [],
                "yolo_debug_path": "",
                "student_count": 0,
                "students": [],
                "excluded_persons": [],
                "behavior_counts": recompute_behavior_counts([]),
                "mouth_open_count": 0,
                "mouth_open_rate": 0.0,
                "is_question_response_frame": bool(frame_info.get("is_question_response_frame")),
                "questions_before_this_frame": frame_info.get("questions_before_this_frame", []),
                "question_text_before_this_frame": "；".join([q.get("question_text", "") for q in frame_info.get("questions_before_this_frame", [])]),
                "class_state": "分析失败",
                "summary": str(e),
                "overall_confidence": 0.0
            }
            results_by_segment[seg_idx] = failed_result
            completed_segments.add(seg_idx)
            append_jsonl_result(partial_jsonl_path, failed_result)
        finally:
            try:
                del result
            except Exception:
                pass
            cleanup_memory()

    results = sorted_results_from_map(results_by_segment)
    atomic_write_json(json_path, results)
    print(f"已汇总生成稳定 JSON：{json_path}")
    print("开始整理结果...")

    student_df = flatten_results(results)
    summary_df = build_segment_summary(results)
    yolo_df = build_yolo_detection_table(results)
    video_summary = build_video_summary(summary_df, questions=questions, audio_status=audio_status)

    analysis_finished_at = datetime.now()
    analysis_elapsed_seconds = max(0.0, (analysis_finished_at - analysis_started_at).total_seconds())
    video_summary.update({
        "video_name": video_path.name,
        "video_path": str(video_path),
        "output_dir": str(OUTPUT_DIR),
        "video_duration_seconds": round(float(video_duration), 2),
        "video_duration_text": format_duration_cn(video_duration),
        "analysis_start_time": format_datetime_cn(analysis_started_at),
        "analysis_end_time": format_datetime_cn(analysis_finished_at),
        "analysis_duration_seconds": round(analysis_elapsed_seconds, 2),
        "analysis_duration_text": format_duration_cn(analysis_elapsed_seconds),
        "large_model_name": ARK_MODEL,
        "video_analysis_model_name": get_video_analysis_model_name(),
        "audio_analysis_model_name": get_audio_analysis_model_name(),
        "model_base_url": ARK_BASE_URL,
        "yolo_model": YOLO_MODEL_PATH,
    })
    video_summary_df = pd.DataFrame([video_summary])

    student_csv_path = OUTPUT_DIR / "classroom_behavior_student_detail.csv"
    summary_csv_path = OUTPUT_DIR / "classroom_behavior_segment_summary.csv"
    summary_csv_legacy_path = OUTPUT_DIR / "classroom_behavior_minute_summary.csv"
    yolo_csv_path = OUTPUT_DIR / "classroom_yolo_detection_detail.csv"
    video_summary_csv_path = OUTPUT_DIR / "classroom_video_summary.csv"
    xlsx_path = OUTPUT_DIR / "classroom_behavior_result.xlsx"

    student_df.to_csv(student_csv_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv_legacy_path, index=False, encoding="utf-8-sig")
    yolo_df.to_csv(yolo_csv_path, index=False, encoding="utf-8-sig")
    video_summary_df.to_csv(video_summary_csv_path, index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        video_summary_df.to_excel(writer, sheet_name="video_summary", index=False)
        summary_df.to_excel(writer, sheet_name="segment_summary", index=False)
        questions_df.to_excel(writer, sheet_name="teacher_questions", index=False)
        transcript_df.to_excel(writer, sheet_name="audio_transcript", index=False)
        student_df.to_excel(writer, sheet_name="student_detail", index=False)
        yolo_df.to_excel(writer, sheet_name="yolo_detection_detail", index=False)

    behavior_chart_path = plot_behavior_timeline(summary_df)
    max_seconds = summary_df["frame_time_second"].max() if not summary_df.empty else 0
    question_timeline_chart_path = plot_question_timeline(questions, max_seconds)

    dashboard_path = generate_dashboard(
        results=results,
        summary_df=summary_df,
        video_summary=video_summary,
        behavior_chart_path=behavior_chart_path,
        question_timeline_chart_path=question_timeline_chart_path,
        questions=questions,
        transcript=transcript
    )

    batch_path = generate_batch_entry_html(
        video_path=video_path,
        video_duration=video_duration,
        analysis_started_at=analysis_started_at,
        analysis_finished_at=analysis_finished_at,
        dashboard_path=dashboard_path,
        xlsx_path=xlsx_path,
        summary_csv_path=summary_csv_path,
        questions_csv_path=questions_csv_path,
        transcript_csv_path=transcript_csv_path,
        video_summary_csv_path=video_summary_csv_path,
        student_csv_path=student_csv_path,
        yolo_csv_path=yolo_csv_path,
        video_summary=video_summary,
    )

    print("分析完成！")
    print(f"JSON 结果：{json_path}")
    print(f"音频转写 CSV：{transcript_csv_path}")
    print(f"老师提问 CSV：{questions_csv_path}")
    print(f"学生明细 CSV：{student_csv_path}")
    print(f"30秒段汇总 CSV：{summary_csv_path}")
    print(f"兼容旧名分钟汇总 CSV：{summary_csv_legacy_path}")
    print(f"YOLO 检测明细 CSV：{yolo_csv_path}")
    print(f"视频总结 CSV：{video_summary_csv_path}")
    print(f"Excel 结果：{xlsx_path}")
    print(f"完整可视化报告：{dashboard_path}")
    print(f"批量入口页：{batch_path}")
    print(f"可以直接双击打开 {OUTPUT_DIR / 'batch.html'} 查看结果入口。")

    if args.open_report:
        webbrowser.open(Path(batch_path).resolve().as_uri())


if __name__ == "__main__":
    main()
