# 课堂视频行为分析工具

本项目用于对课堂视频进行自动化行为分析，支持从课堂视频中抽取关键帧，使用 YOLO 进行人体检测，并结合多模态大模型判断学生课堂行为。同时支持音频转写与老师提问识别，最终生成 HTML 可视化报告和 Excel 数据表。

## 功能特点

* 支持课堂视频自动分析
* 支持 YOLO 人体检测
* 支持学生行为识别：

  * 举手
  * 抬头听讲
  * 低头
  * 交谈
  * 站立或离座
  * 不确定行为
* 支持音频转写
* 支持识别老师提问时间点
* 支持统计提问后学生张嘴率
* 支持生成 HTML 可视化报告
* 支持生成 Excel / CSV 数据表
* 支持断点续跑
* 支持通过 CoPaw Skill 一键调用

## 项目结构

推荐项目目录结构如下：

```text
classroom_behavior_analysis/
├─ analyze_classroom_yolo_known_total.py
├─ requirements.txt
├─ .env
├─ videos/
│  └─ test_1min.mp4
├─ outputs/
│  └─ 分析结果输出目录
└─ README.md
```

如果使用 CoPaw Skill，技能目录结构如下：

```text
C:\Users\Nova\clawd\skills\classroom-behavior-analysis\
├─ SKILL.md
└─ run.bat
```

## 环境要求

建议使用：

```text
Windows 10 / Windows 11
Python 3.11
FFmpeg
本地大模型服务，例如 LM Studio
CoPaw / OpenClaw，可选
```

不建议使用 Python 3.14，因为部分依赖库可能暂不兼容。

## 安装步骤

### 1. 创建虚拟环境

进入项目目录：

```powershell
cd C:\classroom_behavior_analysis
```

创建 Python 3.11 虚拟环境：

```powershell
py -3.11 -m venv .venv
```

激活虚拟环境：

```powershell
.\.venv\Scripts\activate
```

升级 pip：

```powershell
python -m pip install --upgrade pip
```

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

## 配置 `.env`

在项目根目录创建 `.env` 文件。

如果使用本地 LM Studio / OpenAI 兼容接口，可以参考：

```env
ARK_API_KEY=anything
ARK_MODEL=Qwen3.6-35B-A3B-UD-Q5_K_M.gguf
ARK_BASE_URL=http://127.0.0.1:1234/v1
```

如果使用其他 OpenAI 兼容 API，请根据实际情况修改：

```env
ARK_API_KEY=你的API_KEY
ARK_MODEL=你的模型名称
ARK_BASE_URL=你的接口地址
```

注意：`.env` 文件中可能包含敏感信息，不建议上传到 Git 仓库。

## 检查本地大模型接口

如果使用 LM Studio，本地模型服务启动后，可以在终端中检查：

```powershell
curl.exe http://127.0.0.1:1234/v1/models
```

正常情况下会返回模型列表。`.env` 中的 `ARK_MODEL` 应该填写返回结果里的模型 `id`。

## 视频文件放置位置

待分析视频需要放在：

```text
C:\classroom_behavior_analysis\videos\
```

例如：

```text
C:\classroom_behavior_analysis\videos\test_1min.mp4
```

## 直接运行分析

在项目目录中执行：

```powershell
cd C:\classroom_behavior_analysis
.\.venv\Scripts\activate
python -u analyze_classroom_yolo_known_total.py --video "C:\classroom_behavior_analysis\videos\test_1min.mp4" --open-report
```

也可以只传视频名：

```powershell
python -u analyze_classroom_yolo_known_total.py --video test_1min --open-report
```

程序会自动在 `videos` 目录中查找：

```text
test_1min.mp4
```

## 输出结果

分析完成后，结果会输出到：

```text
C:\classroom_behavior_analysis\outputs\
```

典型输出目录类似：

```text
C:\classroom_behavior_analysis\outputs\2026-06-18_test_1min.mp4分析结果\
```

输出内容包括：

```text
classroom_dashboard.html
batch.html
classroom_behavior_result.xlsx
classroom_behavior_result.json
classroom_behavior_student_detail.csv
classroom_behavior_segment_summary.csv
classroom_teacher_questions.csv
classroom_audio_transcript.csv
classroom_yolo_detection_detail.csv
frames/
annotated/
charts/
yolo_debug/
audio/
```

其中：

* `batch.html` 是结果入口页
* `classroom_dashboard.html` 是完整可视化报告
* `classroom_behavior_result.xlsx` 是 Excel 汇总结果
* `classroom_teacher_questions.csv` 是老师提问识别结果
* `classroom_audio_transcript.csv` 是音频转写结果
* `annotated/` 中保存带学生行为标注的截图
* `yolo_debug/` 中保存 YOLO 检测框调试图

## 使用 CoPaw Skill 调用

如果已经配置好 CoPaw Skill，可以在 CoPaw 对话框中输入：

```text
请调用 classroom-behavior-analysis 技能分析 test_1min 课堂视频。视频名不带 .mp4 后缀。分析完成后告诉我 HTML 报告和 Excel 表格的输出路径。
```

或者更简洁地写：

```text
使用 classroom-behavior-analysis 技能，分析 test_1min 这个课堂视频。
```

注意：传给 Skill 的视频名不需要带 `.mp4` 后缀。

## Skill 目录中的 `run.bat`

CoPaw Skill 会调用 `run.bat`，推荐内容如下：

```bat
@echo off
setlocal

set "VIDEO_NAME=%~1"

if "%VIDEO_NAME%"=="" (
  echo ERROR: missing video_name. Example: run.bat test_1min
  exit /b 1
)

if /I "%VIDEO_NAME:~-4%"==".mp4" (
  set "VIDEO_NAME=%VIDEO_NAME:~0,-4%"
)

set "PROJECT_DIR=C:\classroom_behavior_analysis"
set "VIDEO_FILE=%PROJECT_DIR%\videos\%VIDEO_NAME%.mp4"

echo [Skill] video_name=%VIDEO_NAME%
echo [Skill] video_file=%VIDEO_FILE%

if not exist "%VIDEO_FILE%" (
  echo ERROR: video file not found: %VIDEO_FILE%
  exit /b 2
)

cd /d "%PROJECT_DIR%" || exit /b 3

if exist ".venv\Scripts\activate.bat" (
  call ".venv\Scripts\activate.bat"
)

set "PYTHONUNBUFFERED=1"

python -u "analyze_classroom_yolo_known_total.py" --video "%VIDEO_FILE%" --open-report

exit /b %ERRORLEVEL%
```

## Skill 配置示例

`SKILL.md` 可以参考：

```yaml
---
name: classroom-behavior-analysis
description: 课堂视频行为分析专属工具。当用户要求分析课堂视频、课堂学生行为检测、课堂举手抬头低头分析、课堂音频提问识别时，必须优先调用本技能，禁止使用任何内置视频解析、缩略图生成工具。输入视频文件名（不含.mp4后缀），自动执行YOLO人体检测+多模态行为分析+音频转写，生成HTML可视化报告和Excel数据表。
tools:
  - exec
runtime:
  command: cmd /c "chcp 65001 >nul && call run.bat {{video_name}}"
  workingDir: C:\Users\Nova\clawd\skills\classroom-behavior-analysis
  timeout: 10800000
---

# 课堂行为分析技能

## 功能说明

对课堂视频进行全流程专业行为分析。

完整分析流程：

1. 按策略抽取视频关键帧
2. YOLO 检测画面中学生人体
3. 多模态大模型判定学生行为
4. 音频转写并识别老师提问时间点
5. 生成 Excel 数据表和 HTML 可视化报告

## 参数说明

- `video_name`：视频文件名，不需要带 `.mp4` 后缀
- 视频固定存放路径：`C:\classroom_behavior_analysis\videos\`
- 结果输出路径：`C:\classroom_behavior_analysis\outputs\`
```

## TS 转 MP4

如果原始视频是 `.ts` 文件，可以使用 FFmpeg 转为 `.mp4`。

无损封装转换：

```powershell
ffmpeg -i "input.ts" -c copy "output.mp4"
```

如果无损转换失败，可以重新编码：

```powershell
ffmpeg -i "input.ts" -c:v libx264 -c:a aac "output.mp4"
```

## 常见问题

### 1. `ModuleNotFoundError: No module named xxx`

说明依赖没有安装完整，执行：

```powershell
cd C:\classroom_behavior_analysis
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 2. `No module named matplotlib`

单独安装：

```powershell
python -m pip install matplotlib
```

### 3. `unrecognized arguments: test_1min`

说明脚本参数传递方式不对。应该使用：

```powershell
python -u analyze_classroom_yolo_known_total.py --video test_1min --open-report
```

而不是：

```powershell
python analyze_classroom_yolo_known_total.py test_1min
```

### 4. 本地大模型接口连接失败

检查 LM Studio 或本地 API 服务是否启动：

```powershell
curl.exe http://127.0.0.1:1234/v1/models
```

如果无法返回模型列表，需要先启动本地模型服务。

### 5. 分析过程没有输出

可以使用下面命令查看 Python 进程是否还在运行：

```powershell
Get-Process python -ErrorAction SilentlyContinue | Select-Object Name,Id,CPU,WorkingSet,StartTime
```

也可以查看输出目录是否有新文件生成：

```powershell
Get-ChildItem "C:\classroom_behavior_analysis\outputs" -Recurse -File |
Sort-Object LastWriteTime -Descending |
Select-Object -First 20 FullName,Length,LastWriteTime
```

## Git 提交建议

建议不要提交以下内容：

```text
.venv/
.env
videos/
outputs/
*.mp4
*.ts
*.avi
*.mov
*.mkv
*.xlsx
*.csv
*.json
*.pt
*.onnx
*.gguf
__pycache__/
```

推荐 `.gitignore`：

```gitignore
# Python
.venv/
__pycache__/
*.pyc
*.pyo
*.tmp

# Environment
.env

# Large files / runtime data
videos/
outputs/
*.mp4
*.ts
*.avi
*.mov
*.mkv
*.flv
*.wmv
*.m4v

# Result files
*.xlsx
*.csv
*.json

# Model files
*.pt
*.onnx
*.gguf

# IDE
.vscode/
.idea/
```

## 注意事项

本项目默认面向 Windows 环境，路径中使用了 Windows 风格路径。

本项目不识别学生身份，不做人脸识别，不推测姓名、性别、年龄、成绩、性格等隐私信息，仅统计课堂行为表现。

分析结果受视频清晰度、拍摄角度、遮挡情况、音频质量、大模型能力和 YOLO 检测效果影响，仅作为课堂行为数据辅助分析参考。
