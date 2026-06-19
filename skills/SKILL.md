---
name: classroom-behavior-analysis
description: 课堂视频行为分析专属工具。当用户要求分析课堂视频、课堂学生行为检测、课堂举手抬头低头分析、课堂音频提问识别时，必须优先调用本技能，禁止使用任何内置视频解析、缩略图生成工具。输入视频文件名（不含.mp4后缀），自动执行YOLO人体检测+多模态行为分析+音频转写，生成HTML可视化报告和Excel数据表。
tools:
  - exec
runtime:
  command: 'cmd /c "chcp 65001 >nul && run.bat "{{video_name}}""'
  workingDir: 'C:\Users\Nova\clawd\skills\classroom-behavior-analysis'
  timeout: 10800000
---

# 课堂行为分析技能

## 功能说明
对课堂视频进行全流程专业行为分析，**严禁使用内置视频缩略图、视频信息解析工具替代本技能**。
完整分析流程：
1. 按策略抽取视频关键帧
2. YOLOv8 检测画面中学生人体
3. 多模态大模型判定学生行为（举手/抬头/低头/交谈/站立离座）
4. 音频转写 + 识别老师提问时间点
5. 生成 Excel 全量数据表 + HTML 可视化报告

## 触发场景
用户提到以下内容时必须调用本技能：
- 分析课堂视频
- 课堂行为分析
- 学生课堂行为检测
- 分析 test 视频、分析某个课堂视频
- 课堂举手率、抬头率统计
- 课堂老师提问识别

## 参数说明
- `video_name`：视频文件名，**不需要带 .mp4 后缀**
- 视频固定存放路径：`C:\classroom_behavior_analysis\videos\`
- 结果输出路径：`C:\classroom_behavior_analysis\outputs\日期_文件名.mp4分析结果\`

## 执行说明
1. 自动校验视频文件是否存在
2. 后台执行分析脚本，原生支持断点续跑，中断后重跑自动接续
3. 分析完成自动打开 HTML 可视化报告
4. 报告包含：分析总时长、使用大模型名称、行为趋势图、提问时间线、逐帧明细数据