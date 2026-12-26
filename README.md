# Buzz Meeting

> 基于 [Buzz](https://github.com/chidiwilliams/buzz) 的 Windows 线上会议记录增强版。
> 目标是把系统声音 / 应用声音捕获、实时转写、可靠会议录音、会后高质量转写、说话人整理、AI 会议纪要和文档导出整合到同一个桌面应用中。

> [!IMPORTANT]
> **当前版本是 Preview。**
>
> Live Recording 提供单源实时转写。New Meeting 是独立会议入口，已接入录音保存、会后处理和纪要操作。真实设备、模型与安装包的完整流程仍需验证。

## 为什么有这个项目？

原版 Buzz 是一个成熟的本地语音转写工具，已经提供文件转写、实时麦克风转写、多种 Whisper backend、字幕导出、说话人识别等能力。

Buzz Meeting 在此基础上专注一个更具体的场景：

> **日常记录 Teams、Zoom、腾讯会议、浏览器会议、在线课程和其他 Windows 线上音频。**

理想的最终工作流是：

```text
打开 Buzz
    ↓
New Meeting
    ↓
选择麦克风 + 系统声音 / 某个应用
    ↓
Start Meeting
    ↓
实时转写 + 可靠保存音频
    ↓
Stop Meeting
    ↓
高质量会后转写
    ↓
说话人识别 / 整理
    ↓
AI Notes
    ↓
导出 DOCX / Markdown / TXT 会议纪要
```

当前代码已经完成了这条链路中的大量底层能力，但 GUI 仍在继续整合。

---

## 当前版本状态

开发基线为 Buzz 1.4.6，合入上游 67db33ed。详见[整合说明](docs/meeting/BASELINE.md)。主要交付平台为 Windows x64。

## Windows Preview 安装

从本项目 Releases 选择已发布版本。旧版 1.4.5 如附带分卷，需要将同一版本的 EXE 和全部 BIN 放在同一目录。新版使用 CPU 版 Torch，CUDA 可选。

### Windows SmartScreen

当前 Windows Preview 可能没有代码签名。

如果 Windows SmartScreen 阻止启动，请确认下载来源确实是本仓库的 GitHub Release，再根据 Windows 提示选择继续运行。

---

# 当前如何使用

## 1. 实时转写麦克风

打开：

```text
Live Recording
```

在 `Audio source` 中选择：

```text
Microphone
```

选择麦克风、模型、语言后开始实时转写。

## 2. 实时转写整个 Windows 系统声音

打开 `Live Recording`，选择：

```text
Audio source → System audio
```

Buzz 会捕获默认系统输出。

适合 Teams、Zoom、腾讯会议、浏览器会议、YouTube / 在线课程，以及其他通过 Windows 默认输出设备播放的声音。

## 3. 只转写某个应用的声音

Windows 支持时可以选择：

```text
Audio source → Application audio
```

然后选择目标应用，例如 Microsoft Teams、Chrome、Edge 或 Zoom。目标列表发生变化时，可以使用 Refresh 重新枚举。

> [!NOTE]
> 某些多进程应用可能包含同一应用的其他窗口或子进程声音。这是 Windows process-loopback 捕获模型本身需要考虑的行为。

## 4. 当前 Live Recording 的重要限制

当前 Live Recording 的音频来源是**单选**：

```text
Microphone
或
System audio
或
Application audio
```

它目前还不是完整的：

```text
麦克风
+
远端系统 / 应用声音
+
独立双轨录音
+
durable Meeting
```

模式。

## 会议记录与整理

- 通过 New Meeting 选择远端音源和模型，使用 Start Meeting 开始，End & Save 结束。会议模式保留麦克风和远端音轨。结束后用 Open Meeting 或 Meetings 查看详情。
- Meeting Detail 展示音轨和最终转写状态。会后转写可产生词级时间戳。说话人生成是显式操作，审核支持命名、合并、逐词指派和预听。普通文件的说话人编辑与会议审核分别保存。
- AI Notes 提供 Copy AI Request 和 Import AI Response。使用外部 AI 前请核对要分享的内容。也可配置 OpenAI 兼容服务后主动生成。Export Minutes 可将选中的已保存版本导出为 Markdown、TXT 或 DOCX。

# 架构

Buzz Meeting 尽量保留和复用上游 Buzz 已经成熟的转写基础设施，而不是重新实现第二套 Whisper stack。

总体方向：

```text
                         Meeting UI
                              │
                              ▼
                       MeetingSession
                              │
                  ┌───────────┴───────────┐
                  │                       │
                  ▼                       ▼
            AudioSource              Meeting Storage
                  │
        ┌─────────┴─────────┐
        │                   │
        ▼                   ▼
 MeetingRecorder      Live Transcription
        │                   │
        │              LiveSegmenter
        │                   │
        │           RecordingTranscriber
        │
        └─────────────┬─────────────
                      │ Stop
                      ▼
              FinalTranscription
                      │
                      ▼
             SpeakerDiarization
                      │
                      ▼
               Speaker Review
                      │
                      ▼
               MeetingSummary
                 ▲          │
                 │          ▼
         SummaryProvider   DocumentExport
                          DOCX / MD / TXT
```

核心数据边界：

```text
Source audio
    ↓
Transcript + speaker data
    ↓
AI-derived notes
    ↓
Exported documents
```

下游数据可以重新生成，但不应反向修改上游事实。

---

# 设计原则

## 1. 复用 Buzz，而不是重写 Buzz

本项目继续复用 Buzz GUI foundation、Whisper / faster-whisper / whisper.cpp 等 backend、FileTranscriber pipeline、模型管理、音频 / 字幕基础设施，以及现有 exporter / plugin 中可复用的实现。

Meeting 功能尽量通过 adapters、services、repositories 和 pure domain models 扩展。

## 2. 实时转写和可靠录音是不同职责

最终 architecture 中：

```text
AudioSource
    ├── Live transcription
    └── MeetingRecorder
```

实时 ASR 可以因为速度压力采用 bounded queue / degradation policy；可靠录音不能因为 ASR 变慢而丢失 archival audio。

## 3. 麦克风和远端声音应独立保存

目标 Meeting Mode 会尽可能保留 microphone track 和 remote/system/application track，方便会后重转写、speaker processing、问题诊断、独立播放和重新生成派生内容。

## 4. AI 不修改事实层

项目把数据分成：

```text
Source audio
→ transcript / speakers
→ AI notes / exports
```

AI 生成的内容属于派生层。重新生成摘要或会议纪要不应修改原始音频、最终 transcript 或人工确认的 speaker review。

---

# 开发阶段

1. 同步上游并统一工程基线（#54、#55）。
2. 完善会议录制、会后转写、说话人整理和异常恢复的完整流程。
3. 完善 AI 纪要、历史会议管理、导出和正式版交付。

# 从源码运行

## 环境

当前项目 Python 版本要求：

```text
Python >= 3.13, < 3.14
```

推荐使用 Git、Python 3.13、`uv` 和 FFmpeg。

Windows 原生构建还需要对应的 Visual Studio / MSVC build tools、CMake、Git Bash、GNU Make、Vulkan SDK 和 Inno Setup 6。

## Clone

```bash
git clone --recursive https://github.com/787x/buzz-meeting.git
cd buzz-meeting
```

如果已经 clone：

```bash
git submodule update --init --recursive
```

## 安装依赖

```bash
uv sync --locked
uv run --locked python scripts/build_ctc_forced_aligner.py
```

## 运行开发版

```bash
uv run buzz
```

---

# Windows 打包

Windows installer 使用仓库的 `bundle_windows` target。

> [!IMPORTANT]
> Windows packaging 必须让**整个 Make process 运行在 Git Bash 或兼容 Bash 中**。
>
> 不能只在 `cmd.exe` / PowerShell 中把 `bash.exe` 加到 PATH 后直接调用 `make bundle_windows`，因为 Makefile 在解析阶段就会使用 Bash / Unix utilities。

典型流程：

```bash
git submodule update --init --recursive
uv sync --locked
cp -r ./dll_backup ./buzz/
uv run --locked make bundle_windows
```

预期安装程序为 dist/Buzz-1.4.6-windows.exe。建议在干净的独立工作树构建。

## CTC packaging 状态

Windows packaging 对 `ctc_forced_aligner` source state 使用严格验证。

不要为了让 packaging 通过而随意执行：

```text
git clean
git reset
```

特别是不要清除不属于当前任务的开发工作。Packaging 只接受明确认可的 source / generated-artifact 状态，并会自行处理其已知临时 build artifacts。

---

# 测试与稳定性

项目在 Meeting roadmap 完成后进行了额外的 Windows / persistence / lifecycle hardening。

特别关注长时间会议中的 bounded memory / queue behavior、Windows native audio helper lifecycle、process shutdown / cancellation races、test network hermeticity、plugin import isolation、QSettings 跨测试污染，以及 pytest 不触碰真实用户 Buzz registry / DB / cache / model data。

测试基础设施会 sandbox Buzz-specific persistent user state，避免测试修改日常安装版的数据。

---

# 当前已知限制

Live Recording 仅支持单个来源。会议双轨捕获需要 Windows 原生助手及可用的音频设备。模型、说话人依赖和可选 GPU 组件需要单独验证。升级前请备份数据库和会议资料目录。

# 项目文档

Meeting-specific design docs：

- [`docs/meeting/ARCHITECTURE.md`](docs/meeting/ARCHITECTURE.md)
- [`docs/meeting/ROADMAP.md`](docs/meeting/ROADMAP.md)
- [`docs/meeting/DECISIONS.md`](docs/meeting/DECISIONS.md)

这些文档记录项目的目标 architecture、增量 roadmap 和关键设计决定。

---

# 与上游 Buzz 的关系

Buzz Meeting 是基于 [Buzz](https://github.com/chidiwilliams/buzz) 继续开发的 fork。

本项目的目标不是替代或重写 Buzz，而是尽量保持上游转写能力可复用、GUI 保持熟悉、后端模型继续兼容，并把改动集中在 Meeting-specific adapters / services / domain。

感谢 Buzz 原项目及其贡献者提供的基础。

上游资料：

- [Buzz repository](https://github.com/chidiwilliams/buzz)
- [Buzz documentation](https://chidiwilliams.github.io/buzz/)

---

# License

请查看仓库根目录的 [`LICENSE`](LICENSE)。

---

# 项目当前目标

最终希望做到的不是“给 Buzz 多加几个按钮”，而是：

> **打开软件，开始会议，结束会议，然后得到可以整理、搜索、复查和导出的完整会议记录。**

当前 Preview 已经证明 Windows 系统 / 应用音频捕获、核心 Meeting domain 和大量后端能力可以工作。

下一步的核心任务是把这些已经存在的组件真正连接成完整、简单、可日常使用的 Meeting Assistant。
