# Buzz Meeting

> 基于 [Buzz](https://github.com/chidiwilliams/buzz) 的 Windows 线上会议记录增强版。
> 目标是把系统声音 / 应用声音捕获、实时转写、可靠会议录音、会后高质量转写、说话人整理、AI 会议纪要和文档导出整合到同一个桌面应用中。

> [!IMPORTANT]
> **当前开发版本为 Buzz Meeting 1.4.7 Preview，尚未通过稳定版验收。**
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

上述操作已有桌面入口。发布验收进度见[Windows 验证记录](docs/meeting/VERIFICATION.md)。

---

## 当前版本状态

开发基线为 Buzz 1.4.6，合入上游 67db33ed。详见[整合说明](docs/meeting/BASELINE.md)。主要交付平台为 Windows x64。

## Windows Preview 安装

从本项目 Releases 选择已发布版本，或使用可信的本地构建。1.4.7 的安装入口为 `Buzz-1.4.7-windows.exe`，按向导安装后从开始菜单打开 Buzz，无需 Python 或 Git。旧版 1.4.5 如附带分卷，需要将同一版本的 EXE 和全部 BIN 放在同一目录。新版使用 CPU 版 Torch，CUDA 可选。

### Windows 自动构建与发布

每次合并到 `main` 后，[Windows Build & Release](https://github.com/787x/buzz-meeting/actions/workflows/windows-release.yml) 独立构建安装包。在运行页面确认 `build` 和 `install` 均成功后，可下载保留 14 天的 `Buzz-Meeting-Windows-x64` 测试产物。普通用户请优先从 [Releases](https://github.com/787x/buzz-meeting/releases) 下载安装包。

维护者可在 Actions 中选择 **Run workflow → main**。留空 `release_tag` 只构建，填写 `meeting-v1.4.7-rc.1` 会公开发布候选版，填写 `meeting-v1.4.7` 会公开发布正式版。推送相同格式的 Git 标签也会直接触发发布。版本号须匹配项目，发布前请完成[验收清单](docs/meeting/RELEASE_CHECKLIST.md)。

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

1. 先在 Preferences → Models 下载 Faster Whisper 模型。可选 Tiny 做实时预览，再选较大的本地模型做会后转写。缺少模型时仍可保存音频，安装对应模型后回到详情重试。
2. 用 New Meeting 填写名称，选麦克风和远端来源，线下选 Microphone only。Start Meeting 后查看音量、计时和初步字幕，End & Save 后查看最终转写进度。实时字幕可能遗漏内容。
3. 在 Meetings 按标题、日期搜索，按来源和状态筛选。打开会议后在 Speakers 生成说话人、预听和命名。Transcript 可以回放、改字、选中多行调整归属。Original text 可查看和导出所选转写版本的原文，Export TXT 导出带时间和说话人的当前记录。
4. 在 AI Notes 生成纪要。即使正在浏览历史转写，生成也使用最新完成的有效记录、已保存修订、会议名和开始时间。自动归属带推断标记。多人同段只在词与文本仍能对应时提供局部归属。没有可用姓名时保留未知。
5. 选择历史纪要，使用 Verify in transcript 核对有时间依据的条目。应用校验时间边界，事实、责任人和结论仍需人工核实。Edit as New Version 可修改当前来源的纪要，日期用 YYYY-MM-DD 或留空。修改条目会移除其旧引用。生成和编辑都保存新版本。STALE 表示来源已变化，INDETERMINATE 表示需要重新核对。Export Minutes 导出选中版本的 DOCX、Markdown 或 TXT。

### 两种纪要生成方式

- Manual AI 无需密钥。Copy AI Request 后核对字符数和拟分享内容，自行粘贴到可信助手。把含 BUZZ- 校验行及 JSON 的完整回复粘贴至同一会议的 Import AI Response。重启后可对未改变的记录和相同指示重新复制以恢复校验。外部模型容量不足时换用更大上下文或 API 自动分段。
- API Configuration 填写兼容 Chat Completions 的 Base URL、模型、超时和密钥。密钥按端点保存在系统凭据存储中。使用可信 HTTPS 地址，本机服务可不填密钥。Generate with API 才会提交文本、必要元数据、指示和分段纪要，不发送录音。Cancel API 可停止后续处理，已发出的请求可能仍会计费。
- API input limit 按 UTF-8 字节估算提示和输入，默认 24 KB，不能精确折算成模型 token。请为输出留空间。短记录一次处理，超限则按时序提取、逐级汇总。上下文报错时调小预算，无法继续压缩时改用更大模型和预算或要求更简短的纪要。分段失败不会保存成完整纪要，重新生成会从头处理。写入失败可 Retry Save。

### 保存与备份

在 Info 改名或打开录音目录复制音轨。Meetings → Backup folder 打开资料位置。完全退出 Buzz 后一起复制 Buzz.sqlite、meetings 及单独导出的文件。数据库包含其他 Buzz 历史，备份请妥善保管。恢复前保留现有资料副本，使用兼容版本并保持目录结构。Delete meeting 确认后永久删除数据库中的会议、转写、说话人和纪要，整个会议文件夹移至回收站。回收站不可用时会提示保留位置。卸载时如要保留资料，请拒绝清除数据。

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
3. 纪要编辑、导出和会议管理已经接入。发布前仍需完成真实设备、服务与安装升级验收。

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

预期安装程序为 dist/Buzz-1.4.7-windows.exe。建议在干净的独立工作树构建。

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

# 发布状态

当前仅供 Preview 验证。正式发布前请逐项完成[发布清单](docs/meeting/RELEASE_CHECKLIST.md)。
