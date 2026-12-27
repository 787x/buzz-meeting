# Buzz Meeting 工程基线

本分支基于 Buzz 1.4.6 的 [67db33ed190537f41e1db987a568ab95c96467b6](https://github.com/chidiwilliams/buzz/commit/67db33ed190537f41e1db987a568ab95c96467b6)。#54 压缩合并至 de01c7ca，文件树与原整合分支 2e64da36 相同。#55 先记录已整合的 35c381c4 祖先，再常规合并其后的 94 个提交。合入主线时请保留合并提交，以便后续直接合并 upstream/main。

- 保留 fork 品牌、许可证、会议表、音轨与资料关联、增量分段、最终转写词序、审核和 AI Notes。普通文件沿用上游结构化说话人和元数据。共享 NeMo 内存优化、MSDD 人数参数与 Sortformer 适配，长文本对齐沿用上游分块处理。
- 数据库增加普通转写和片段元数据、插件标识和参数。旧行使用空元数据和空插件配置。升级前备份数据库与关联目录，避免用旧程序回写新库。
- Python 3.13 x64 和 uv.lock 为依赖基准。Demucs 改用 PyPI，旧工作树可能留下未跟踪的 demucs_repo，构建不再使用它。保留 whisper.cpp、whisper_diarization、deepmultilingualpunctuation 和 ctc_forced_aligner 四个子模块。构建脚本会应用 patches 下的补丁。
- Windows 使用 CPU Torch 2.8.0，可选 CUDA 12.9。whisper.cpp 使用独立的 Vulkan 路径。安装版 CUDA 下载、重启切换、长音频和真实双轨设备需单独验证。构建命令见根 README，发布检查见 RELEASE_CHECKLIST.md。
- 当前界面已有独立会议入口、详情、显式说话人生成与审核、API 和手动纪要及导出。1.4.7 Preview 已加入分段生成、纪要修订、来源核对和会议资料管理。安装版验收进度见 [验证记录](VERIFICATION.md)。

## 历史记录（仅适用于 PR0）

This file records facts that have already been verified for the PR0 development
baseline. It is not a test report for every Buzz feature and does not claim that
PR0 reran the full project test suite.

## Verified baseline

| Item | Verified result |
| --- | --- |
| Platform | Windows 11 AMD64 |
| Buzz version | 1.4.5 |
| Python requirement | `>=3.12,<3.13` |
| `uv sync` | PASS |
| Buzz GUI launch | PASS |
| Vulkan initialization | PASS |
| Faster Whisper Large-v3 file transcription | PASS |
| `RecordingTranscriber` focused tests | PASS |
| `whisper.cpp` | Locally built and runnable after supplying the required runtime files |

Development baseline tag: `meeting-dev-baseline-2026-08-23`.

## Known development-environment notes

1. The current local `whisper.cpp` build was produced with MSYS2 UCRT64/MinGW.
   Local development therefore requires the corresponding MinGW runtime DLLs.
2. Installing the optional DeepFilterNet plugin currently produces a warning
   because Rust/Cargo is not installed on this machine. The warning does not
   block the Buzz GUI or the main meeting-development path.
3. Do not claim that the full project test suite passes unless that suite is
   actually run for the task being reported.
