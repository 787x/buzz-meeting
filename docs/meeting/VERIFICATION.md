# Buzz Meeting 1.4.7 Preview 验证记录

基于 `d0bee740abbdb0379361a175dbc76a3a289d37dd` 和本地工作区改动。Windows x64、Python 3.13.15、Torch 2.8.0 CPU。尚未发布，不能据此认定为稳定版。

## 自动化

使用仓库 .venv，设置 QT_QPA_PLATFORM=offscreen，分别执行 `python -m pytest -o addopts= -o log_cli=false --tb=short -q`。通配符表示按文件名展开。日志在本地 build 下，不随版本分发。

| 范围 | 通过 | 跳过 | 日志 |
| --- | ---: | ---: | --- |
| tests/meeting 和 tests/widgets 下的 meeting_notes、meeting_detail_widget、meetings_library_widget | 1471 | 2 | finalcore.log |
| tests/widgets/meeting_product_e2e_test.py | 18 | 0 | productdispose.log、productdispose2.log（重复验证） |
| tests/widgets 下的 meeting_capture_widget、meeting_mode、meeting_speaker_generation 和 tests/audio_capture/meeting_audio_fanout_test.py | 89 | 0 | capture.log |
| tests/db/meeting*_test.py 和 tests/windows_release_script_test.py | 175 | 0 | dbrelease.log |
| tests/widgets/main_window_test.py -k meeting | 7 | 0 | mainmeeting.log |
| tests/cuda_setup_test.py 和 tests/cuda_manager_test.py | 83 | 1 | cuda.log |

合计 1843 项通过，3 项因 POSIX 文件语义或符号链接权限跳过。合并运行重复出现 Windows access violation（combined.err，当前线程为 invalid frame），显式释放测试窗口后单独运行产品组两次通过，当时未确定根因，后续定位见下。产品测试使用受控音源和 Provider。长纪要测试以 7200 条合成记录核对顺序、末段和预算，不代表实际录制时长或真实模型质量。另有本机 HTTP 挂起后主动取消和进程回收测试。

## 合并测试崩溃追查（PR #57 合并后的源码）

Windows 11、Python 3.13.15、PyQt 6.11.0、Qt 6.11.1。原生栈显示 Qt 定时器经 PyQt 调用 Python 时读地址 0x18。记录 Qt 定时器事件后定位到主窗口首次启动的 500 ms CUDA 安装提示。

- 在触发首次提示的环境，依次运行 meeting_notes_test.py 的 test_confirmed_close_waits_for_persistence_and_verified_thread_completion 和 test_cancelled_active_meeting_close_does_not_start_ai_shutdown。在第二个测试开始前执行 gc.collect() 和 QTest.qWait(700)，旧代码复现访问冲突。替换提示对话框为 Mock 后仍可复现，未进入安装流程。
- 对照组按 Application.window 保留主窗口引用，同样等待后未崩溃，但关闭后仍试图显示一次提示。正常应用持有主窗口，退出时通过 aboutToQuit 安排删除。反复打开会议详情不重建主窗口。未在正常安装版使用中复现该访问冲突。
- 修复将捕获主窗口的闭包换为窗口绑定的 Qt 槽，并在确认退出时停止定时器。新增关闭但未销毁窗口的回归测试。上述两项复现测试以及强制垃圾回收的 70 项组合测试均通过。原分组范围加 3 项 CUDA 提示测试合并到同一 pytest 进程后，1846 项通过、3 项跳过、52 项未选中（avfull.log），未加载诊断插件。此前构建的 1.4.7 安装包不包含此修复。

## 真实组件

- 新目录使用 ModelDownloader 下载 Faster Whisper Tiny，成功识别缓存。实时预览模型对仓库法语样例输出 2 段。最终转写适配器用 Tiny 在 CPU 转写拉脱维亚语样例，得到 1 段、10 个词，正常关闭。NeMo MSDD 在 CPU 上对法语样例输出 6 个区间。未评估多人准确率。
- whisper.cpp Vulkan 在 AMD 核显上完成样例推理。RTX 5070 Laptop 上强制使用 CTranslate2 CUDA 初次未找到 cudnn_ops64_9.dll。修复进程内动态库搜索路径后，使用新下载的 Tiny 模型完成推理。以上为开发环境实测，安装版的可选 CUDA 扩展仍需单独验证。
- 原生 Windows 音频助手自检通过。自检不能证明真实双轨采集、断音恢复或长时间录制质量。

## 构建方式和限制

工作区已有修改过的 ctc_forced_aligner 与 whisper_diarization 子模块。保留现场，复用当前原生组件。使用 `python -m PyInstaller --noconfirm --distpath dist/final147 --workpath build/preview Buzz.spec` 和 `iscc /DBundleRoot=dist\final147\Buzz installer.iss`。这条本地验证路径不代替干净工作树的 `uv run --locked make bundle_windows` 和已验证合并 SHA 的正式构建。版本一致性和生成物检查通过。PyInstaller 提示部分可选 bitsandbytes CUDA 依赖、非 SQLite 数据库驱动和 TBB 不可用。Inno 提示管理员安装与 HKCU 项可能属于不同账户。

## Windows 11 安装实测

- 首版在 build/smoke147/App 以当前用户安装，隔离会议数据，关闭遥测并使用本地模型。通过 New Meeting 录制约 18 秒麦克风和系统声，系统声来自仓库样例播放，麦克风没有可识别语音。看到实时字幕，最终处理两轨完成，系统声 1 段 10 词。首次分人因静音轨失败。
- 在该会议复制 Manual AI 请求，导入带关联码的本地测试响应，编辑中文标题另存，核对 Markdown 内容和数据库两版纪要。未使用外部助手。DOCX 和 TXT 由自动化回读验证。
- 操作 GPU 提示时自动化误触发了可选 GPU 组件下载安装，位于测试数据目录。未验证安装版 GPU 推理。
- 最终包 `dist/Buzz-1.4.7-windows.exe`，632902684 字节，SHA-256 `A23A54776F022FD83710522DC1CC491CC0C670050F3C33C31417D5B65E92E95B`。覆盖安装到上述测试目录成功，主程序与打包目录哈希相同，原生音频助手自检通过。重新启动打开 Meetings，三条测试记录及上述会议转写可见。最终包复测同一录音，跳过无转写词的静音轨，界面显示 Speaker Review saved 和 Speaker 1。切换到 AI Notes 可见先前保存的人工修订版，来源状态变为 INDETERMINATE，编辑禁用。

## 发布前仍需完成

- 在独立 Windows 用户下测试干净安装、快捷方式、旧版资料升级、卸载保留资料、安装后下载模型和切换 CUDA。
- 真实线下和线上会议，覆盖 30、60、120 分钟录制、实时字幕、最终转写、分人、音频中断和重启。检查时长、波形、内存和 CPU。
- 真实 OpenAI 兼容模型的短会议与分段汇总、限额和失败恢复。当前未配置会议 API 模型。外部 Manual AI 助手的结果质量需要独立验收。
- 在 Word 中人工检查中文长段落和跨页排版。进行干净构建、独立复核及 CI。未创建正式版本标签或发布安装包。
