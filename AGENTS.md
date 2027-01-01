# About

`kino` 是一个面向 Apple Silicon 的极简、可扩展本地 MLX 语音识别栈：以常驻推理服务（UDS Daemon）与 CLI 为核心，配合轻量 macOS 菜单栏客户端（`KinoApp`）实现按住说话、松开上屏，并通过 **Qwen3-ASR-1.7B + 纯 MLX DFlash2 投机解码** 将端到端延迟压至 ~279 ms（8-bit 无损等价）。

## 项目知识

### 仓库本体

```
./
├── AGENTS.md                        # 本文件：项目架构知识与强制规则
├── pyproject.toml                   # Python 包配置（console_scripts: kino）
├── src/kino/
│   ├── config.py                    # ~/.kino（或 KINO_HOME）目录初始化、默认 config.toml 模板与加载
│   ├── storage.py                   # 录音归档与 recordings/index.jsonl 追加写入（预留 LRU 清理元数据）
│   ├── core/
│   │   ├── types.py                 # 锁定契约：AudioClip / TranscribeRequest / TranscriptResult / ASREngine / Interceptor
│   │   └── pipeline.py              # OkHttp 风格洋葱模型拦截器链（音频前拦截 -> 引擎推理 -> 文本后拦截，支持短路）
│   ├── interceptors/
│   │   └── loader.py                # 外部拦截器动态加载器（支持 module:attr 与 ~/.kino/interceptors/*.py）
│   ├── engines/
│   │   ├── registry.py              # 引擎注册表与惰性加载工厂（禁止在顶层 import mlx）
│   │   ├── dummy.py                 # 零 MLX 依赖的测试/冒烟引擎
│   │   └── qwen3_asr_mlx/
│   │       ├── engine.py            # Qwen3-ASR-1.7B MLX 引擎适配（常驻 Session、分阶段计时、DFlash2 开关）
│   │       ├── dflash2.py           # 纯 MLX DFlash2 块并行草稿模型与目标层隐状态捕获（无 mlx_lm 依赖）
│   │       └── profiler.py          # mx.synchronize() 边界分阶段计时与显存峰值采样
│   ├── daemon/
│   │   ├── protocol.py              # UDS NDJSON 线协议编解码（ping / transcribe / shutdown）
│   │   ├── server.py                # 常驻 Unix Domain Socket 服务（~/.kino/run/kino.sock）
│   │   └── client.py                # Python UDS 客户端
│   └── cli/
│       └── main.py                  # `kino` CLI（transcribe / daemon start|stop|status / config）
├── macos/KinoApp/                   # 极简 SwiftPM macOS 菜单栏客户端（无主窗口）
│   ├── Package.swift
│   ├── Sources/KinoApp/
│   │   ├── main.swift               # AppKit 入口
│   │   ├── AppController.swift      # 菜单栏状态机、热键回调编排、Daemon 心跳防抖与粘贴回退提示
│   │   ├── HotkeyMonitor.swift      # CGEventTap 全局热键监听与录制改键（默认右 Option = 61，屏蔽 Caps Lock = 57）
│   │   ├── AudioRecorder.swift      # AVAudioEngine 16 kHz mono Int16 WAV 录音与临时文件清理
│   │   ├── UDSClient.swift          # POSIX Unix Socket 客户端（SO_NOSIGPIPE，与 Python 协议对齐）
│   │   ├── ConfigStore.swift        # 读写 ~/.kino/config.toml（保留注释与其他区块，与 Python 默认配置逐字节一致）
│   │   ├── Clipboard.swift          # 保留原剪贴板的 Cmd+V 粘贴（门控于 AXIsProcessTrusted）
│   │   └── Permissions.swift        # 麦克风 / 辅助功能 / 输入监控权限检查与系统设置跳转（参考 Hex）
│   └── Tests/KinoAppTests/          # Swift 单元测试（ConfigStore / UDSClient 协议 / Hotkey 状态机）
├── bench/
│   ├── bench_asr.py                 # 8-bit vs 4-bit 基线压测脚本
│   └── bench_dflash2.py             # DFlash2 完整 1+5 对比压测与 bits × block_size 扫描脚本
├── fixtures/audio/                  # 6 条真实 16 kHz mono WAV 评测样本（中英短句、混读长句、停顿自纠）
├── docs/
│   ├── baseline_report.md           # 8-bit vs 4-bit 基线拆解报告
│   └── dflash2_report.md            # DFlash2 投机解码加速与 0.0000 CER 等价验证报告
└── tests/                           # pytest 套件（test_core / test_daemon_cli / test_dflash2）
```

### 四层解耦架构

整个语音识别链路严格拆分为四层，禁止跨层耦合：

1. **核心契约层（`kino.core.types`）**：锁定 `AudioClip`、`TranscribeRequest`、`TranscriptResult`、`EngineCapabilities`、`ASREngine`、`AudioInterceptor`、`TextInterceptor`。上层前端与拦截器只依赖契约，不感知具体模型。
2. **拦截器管线层（`kino.core.pipeline` + `kino.interceptors`）**：采用 OkHttp 风格洋葱模型，音频拦截器按注册顺序包在引擎调用之前、文本拦截器包在引擎返回之后，任一环节可修改载荷或短路返回。**当前阶段只保留扩展接口与加载机制，不内置静音切分、VAD、标点改写或热词替换实现**。
3. **模型引擎层（`kino.engines.*`）**：各模型以独立子包实现 `ASREngine` 并通过 `registry.py` 惰性注册。`kino.engines` 包顶层严禁 `import mlx` 或具体重型引擎，确保 CLI / 测试 / 轻量引擎（如 `dummy`）可在无 MLX 开销下启动。
4. **前端接入层（`daemon` / `cli` / `macos/KinoApp`）**：所有前端均为薄壳。Daemon 通过 `~/.kino/run/kino.sock` 暴露单行 NDJSON 协议（一连接一请求一响应后关闭）；`KinoApp` 不内嵌模型，只负责录音、热键、权限、UDS 调用与剪贴板粘贴。

### DFlash2 投机解码要点

- **目标模型红线**：本项目**仅使用 Qwen3-ASR-1.7B**，严禁下载或引入 `0.6B` 草稿模型。
- **层索引约定**：`mattymchen/Qwen3-ASR-1.7B-speculator.dflash2` 的 `aux_hidden_state_layer_ids: [2, 14, 25]` 遵循 `speculators`（即 HF `output_hidden_states`）约定：下标 `0` 为 embedding 输出，下标 `N` 为第 `N-1` 个 decoder block 输出。因此在 28 层目标解码器中必须捕获 **0-indexed 第 `1, 13, 24` 层**（由 `translate_aux_layer_ids` 负责转换）；若误按 z-lab 约定直接取 `layers[layer_id]` 会错位导致接收率崩塌。
- **无损等价门禁**：任何解码器或投机解码改动都必须在 6 条 `fixtures/audio/*.wav` 上满足与同目标基线 **CER = 0.0000（逐字符完全一致）**。
- **默认推荐档位**：在 M5 32GB 上，`8-bit + DFlash2 (draft_bits=4, block_size=8)` 的 6 条中位延迟（279 ms，2.74×）优于 `4-bit + DFlash2`（289 ms），且完全无损；默认配置已锁定 8-bit。

### 通用数据目录与双端配置一致

- 所有运行时配置、录音历史、外部拦截器、日志与 UDS socket 统一收敛在 `~/.kino/`（支持 `KINO_HOME` 环境变量覆盖，Swift 与 Python 均展开前导 `~`）；**模型默认下载到 `~/.kino/models/`**（`KINO_HOME` 覆盖时为 `$KINO_HOME/models/`），后续产品化下载流程以此为默认目标目录。
- Python `src/kino/config.py`（`DEFAULT_CONFIG_TEXT`）与 Swift `macos/KinoApp/Sources/KinoApp/ConfigStore.swift`（`defaultToml`）必须保持**逐字节一致**。
- `save_recordings = false` 语义由 Daemon 配置统一裁决：Python/Swift 客户端在未显式覆写时必须省略 JSON 中的 `save_recording` 字段，不得硬编码 `true`。

### 运行环境与调试

- Python 命令在项目虚拟环境中执行并运行 `python -m pytest tests/`；模型默认位于 `~/.kino/models/`，`HF_HOME` 应指向该目录（勿用全局缓存），且清空可能过期的全局 Token。
- Swift 客户端构建与单测：
  ```bash
  cd macos/KinoApp && swift build && swift test
  ```

## HARD GATE | MUST FOLLOW

### 共识

- 对话可能被压缩；若恢复后上下文缺失，先读本文件再动手，不得凭记忆假设测试状态或文件路径。
- 文本搜索统一用 `rg`，不要用 `grep -r`（避免扫描虚拟环境、模型缓存与构建产物）。
- 提交信息使用英文简洁格式（如 `feat: ...` / `fix: ...`）；**未经用户明确指令，禁止执行 `git commit` 或 `git push`**。

### 边界

- **严禁引入 0.6B 模型**（包括下载、配置示例或基准对比）。
- **严禁污染全局 `~/.cache/huggingface`**；所有模型默认下载到 `~/.kino/models/`，临时文件通过 `HF_HOME` 等配置隔离在本地目录下。
- **不要删除或替换外部依赖 `mlx_qwen3_asr` 的安装来源**：引擎深度耦合其内部接口，升级前必须验证无损等价门禁（见上文 CER 要求）。
- **v1 不实现具体拦截器**：除非用户明确要求，不要擅自添加静音切分、VAD、标点修正或热词替换插件，只维护好拦截器接口与加载器。
- 用户提问（探讨方案、询问边界或假设性问题）时直接作答，严禁借机擅自修改代码。
- `KinoApp` 的真机硬件/权限/全局热键 QA 归用户负责，不伪造硬件行为测试结论；实测性能与单测由 Agent 负责补齐并如实报告。

### 架构决策

- 采用能满足当前需求的最简单分层方案，拒绝无收益的抽象和过度防御（如人工操作不可复现的极端微秒竞态）。
- 不保留死代码和过时兼容层；修改协议或默认配置时，Python 与 Swift 双端同步更新，不留历史字段包袱。
- 性能结论必须基于 `mx.synchronize()` 括号化计时与 1 warmup + 多次中位数实测（`bench/`），禁止用冷启动单次结果或推算数字代替实测。

### 实现与测试

- 修改 `src/kino/core/types.py`、UDS 协议或 `config.toml` 结构前，必须同步评估 Python Daemon/CLI 与 Swift `KinoApp` 双端影响，并同时跑通 `pytest tests/` 与 `swift build && swift test`。
- 禁止高频“改两行 -> 编译 -> 再改”的无效循环；逻辑收口后再统一编译和验证。
- `tests/test_dflash2.py` 必须保持对 `kino.engines.qwen3_asr_mlx` 的测试函数内惰性导入，不得破坏 `test_core.py` 对引擎注册表惰性加载的断言。

## Preferred Skills

- **宿主机桥接**：调用宿主机 CLI / 构建 / Orca 时加载 `use-gemini-bridge`。
- **多代理委派与提示词对齐**：拆分子任务通过 Orca + Pi 派发时参考 `dispatch-pi`、`orca-cli`、`prompting`。
- **代码审查**：交付或大改前使用 `reviewing` 做只读高 ROI 审查，筛完再就地修。
