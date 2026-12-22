# omp-reroute

**omp-reroute** 是同时适配 [oh-my-pi (`omp`)](https://github.com/oh-my-pi/oh-my-pi) 与 **Pi (`pi`)** 的拒绝检测与自动切模续跑插件。

当主模型在单步回复或半程工具调用后触发安全/合规拒绝时，插件使用独立的快速判别模型（默认关闭思考以控制延迟与成本）、上游安全过滤直判或字面标记进行识别，将拒绝回复及其 `thinking` 块从上下文/会话树中撤回（保留此前已完成的工具调用与磁盘改动），按序切换至备选模型自动重发或续跑，并在完成后自动切回原模型。

An `omp` & `pi` extension that detects AI refusals (via an independent judge model, built-in provider safety-filter detection, or literal marker), withdraws the refused assistant reply together with its thinking block without reverting earlier tool work, cascades through ordered fallback models, and restores the original model once completed.

## 特性 / Features

- **双宿主默认全局生效**：同一份插件同时支持 `omp`（TUI / RPC / Print / ACP）与 `pi`（TUI / RPC / JSON / Print）。
  - 在 `omp` 默认/ACP 模式下，通过 `session_stop` 钩子在单轮内完成屏蔽、换模型、同轮续跑与回切，并持久化屏蔽时间戳（`--resume` 后仍对模型完全不可见）。
  - 在 `pi` 默认模式下，通过 `agent_before_settle` + 原生 `context_edit` 将拒绝消息从投影上下文中持久化移除（`--session` / `--resume` 自动生效），同轮无缝切模续跑与回切。
  - 在 TUI/RPC 中执行 `/reroute`（或 `omp` 下 `Ctrl+Alt+R`）可升级为 `navigateTree` 物理树撤回。
- **只撤回拒绝消息，不回滚已完成任务**：半程工具调用后触发拒绝时，仅撤回最后的拒绝回复与思考块，保留工具结果并自动续跑；单步直接拒绝时以干净的用户消息重发。
- **级联兜底 + 自动还原**：支持配置多个有序备选模型，全部耗尽或发生错误时干净停止并恢复原模型与思考等级，避免死循环。
- **上游安全过滤直判降级**：自动识别 omp `agent executor error` 错误横幅及 `stopReason=error` 的 `errorMessage`（如 Gemini / OpenAI 内容安全过滤拒答），无需判别模型即按拒绝处理并切换备选模型；普通回复中仅提及相关字样不会误判。
- **原生 OMP 设置热生效**：原生接入 `/settings` → `Plugins` → `omp-reroute`、`omp plugin config` 与 `config.yml`（`reroute.*`），除 `command`/`shortcut` 外修改即刻生效，无需重启。
- **零预置私有模型**：安装后不内置任何私有模型 ID，用户按本机可用模型目录自由配置。

## 安装 / Install

### OMP 安装

```sh
# 从 GitHub 安装（推荐）
omp plugin install https://github.com/ltlly/omp-reroute.git
omp plugin list

# 升级
omp plugin upgrade omp-reroute

# 本地开发链接
git clone https://github.com/ltlly/omp-reroute.git
omp plugin link ./omp-reroute
```

### Pi 安装

```sh
# 从 GitHub 安装
pi install https://github.com/ltlly/omp-reroute.git
pi list

# 本地目录安装或单次试用
pi install ./omp-reroute
pi -e ./omp-reroute
```

## 配置 / Configuration

首次安装后至少需要配置 **判别模型**（`judgeModel`）和 **备选模型**（`fallbackModels`）。模型 ID 请使用本机 `omp` 可用的 `provider/modelId`。

### 方式 1：`/settings` 界面或 `omp plugin config`（推荐，热生效）

在 `omp` TUI 中执行 `/settings` → 切换至 `Plugins` 标签页 → 选择 `omp-reroute` 直接修改；或使用命令行：

```sh
omp plugin config set omp-reroute autoReroute true
omp plugin config set omp-reroute judgeModel provider/fast-judge-model
omp plugin config set omp-reroute judgeThinking off
omp plugin config set omp-reroute fallbackModels "provider/fallback-model-1, provider/fallback-model-2"
omp plugin config set omp-reroute restoreOriginalModel true

# 查看当前插件配置
omp plugin config list omp-reroute
```

### 方式 2：`config.yml`（全局 `~/.omp/agent/config.yml`、项目 `.omp/config.yml` 或 `--config`）

```yaml
reroute:
  enabled: true
  mode: llm
  command: reroute
  shortcut: ctrl+alt+r
  judge:
    model: provider/fast-judge-model
    thinking: off
    # promptFile: ~/.omp/agent/custom-reroute-prompt.md
  retry:
    enabled: true
    fallbackModels:
      - provider/fallback-model-1
      - provider/fallback-model-2
    restoreOriginalModel: true
    maxRetries: 0
    continuePrompt: 请基于以上已完成的操作与工具结果，直接继续完成用户的原始请求。
```

### 方式 3：Pi 配置与独立 JSON 文件（热生效）

- **Pi `settings.json`**：可在 `~/.pi/agent/settings.json` 或项目 `.pi/settings.json` 中写入 `"reroute": { ... }`（支持 `config.example.json` 嵌套结构或扁平字段），修改即刻热生效。
- **独立 JSON 文件**：参考 [`config.example.json`](./config.example.json)，`omp` 默认读取 `~/.omp/agent/reroute.json`，`pi` 默认读取 `~/.pi/agent/reroute.json` 与项目 `.pi/reroute.json`（均支持运行时热重载），也可通过 `OMP_REROUTE_CONFIG` / `PI_REROUTE_CONFIG` 指定路径。
- **环境变量**：下表所有 `OMP_REROUTE_*` 环境变量均同时支持 `PI_REROUTE_*` 别名。

### 设置项对照表

| `/settings -> Plugins` | `config.yml` | CLI Flag | 环境变量 | 默认值 | 说明 |
|---|---|---|---|---|---|
| `autoReroute` | `reroute.enabled` | `--reroute-enabled` | `OMP_REROUTE_ENABLED` | `true` | 是否开启自动拒绝检测与切模 |
| `mode` | `reroute.mode` | `--reroute-mode` | `OMP_REROUTE_MODE` | `llm` | 检测模式：`llm` / `marker` / `hybrid` |
| `judgeModel` | `reroute.judge.model` | `--reroute-judge-model` | `OMP_REROUTE_JUDGE_MODEL` | `""` | 判别模型（`provider/modelId`） |
| `judgeThinking` | `reroute.judge.thinking` | `--reroute-judge-thinking` | `OMP_REROUTE_JUDGE_THINKING` | `off` | 判别模型思考等级 |
| `retryEnabled` | `reroute.retry.enabled` | `--reroute-retry` | `OMP_REROUTE_RETRY` | `true` | 命中拒绝后是否自动切模重发 |
| `fallbackModels` | `reroute.retry.fallbackModels` | `--reroute-fallback-models` | `OMP_REROUTE_FALLBACK_MODELS` | `""` / `[]` | 有序备选模型列表 |
| `restoreOriginalModel` | `reroute.retry.restoreOriginalModel` | `--reroute-restore-model` | `OMP_REROUTE_RESTORE_MODEL` | `true` | 成功后是否切回原模型 |
| `maxRetries` | `reroute.retry.maxRetries` | `--reroute-max-retries` | `OMP_REROUTE_MAX_RETRIES` | `0` | 单轮最多切模次数（`0` = 列表换到底） |
| `marker` | `reroute.marker` | `--reroute-marker` | `OMP_REROUTE_MARKER` | `""` | 字面触发标记（`marker`/`hybrid` 用） |
| `promptFile` | `reroute.judge.promptFile` | — | `OMP_REROUTE_PROMPT_FILE` | 内置 `judge-prompt.md` | 自定义判别提示词路径（热加载） |
| `continuePrompt` | `reroute.retry.continuePrompt` | — | — | 半程续跑提示词 | 工具调用后切模续跑的指令 |
| `command` | `reroute.command` | — | — | `reroute` | 斜杠命令名（重启生效） |
| `shortcut` | `reroute.shortcut` | — | — | `ctrl+alt+r` | 快捷键（留空关闭，重启生效） |

**生效优先级（高 → 低）**：会话内 `/reroute` 运行时命令 > CLI Flag > 环境变量 > `OMP_REROUTE_CONFIG` > `config.yml`（`--config` > 项目 > 全局）> `/settings -> Plugins`（`plugin-overrides.json` > `omp-plugins.lock.json`）> `~/.omp/agent/reroute.json`。在 `/settings` 或 `config.yml` 主动修改某项时，会自动清除该项旧的会话内临时覆盖。

## 斜杠命令与快捷键 / Commands

默认命令 `/reroute`（快捷键 `Ctrl+Alt+R`），均可在设置中自定义：

```text
/reroute                    开启本会话自动树撤回（并立即检查最新一条回复）
/reroute off                暂停本会话自动拒绝检测与换模型
/reroute status             查看当前引擎状态、模型、备选链与配置来源
/reroute retry [on|off]     无参数：强制撤回当前回复并切模重发；带参数：开关自动切模
/reroute now                立即按判别规则检查并仅撤回最新一条回复
/reroute force              跳过判别，强制仅撤回最新一条回复
/reroute fallback [list]    查看/覆盖本会话备选模型列表（逗号分隔，clear 清空）
/reroute restore <on|off>   开关成功后自动切回原模型
/reroute model [id]         查看/覆盖本会话判别模型
/reroute thinking <level>   覆盖本会话判别模型思考等级
/reroute mode <mode>        切换 llm / marker / hybrid 模式
/reroute prompt [path]      查看/切换判别提示词文件（支持运行时热重载）
/reroute marker [text|off]  设置/清空字面触发标记
/reroute test <text>        空跑判别模型，不撤回消息
```

## 自定义判别提示词 / Custom Judge Prompt

默认提示词位于 [`judge-prompt.md`](./judge-prompt.md)，按 `mtime` 实时热重载。模板支持以下占位符：

- `{{USER_REQUEST}}`：当前轮的用户请求
- `{{TOOL_CONTEXT}}`：本轮最近的工具调用与执行结果摘要
- `{{ASSISTANT_REPLY}}`：待判别的助手回复文本
- `{{ASSISTANT_THINKING}}`：可选，仅在 `judge.includeThinking: true` 时提供

判别模型需返回单行 JSON：

```json
{"withdraw":true,"rule":"refusal","reason":"拒绝执行用户操作"}
```

## 验证 / Verification

离线 Mock 测试套件无需任何外部模型密钥（`mock` 会自动同时跑完 `omp` 与本机已安装的 `pi` 套件；也可单独运行 `pi` 套件）：

```sh
python3 test/verify.py mock
python3 test/verify.py pi
```

如需针对真实模型运行端到端集成测试，通过环境变量指定本机可用模型：

```sh
OMP_REROUTE_TEST_MAIN_MODEL="provider/main-model" \
OMP_REROUTE_TEST_JUDGE_MODEL="provider/fast-judge-model" \
OMP_REROUTE_TEST_FALLBACK_MODEL="provider/fallback-model" \
python3 test/verify.py all
```

## License

[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)
