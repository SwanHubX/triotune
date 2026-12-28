# Triotune Agent Skill

[![Skill Version](https://img.shields.io/badge/Skill-v0.2.0-7c3aed)](triotune-skill/SKILL.md)
[![Triotune Version](https://img.shields.io/badge/Triotune-v0.1.8-2563eb)](../pyproject.toml)

本目录存放 **Triotune** 的 Agent Skill（`triotune-skill`），帮助 Claude Code、Codex、Antigravity、Cursor 等 AI 助手快速理解 Triotune 相对 PyTRIO 的封装层次，并完成数据预检、训练（SFT / 图像 SFT / DPO / 11 种 PPO 系列 / OPD / AgentRL / GiGPO）、推理（`infer`）、评测（`eval`）与续训排查。

## 目录结构

```text
skill/
├── README.md
├── scripts/
│   └── validate_skill.py           # 校验元数据、openai.yaml、本地链接与路由覆盖
└── triotune-skill/                 # 自包含 Skill 目录（name: triotune-skill）
    ├── SKILL.md                    # 轻量总入口：定位、工作流、任务路由与红线规则
    ├── agents/
    │   └── openai.yaml             # Codex / OpenAI Agent UI 元数据
    └── references/                 # 按任务路由、按需加载的模块化参考文档
        ├── overview.md             # Triotune vs PyTRIO 边界、选型、仓库地图与 Python API 契约
        ├── data.md                 # 数据源语法、行格式、内置注册表与加载预检
        ├── dataset-prep.md         # URL/Hub/本地数据转换、算法输入契约与 data/ 脚本落盘
        ├── training.md             # 通用训练工作流、输出约定与算法索引
        ├── sft.md                  # 文本/图像 SFT 与 Qwen4 模板
        ├── grpo.md                 # GRPO 数据、reward factory、CLI/YAML 与 Python API
        ├── ppo.md                  # PPO critic 预设
        ├── drgrpo.md               # Dr.GRPO 预设
        ├── liteppo.md              # LitePPO 预设
        ├── rloo.md                 # RLOO 预设
        ├── reinforce.md            # REINFORCE 预设
        ├── reinforce_baseline.md   # REINFORCE with group baseline 预设
        ├── gspo.md                 # GSPO 序列级目标
        ├── sapo.md                 # SAPO 平滑门控目标
        ├── cispo.md                # CISPO 截断 ratio 目标
        ├── dapo.md                 # DAPO dynamic sampling 预设
        ├── dpo.md                  # DPO 偏好数据、CLI/YAML 与限制
        ├── opd.md                  # Prompt OPD、Teacher 与 rollout 配置
        ├── agentrl.md              # AgentRL、agent probe、Agent OPD、GiGPO 与 OpenAI 集成
        └── eval-and-ops.md         # CLI 覆盖规则、infer/eval、Checkpoint/续训、资源命名与排错
```

## 使用方式

### 1. 仓库内直接使用

直接让 AI 助手阅读 `skill/triotune-skill/SKILL.md`，它会按任务路由只加载相关的 1–3 份 `references/*.md`；涉及外部数据时，再加载 `dataset-prep.md`，并结合仓库 `docs/` 与 `examples/` 完成任务。

### 2. 安装到用户级 Agent Skills 目录

```bash
# Antigravity / Codex / 通用 Agent Skills
mkdir -p ~/.agents/skills
ln -s "$(pwd)/skill/triotune-skill" ~/.agents/skills/triotune-skill

# Claude Code
mkdir -p ~/.claude/skills
ln -s "$(pwd)/skill/triotune-skill" ~/.claude/skills/triotune-skill

# 或使用 skills CLI 从本地目录安装
npx skills add ./skill/triotune-skill -g -y
```

### 3. 本地校验

```bash
python skill/scripts/validate_skill.py skill/triotune-skill
```

如需单独打包分发，直接在 `skill/triotune-skill/` 目录内压缩即可（确保压缩包根目录为 `SKILL.md`、`agents/`、`references/`，排除缓存文件）。
