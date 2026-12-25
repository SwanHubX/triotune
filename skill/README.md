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
    └── references/                 # 5 份按需加载的模块化参考文档
        ├── overview.md             # Triotune vs PyTRIO 边界、选型、仓库地图与 Python API 契约
        ├── data.md                 # 数据源语法、行格式、内置注册表与加载预检
        ├── training.md             # SFT（含图像 SFT / Qwen4）、PPO 系列、DPO 与 Prompt OPD
        ├── agentrl.md              # AgentRL、agent probe、Agent OPD、GiGPO 与 OpenAI 集成
        └── eval-and-ops.md         # CLI 覆盖规则、infer/eval、Checkpoint/续训、资源命名与排错
```

## 使用方式

### 1. 仓库内直接使用

直接让 AI 助手阅读 `skill/triotune-skill/SKILL.md`，它会按任务路由只加载相关的 1–2 份 `references/*.md`，并结合仓库 `docs/` 与 `examples/` 完成任务。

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
