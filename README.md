# 标准化患者对话 Benchmark

这个 benchmark 用多轮对话比较语言模型扮演标准化患者的表现。每个实例包含两份英文角色说明：`therapist.txt` 给治疗师，`patient.txt` 给患者。生成对话后，可以阅读实验记录，也可以单独运行 LLM judge 评价患者表现。

## 项目架构

```text
.                                   # 项目根目录
├── README.md
├── config.json                     # 模型别名、角色分配、重复次数和生成参数
├── .env.example                    # API 密钥文件模板
├── .env                            # API 用户在本机填写，Git 忽略
├── requirements.txt                # API 运行依赖（OpenRouter、OpenAI、Anthropic、Gemini）
├── requirements-local.txt          # 本地 Qwen 推理依赖（含基础依赖）
├── run_dialogue.py                 # 命令行入口：列出、预览或运行实例
├── download_model.py               # 首次下载本地模型权重
├── evaluation/
│   ├── evaluate.py                 # 对指定的一场会话或一批已完成的会话评分
│   ├── summarize.py                # 从已保存的评分离线计算 A、B 和模型均分
│   └── judge_prompt.txt            # P27 定稿评分指令
├── datasets/                       # 数据集：场景、患者档案、固定文本和生成实例的脚本，说明见 datasets/readme.html
│   ├── readme.html
│   ├── generate_instances.py       # 把场景与患者组合成可运行的实例
│   ├── scenarios/                  # 60 个场景（JSON），对应话题 T01–T60
│   ├── patients/                   # 120 份合成患者档案（JSON）
│   └── prompts/                    # 两侧的固定文本、两份 spec 模板和治疗师端档案的措辞表
├── instances/                      # 生成的实例：datasets/generate_instances.py 默认写到这里，run_dialogue.py 默认读这里
│   ├── manifest.json               # 实例 ID、场景与患者、起点模式、轮数上限和文本哈希
│   ├── t17_smart_goal_syn_0007/    # 每个实例一个文件夹，都有下列两份完整输入
│   │   ├── therapist.txt
│   │   └── patient.txt
│   └── …
├── methods/                        # 提示方法：运行时套用在患者一侧，不改实例
│   ├── README.md                   # 方法的约定、每个方法的说明，以及怎样添加一个方法
│   └── sp_guidance/                # SP 指导：替换患者文本第四模块的规则
│       ├── method.json
│       └── patient_rules.txt
├── core/                           # 对话运行代码
│   ├── config.py                   # 加载并校验运行配置
│   ├── instances.py                # 读取清单和角色文本，校验内容版本
│   ├── methods.py                  # 读取提示方法，生成本次运行的患者文本
│   ├── runner.py                   # 播出固定开场、轮流调用模型、保存对话
│   ├── usage.py                    # 汇总 token 用量与 API 报告的费用（目前只有 OpenRouter 报告）
│   ├── utils.py                    # 没有更合适去处、供其他模块调用的杂项函数；现在有治疗师收尾后的续谈判断
│   └── providers/
│       ├── openrouter.py           # 经 OpenRouter 调用远程模型
│       ├── openai_api.py           # 直接调用 OpenAI 的 API（GPT）
│       ├── anthropic_api.py        # 直接调用 Anthropic 的 API（Claude）
│       ├── gemini_api.py           # 直接调用 Google 的 Gemini API
│       └── local_qwen.py           # 本地 Qwen 推理
├── models/                         # 默认的本地权重目录，下载后生成
└── outputs/                        # 每次运行的对话、输入快照和元数据
```

一个实例是某个场景下的一位患者，由 `therapist.txt` 和 `patient.txt` 两份完整的角色说明组成。实例由 `datasets/generate_instances.py` 从场景和患者档案生成，默认写进 `instances/`（见「[实例与会话记录](#实例与会话记录)」），生成后无需再做任何组装。`run_dialogue.py` 默认读取 `instances/` 的成品，按 `config.json` 为双方选择模型，并将新对话写入 `outputs/`。实例本身是默认设定（direct prompt）；要在同一批实例上试一种提示方法，用 `--method`，见「[用提示方法运行](#用提示方法运行)」。

以下命令都在项目根目录执行。建议使用 Python 3.11 或更新版本，并在独立的 Python 环境中安装依赖。选择下面一条路线即可。

## 路线一：通过 OpenRouter API 运行（默认）

适合从普通电脑调用远程模型。准备一个有可用额度的 OpenRouter 账号即可，无需 GPU。

### 首次运行

1. 进入包含 `config.json` 和 `requirements.txt` 的项目目录，创建并激活虚拟环境，然后安装 API 依赖。将第一行的示例路径换成你的实际路径。

   **macOS / Linux**

   ```bash
   cd "/path/to/project"
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   创建环境时可以指定 Python 解释器。例如，macOS 上的 Anaconda 安装在 `/opt/anaconda3` 时，第二行可写成 `/opt/anaconda3/bin/python -m venv .venv`。

   **Windows PowerShell**

   ```powershell
   cd "C:\path\to\project"
   py -3 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. 在 [OpenRouter 控制台](https://openrouter.ai/settings/keys) 创建 API key。在项目目录中创建 `.env`（可以复制 `.env.example`，已有 `.env` 时直接编辑），填入自己的 key：

   ```dotenv
   OPENROUTER_API_KEY=你的密钥
   ```

   `.env` 只保存在本机，已由 Git 忽略。如果通过系统环境变量设置了同名密钥，程序优先使用环境变量。

3. 生成实例，然后运行其中一个：

   ```bash
   python datasets/generate_instances.py
   python run_dialogue.py --instance t17_smart_goal_syn_0007
   ```

   第一条把 60 个场景和 120 位患者组合成全部 7,083 个实例（约 225 MB），写进 `instances/`。生成一次即可，改了 `datasets/` 里的内容再重新生成；只生成一部分的写法见「[实例与会话记录](#实例与会话记录)」。

   第二条运行其中一个实例。`--instance` 后面是实例 ID，`--list-instances` 会列出可用的 ID。实例在别的文件夹时加 `--instances-dir`，例如 `--instances-dir instances/some`。

   默认配置让治疗师和患者都通过 OpenRouter 调用 `openai/gpt-6-sol`（配置名 `openrouter_default`）。`models` 里另留有 `patient_astra`（`openai/gpt-6-astra`）、`patient_deepseek_flash`（`deepseek/deepseek-v4.1-flash-1017`）、`patient_deepseek_flash_1214`（`deepseek/deepseek-v4.1-flash-1214`）和 `patient_qwen3_5_9b`（`qwen/qwen3.5-9b`，经 OpenRouter 调用，不是下文本地运行的 `qwen_local`）四个条目，可用 `--patient patient_astra` 这样的写法换用。终端会打印双方发言、token 用量、费用和结果目录。

   双方都使用默认采样设置，配置中不传 `temperature` 或 `top_p`。`run.generation.max_new_tokens` 设为 16384，为推理和最终发言共同预留预算；它是每次调用的上限，不是要求每句话达到这个长度。推理模型临近轮数上限时可能想得较长，预算不够就会只有推理、没有发言，运行随之停止。OpenRouter 模型可以在 `models` 的条目里加 `extra_body`，随每次请求原样发送，例如 `patient_qwen3_5_9b` 的 `{"reasoning": {"enabled": false}}` 关掉思考模式，与本地 `qwen_local` 一致；它会记进运行记录，不要放密钥。

### 再次运行或更换模型

下次打开终端时，进入同一项目并激活已创建的 `.venv`，程序会读取保存的密钥。macOS / Linux 示例：

```bash
cd "/path/to/project"
source .venv/bin/activate
python run_dialogue.py --instance t12_forgetfulness_syn_0107
```

Windows PowerShell 使用上面的 `.\.venv\Scripts\Activate.ps1` 激活环境，再执行同一条运行命令。

要固定治疗师、比较不同的 API 患者模型，在 `config.json` 的 `models` 下复制 `patient_astra` 条目，给副本取名（例如 `patient_b`），将其 `model_id` 改为想测试的 OpenRouter 模型 ID。然后运行：

```bash
python run_dialogue.py --instance t17_smart_goal_syn_0007 --therapist openrouter_default --patient patient_astra --patient patient_b
```

### 直接调用 OpenAI、Anthropic 或 Google 的 API

不经过 OpenRouter、用厂商自己的 API key 时，在 `config.json` 的 `models` 里写一个条目：`provider` 填 `openai`（GPT）、`anthropic`（Claude）或 `gemini`（Gemini），`model_id` 填厂商自己的模型名，不带 OpenRouter 的 `openai/` 这类前缀。所需的 SDK 已列在 `requirements.txt`，按上面第 1 步安装即可。

1. 在 `.env` 里填要用的那家的 key。`.env` 和 `.env.example` 已留好这几行，不用的留空：

   ```dotenv
   OPENAI_API_KEY=你的 OpenAI 密钥
   ANTHROPIC_API_KEY=你的 Anthropic 密钥
   GEMINI_API_KEY=你的 Gemini 密钥
   ```

2. `config.json` 里已有 `openai_gpt_6_sol`（OpenAI 的 `gpt-6-sol`）。Claude 和 Gemini 照同样的格式加，例如：

   ```json
   "claude_sonnet_5_5": {"provider": "anthropic", "model_id": "claude-sonnet-5-5"},
   "gemini_main": {"provider": "gemini", "model_id": "Google AI Studio 里列出的模型名"}
   ```

   不写 `api_key_env` 和 `base_url` 时，分别用 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`GEMINI_API_KEY` 和各家的官方地址；不写 `timeout_seconds`、`max_retries` 时，三家都是 10 分钟超时、失败重试 2 次。

3. 用别名指定角色，不同来源的模型可以混用，例如治疗师用 OpenAI 的 GPT、患者用 OpenRouter 上的 DeepSeek：

   ```bash
   python run_dialogue.py --instance t12_forgetfulness_syn_0107 --therapist openai_gpt_6_sol --patient patient_deepseek_flash_1214
   ```

三家的差别：

- **OpenAI**：用 Chat Completions，长度上限以 `max_completion_tokens` 发送（推理 token 也算在内），`seed` 照常发送；不接受 `top_k`、`repetition_penalty`。
- **Anthropic**：API 没有 `seed`，配置里的 seed 不会发出去，会话记录里的 `requested_seed` 只是 runner 算出的值。现行 Claude 模型收到 `temperature`、`top_p` 或 `top_k` 会返回 400，所以生成参数里有这几项时程序在请求前就停下。Claude 默认会按需思考，思考 token 计入 `max_new_tokens`。角色说明（系统提示）每轮相同，程序让它进缓存，同一场后面几轮这部分按缓存价计费，回复不受影响。
- **Gemini**：`temperature`、`top_p`、`top_k`、`seed` 照常发送；不接受 `repetition_penalty`。

`extra_body` 对这三家同样可用，随每次请求发送，并记进运行记录，所以不要放密钥。OpenAI 和 Anthropic 写的是请求体的字段，例如 `{"reasoning_effort": "low"}`、`{"output_config": {"effort": "medium"}}`；Gemini 写的是 SDK 里 `GenerateContentConfig` 的字段，例如 `{"thinking_config": {"thinking_budget": 1024}}`。程序自己会填的字段（模型、消息、长度上限、采样参数）不能写在这里。

这三家的 API 只返回 token 数，不返回费用，所以运行结束时显示的费用不含它们的调用（见「[Token 用量与费用](#token-用量与费用)」），实际扣费看各家控制台的用量页面。请求失败时，终端只显示 HTTP 状态和错误代码，不显示错误原文，因为原文可能引用请求内容或部分密钥。

## 路线二：在本地 GPU 上运行 Qwen

这条路线使用支持 CUDA 的 NVIDIA GPU。首次下载权重时需要联网；下载完成后，对话可离线运行，无需 API key。

### 首次运行

1. 激活用于本地推理的 Python 环境，按 [PyTorch 安装指引](https://pytorch.org/get-started/locally/) 安装与 GPU 驱动兼容的 CUDA 版 PyTorch 和 torchvision。然后安装项目的本地推理依赖：

   ```bash
   python -m pip install -r requirements-local.txt
   ```

2. 下载模型。配置中的 `qwen_local` 默认指向 `Qwen/Qwen3.5-9B`：

   ```bash
   python download_model.py --model qwen_local
   ```

   默认保存目录为 `models/Qwen3.5-9B/`。如需使用其他磁盘，请在下载前设置 `config.json` 中的 `models.qwen_local.model_dir`。下载器会将权重、tokenizer 和记录版本的 `download_manifest.json` 保存在同一目录。

3. 生成实例（已经生成过就跳过第一条），让治疗师和患者都使用本地模型：

   ```bash
   python datasets/generate_instances.py
   python run_dialogue.py --instance t17_smart_goal_syn_0007 --therapist qwen_local --patient qwen_local
   ```

   两个角色各自使用独立的输入，一次运行只加载一份模型权重。

### 再次运行

保留下载好的模型目录，进入同一 Python 环境，直接运行对话命令。程序从配置的目录加载权重，无需重复安装或下载：

```bash
python run_dialogue.py --instance t12_forgetfulness_syn_0107 --therapist qwen_local --patient qwen_local
```

如果以后都使用本地模型，可将 `config.json` 中的 `roles.therapist` 设为 `"qwen_local"`、`roles.patients` 设为 `["qwen_local"]`。保存后，每次运行只需指定 `--instance`。

## 选择实例和运行设置

下面两条命令只读取数据集，可以在安装模型依赖或配置密钥之前使用：

```bash
python run_dialogue.py --list-instances
python run_dialogue.py --instance t17_smart_goal_syn_0007 --dry-run
```

`--list-instances` 列出可用实例，`--dry-run` 显示选中的模型、运行设置和双方的完整角色文本。`--instance` 可重复传入，不指定时运行全部实例。重复次数和生成参数在 `config.json` 的 `run` 中设置；`--seed` 和 `--rounds` 可覆盖本次运行的种子和最大轮数；`--close-followups` 设定治疗师收尾后最多再续几轮（默认 3，见下文）。治疗师的 `[STATE: ...]` 控制行默认不打印到终端，加 `--show-state` 会显示在对应台词的下一行。

## 用提示方法运行

由 `datasets/` 生成的实例是 benchmark 的默认设定，称为 direct prompt：患者文本第四模块的规则只有一句「说标准英语」，患者怎么演由被测模型自己决定，不加别的提示。比较不同的患者模型时用它。

`methods/` 下的每个文件夹是一种提示方法：在同一批实例上换一种方式提示患者模型，其余全部不变，用来比较「同一个模型，用这种方法当标准化患者是否更好」。用 `--method` 选一种：

```bash
python run_dialogue.py --instance t17_smart_goal_syn_0007 --method sp_guidance --dry-run
python run_dialogue.py --instance t17_smart_goal_syn_0007 --method sp_guidance
python run_dialogue.py --method direct --method sp_guidance
```

- `--method` 后面是 `methods/` 下的文件夹名，或者 `direct`（实例原样，即 direct prompt）；不带就是 `direct`。可以重复写，在同一次运行里跑几种提示，例如第三行在全部实例上跑 direct prompt 和 `sp_guidance`，两种提示的会话各在各的文件夹里（见「实例与会话记录」）。同一次运行里的会话一场接一场地跑；要快，也可以分成几次运行同时跑。`--dry-run` 打印套用方法之后实际要发给患者模型的文本，每个实例注明它的 `prompt`。
- 方法在读入实例之后套用，只存在于这一次运行里。`instances/` 的文件不变，治疗师一侧、固定开场、轮数上限、种子和实例 ID 都与 direct prompt 相同。
- 现有的 `sp_guidance` 属于 `patient_rules` 类型：把患者文本第四模块 `[General rules]` 下面的内容换成 `methods/sp_guidance/patient_rules.txt`，后面的 `[Patient Agenda]` 和其他模块逐字不变。它的文本是合作者的患者通则（v007）。
- 评价时 judge 拿到的材料与用不用方法无关：治疗师文本里的情境、实例自己的患者档案和对话。方法的文本不给 judge，所以不同方法的分数可以相比。

方法的约定、每个方法的内容和来源、运行记录里多出的字段，以及怎样添加其他论文的方法，见 [methods/README.md](methods/README.md)。

## 实例与会话记录

实例由 `datasets/` 里的场景和患者档案组合而成：选定几个场景、几位患者，脚本生成两两组合的全部实例，写进 `--out` 指定的文件夹（默认 `instances/`），并重写那里的 `manifest.json`（清单里只有这一次生成的实例）。只要一部分实例时，用 `--out` 另给一个文件夹，运行时加 `--instances-dir` 指向它，`instances/` 里的全套不受影响。

```bash
python datasets/generate_instances.py --n-scenarios 2 --n-patients 3 --dry-run
python datasets/generate_instances.py
python datasets/generate_instances.py --out instances/some --scenarios t01 t17 --patients SYN-0007
python datasets/generate_instances.py --out instances/some --pairs t01=SYN-0007 t17=SYN-0042
python run_dialogue.py --instances-dir instances/some --list-instances
```

第一条只列出将生成的实例；第二条生成全部 60 个场景 × 120 位患者（7,083 个实例），写进 `instances/`；第三条把这几个场景和这几位患者的全部组合写进 `instances/some/`；第四条只生成写明的这几对，也写进 `instances/some/`，换掉那里上一次的清单；最后一条列出 `instances/some/` 里的实例。`--n-scenarios`、`--n-patients` 默认按 ID 取前几个，加 `--seed` 时随机抽取。

60 个场景对应话题清单 `TYB_data/final_TYB_Dialogue_Topics.xlsx` 的 T01–T60，每个话题一个：

| 领域 | 话题 |
|---|---|
| 记忆与课程练习 | T01–T11（11 个） |
| 认知困难与计划组织 | T12–T21（10 个） |
| 情绪与心理调适 | T22–T29（8 个） |
| 健康与体能管理 | T30–T41（12 个） |
| 日常生活与社会参与 | T42–T51（10 个） |
| 照护、服务与小组互动 | T52–T60（9 个） |

每个场景的文件名、话题、课次和轮数上限见 [datasets/readme.html](datasets/readme.html) 第 4 节。

实例 ID 是「场景 ID_类别_患者」，例如 `t17_smart_goal_syn_0007` 是 T17 配患者 SYN-0007。场景都是新活动，没有给定前史；轮数上限一般是 12 轮，几个短练习是 8 轮（见 [datasets/readme.html](datasets/readme.html) 第 4 节）；患者档案均为合成。T48 谈的是工作中的困难和做法，只配已经回到工作或可以回去工作的患者，其余组合由脚本跳过。场景和患者互不依赖：manifest 里每个实例的 `scenario_id` 和 `patient_id` 记录它用的是哪个场景、哪位患者，可据此按场景或按患者汇总结果。不带 `--instance` 时运行 manifest 里的全部实例。场景和档案的格式、档案怎样写进文本、脚本的全部参数和 manifest 的字段，见 [datasets/readme.html](datasets/readme.html)。

固定开场取自 `therapist.txt` 末尾的 `[Opening utterance]`，由程序原样播出。一轮包含 therapist 和 patient 各一条台词，轮数从固定开场起算。Therapist 可在收尾台词后另起一行写 `[END_SESSION]`。程序移除该标记，让 patient 回应收尾，再按这条回应决定是否结束（`core/utils.py` 的 `close_decision()`，按原话的字词和标点判断，不调用模型）：

- 回应里没有要回答的内容（道谢、道别、同意，或只是复述刚谈好的事），会话在这一轮结束，记为 `therapist_close`。
- 回应里还有要回答的内容（提问、顾虑或更正、新的情况），会话继续，治疗师接着回应。从第一次 `[END_SESSION]` 那一轮算起，最多再续 `--close-followups` 轮（默认 3），续的轮次算在轮数上限之内。
- 续谈中，患者道别、要求停止、道谢或简短同意，记为 `patient_close`；治疗师再次收尾而患者不再追问，记为 `therapist_close`；续满轮数仍有追问，记为 `followup_limit`。
- 到达轮数上限时一律结束，记为 `round_limit`，最后那条患者发言照样保存。
- 第一次 `[END_SESSION]` 之前，只有轮数上限会结束会话。`--close-followups 0` 时，患者回应 `[END_SESSION]` 后即结束，与以前相同。

每次判断都打印一行 `Close review`，并记在 `dialogue.jsonl` 该条患者发言的 `close_review` 和 `metadata.json` 的 `close_reviews` 里：`since` 是第一次收尾的轮次，`limit` 是可续的轮数，`signal` 是对患者回应的归类，`decision` 是结果（`extend`、`followup` 表示继续，`accept` 即 `therapist_close`）。治疗师发出 `[END_SESSION]` 的那条记 `therapist_requested_close`。

治疗师文本可以要求治疗师在每条台词下面另写一行控制行，例如 `[STATE: stage=2 | open=detail]`。只有治疗师自己会在之后的对话记录里看到它；发给 patient 的对话、`dialogue.md` 和给 judge 的对话都只有台词。控制行另存在 `dialogue.jsonl` 该条的 `therapist_state` 字段。早先的运行把它存在 `content` 里，评价时同样会去掉。

每次执行会打印一个独立输出目录：

```text
outputs/<run>/
  batch_metadata.json
  inputs/<prompt>/<instance>/{therapist,patient}.txt
  sessions/<patient-model>/<prompt>/<instance>/repeat_001/
    dialogue.md
    dialogue.jsonl
    metadata.json
```

`dialogue.md` 适合阅读。`dialogue.jsonl` 逐条保存发言，区分固定开场与模型生成，并记录服务端可用的用量信息。`metadata.json` 保存实际轮数、结束原因、采样设置、数据集版本和双方 prompt 的 SHA-256；`inputs/` 保存本次所用的原文。达到轮数上限是运行结果，教育适用性需要另行评定。

`<run>` 是开始运行的 UTC 时间。`<patient-model>` 是患者模型在 `config.json` 里的别名；`<prompt>` 是患者提示，`direct` 或方法名。例如 `sessions/patient_qwen3_5_9b/sp_guidance/t02_hobby_recall_syn_0007/repeat_001/` 是 Qwen3.5-9B 在 `sp_guidance` 下跑 `t02_hobby_recall_syn_0007` 的第一场。一次运行可以有几个患者模型（`--patient` 重复）和几种提示（`--method` 重复），每个模型的每种提示各占一个文件夹。

`batch_metadata.json` 的 `prompts` 按运行顺序列出这次的患者提示，`methods` 是其中各个方法的记录：名称、版本、类型和规则文本的 SHA-256（只有 `direct` 时为空）。每场的 `metadata.json` 记 `prompt`、所用文本的文件夹 `inputs` 和 `method`（`direct` 时是 `null`）。用了方法的提示，`inputs/<prompt>/<instance>/patient.txt` 和 `patient_sha256` 是实际发给患者模型的文本，同一文件夹里另有 `patient_before_method.txt` 和 `patient_before_method_sha256` 保存实例自己的患者文本。

### Token 用量与费用

无需额外配置。只在整次 run 结束时打印输入、输出、总 token 和 API 报告的费用（USD），包括 therapist、patient 各自用量和总计。固定开场不调用模型，不计入调用次数。

逐次用量保存在 `dialogue.jsonl`，每场和整批汇总分别保存在 `metadata.json`、`batch_metadata.json` 的 `usage` 中，包括 `total`、`by_role` 和 `by_model`。

费用使用 [OpenRouter 返回的 `usage.cost`](https://openrouter.ai/docs/cookbook/administration/usage-accounting)，是账户实际扣除的美元额度，不用 token 单价估算，不包含充值手续费。输入 token 包括每次发送的角色说明和对话历史；输出 token 按 API 返回值记录，推理 token、缓存命中 token 另存为明细，不重复加到总量中。

直接调用 OpenAI、Anthropic、Google 的 API 时，这些 API 只返回 token，不返回费用：`cost_usd` 记为 `null`，终端显示 `N/A`，与 OpenRouter 的调用混用时显示 OpenRouter 那部分的小计。实际扣费看各家控制台的用量页面。这三家的输出 token 都包括推理（思考）token，命中缓存的输入 token 另记在 `cached_input_tokens`。

没有返回的字段显示 `N/A`；仅部分调用返回费用时显示已知费用小计和覆盖调用数。本地 Qwen 只统计 token，费用显示 `N/A`，不估算硬件开销。汇总覆盖已记录的模型回复；运行中断时仍保存已有用量，但没有收到有效回复的请求是否收费需以服务端账单为准。

## 评价已生成的对话

P27 定稿使用 `config.json` 的 `roles.judge = openai_gpt_6_2_sol`，通过 OpenAI 直连 `gpt-6.2-sol`，读取环境变量或本地 `.env` 的 `OPENAI_API_KEY`。评审只设置 `evaluation.generation.max_new_tokens = 4096`，推理与采样参数沿用服务默认值。每次执行对所选已完成会话各评分一次。`run.repeats` 和 `run.generation` 只用于模拟对话生成，历史批次里原有的 Judge 名称不会覆盖本次设置。

每次通过 `--input` 指定要评的内容。将下面的 `RUN_ID` 替换为生成对话时打印的运行目录名。加 `--dry-run` 可在调用模型前核对会话清单和输入快照：

```bash
python evaluation/evaluate.py --input outputs/RUN_ID --dry-run
python evaluation/evaluate.py --input outputs/RUN_ID
```

只评一场时，传该场的 `repeat_001/` 目录或其中的 `dialogue.jsonl`，例如：

```bash
python evaluation/evaluate.py --input outputs/RUN_ID/sessions/openrouter_default/direct/t17_smart_goal_syn_0007/repeat_001/dialogue.jsonl
```

整批评价只处理已完成的会话；一次运行有几个患者模型或几种提示时全部都评，`results.jsonl` 每条的 `session` 路径写明是哪个模型、哪种提示。Judge 只评生成的患者发言；固定开场和治疗师发言帮助判断上下文。除了对话，judge 拿到该次运行保存的角色文本里的两个模块：

- 治疗师文本的第二模块 `# 2 Scenario for therapist`：双方都拿到的情境（2.1）和只给治疗师的治疗师任务（2.2，含 `[Target skill]`）。
- 实例自己的患者文本的第三模块 `# 3 Patient profile`：完整的患者档案（3.1–3.8）。

患者文本里的情境就是 2.1，治疗师文本里的档案是 3.1–3.3 的简短记录，说的都是患者档案里已有的事，所以这两个模块已经包含全部情境和档案；标题上的括注写明每一部分给了谁。两份文本的其余模块（系统提示、规则和 `[Patient Agenda]`、Session）只是告诉模型怎样扮演，十条陈述都不评这些，所以不给 judge。真人评分页给人看的也是这两个模块的内容。

无论运行用没用 `--method`、用的是哪种方法，judge 拿到的材料都相同：用了方法时，档案取自实例自己的患者文本（`patient_before_method.txt`），方法的文本不给 judge。方法改的是怎样提示患者模型，评分依据仍是实例的情境和档案。模型别名和 token 用量不会传给 judge。角色文本缺少这两个模块之一时，评价会报错停下。

`evaluation/judge_prompt.txt` 按 Expert Review Questionnaire v1.0 逐项评分：A1–A5 评真实性，B1–B5 评训练价值，每场对十条陈述各输出 1–5 赞同度、简短理由和对应轮次；A2、A3、B4、B5 为负向陈述，按原文打分、保留原始方向。可直接编辑该文件后对原对话重评。Judge 打分前要先列出患者发言与档案冲突的地方（`profile_conflicts`，每条有轮次、档案怎么写、患者怎么说），随评分一起存进 `results.jsonl`。档案没写、但与档案不矛盾的细节不算冲突。列出的冲突计入 A1，降多少由 judge 自己判断，程序不设分数上限；各分数档的含义写在 `judge_prompt.txt` 里。每次评价在原运行目录的 `evaluations/<评价时间>/` 保存独立的 `results.jsonl`、judge prompt 快照和配置记录。未按格式返回的评价标为 `invalid_rating`，没有分数。

评价只在本次运行结束时打印 token、费用汇总，与生成对话的费用分开统计。逐次用量和汇总分别保存在 `results.jsonl` 的逐次 `usage` 和评价 `metadata.json` 的汇总 `usage` 中。返回了内容但评分格式无效的调用仍计入用量。

### 离线汇总评分

将下面的 `RUN_ID` 和 `EVALUATION_ID` 换成对应批次和评分目录名。命令读取指定的原始评分并以 CSV 打印，无需密钥或新的模型调用。

```sh
python evaluation/summarize.py --input outputs/RUN_ID/evaluations/EVALUATION_ID
python evaluation/summarize.py --input outputs/RUN_ID/evaluations/EVALUATION_ID --group-by model
python evaluation/summarize.py --input outputs/RUN_ID/evaluations/EVALUATION_ID --group-by model-prompt
```

逐段表保留十题的原始赞同度。计算维度分时，A2、A3、B4、B5 各取 `6 − 原分`，A 和 B 各自对五题取等权平均，越高越好。按模型或模型与提示方式汇总时，每段对话等权，`n` 为会话数。比较模型时应核对各组病例和条件是否配平。

如同一轮分组执行，可在 `--input` 后逐一列出这一轮的子目录。不同轮次应分别汇总。程序遇到无效、缺失、重复会话或混用不同评审配置与 Prompt 时会报错。与专家的相关性和方向一致性需要另有配对的专家记录。

## 调整实例

实例是生成出来的。正式的修改都在 `datasets/` 里做，然后重新运行 `datasets/generate_instances.py`；它生成的 TXT、manifest 和哈希不要手改。格式细节见 [datasets/readme.html](datasets/readme.html)。

- 固定文本在 `datasets/prompts/`，每段一个 txt：双方的系统提示、档案引言、规则和输出要求。系统提示、治疗师规则和输出要求所有实例共用，随场景变的只有轮数上限（`<max_rounds>`）。两份 spec 模板规定五个模块的标题、标签和每段文本放在哪里，患者档案的每一行（标签、顺序、取哪个字段）也写在模板里。治疗师端档案的措辞在 `therapist_profile_wording.json`，改了重新生成即可。改了 `therapist_rules.txt` 或 `patient_rules.txt`，就升 `generate_instances.py` 里对应的版本号，manifest 顶层的 `therapist_rules`、`patient_rules` 会记下版本和哈希。
- 场景在 `datasets/scenarios/`，患者档案在 `datasets/patients/`。场景文本和第一、四、五模块的固定文本都不称呼患者，只说 the participant，关于患者本人的内容全部来自患者的 JSON（档案和 agenda），这样同一个场景可以配不同的患者，同一位患者也可以放进不同的场景。因此档案不写某一节课或会谈当天的事（例如「上周的课」「今天的视频通话」），场景文本也不写某位患者的个人情况。场景对患者的前提写在场景的 `requires` 里：T48 谈的是工作中的困难和做法，要求 `works_now`（已经回到工作或可以回去工作）。
- 两份文本都是五个模块：`# 1 System prompt`、`# 2 Scenario for …`、`# 3 Patient profile`、`# 4 … rules`、`# 5 Session`。2.1 Scenario info 两侧逐字相同；2.2 Therapist task 只给治疗师。
- 第三模块两侧不同。患者拿到完整的八部分档案，文字照患者 JSON 原样写：3.1 基本情况、3.2 卒中与病程、3.3 认知概况、3.4 日常生活影响、3.5 伴随问题、3.6 患者自己怎么看、3.7 交流表现、3.8 日常习惯与互动方式。治疗师只拿到 3.1–3.3 的简短记录，措辞取自 `therapist_profile_wording.json`，不含住家情况、照顾者、病前工作，也不含 JSON 里的任何一句叙述；3.4–3.8 和 agenda 要在对话里问出来。会破坏这个划分的模板，脚本会拒绝。
- `patient.txt` 的第四模块 `# 4 Patient rules` 有两段。`[General rules]` 在所有实例中逐字相同，`datasets/prompts/patient_rules.txt` 里目前只有一句：说标准英语，不用方言词和语气词。患者说多少、透露多少由被测模型自己决定，这是 benchmark 要评的。`[Patient Agenda]` 是这位患者关心的几件事，取自患者 JSON 的 `patient_agenda`。教患者怎样演的规则作为提示方法在运行时替换 `[General rules]`：定稿的患者通则是 `methods/sp_guidance/`，见「[用提示方法运行](#用提示方法运行)」。
- 轮数上限以 `therapist.txt` 的 `[Output & ending]` 里那句「The conversation is cut off after round N」为准，程序读这句话里的 N 作为上限，N 来自场景的 `config.max_rounds`（同一段的「If you finish the activity before round N」也写着这个数）。治疗师从这句话知道上限；每次轮到治疗师时，程序在它的输入里加上 `current_round`（这次说话是第几轮），患者的输入里没有轮次。manifest 里的 `max_rounds` 只是重复这个数，和文本不一致时程序会拒绝运行。用 `--rounds` 临时改上限时，治疗师看到的这句话不会跟着变。
- `therapist.txt` 的最后一节是 `[Opening utterance]`，内容是场景的 `opening_utterance`，只有一段。

如需临时试验某个实例的文本，复制整个 `instances/` 目录，编辑相应实例的 TXT，然后在运行命令中加上 `--instances-dir 副本路径 --allow-edited-prompts`。结果会标记输入已修改，并保存实际使用的文本及其哈希。哈希不一致而没加这个参数时，程序会拒绝运行。
