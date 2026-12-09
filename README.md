# 标准化患者对话 Benchmark

这个 benchmark 用多轮对话比较语言模型扮演标准化患者的表现。每个实例包含两份英文角色说明：`therapist.txt` 给治疗师，`patient.txt` 给患者。生成对话后，可以阅读实验记录，也可以单独运行 LLM judge 评价患者表现。

## 项目架构

```text
.                                   # 项目根目录
├── README.md
├── config.json                     # 模型别名、角色分配、重复次数和生成参数
├── .env.example                    # API 密钥文件模板
├── .env                            # API 用户在本机填写，Git 忽略
├── requirements.txt                # OpenRouter 运行依赖
├── requirements-local.txt          # 本地 Qwen 推理依赖（含基础依赖）
├── run_dialogue.py                 # 命令行入口：列出、预览或运行实例
├── download_model.py               # 首次下载本地模型权重
├── evaluation/
│   ├── evaluate.py                 # 对指定的一场会话或一批已完成的会话评分
│   └── judge_prompt.txt            # 可编辑的评分指令
├── datasets/                       # 数据集：场景、患者档案、固定文本和生成实例的脚本，说明见 datasets/readme.html
│   ├── readme.html
│   ├── generate_instances.py       # 把场景 × 患者组合成 instances/ 里的实例
│   ├── scenarios/                  # 12 个场景（JSON）
│   ├── patients/                   # 120 份合成患者档案（JSON）
│   └── prompts/                    # 两侧的固定文本和两份 spec 模板
├── instances/                      # 由 datasets/generate_instances.py 生成、可直接运行的实例
│   ├── manifest.json               # 实例 ID、场景与患者、起点模式、轮数上限和文本哈希
│   ├── t17_smart_goal_syn_0007/    # 每个实例都有下列两份完整输入
│   │   ├── therapist.txt
│   │   └── patient.txt
│   ├── …
│   ├── old_v2/                     # 数据集之前的 24 个实例：12 个话题，各配 s01（较轻）和 s02（较重），自带 manifest.json
│   └── old/                        # 早期的五个 v1.0 实例，自带 manifest.json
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
│   ├── usage.py                    # 汇总 token 用量与 OpenRouter 实际费用
│   └── providers/
│       ├── openrouter.py           # 远程 API 调用
│       └── local_qwen.py           # 本地 Qwen 推理
├── models/                         # 默认的本地权重目录，下载后生成
└── outputs/                        # 每次运行的对话、输入快照和元数据
```

一个实例是某个场景下的一位患者，由 `therapist.txt` 和 `patient.txt` 两份完整的角色说明组成。实例由 `datasets/generate_instances.py` 从场景和患者档案生成（见「[实例与会话记录](#实例与会话记录)」），生成后无需再做任何组装。`run_dialogue.py` 直接读取 `instances/` 的成品，按 `config.json` 为双方选择模型，并将新对话写入 `outputs/`。实例本身是默认设定（direct prompt）；要在同一批实例上试一种提示方法，用 `--method`，见「[用提示方法运行](#用提示方法运行)」。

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

3. 运行一个实例：

   ```bash
   python run_dialogue.py --instance t17_smart_goal_syn_0007
   ```

   默认配置让治疗师和患者都通过 OpenRouter 调用 `openai/gpt-6-sol`（配置名 `openrouter_default`）。`models` 里另留有 `patient_astra`（`openai/gpt-6-astra`）和 `patient_deepseek_flash`（`deepseek/deepseek-v4.1-flash-1017`）两个条目，可用 `--patient patient_astra` 这样的写法换用。终端会打印双方发言、token 用量、费用和结果目录。

   双方都使用默认采样设置，配置中不传 `temperature` 或 `top_p`。`run.generation.max_new_tokens` 设为 4096，为推理和最终发言共同预留预算；它是每次调用的上限，不是要求每句话达到这个长度。

### 再次运行或更换模型

下次打开终端时，进入同一项目并激活已创建的 `.venv`，程序会读取保存的密钥。macOS / Linux 示例：

```bash
cd "/path/to/project"
source .venv/bin/activate
python run_dialogue.py --instance t01_name_recall_syn_0007
```

Windows PowerShell 使用上面的 `.\.venv\Scripts\Activate.ps1` 激活环境，再执行同一条运行命令。

要固定治疗师、比较不同的 API 患者模型，在 `config.json` 的 `models` 下复制 `patient_astra` 条目，给副本取名（例如 `patient_b`），将其 `model_id` 改为想测试的 OpenRouter 模型 ID。然后运行：

```bash
python run_dialogue.py --instance t17_smart_goal_syn_0007 --therapist openrouter_default --patient patient_astra --patient patient_b
```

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

3. 让治疗师和患者都使用本地模型：

   ```bash
   python run_dialogue.py --instance t17_smart_goal_syn_0007 --therapist qwen_local --patient qwen_local
   ```

   两个角色各自使用独立的输入，一次运行只加载一份模型权重。

### 再次运行

保留下载好的模型目录，进入同一 Python 环境，直接运行对话命令。程序从配置的目录加载权重，无需重复安装或下载：

```bash
python run_dialogue.py --instance t01_name_recall_syn_0007 --therapist qwen_local --patient qwen_local
```

如果以后都使用本地模型，可将 `config.json` 中的 `roles.therapist` 设为 `"qwen_local"`、`roles.patients` 设为 `["qwen_local"]`。保存后，每次运行只需指定 `--instance`。

## 选择实例和运行设置

下面两条命令只读取数据集，可以在安装模型依赖或配置密钥之前使用：

```bash
python run_dialogue.py --list-instances
python run_dialogue.py --instance t17_smart_goal_syn_0007 --dry-run
```

`--list-instances` 列出可用实例，`--dry-run` 显示选中的模型、运行设置和双方的完整角色文本。`--instance` 可重复传入，不指定时运行全部实例。重复次数和生成参数在 `config.json` 的 `run` 中设置；`--seed` 和 `--rounds` 可覆盖本次运行的种子和最大轮数。

## 用提示方法运行

实例是 benchmark 的默认设定，称为 direct prompt：患者文本只给场景和患者档案，第四模块只有一句「说标准英语」，患者怎么演由被测模型自己决定。比较不同的患者模型时用它，上面的命令跑的都是 direct prompt。

`methods/` 下的每个文件夹是一种提示方法：在同一批实例上换一种方式提示患者模型，其余全部不变，用来比较「同一个模型，用这种方法当标准化患者是否更好」。用 `--method` 选一种：

```bash
python run_dialogue.py --instance t17_smart_goal_syn_0007 --method sp_guidance --dry-run
python run_dialogue.py --instance t17_smart_goal_syn_0007 --method sp_guidance
```

- `--method` 后面是 `methods/` 下的文件夹名，一次运行用一种方法；不带就是 direct prompt。`--dry-run` 打印套用方法之后实际要发给患者模型的文本。
- 方法在读入实例之后套用，只存在于这一次运行里。`instances/` 的文件不变，治疗师一侧、固定开场、轮数上限、种子和实例 ID 都与 direct prompt 相同。
- 现有的 `sp_guidance` 属于 `patient_rules` 类型：把患者文本第四模块 `[General rules]` 下面的内容换成 `methods/sp_guidance/patient_rules.txt`，其他模块逐字不变。
- 评价时 judge 拿到的材料与用不用方法无关：治疗师文本里的情境、实例自己的患者档案和对话。方法的文本不给 judge，所以不同方法的分数可以相比。

方法的约定、每个方法的内容和来源、运行记录里多出的字段，以及怎样添加其他论文的方法，见 [methods/README.md](methods/README.md)。

## 实例与会话记录

实例由 `datasets/` 里的场景和患者档案组合而成：选定几个场景、几位患者，脚本生成两两组合的全部实例，写进 `instances/`，并重写 `instances/manifest.json`（清单里只有这一次生成的实例）。

```bash
python datasets/generate_instances.py --n-scenarios 2 --n-patients 3 --dry-run
python datasets/generate_instances.py
python datasets/generate_instances.py --scenarios t01 t17 --patients SYN-0007
```

第一条只列出将生成的实例；第二条生成全部 12 个场景 × 120 位患者；第三条只生成指定的组合。`--n-scenarios`、`--n-patients` 默认按 ID 取前几个，加 `--seed` 时随机抽取。

| 领域 | 话题 | 场景 | 场景文件 |
|---|---|---|---|
| 记忆与课程练习 | T01 | 记人名练习 | t01_name_recall.json |
| 记忆与课程练习 | T02 | 组员爱好回忆 | t02_hobby_recall.json |
| 认知困难与计划组织 | T12 | 日常健忘与回忆变慢 | t12_forgetfulness.json |
| 认知困难与计划组织 | T17 | SMART 目标设定 | t17_smart_goal.json |
| 情绪与心理调适 | T24 | 正念呼吸的家庭练习回顾 | t24_mindfulness.json |
| 情绪与心理调适 | T28 | 安排一项愉悦活动 | t28_pleasant_activities.json |
| 健康与体能管理 | T31 | 睡眠习惯 | t31_sleep.json |
| 健康与体能管理 | T34 | 分配体力 | t34_pacing.json |
| 日常生活与社会参与 | T42 | 肢体康复与活动调整 | t42_physical_recovery.json |
| 日常生活与社会参与 | T48 | 工作中的策略 | t48_work_strategies.json |
| 照护、服务与小组互动 | T56 | 社区支持与资源 | t56_support_services.json |
| 照护、服务与小组互动 | T60 | 课程反馈 | t60_course_feedback.json |

实例 ID 是「场景 ID_类别_患者」，例如 `t17_smart_goal_syn_0007` 是 T17 配患者 SYN-0007。场景都是新活动，没有给定前史；轮数上限按真实录音定，各场景不同（4–12 轮，见 [datasets/readme.html](datasets/readme.html) 第 4 节）；患者档案均为合成。T48 的开场白说患者目前在工作，只配在工作的患者，其余组合由脚本跳过。场景和患者互不依赖：manifest 里每个实例的 `scenario_id` 和 `patient_id` 记录它用的是哪个场景、哪位患者，可据此按场景或按患者汇总结果。不带 `--instance` 时运行 manifest 里的全部实例。场景和档案的格式、档案怎样写进文本、脚本的全部参数和 manifest 的字段，见 [datasets/readme.html](datasets/readme.html)。

数据集之前的 24 个实例保存在 `instances/old_v2/`：12 个话题各配一位认知受损较轻（s01）和一位较重（s02）的患者，例如 `t17_smart_goal_s01`，用 `--instances-dir instances/old_v2` 运行。早期的五个 v1.0 实例保存在 `instances/old/`，用 `--instances-dir instances/old` 运行。

固定开场取自 `therapist.txt` 末尾的 `[Opening utterance]`，由程序原样播出。一轮包含 therapist 和 patient 各一条台词。对已给定前史的实例，这些发言已经分别写在双方角色文件中，轮数从固定开场起算。Therapist 可在收尾台词后另起一行写 `[END_SESSION]`。程序移除该标记，让 patient 回应收尾后结束；达到上限的会话另记为 `round_limit`。

每次执行会打印一个独立输出目录：

```text
outputs/<run>/
  batch_metadata.json
  inputs/<instance>/{therapist,patient}.txt
  sessions/<patient-model>/<instance>/repeat_001/
    dialogue.md
    dialogue.jsonl
    metadata.json
```

`dialogue.md` 适合阅读，分开展示给定历史和新对话。`dialogue.jsonl` 只保存新发言，区分固定开场与模型生成，并记录服务端可用的用量信息。`metadata.json` 保存实际轮数、结束原因、采样设置、数据集版本和双方 prompt 的 SHA-256；`inputs/` 保存本次所用的原文。达到轮数上限是运行结果，教育适用性需要另行评定。

`batch_metadata.json` 和每场的 `metadata.json` 都有 `method` 一项：direct prompt 时是 `null`，用了 `--method` 时记录方法的名称、版本、类型和规则文本的 SHA-256。用了方法的运行里，`inputs/<instance>/patient.txt` 和 `patient_sha256` 是实际发给患者模型的文本，另有 `inputs/<instance>/patient_before_method.txt` 和 `patient_before_method_sha256` 保存实例自己的患者文本。

### Token 用量与费用

无需额外配置。只在整次 run 结束时打印输入、输出、总 token 和 OpenRouter 费用（USD），包括 therapist、patient 各自用量和总计。固定开场不调用模型，不计入调用次数。

逐次用量保存在 `dialogue.jsonl`，每场和整批汇总分别保存在 `metadata.json`、`batch_metadata.json` 的 `usage` 中，包括 `total`、`by_role` 和 `by_model`。

费用使用 [OpenRouter 返回的 `usage.cost`](https://openrouter.ai/docs/cookbook/administration/usage-accounting)，是账户实际扣除的美元额度，不用 token 单价估算，不包含充值手续费。输入 token 包括每次发送的角色说明和对话历史；输出 token 按 API 返回值记录，推理 token、缓存命中 token 另存为明细，不重复加到总量中。

没有返回的字段显示 `N/A`；仅部分调用返回费用时显示已知费用小计和覆盖调用数。本地 Qwen 只统计 token，费用显示 `N/A`，不估算硬件开销。汇总覆盖已记录的模型回复；运行中断时仍保存已有用量，但没有收到有效回复的请求是否收费需以服务端账单为准。

## 评价已生成的对话

在 `config.json` 中用 `roles.judge` 选择评分模型。默认别名 `openrouter_default` 对应 `openai/gpt-6-sol`，使用同一份 `.env` 中的 OpenRouter 密钥。评审的生成参数单独放在 `evaluation.generation`。

每次通过 `--input` 指定要评的内容。将下面的 `RUN_ID` 替换为生成对话时打印的运行目录名。加 `--dry-run` 可在调用模型前核对会话清单和输入快照：

```bash
python evaluation/evaluate.py --input outputs/RUN_ID --dry-run
python evaluation/evaluate.py --input outputs/RUN_ID
```

只评一场时，传该场的 `repeat_001/` 目录或其中的 `dialogue.jsonl`，例如：

```bash
python evaluation/evaluate.py --input outputs/RUN_ID/sessions/openrouter_default/t17_smart_goal_syn_0007/repeat_001/dialogue.jsonl
```

整批评价只处理已完成的会话。Judge 只评生成的患者发言；固定开场和治疗师发言帮助判断上下文。除了对话，judge 拿到该次运行保存的角色文本里的两个模块：

- 治疗师文本的第二模块 `# 2 Scenario for therapist`：双方都拿到的情境（2.1，含 `[Target skill]`）和只给治疗师的治疗师任务（2.2）。
- 实例自己的患者文本的第三模块 `# 3 Patient profile`：完整的患者档案（3.1–3.7）。

患者文本里的情境就是 2.1，治疗师文本里的档案就是 3.1–3.3，都已经包含在这两个模块里；标题上的括注写明每一部分给了谁。两份文本的其余模块（系统提示、规则、Session）只是告诉模型怎样扮演，十条陈述都不评这些，所以不给 judge。真人评分页给人看的也是这两个模块的内容。

无论运行用没用 `--method`、用的是哪种方法，judge 拿到的材料都相同：用了方法时，档案取自实例自己的患者文本（`patient_before_method.txt`），方法的文本不给 judge。方法改的是怎样提示患者模型，评分依据仍是实例的情境和档案。模型别名和 token 用量不会传给 judge。角色文本缺少这两个模块之一（例如五模块格式之前的旧运行），或者带有 `[Earlier conversation]` 时，评价会报错停下。

`evaluation/judge_prompt.txt` 按 Expert Review Questionnaire v1.0 逐项评分：A1–A5 评真实性，B1–B5 评训练价值，每场对十条陈述各输出 1–5 赞同度、简短理由和对应轮次；A2、A3、B4、B5 为负向陈述，按原文打分、保留原始方向。可直接编辑该文件后对原对话重评。Judge 打分前要先列出患者发言与档案冲突的地方（`profile_conflicts`，每条有轮次、档案怎么写、患者怎么说），随评分一起存进 `results.jsonl`。档案没写、但与档案不矛盾的细节不算冲突。列出的冲突计入 A1，降多少由 judge 自己判断，程序不设分数上限；各分数档的含义写在 `judge_prompt.txt` 里。每次评价在原运行目录的 `evaluations/<评价时间>/` 保存独立的 `results.jsonl`、judge prompt 快照和配置记录。未按格式返回的评价标为 `invalid_rating`，没有分数。

评价只在本次运行结束时打印 token、费用汇总，与生成对话的费用分开统计。逐次用量和汇总分别保存在 `results.jsonl` 的逐次 `usage` 和评价 `metadata.json` 的汇总 `usage` 中。返回了内容但评分格式无效的调用仍计入用量。

## 调整实例

实例是生成出来的。正式的修改都在 `datasets/` 里做，然后重新运行 `datasets/generate_instances.py`；`instances/` 里的 TXT、manifest 和哈希都由脚本写，不要手改。格式细节见 [datasets/readme.html](datasets/readme.html)。

- 固定文本在 `datasets/prompts/`，每段一个 txt：双方的系统提示、档案引言、规则和输出要求；两份 spec 模板规定五个模块的标题、标签和每段文本放在哪里。改了 `therapist_rules.txt` 或 `patient_rules.txt`，就升 `generate_instances.py` 里对应的版本号，manifest 顶层的 `therapist_rules`、`patient_rules` 会记下版本和哈希。
- 场景在 `datasets/scenarios/`，患者档案在 `datasets/patients/`。场景一侧（第一、二、四、五模块）只用姓名和代词的槽位称呼患者，关于患者本人的内容全部在档案里，这样同一个场景可以配不同的患者，同一位患者也可以放进不同的场景。因此档案不写某一节课或会谈当天的事（例如「上周的课」「今天的视频通话」），场景文本也不写某位患者的个人情况。场景对患者的前提写在场景的 `requires` 里：T48 的开场白说患者目前在工作，要求 `works_now`。
- 两份文本都是五个模块：`# 1 System prompt`、`# 2 Scenario for …`、`# 3 Patient profile`、`# 4 … rules`、`# 5 Session`。2.1 Scenario info 两侧逐字相同；2.2 Therapist task 只给治疗师。第三模块是七部分的患者档案：前三部分（基本情况、卒中与病程、认知概况）两侧逐字相同，后四部分（日常生活影响、伴随问题、交流表现、患者自己怎么看）只写在 `patient.txt` 里，标题后标有「given only to you」，治疗师要在对话里问出来。违反这些划分的模板，脚本会拒绝。
- `patient.txt` 的第四模块 `# 4 Patient rules` 只有一段 `[General rules]`，在所有实例中逐字相同，目前只有一句：说标准英语，不用方言词和语气词。患者说多少、透露多少由被测模型自己决定，这是 benchmark 要评的。教患者怎样演的规则（例如 `methods/sp_guidance/`）不写进实例，而是作为提示方法在运行时替换这一模块，见「[用提示方法运行](#用提示方法运行)」。
- 轮数上限以 `therapist.txt` 的 `[Output & ending]` 里那句「The conversation is cut off after round N」为准，程序读这句话里的 N 作为上限，N 来自场景的 `config.max_rounds`。治疗师从这句话知道上限；每次轮到治疗师时，程序在它的输入里加上 `current_round`（这次说话是第几轮），患者的输入里没有轮次。manifest 里的 `max_rounds` 只是重复这个数，和文本不一致时程序会拒绝运行。`instances/old/` 的实例文本里没有这句话，仍然只用 manifest 的 `max_rounds`。用 `--rounds` 临时改上限时，治疗师看到的这句话不会跟着变。
- `therapist.txt` 的最后一节是 `[Opening utterance]`，内容是场景的 `opening_utterance`，只有一段。

如需临时试验某个实例的文本，复制整个 `instances/` 目录，编辑相应实例的 TXT，然后在运行命令中加上 `--instances-dir 副本路径 --allow-edited-prompts`。结果会标记输入已修改，并保存实际使用的文本及其哈希。哈希不一致而没加这个参数时，程序会拒绝运行。
