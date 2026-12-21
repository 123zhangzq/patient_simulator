# 提示方法（methods）

由 `datasets/generate_instances.py` 生成的实例是 benchmark 的默认设定，称为 **direct prompt**：患者拿到的就是实例自己的 `patient.txt`，第四模块的规则只有一句「说标准英语」，不加别的提示。比较不同的患者模型时用它。

**方法**是在同一批实例上换一种方式提示患者模型，其余全部不变。它回答另一个问题：同一个模型，用某种提示方法当标准化患者，会不会比 direct prompt 好。每个方法在本目录下占一个文件夹；我们自己的 SP 指导是其中之一，其他论文的方法（例如 PATIENT-Ψ、Roleplay-doh）以后也放在这里。

所有方法的说明都写在这一份 README 里，每个方法一节，见「现有方法」。方法的文件夹里不另放 README。

## 运行

```bash
python run_dialogue.py --instance t17_smart_goal_syn_0007 --method sp_guidance --dry-run
python run_dialogue.py --instance t17_smart_goal_syn_0007 --method sp_guidance
python run_dialogue.py --method direct --method sp_guidance
```

实例由 `python datasets/generate_instances.py` 生成，默认在 `instances/`（见 [README](../README.md)）。

`--method` 后面是本目录下的文件夹名，或者 `direct`（实例原样）；不带 `--method` 就是 `direct`。可以重复写，在同一次运行里跑几种提示，例如第三行在全部实例上跑 direct prompt 和 `sp_guidance`。方法的文件夹不能叫 `direct`。`--dry-run` 会打印套用方法之后实际要发给患者模型的文本。`--patient`、`--instance`、`--rounds`、`--seed` 等参数照常使用。

## 比较方法时保持不变的东西

- `instances/` 里的文件不改。方法在读入实例之后、调用模型之前套用，只存在于这一次运行里，所以 manifest 的哈希校验照常进行。
- 治疗师的文本和模型、固定开场、轮数上限、种子和重复次数。
- 实例 ID。同一个实例在不同方法下用同一个 ID，方便逐实例配对。
- 评分依据。无论用不用方法、用的是哪种方法，judge 拿到的都是同样三样：治疗师文本的第二模块（情境）、实例自己的患者文本的第三模块（患者档案）和对话，评分 prompt 也相同。两份文本的其余模块（系统提示、规则、Session）和方法的文本都不给 judge：它们是提示模型的方式，不是评分的依据。Judge 如果看到方法的文本，就会按方法的要求去评，不同方法的分数无法相比。

## 现有方法

| 文件夹 | 类型 | 内容 |
|---|---|---|
| [sp_guidance](sp_guidance/) | `patient_rules` | 合作者的患者通则（v007）：怎样作为档案里这个人说话，共八条 |

### sp_guidance：SP 指导

用 `--method sp_guidance` 运行。它把患者文本第四模块 `[General rules]` 下面的内容换成 [sp_guidance/patient_rules.txt](sp_guidance/patient_rules.txt)（1,759 词），后面的 `[Patient Agenda]` 和其余模块不变。

**内容。** 合作者的患者通则（v007，2026-12-21）。全文用第二人称对扮演者说话，共八条，每条一个标题句加几行说明：

1. Speak as the person in Section 3：用档案里这个人的关注、能力和看法去理解情境和问题。
2. Let your usual style and the question guide how much you say：说多少由这个人平时的风格和问题决定；尽量答被问到的，一个是、一个时间或一个细节往往就够，请你解释或归总时再尽力多说。
3. Keep track of what you know first hand, what you suspect and what you cannot tell：分清亲身经历、听来的和猜的，不为迎合问题编出事情或承诺。
4. Use only what you could take in and bring to mind now：只用此刻听进去、想得起的；前面的话轮不是可以翻看的笔记；听到、认出、复述和事后想起是不同的事。
5. Let your thinking, language and stamina fit this task：按 3.2–3.8 的发现，看任务熟不熟、要记多少、累不累、得到多少帮助；按受损的能力（注意或速度、记忆、计划）各有说明；不假装失误或恢复，没有固定的失误次数。
6. You can want an outcome yet find a suggestion unworkable：可以想要结果而不接受某个建议；客气的同意、相信和决定去做是分开的。
7. Use your own spoken English：用自己的口语，避免套话式的开头、填充词和结尾；找词按 3.7；累了、没有隐私时可以少说，想停就说。
8. Finish when you have said your piece：说完就结束，不表现进步、不另加承诺；没解决的问题需要时可以提，但不留到最后、不编；治疗师明确结束后不加新的行动、条件或计划；分数、病例说明和临床标签不说出口。

它没有 direct prompt 的那句 `The patient speaks standard English, …`，语言上的要求由第 7 条给出。

**来源。** 合作者交付的文本 `materials/from_Pengxiang/llm_judge_v2(agent)/01_Roles/Patient_General_Rules.txt`，这里是它的逐字节副本。之前的版本在 git 历史里。

## 文件夹里有什么

```text
methods/<方法名>/
  method.json        # 名称、版本、类型，以及这种类型需要的文件
  patient_rules.txt  # 类型为 patient_rules 时：替换第四模块规则的文本
```

`method.json` 的字段：

| 字段 | 说明 |
|---|---|
| `name` | 必须与文件夹名相同，只用字母、数字、下划线和连字符 |
| `version` | 版本号。改动文本就升版本，之前的运行记录着当时的版本和哈希 |
| `type` | 方法的类型，决定程序怎样套用它，见下 |
| `rules_file` | `patient_rules` 类型必填：规则文本的文件名，放在同一文件夹里 |
| `label`、`description` | 可选：显示用的名称和一句话说明。运行对话的程序不读取；生成真人评分页的脚本用 `label` 给对话命名 |

## 方法的类型

目前只有一种。

**`patient_rules`**：把患者文本第四模块里 `[General rules]` 标签下面的内容整段换成 `rules_file` 的文本。标题 `# 4 Patient rules`、标签和后面的 `[Patient Agenda]` 保留，第一、二、三、五模块逐字不变。对规则文本的要求：

- 不能有以 `#` 开头的行，否则会被当成患者文本的模块标题。
- 是整段替换，direct prompt 的那句 `The patient speaks standard English, without dialect words or particles.` 不会留下。方法要保留它就自己带上；`sp_guidance` 用自己的第 6 条代替它。
- 同一份文本用在所有实例上，所以只用 the patient、the therapist、the profile 这样的说法，不写任何一位患者或一个场景的具体内容。

## 运行记录

每种提示在输出目录里有自己的文件夹：文本在 `inputs/<提示>/<实例>/`，会话在 `sessions/<患者模型>/<提示>/<实例>/`，`<提示>` 是 `direct` 或方法名。用了方法的提示多出下面几项：

- `batch_metadata.json` 的 `methods` 和每场 `metadata.json` 的 `method`：名称、版本、类型和规则文本的 SHA-256（`rules_sha256`）。`direct` 的会话里 `method` 是 `null`。
- `inputs/<方法名>/<实例>/patient.txt` 是实际发给患者模型的文本（已套用方法），`metadata.json` 的 `patient_sha256` 是它的哈希。
- `inputs/<方法名>/<实例>/patient_before_method.txt` 是实例自己的患者文本，`metadata.json` 的 `patient_before_method_sha256` 是它的哈希。`evaluation/evaluate.py` 从这一份里取患者档案给 judge。

## 添加一个方法

只换第四模块规则的方法（与 `sp_guidance` 同类）不用改代码：

1. 新建 `methods/<方法名>/`，写 `method.json`（`type` 填 `patient_rules`）和规则文本。
2. 用 `python run_dialogue.py --instance <某个实例> --method <方法名> --dry-run` 检查发给患者模型的文本。
3. 在上面「现有方法」的表里加一行，并在表后加一节，写明怎样运行、文本的内容和来源。

移植其他论文的方法时，先看它的提示方式能不能写成一段规则文本。可以的话照上面做。不可以的常见情形有两种，都需要在 `core/methods.py` 里加一种新的 `type`（把名字加进 `TYPES`，在 `load_method` 里读它需要的文件，在 `apply_method` 里产生患者 prompt）：

- **整份患者 prompt 按论文的模板重写**（例如把档案改写成论文要求的结构）。新类型从实例的患者文本生成新的 prompt。实例给了什么信息，方法才能用什么信息，不能补充实例里没有的患者内容。
- **每一轮生成之后还有别的步骤**（例如先生成、再按若干条原则检查并改写）。除了新类型，还要在 `core/runner.py` 的 `_generate` 里为患者一方加上这些步骤，额外的模型调用要计入用量和费用。

无论哪一种，「比较方法时保持不变的东西」都要继续成立：治疗师一侧不动，`patient_before_method` 仍然保存实例自己的患者文本，judge 拿到的仍然只是情境、实例自己的患者档案和对话。

## 报告结果时

- 一个方法在哪些实例上调过参（看着这些实例的输出改过文本），就不能用这些实例来报告它的成绩。文本定稿、版本冻结以后，在没有参与调参的实例上测。
- 方法之间、方法与 direct prompt 之间比较时，患者模型、治疗师、实例、重复次数和评分方式都要相同。
- 移植来的方法尽量保留原论文的提示内容，只做适配本 benchmark 所必需的改动，并在本文件该方法的一节里逐项写明改了什么。
