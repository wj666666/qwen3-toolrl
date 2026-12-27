# Qwen3 工具调用强化学习 · 方案 B

独立实验目录。所有命令都从本目录运行。默认入口只负责预实验和报告，结束后退出。没有租卡、上传数据或自动启动正式训练的逻辑。原始探针脚本保持不变。

## 先看本机检查

[验证记录](VERIFICATION.md) 区分真实输入、CPU 前缀检查、合成测试和待上卡项目。正式的模型推荐需要两组各 1,024 条真实回答。合成测试只在临时目录中跑，不能作为实验成绩。

使用 Python 3.12 和 uv。Windows 可以直接使用本目录下安装好的 `.venv\Scripts\python.exe` 替换命令中的 `python`。新机器按用途选择一行。

| 环境 | 安装命令 |
|---|---|
| CPU 验证，Windows PowerShell 7 | `uv venv --python 3.12 .venv && uv pip install -r cpu.lock --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match && .\.venv\Scripts\Activate.ps1` |
| 单卡 Linux x86_64 | `uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -r gpu.lock` |

GPU 安装后只暴露目标卡，例如 `export CUDA_VISIBLE_DEVICES=0`。锁文件通过 uv 解析，Linux 环境仍依赖目标机驱动和 GPU 内核实测。记录型号、显存、架构、CUDA、PyTorch、vLLM 和上游提交。若有多个驱动条目，以目标设备为准。

| 操作 | 命令 |
|---|---|
| 环境清单 | `python -m experiment check` |
| 下载并校验数据、两套分词器，重建固定划分 | `python -m experiment prepare` |
| 预缓存两模型全部权重，约 5.57 GB | `python -m experiment cache-models` |
| 单元及离线集成测试 | `python -m pytest -q` |
| 256 个真实训练提示，构造 1,024 条回答对照计算 | `python -m experiment simulate` |
| 可选的单题 CPU 前缀检查 | `python -m experiment cpu-prefix --model 0.6B` |
| 双模型预实验，完成后停止 | `python -m experiment` |
| 仅通过原始批次重新评分、汇总和绘图 | `python -m experiment pilot-report` |

Linux 可直接解压代码包，或者复制本目录并排除 `.venv`、`.cache/verify`、测试缓存和 `runs`。离线迁移时额外携带 `.cache/ToolRL/dataset/rlla_4k/`、`.cache/Qwen3-0.6B/` 和 `.cache/Qwen3-1.7B/`。复制后再跑 prepare，仅下载缺失的文件。输入文件按 SHA-256 校验，校验错误会停止。权重只从锁定的官方版本读取。无需复制上游 Git 仓库。

## 数据和模板

[数据清单](data/manifest.json) 包含文件名、版本、哈希、字段样例、输入长度、过滤、重复来源、划分和重复抽样统计。[固定 ID](data/splits.json) 与 [训练顺序](data/order.json) 由 prepare 生成。题目正文和标签存放在本机 .cache 下分开的 JSONL 中。

| 来源 | 原始 | 超过 2,048 token | 无效标签 | 去重减少 | 保留 |
|---|---:|---:|---:|---:|---:|
| train.parquet | 3,920 | 19 | 1 | 9 | 3,891 |
| test.parquet | 80 | 1 | 0 | 0 | 79 |

| 划分 | 单调用 | 多调用 | 无调用 | 合计 |
|---|---:|---:|---:|---:|
| 训练 | 1,609 | 1,487 | 406 | 3,502 |
| 验证 | 168 | 169 | 52 | 389 |
| 测试 | 36 | 35 | 8 | 79 |

- 沿用 [ToolRL 的独立测试文件](https://github.com/qiancheng0/ToolRL/tree/8cee13ec0ca72f0461da372a93a6fd8140dbb840/dataset/rlla_4k)。训练文件第 2731 行按零起算，有四个空工具名。保留原文件，在建库时隔离。超长输入整题过滤。
- 将用户历史及排序后的工具定义做 NFKC、大小写折叠、空白归一化和 JSON 键排序，按其哈希去重。八个重复组的标注均一致。保留测试集优先。剩余训练来源用种子 42 随机留出约 10% 做验证。预实验仅在训练部分无放回抽 256 题。
- 两个官方检查点 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 和 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) 逐题比对模板文本和 token ID。启用 thinking，提示结束于 assistant 换行，保留原始 ToolRL 系统说明，不重复传 tools 或手填 think。见[模板](data/chat_template.jinja)和[首个渲染提示](data/pilot_prompt.txt)。
- 只解码新 token，保留采样得到的 EOS ID 和结束原因，评分前去掉末尾的 EOS。raw 为新生成文本，score_input 为按原评分器处理后的输入。不会执行工具。提示中的示例和历史调用不参与评分。

## 评分与三个对照

对照实现位于 [experiment/vendor](experiment/vendor/NOTICE.md)，固定 [NVlabs/GDPO 的 verl 分支代码](https://github.com/NVlabs/GDPO/tree/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/verl-GDPO)。旧版环境要求 Transformers 低于 4.48，[Qwen3 加载至少需要 4.51](https://huggingface.co/Qwen/Qwen3-0.6B#quickstart)。这里移植原版评分、GRPO 优势、log probability 与 PPO 损失函数，由单卡循环调度 Transformers 和 vLLM，未启动旧版 Ray/FSDP 训练器。

**保留的原行为**

- F 由参考答案决定期望的标签组合，换行位置严格。多一个空行可能使 F 为零。C 单独读取首个工具块，每行一个 JSON，标签或解析错误可能使 C 降至 −3。无需调用的题恒取 C=N=K=V=0，哪怕模型多调工具。
- 工具名按多重集交并比。遍历每个目标调用，在尚未使用的同名候选中贪心选参数键交并比与正确值数之和最高者，同分沿用先出现者。一轮匹配同时产生 n、k、v。
- 目标有 m 次调用、共 p 个参数时，原始容量 D=1+m+p，原式为 C=6(n+k+v)/D−3。把每个可得原始分按相同线性变换记账，得到 **N=3(2n−1)/D，K=3(2k−m)/D，V=3(2v−p)/D**。常数偏移随各自满分容量变化，组内中心化后会抵消。解析失败等价于三项原始得分全零。每条记录对照未经修改的 rlla.py，F、C 或分解不符即停止。
- EM 独立解析完整的调用块。对象键无序、数组有序，布尔值、整数、浮点数和字符串分别比对，重复 JSON 键、额外字段、额外调用都不能通过。并行调用按多重集，显式结果引用保序。原数据没有依赖标志，本批未检测到显式引用，无法自动识别只写在自然语言中的隐含依赖。无调用要求有效 think 和非空 response 且没有调用。EM 不判回答的事实质量。另报 F 与 EM 同时通过率。

| 组 | 优势 | 问题 |
|---|---|---|
| A | Zg(F+C) | GRPO 基线 |
| B | Zb[Zg(F)+Zg(C)] | B−A 比较归一化 |
| C | Zb[Zg(F)+Zg(N)+Zg(K)+Zg(V)] | C−B 比较正确性拆分 |

**明确的归一化差异**　上游 [ray_trainer.py](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/verl-GDPO/verl/trainer/ppo/ray_trainer.py#L175-L201) 最后在有效 token 上用 rsqrt(var+1e−8) 白化，会按输出长度加权。本实验按方案的回答口径执行。组内使用每题 4 条，批内使用 32×4 条，均按样本标准差加 1e−6，零方差返回零。先产生每条回答一个优势，再广播至有效响应 token。每个训练批逐项核对 NumPy 离线结果与移植的 verl 算子。损失单独按有效响应 token 求平均。

## 预实验与人工选择

每模型 8 个逻辑批次。两个模型相同问题顺序，逐请求由种子 42 和位置生成独立采样种子。temperature=1、top_p=1、top_k=−1、输出上限 1,024。关闭 vLLM 前缀缓存，避免策略更新后复用旧 KV。预实验按模型启动独立进程，已完成的批次可复用。

在 `runs/pilot/` 查看 pilot_report.md、pilot_metrics.csv、pilot_samples.jsonl、fig1.png、suggestion.json 和 review.jsonl。先人工复核每模型抽出的 20 条及每批 perf.prefix。若某类案例不存在，报告会说明。报告中冲突率以所有回答对为分母，方向比较将两侧非零的组内向量中心化并单位化，零向量另列。数值平局容差 1e−6。

任一模型截断率超过 5% 时停止推荐，检查模板和长度后在新目录重测两者。活跃率参考线为 C 至少 20%、F 至少 10%，且 AB 和 BC 都有方向或排序不同的问题。优先 1.7B，结合可区分题数和实测吞吐判断。若都没有信号就停止。没有真实报告或没有推荐时训练入口会拒绝启动。

## 选模后单独执行

以下是 Linux 命令示例。把 MODEL 和 PRICE 设为选定的型号（0.6B 或 1.7B）和实际每小时价格，STEPS 为统一预算（默认 125，支持 10 至 125）。命令之间没有自动串联。共享参数和三份最小差异配置在 [config](config/shared.json)。

| 操作 | 一行命令 |
|---|---|
| A 组前 10 步，检查后停止 | `python -m experiment train --model "$MODEL" --group A --steps "$STEPS" --hourly-price "$PRICE"` |
| 离线估算剩余费用 | `python -m experiment estimate --steps "$STEPS" --hourly-price "$PRICE"` |
| 从 A 的恢复点继续 | `python -m experiment train --model "$MODEL" --group A --steps "$STEPS" --resume` |
| 单独开始 B 或 C | `python -m experiment train --model "$MODEL" --group B --steps "$STEPS"` |
| 单独恢复 B 或 C | `python -m experiment train --model "$MODEL" --group B --steps "$STEPS" --resume` |
| 四个检查点各评测一次 | `for g in Base A B C; do python -m experiment evaluate --model "$MODEL" --group "$g" || break; done` |
| 从日志重新生成最终报告 | `python -m experiment summary` |

- B、C 启动时都从原始检查点开始。首次启动前要有通过的 A 审计。上表中将 B 替换为 C 即可执行 C。每组独立保存配置、环境、每步指标、逐条生成、验证输出、最新可恢复状态 latest.pt 和最后一步的 Hugging Face 权重 final/。只恢复本实验可信的本地状态。
- 共用 4,000 个题目 ID，训练题打乱循环，默认每组有 498 次重复抽取。每个 rollout 32 题 × 4 次，两个 16 题的 PPO mini-batch，各自执行一次 AdamW 更新。每轮只遍历一遍，125 个 rollout 对应 250 次更新。旧策略的 log probability 在首个更新前统一缓存。每次微批默认两条，按有效 token 数累积。
- BF16 全参前反向，FP32 主权重、梯度累积和 AdamW 状态，避免 1e−6 更新直接被 BF16 舍入。权重衰减取 AdamW 默认 0.01。无 LoRA、独立参考模型、KL 或熵奖励。单卡同时保留 vLLM 与训练副本，交替执行。每步同步并检查参数覆盖、词嵌入、归一化和打包注意力投影。第 10 步 A 额外验证，后续每 25 步和最后一步验证。恢复时重载权重、优化器、随机状态与数据游标。显存峰值统计 PyTorch 分配器，另记录采样前后整卡占用，不等于整卡的精确峰值。
- 审计文件在 runs/training/A/audit.json。费用排除前两步预热，按余下 rollout、验证和保存估计。默认由验证耗时按题数折算四次测试，传 `--eval-seconds` 可替换为每个检查点的实测秒数。预算估算不含租机启动和人工检查等等待时间。
- 若预算不足，先归档 runs/training，再用更小的统一 STEPS 从 A 重启。若显存不足，先降低 max_num_seqs、micro_responses，检查 KV 缓存、梯度检查点和权重副本。保持 32×4 不变。调整共同配置后设置新的 TOOLRL_RUNS 输出目录，重新 prepare 和双模型预实验。已有实验的模型、预算和配置被锁定，防止混用。
- 三组全部完成再进行统一贪心评测，成功保存后拒绝重复生成。runs/summary/report.md、metrics.csv、statistics.json、cases.jsonl、fig2.png 和 fig3.png 记录原始曲线、内部测试结果、同题改善和退化、10,000 次配对 bootstrap 和各项差值。79 题中一道约 1.27 个百分点。单种子区间只描述题目抽样的不确定性。未启用可选 BFCL 外测。

本项目更换了论文的模型并缩小训练预算，属于方法复现及扩展。允许零提升和退化，不以测试集结果选择模型或回调超参数。
