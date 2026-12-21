<h1 align="center">EduMind 2.0</h1>

<p align="center"><strong>面向多模态备课的教学智能体 · 三阶段后训练</strong></p>

<p align="center">
  <img alt="基础模型 Qwen3-VL 2B" src="https://img.shields.io/badge/Qwen3--VL-2B-295CA1?style=flat-square">&nbsp;
  <img alt="参数高效微调 LoRA" src="https://img.shields.io/badge/PEFT-LoRA-047665?style=flat-square">&nbsp;
  <img alt="事实核验 GRPO" src="https://img.shields.io/badge/Verifier-GRPO-6952A3?style=flat-square">&nbsp;
  <img alt="推理框架 LangGraph" src="https://img.shields.io/badge/LangGraph-FAISS_%2B_Neo4j-276B72?style=flat-square">&nbsp;
  <img alt="Apache 2.0 许可证" src="https://img.shields.io/badge/Apache-2.0-475569?style=flat-square">
</p>

<p align="center">
  <a href="#三阶段后训练">三阶段后训练</a>　·　
  <a href="#系统架构">推理流程</a>　·　
  <a href="#核心代码">核心代码</a>
</p>

**EduMind** 是面向课堂备课的多模态教学智能体。以“冷锋与暖锋”为例，模型需要选出能说明两者差异的教材和示意图，安排好概念的讲解顺序，并为每个关键判断找到依据。三阶段后训练围绕这三项能力展开。

<p align="center">
  <img src="assets/post-training.svg" width="100%" alt="检索器查找材料，Planner 组织讲解，Verifier 拆分并核验原子事实">
</p>

## 三阶段后训练

### 01　知识点引导的多模态对比学习

**面对两张相似的锋面图，模型怎样找到能解释冷锋的那一张？**

一段教材文字和一张示意图可以讲解同一个概念，两张画法相似的图却可能描述不同的过程。EduMind 用知识点标注建立跨模态联系。与查询共享知识点的材料都可以成为正例，同章但知识点不同的材料则可作为困难负例。

检索器用 **Qwen3-VL-Embedding-2B** 将教材、插图、课件和视频映射到同一向量空间。LoRA 微调采用多正例 InfoNCE，提高同一查询下所有正例的总概率。这样，规划教学内容时就能围绕同一知识点查找不同形式的材料。

### 02　先修关系约束的教学规划微调

**一节课里，哪些概念必须先讲，哪些可以调换顺序？**

讲解冷锋和暖锋之前，学生需要先理解气团移动和锋的形成。具备这些基础后，两类锋都可以先讲。构建教学示范轨迹时，系统从目标概念沿先修关系向前追溯，排除学生已经掌握的内容，再把检索器实际找到并读取的材料纳入示范。

**Qwen3-VL-2B-Instruct** 通过监督微调（SFT）学习规划、调用工具和组织讲解。交叉熵引导模型学习示范中的具体顺序，先修依赖损失则关注所有合法下一步的总概率。即使示范先讲冷锋，只要暖锋的先修条件也已满足，依赖损失就认可这两种选择。必要内容全部排入计划后，模型才应结束规划。

### 03　独立 Verifier 的原子事实核验训练

**“冷气团推进，迫使暖空气抬升，冷锋每小时移动 40 公里。”这段话能从教材中得到多少支持？**

假设教材只描述了冷锋的形成过程。Verifier 要将讲解拆为三条可以单独核查的陈述，前两条有教材支持，具体速度缺少依据。它把缺证的原句和修改建议交给 Planner，由 Planner 决定补查资料、限定说法或删除数字。

训练时固定请求、讲解和已读证据，冻结第一阶段的检索器和第二阶段的 Planner。基于原始 **Qwen3-VL-2B-Instruct** 初始化独立的 **Verifier LoRA**，每份讲解默认采样 4 份单轮核验报告。每条事实保留草稿原意，并标注 `supported`（支持）、`contradicted`（矛盾）或 `unsupported`（证据不足）。标准事实和标签只供评分使用。

**两项奖励共用一次匹配。** 冻结的 E1 对标准事实和预测事实编码。以余弦相似度为权重，通过匈牙利算法求全局最优一对一匹配。配对时只看文本相似度，核验标签只参与第二项奖励。

<details>
<summary>奖励公式与漏检示例</summary>

记标准事实数为 $m$，预测事实数为 $n$，余弦相似度为 $C_{ij}$，最优配对集合为 $M$。$y_i$ 与 $\hat y_j$ 分别是标准和预测标签。

$$
R_{\mathrm{split}} = \frac{2\sum_{(i,j)\in M} C_{ij}}{m+n}
$$

$$
R_{\mathrm{verify}} = \frac{\sum_{(i,j)\in M} C_{ij}\,\mathbf{1}[y_i=\hat y_j]}{m}
$$

**未匹配的标准事实在分子中贡献 0，在分母中仍计数。** 例如，4 条标准事实中只找出 3 条，相似度为 0.95、0.90、0.85，且标签全部正确。拆解奖励为 $2\times2.70/7\approx0.7714$，核验奖励为 $2.70/4=0.675$。

- 配对数量为 $\min(m,n)$，没有最低相似度阈值，保留负余弦。两边数量相同时，语义较远的事实也可能被配对。
- 多出的预测会增大拆解奖励的分母。重复预测无法重复占用同一条标准事实。标签错误的配对不贡献核验奖励。
- 空标准集会被拒绝。空预测和无效报告两项均记零。

</details>

两项奖励分别进行组内标准化，再按[配置](configs/phase5_verifier.json)融合优势，默认各占 0.5。零方差的奖励项贡献为零，整组优势为零时跳过更新。GRPO 使用原始基座作为参考模型，仅优化 Verifier LoRA。反馈文本没有额外的独立奖励。验证集按两项原始奖励的加权平均值选模，若未超过初始基准，`best_adapter` 为空。

## 系统架构

LangGraph 只注册 Research、Planner 和 Verifier 三个节点。Research 融合 Neo4j 图查询与 FAISS 向量排名，去重后默认读取 3 份新材料。Planner 和 Verifier 在同一基座上切换各自的 LoRA，通过候选稿和审核意见协作，不合并权重。

```mermaid
flowchart LR
    S([教学请求]) --> R["Research<br/>FAISS + Neo4j"]
    R -->|已读证据和计算结果| P["Planner<br/>规划、讲解与修订"]
    P -->|补查或计算| R
    P -->|提交草稿| V["Verifier<br/>规则检查与逐条核验"]
    V -->|继续修订，返回错误和建议| P
    V -->|审核通过| E([交付讲解])
    V -->|概率早停| F([保留未通过草稿和意见])
    classDef retrieval fill:#e1ecfa,stroke:#295ca1,color:#173e73
    classDef planning fill:#d9f1ed,stroke:#047665,color:#075c50
    classDef checking fill:#ebe5fa,stroke:#6952a3,color:#4c387e
    class R retrieval
    class P planning
    class V checking
```

**Planner 按需交稿。** 证据充足时立即提交。否则可一次提出多条 `retrieve` 或 `calculate` 请求，Research 按序执行，默认每批最多 5 项。Planner 每轮最多执行 3 步，最后一步必须提交候选稿，收到审核反馈后重新计数。

**Verifier 按概率决定是否继续。** 在 `verifier-grpo` 模式中，结构、引用和报告格式有效后，以有证据支持的事实数除以报告中的事实总数得到 $p_t$。这是模型自报的支持率。审核轮次 $t$ 从 1 开始，继续概率为

$$
q_t=(1-p_t)^{1+\alpha(t-1)},\qquad \alpha=0.5
$$

每轮抽取 $u_t\sim U[0,1)$。若 $u_t<q_t$，把意见交回 Planner。否则结束，全部有依据记为 `passed`，仍有问题记为 `adaptive_stop`。后者保留未通过的草稿和错误，正式答案留空。比如第 2 轮支持率为 75% 时，继续概率为 12.5%，早停概率为 87.5%。

该规则仅用于推理。每次审核记录轮次、支持率、继续概率和抽样值。审核次数没有硬上限，结构或引用错误、无效报告直接退回。若连续出现这些问题或支持率始终为零，任务可能需要调用方中断。

## 核心代码

| 任务 | 实现 |
|---|---|
| 多模态检索 | [对比学习](scripts/run_reorganized_retrieval.py) · [混合检索](src/edumind/hybrid.py) |
| 教学规划 | [规划微调](scripts/train_planning.py) · [先修关系](src/edumind/planning.py) |
| 事实核验 | [样本构建](scripts/build_verifier_data.py) · [单轮 GRPO](scripts/train_verifier_grpo.py) · [匹配与奖励](src/edumind/verifier_reward.py) · [Adapter 路由](scripts/verifier_policy.py) |
| 智能体推理 | [统一入口](scripts/run_agent.py) · [LangGraph](src/edumind/harness.py) · [事实反馈与早停](src/edumind/verifier.py) |

仓库提供核心代码、配置模板和使用模拟输入的[自动化测试](tests)。数据集、教材标注、模型、索引及训练产物需自行准备。尚未完成新版 Verifier 的真实模型训练和端到端评测。

### 在本地运行

只验证匹配、奖励和 LangGraph 路由时，可以在 Python 3.10+ 环境中使用模拟数据，无需 GPU 或图数据库。

```bash
python -m pip install -e ".[test]"
python -m pytest
```

<details>
<summary>真实模型训练和推理所需的文件</summary>

在支持 BF16 的 CUDA 环境中安装与显卡匹配的 PyTorch、torchvision 以及 `requirements-phase2.txt` 和 `requirements-harness.txt`。请在仓库根目录运行命令，并将 `EDUMIND_STORAGE` 指向自己的数据盘。

将 `configs/` 下的 `*.example.json` 复制为对应的 `*.json`，填写数据目录名、模型快照和文件 SHA-256。构建教学轨迹或导入图谱还需本地的 `configs/knowledge_dependency_seed.json`。可在其中的 `calculations` 字段按教材主题编号提供提示版本、题干、表达式和单位。

[加载程序](scripts/phase4_context.py)会检查数据盘中的模型与资源目录，以及 `experiments/` 下的 `reorganized-retrieval-v1` 检索权重、`phase4-sft/e1_index` 索引和 `phase4-planning-v1/ours` 规划权重。

如果已有标注讲解，可直接使用下方 JSONL 格式。也可以用 [build_verifier_data.py](scripts/build_verifier_data.py) 按主题生成英文模板样本。脚本从资源目录的 `T_<topic>` 小节读取前 850 个字符，校验原文锚点和划分，每个主题组合 6 份草稿。模板标签依赖输入标注，脚本不会判断标注的语义正确性。

- `--seeds` 指向 JSON 数组，每项包含 `id`、`topic`、`split`、`question`、`anchor` 和 `facts`。每条事实提供 `id` 和 `evidence_anchors` 短语列表。
- `--claims` 指向以主题 `id` 为键的 JSON 对象。每项提供 `supported`、`also_supported`、`contradicted`、`unsupported` 四个英文陈述。示例见[样本构建测试](tests/test_verifier.py)。

第三阶段的输入目录需要 `train.jsonl` 与 `validation.jsonl`，每行一个对象。下面的示意行使用虚构的资源 ID。实际样本须引用资源目录中的文本和原始划分，训练集和验证集之间不得共用父文档。

```json
{"id":"example-1","split":"train","request":"解释冷锋的形成","sources":[{"resource_id":"doc-A","text":"冷空气推进，迫使暖空气抬升。"}],"candidate":{"plan":["A"],"lesson":[{"point":"A","explanation":"冷空气推进，暖空气被迫抬升，锋面每小时移动40公里。"}],"citations":["doc-A"]},"gold":[{"text":"冷空气推进。","label":"supported"},{"text":"暖空气被迫抬升。","label":"supported"},{"text":"锋面每小时移动40公里。","label":"unsupported"}]}
```

```bash
data="$EDUMIND_STORAGE/verifier-data"
run="$EDUMIND_STORAGE/experiments/verifier-grpo"
python scripts/train_verifier_grpo.py --storage "$EDUMIND_STORAGE" --data "$data" --output "$run"
```

使用新的输出目录。训练完成后查看 `training.json` 的 `best_adapter`。推理前需配置 `NEO4J_URI` 与 `NEO4J_PASSWORD` 并用[导入脚本](scripts/import_neo4j.py)载入图谱。备课和 Demo 默认使用第二阶段模型，传入核验权重后启用独立 Verifier。可用 `--review-seed` 复现相同请求顺序下的抽样。

```bash
best=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_adapter"] or "")' "$run/training.json")
if [ -n "$best" ]; then
  python scripts/run_agent.py demo --storage "$EDUMIND_STORAGE" --topic "cold fronts" \
    --verifier-adapter "$run/$best" --review-alpha 0.5 --review-seed 42
fi
```

</details>

代码采用 [Apache 2.0 许可证](LICENSE)。
