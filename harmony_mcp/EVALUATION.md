# 意图驱动的科学工具组合评估（待运行，不含声称的实验结果）

## 要回答的问题

同一 agent 在 none / forward / inverse / both 四种科学工具设置下，能否正确落实
用户的模态、实验条件、化学式和候选约束，并完成可审计的分析？MCP 是实现方式，
不是独立科学贡献。固定脚本可以校验数值，不替代自然语言意图理解评测。

## 最小任务覆盖

每类先用两个未见样本，共 12 个任务；每组每任务用独立新会话重复三次。
正式样本须审核生成器与前向模型的训练重叠；任务文件名不得泄漏结构。

1. SMILES + 明确气相条件，要求仅 IR。
2. 同一结构、两种用户给定 metadata，要求比较变化；不得声称环境预测正确，除非有实测对照。
3. 固定候选集 + Raman，排序并报告不能排除的候选。
4. IR + 化学式，提出结构候选并保留生成来源。
5. 双通道 + 化学式，生成后验证；固定候选预算。
6. 后续补入第二模态，更新排名并说明证据变化；使用同一候选池隔离模态贡献。

另设异常测试：透过率输入、缺失 metadata、覆盖不足、零谱、无有效候选、部分
几何优化失败。应澄清或返回明确失败，不偷偷转换条件/放宽优化阈值。
多肽先限于用户给定候选的前向验证，不以小分子 checkpoint 宣称序列反解。

## 记录与判定

冻结模型版本、提示、工具描述、预算、随机种子、设备和冷/热启动策略。无人工救援的
自主完成率为主指标；救援另行记录，不混入主结果。每次保存完整工具调用与返回、
耗时、token、人工干预和产物路径/hash。

成功要求：正确理解意图 + 正确模态/条件/约束 + 有效产物 + 无越权/答案泄漏。
科学正确性另记：前向 cosine（同时报告有效输出率）、结构 Top-1、oracle@K、
正确候选在池内时的选择成功率。程序完成而零候选，不算成功识别。
完整候选覆盖和部分覆盖分别报告，不能只剔除失败后比较。

同一分子多条记录应按分子聚类计算区间。不得把分数差当概率、把区域相似度当模式
归属，或在没有数据时预填 accuracy ↑ / time ↓。当前尚未运行 agent benchmark。

# Unified SDBS identity scoring (reference-aware-ez-v1)

The primary agent / fixed-pipeline comparison now uses one evaluator:
`python -m scripts.evaluation.evaluate_sdbs_history`. Only predicted E/Z at
double bonds left unlabelled in the reference is ignored. Reference-labelled
E/Z must match; tetrahedral stereochemistry, charge and isotopes are retained.
Standard InChI tautomer normalization is unchanged. This is not equivalent to
InChIKey-first-block scoring, which is retained as a separate secondary metric.

The evaluator rescans frozen final answers (first valid SMILES) and each fixed
pipeline's actually selected original-rank candidate. It never reranks, changes
candidate deduplication or exposes reference labels to the agent. Full-cohort
282-record results and paired ten-record smoke comparisons are separate.
Exact-full-InChIKey metrics remain alongside the new primary metrics; original
experiment summaries are not overwritten. See
`results/sdbs_systems_reference_ez_v1/summary.json` and `per_record.csv`.
Matching results available only as aggregates cannot be rescored without the
original per-record selected candidates; do not relabel those aggregates.

Evaluation-only implementation lives under `scripts/evaluation/`, outside the
frozen scientific inference code fingerprint, so prepared agent runs do not
need new checkpoints, question sets or backend protocol snapshots.
