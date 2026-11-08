# 方案 A：站立先验重定心（运行说明，交执行线程）

决策线程 2026-10-22 批准做方案 A，定位是“形状”的 v2 候选，不碰 FL/FW 的来源。判据已写死在 `judge.py`。排程：本机 V0–V3、S2 浮点 TOC 导出之后，执行线程用本机 GPU 跑。B、C 不做。

## 1. 它做什么

- 先验是 FIND 隐变量 x = [形状 100, 姿态 100] 的高斯分布。秩 k 和各向同性方差 s² 用 5 折交叉验证似然选，留出脚的能量 E 校准到约 0.5。
- 训练样本是 H6 冻结 FIND 对站立扫描的拟合：宁波 50 例 + UQ fBW。Foot3D Multiview、P01、P02 只打分，不进先验；P03–P06 不进任何输入，脚本见到就拒绝。
- 挂进 MVP 的方式是在 `shapevec`、`posevec` 上注册梯度钩子，每次 `backward()` 后给梯度加 `w · ∂E/∂x`，等价于目标函数加 `w · E`。
  - 冻结的 MVP 代码（`local/mvp`）一行不改，开关全在环境变量里（见 `reconstruction/shape_prior/autoinstall/sitecustomize.py`）。
  - `torch.autograd.grad` 不触发钩子，所以现有的梯度平衡（`--heel-balance` 等）只看数据项。
- 权重用“梯度平衡”给：每个 FIND 模型第一次 backward 时，令先验梯度范数 = β × 数据梯度范数，之后不变。β 只在 Foot3D 上选。
- FOCUS 自带的 `data/find/model.pth` 与 H6 用的 FIND `model_v1/model_best.pth` 已逐个张量比过，37 个张量全同，所以隐变量通用。
- 需要 torch ≥ 2.1（`register_post_accumulate_grad_hook`）。本机 sm120 环境满足。

## 2. 输入与输出位置

| 东西 | 位置 |
|---|---|
| 先验文件 | 云端拟合跑完后放 `/mnt/project-files/亚洲人脚型数据集调研/prior_a/`：`prior_recenter.npz`（主档）、`prior_loading_a0.8.npz`、`prior_uq_only.npz`、`prior_uq_shift.npz`，各带 `.report.json`（含 sha256）。执行线程入数据库 `derived/asian_foot_h6/priors/`。H6 逐例拟合表 `h6_per_scan.json` 同目录 |
| Foot3D 结果 | `derived/c2_foot3d/mvp/prior_a_b<β>/`，结构同 `recommended/`（`meshes/`、`groups/`、`summary.json`）；先验日志放 `prior_log/` |
| P01/P02 结果 | 照现在 V0–V3 的目录习惯，另起档名 `prior_a`；消融档 `prior_a_loading`、`prior_a_uqshift` |
| 形状评测与判定 | `derived/asian_foot_h6/prior_a_eval/`：`f3d_<档>.json`、`p_<档>.json`、`selection.json`、`decision.json`、`sizes.json` |

## 3. 跑之前：单例预检（约 15 分钟）

Foot3D 0035 用推荐档原命令跑两遍：
- 一遍不设环境变量；
- 一遍设 β = 0.1（设法见第 4 节）。

核对四件事：
1. 不设变量时的网格与 `recommended/meshes/0035.obj` 一致（顶点最大差 < 0.01 mm）。不一致说明 MVP 本身有随机性：记下差多少，判定时按配对比较照常进行。
2. 设变量时日志打印 `shape prior attached`。`prior_log/*.json` 里 `models` 的个数等于实际拟合的起点数，`calls` ≈ 2 × 外层轮数 × 1000。
   - 如果 `models` 只有 1 个而起点有 2–3 个，说明 MVP 复用同一个 FIND 对象，平衡权重只在第一个起点上算。这种情况改用固定权重 `FTR_SHAPE_PRIOR_WEIGHT`，取值 = 第一个起点日志里的 `weight`，并告诉我。
3. 先验没进 FOCUS-O 起点：Foot3D 起点是复用 `h2` 的，不受影响。P01/P02 若在同一进程树里重跑 FOCUS-O，就用 `FTR_SHAPE_PRIOR_ONLY_IN` 只放行 MVP 拟合脚本（见第 4 节）。
4. 有 `mvp_constraint_unmet` 或显存异常就停，告诉我。

## 4. 怎么开（只加环境变量，原命令不变）

PowerShell：
```
$env:PYTHONPATH = "<代码根>\project\A4MarkProject\project\reconstruction\shape_prior\autoinstall;" + $env:PYTHONPATH
$env:FTR_SHAPE_PRIOR = "<数据库>\derived\asian_foot_h6\priors\prior_recenter.npz"
$env:FTR_SHAPE_PRIOR_BALANCE = "0.1"
$env:FTR_SHAPE_PRIOR_ONLY_IN = "mvp"
$env:FTR_SHAPE_PRIOR_LOG = "<输出档>\prior_log"
python scripts/mvp_run_foot3d_all.py <推荐档或 V0–V3 选中档的原参数> ...
```

Git Bash：把分号换成冒号，用 `export`。

说明：
- `FTR_SHAPE_PRIOR_ONLY_IN` 只在 `sys.argv[0]` 含这段文字的进程里生效。
- 跑完把这些变量清掉，避免后续任务误带先验。
- 一次一个重任务，走 `run_with_memory_guard.py`。显存与现 MVP 相同，先验只多一次 200×k 的矩阵乘。

## 5. 判定流程（规则写在 `judge.py`，不在 P01/P02 上调任何数）

### 5.1 Foot3D 选 β（13 例，去 0042）

1. 基线形状指标我已在云端算好（推荐档，13/13 成功，对齐后扫描到网格平均距离的中位数 1.659 mm），文件 `/mnt/project-files/亚洲人脚型数据集调研/prior_a/f3d_recommended_shape.json`。若 V0–V3 选中档不是推荐档，先用 `shape_eval.py` 对选中档重算。
2. 跑 β = 0.1。
   - 为省时，只跑推荐档每例的选中起点（与基线同一起点）。若 MVP 驱动支持指定起点就用，不支持就全起点跑。
   - 然后跑形状评测：`python scripts/prior_a/shape_eval.py --foot3d-data <数据库> --tier prior_a_b0.1 --out f3d_b0.1.json`。它自己按 `derived/c2_foot3d/mvp/<档>/meshes/` 和 Foot3D 真值配 13 例，side 取 C2 报告。
3. `python scripts/prior_a/judge.py next --base f3d_recommended_shape.json --tried b0.1=f3d_b0.1.json` 会打印下一个 β：0.3 或 0.03。跑它，同样评测。
4. 两个 β 都过 E1 评测：`python scripts/run_mvp_e1_eval.py --data <数据库> --out <dir> --tiers recommended prior_a_b0.1 prior_a_b<第二个>`。
5. `python scripts/prior_a/judge.py select --base ... --tried b0.1=... b<x>=... --e1 <dir>/e1_results.json --base-tier recommended --out selection.json`，得到 β* 与护栏结论。护栏有两条：
   - Chamfer 均值增量 ≤ 0.3 mm；
   - FL、FW 的 RMSE 增量 ≤ 1 mm。
   两个 β 都不过护栏，方案 A 停，不跑 P01/P02。

### 5.2 P01 + P02 判定（同站位配对，事后、开发集）

1. 用 β* 和 V0–V3 选中档的设置跑 P01、P02 全部可用组，全起点，与正式方法一致。
2. 形状评测：清单每行一个同站位扫描–照片配对。
   - candidate 是该组 MVP 网格（mm）。
   - scan 是同站位扫描的原始 OBJ，`scan_mode` ring（A7 清理，H6 的 people1 走法）；或已清理好的网格，`scan_mode` mesh。
   - side 是 left 或 right。
   - 基线档与先验档各跑一次 `shape_eval.py`。
3. 尺寸：用现有打分流程给两档出逐配对 FL/FW。按下面的最小格式写 `sizes.json`：
   `[{"pair": ..., "FL_true": ..., "FW_true": ..., "base": {"FL": ..., "FW": ...}, "cand": {"FL": ..., "FW": ...}}]`
   - 真值按预案第 3 节的参考值；
   - FL/FW 取该档报告的方法输出；
   - 方法输出若来自 B4、不随先验变，两档相同即可。
4. `python scripts/prior_a/judge.py decide --base p_base.json --cand p_prior.json --sizes sizes.json --selection selection.json --out decision.json`。四条全过才进入第 5 步跑 C5，任何一条不过方案 A 就停，C5 不跑：
   - S1：对齐后扫描到网格平均距离，各配对的中位数要比基线低；
   - S2：趾区（u ≥ 0.8）距离中位数不高于基线 + 0.1 mm；
   - S3：按 5.1，底线逐组通过数不减少，FL、FW 平均 |误差| 不高于基线 + 0.1 mm；
   - S4：Foot3D 护栏过了。
   - 0.1 mm 是“不变差”的容差，决策线程 2026-10-22 已确认，趾区和 FL/FW 平均 |误差| 都按它判。
5. C5（决策线程 2026-10-22 定：放在最后、有条件地跑）：只有 Foot3D 选 β 和 S1–S4 全过才跑。
   - 用 β* 和基线档设置跑 C5 开发组，约 2 小时；
   - 用现有 C5 分析算同脚组内 SD，写 `c5_sd.json`：`{"base": {"FL": .., "FW": ..}, "cand": {"FL": .., "FW": ..}}`；
   - `python scripts/prior_a/judge.py c5 --decision decision.json --sd c5_sd.json --out final.json`。S5：FL、FW 的 SD 都不超过基线的 1.1 倍。
   - S1–S5 全过才采纳为 v2 形状候选（事后、开发集）。`decide` 在 S1–S4 没全过时 `run_c5` 为 false，`c5` 命令会拒绝运行。

### 5.3 消融（只报告，不进判定，排在主档之后，GPU 有空再跑）

- 先在云端做一张不用 GPU 的形状空间消融表（`prior_table.py`）：各先验变体对 P01（以及 P02 的 H6 扫描拟合，若执行线程用 `scripts/h6/h6fit.py` 拟合 P02 扫描后给我）、Foot3D、留一受试者的宁波/UQ 的似然。四个变体：
  - 重定心；
  - 负重形变 α = 0.5 / 0.8 / 1.0；
  - 只用 UQ；
  - UQ + 亚洲均值平移。
- MVP 上的消融：负重形变档（`prior_loading_a0.8.npz`）、亚洲均值平移档（`prior_uq_shift.npz`），各在 P01 + P02 上用 β* 跑一遍。只跑基线选中起点，约 1–1.5 小时一档。
- α 的说明：α = 0.8，按 Xiong 2009 事先写死，未用数据标定（决策线程 2026-10-22 定；不申请非 CC0 的 UQ 重复扫描集）。可公开用的 UQ CC0 数据只有坐姿（mBW）和单脚一倍体重（fBW）两档，没有半体重，定不出半体重的 α。形状空间消融表里 α = 0.5 / 1.0 只作敏感性并列。

## 6. GPU 时间（按 `recommended/convergence.md` 与 v2_girth 的实测重估）

H6 报告里写的“每次 5–10 分钟”低估了。实测每个起点每个外层轮约 65 秒，选中起点平均约 6 轮，每例 2–3 个起点。

| 步骤 | 估计 |
|---|---|
| 单例预检 | 0.3 h |
| Foot3D β = 0.1 与第二个 β，只跑选中起点 | 2 × 约 1.5 h |
| P01 + P02 主档，全起点 | 约 2.5 h |
| 主档合计 | **约 6 h**（Foot3D 若只能全起点，再加约 3 h） |
| 消融两档（可选） | 各约 1–1.5 h |
| C5（只在 Foot3D 选 β 和 S1–S4 全过后跑） | 约 2 h |
