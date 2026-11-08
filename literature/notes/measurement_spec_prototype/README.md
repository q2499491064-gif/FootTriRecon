# 尺寸算法规格书参考原型（spec-v2.4）

对应 `literature/notes/尺寸算法规格书.md`（v2.1：v2 修订原因见规格第 13 节，v2.1 新增 IG_GB、TH、BH、HPH、接触点投影的围度规则、斜截面平面内坐标，以及在配准后的楦上复用足平面的 `section_on_plane` / `heel_point_height_on`）。v2.2 再改：第二趾回退比例 0.45、按高度定初始朝向、取消趾尖高度上限、剔除残片分量、趾冠轮廓取各趾最前 15 mm、围度分区投地只作对照选项（默认关闭，云端核实其前提不成立）；新增诊断量 BG_allproj。v2.3：天际线改为 9 个窗口取中位数（`_toe2_skyline_multi`）、截面截断参照 max(z_c, 0)、HPH 在带不封闭时置空。v2.4：第二趾第二级改为解剖窗口（`_toe2_window`，M1 外侧 (0.44 ± 0.05)·FW 窗口内最前点），天际线只作诊断，新增 `toe2_split`。学习线程编写，用于验证规格自洽与稳定；执行线程在代码根内正式实现（C3）。只依赖 numpy、scipy，CPU 运行。按用户规则在云端运行，不在本机运行。

**运行状态**：云端已运行 `test_spec_cases.py`（T1 到 T12、v2.1 输出与平面、T9，22 项全部通过，v2.4 原型，2026-10-16）；`run_foot3d.py` 没有在云端运行。本原型不是正式实现，Foot3D 上的所有结果以代码根 `project/A4MarkProject/project/measurement/` 的正式实现与 `scripts/run_c3_eval.py`、测试为准（`project/reports/C3_Foot3D尺寸验证报告.md`）。v2.4 起代码根的 `foot_measure.py` 与本原型逐字节相同。

| 文件 | 作用 |
|---|---|
| `foot_measure.py` | 规格的参考实现：`measure_foot(V_mm, F, footedness, params=None, markers=None, points=None)`；`measurement_points` / `resample_points`（足底接触面高度 + 统一测量点集）；`STABILITY_VARIANTS`（13 组，验收线）与 `CONSTANT_SENSITIVITY`（14 组，只报告） |
| `objio.py` | 简易 OBJ 读取 |
| `test_spec_cases.py` | 规格第 9 节解析用例（长方体、半椭球开/闭、刚体与竖直平移不变、镜像、重采样性质、斜截面 T10、足弓跨越 T11、分区投地对照选项 T12、v2.1 输出与平面） |
| `run_foot3d.py` | 在 Foot3D Multiview 14 例真值扫描与作者发布拟合上运行：定义稳定性、常数敏感性、镜像不变性、第二趾方法计数、各方法尺寸误差 |
| `results_foot3d_v0_before_fixes.json` | 规则修订前（v0）的运行结果，仅供对照 |

## 运行

```bash
python -I test_spec_cases.py
python -I run_foot3d.py <P>
```

`<P>` 目录结构：
```
<P>/foot3d_mv/<sid>/mesh.obj              # Foot3D Multiview 真值扫描（单位 m），sid = 0035…0048
<P>/paper_fits/<METHOD>/<sid>/mesh.obj    # METHOD ∈ COLMAP, FOUND, FOCUS_O, FOCUS_SFM（单位 m）
```
数据来源：Foot3D Multiview 需在 https://github.com/OllieBoyne/Foot3D 填表申请；作者拟合结果见 FOCUS 仓库 README 的 “3D Fits” 下载链接（Google Drive）。

计算量：每个网格先建一次测量点集（间距 ≤ 1 mm），参数变体之间复用；只有改 `resample_h` 的两个常数变体要重建点集。

## 需要检查的结果（规格第 8 节）

1. `test_spec_cases.py` 全部 PASS。
2. 定义稳定性（`STABILITY_VARIANTS`）：FL、FW 变化范围最大值 **≤ 0.3 mm**；BG ≤ 2 mm、IG/IH/HW ≤ 1 mm 为暂定目标。超出的样本逐例看 flags 与 landmarks。
3. 常数敏感性（`CONSTANT_SENSITIVITY`）：只报告；谷深、趾冠凹陷变体使第二趾判定翻转的样本单独列出。
4. 镜像不变性：最大差 < 0.01 mm。
5. 第二趾方法计数（profile / skyline / fallback），真值与各拟合分开列；floor_offset 分布。
6. 各方法相对真值的 FL、FW、BG、IG、IH、HW 误差，以及“FL ≤ 2 mm 且 FW ≤ min(2 mm, 2%)”的样本数。
