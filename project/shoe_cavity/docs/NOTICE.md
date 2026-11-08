# NOTICE：衍生数据与许可

本目录中的下列文件是 Open Run 楦的衍生数据：

- `openrun42_lattice_S21_M32.npz`：Open Run EU42 楦的 21 站 × 32 点截面控制点格；
- `openrun42_gb_lattice_S21_M32.npz`、`openrun42_gb_preshape.json`：同一控制点格经一次平滑 FFD 预整形（跗围 = 跖围 + 3.0 mm、足背高 = 参考足 + 5.0 mm，其余量与款式不变量保持，`scripts/build_gb_base_last.py`）得到的“GB 对齐的基础楦”及其前后数字；
- `figs/openrun_section_fits.png`、`figs/openrun_error_profile.png`、`figs/foot_vs_last_sections.png`、`figs/gb_base_last_sections.png`：含该楦截面或重建误差的图。

**原作**："Open Run" by "Open Footwear" (openfootwear.com)，<https://www.openfootwear.com/files/OpenRun_ver1_size42.zip>。
**许可**：Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)，<https://creativecommons.org/licenses/by-sa/4.0/>。

**改动**：删除 3 处工装特征（腿部销孔、前掌凹点、足跟凹点）并封口；旋转到楦坐标系（x 从跟端后沿指向楦头，绕 z 旋 −3.07°）；拟合成余弦站位的 21 站 × 32 点闭合周期三次 B 样条控制点格。GB 对齐版另加：沿长度 s = 0.2–0.8 的 FFD 控制面上的平滑横向 / 竖向位移（曲面最大位移 9.3 mm、均方根 2.5 mm），底面、跟高、前翘、俯仰角不变。

**授权**：这些衍生数据继续按 CC BY-SA 4.0 授权；转载或公开时需保留署名、注明改动并沿用同一许可。仓库目前为私有，将来公开时按此执行。

原始 STL 不入库：`scripts/fetch_openrun.py` 下载后校验 SHA-256（`3b9451c316cff378b8ba77945eebaca8b10216751df22e8327a8e8d0c0d63645` 为楦文件，`513754b4d4513615cfc8891723ea37066674cd3ebb8c20d2eed6cf507de88337` 为压缩包）。
