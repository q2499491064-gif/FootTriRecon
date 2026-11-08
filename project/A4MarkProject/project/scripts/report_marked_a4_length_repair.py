"""Create the measured-model report and figures; never accepts foot GT."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
import trimesh

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reconstruction.marked_a4.contour_evidence import extract_external_contour,extract_external_contour_legacy,project_mm,projected_a4_region
from reconstruction.partial_a4.geometry import initialize_plantar_plane
from reconstruction.partial_a4.optimizer import _contact_envelope_heights_mm


def link(label,path):return f'[{label}]({Path(path).resolve().as_posix()})'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);args=p.parse_args()
    run=args.run_dir.resolve();out=run/'report';out.mkdir(exist_ok=True)
    selected=run/'length_surface_repair_v2';record=json.loads((selected/'result.json').read_text())
    closure=json.loads((run/'repair_frozen.json').read_text())
    qc=json.loads((run/'comparison/comparison.json').read_text())
    new=qc['candidates']['length_surface_repair_v2'];old=qc['candidates']['delivery/final']
    source=ROOT/'outputs/marka4_20261010/delivery';frozen=json.loads((source/'prediction_frozen.json').read_text())
    if not all(sha(source/name)==value for name,value in frozen['frozen_output_sha256'].items()):raise ValueError('Old frozen outputs changed')
    if not all(sha(run/name)==value for name,value in closure['output_sha256'].items()):raise ValueError('Repair frozen outputs changed')
    camrecord=json.loads((selected/'camera_estimate.json').read_text());cams=camrecord['views']
    mesh=trimesh.load(selected/'candidate_mm.obj',force='mesh',process=False)
    original=trimesh.load(source/'final/candidate_mm.obj',force='mesh',process=False)
    length=new['planar_length_mm'];width=new['planar_width_mm']
    delta_length=length-old['planar_length_mm'];delta_width=width-old['planar_width_mm']
    fig,ax=plt.subplots(figsize=(6.5,9))
    for obj,color,label in [(original,'#999999','Original frozen model'),(mesh,'#2467a3','Repair candidate')]:
        xy=np.asarray(obj.vertices)[:,:2];h=ConvexHull(xy);polygon=xy[h.vertices]
        ax.fill(polygon[:,0],polygon[:,1],color=color,alpha=.12,label=label)
        ax.plot(*np.vstack([polygon,polygon[0]]).T,color=color,lw=1.5)
    rectangle=np.array(record['model_measurements']['minimum_area_rectangle_xy_mm'])
    long=(rectangle[1]-rectangle[0])/length;wide=(rectangle[2]-rectangle[1])/width
    a=rectangle[0]-wide*9;b=rectangle[1]-wide*9
    ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'<->','color':'#b83025'})
    ax.text(-83,0,f'Length\n{length:.2f} mm',color='#b83025',ha='center')
    a=rectangle[1]+long*10;b=rectangle[2]+long*10
    ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'<->','color':'#b83025'})
    ax.text((a[0]+b[0])/2,-145,f'Width {width:.2f} mm',ha='center',color='#b83025')
    ax.set(xlim=(-102,100),ylim=(-160,145),xlabel='A4 world X (mm)',ylabel='A4 world Y (mm)',
        title='Candidate mesh projected onto A4 plane\nModel dimensions; anatomical accuracy unverified')
    ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(loc='upper right',fontsize=8)
    fig.tight_layout();fig.savefig(out/'model_dimensions.png',dpi=170);plt.close(fig)
    combined=[];edge_counts={}
    for view,camera in cams.items():
        pred=run/'delivery/base/predictor/prediction'/view
        rgb=cv2.imread(str(pred/'rgb.png'));mask=cv2.imread(str(pred/'mask.png'),0)>0
        e=extract_external_contour(rgb[:,:,::-1],mask,projected_a4_region(camera));legacy=extract_external_contour_legacy(rgb[:,:,::-1],mask)
        edge_counts[view]=dict(original_used=int(legacy['accepted'].sum()),current_used=len(e['points_px']),all_mask_points=len(e['accepted']),
            profile_method=e['profile_method'],paper_palette_colors=e['palette_color_count'])
        vis=rgb.copy()
        for obj,color in [(original,(0,0,240)),(trimesh.load(selected/'view_meshes'/(view+'_mm.obj'),force='mesh',process=False),(240,210,0))]:
            uv,depth=project_mm(np.asarray(obj.vertices),camera);raster=np.zeros((640,480),np.uint8)
            for face in obj.faces[np.all(depth[obj.faces]>0,axis=1)]:cv2.fillConvexPoly(raster,np.rint(uv[face]).astype(np.int32),1)
            contours,_=cv2.findContours(raster,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(vis,contours,-1,color,1)
        for point in e['points_px']:cv2.circle(vis,tuple(np.rint(point).astype(int)),1,(0,220,0),-1)
        cv2.putText(vis,view,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
        combined.append(vis)
        if view=='lateral':
            panels=[]
            for name,edge in [('old threshold',legacy),('chroma + paper palette',e)]:
                image=rgb.copy();pts=edge.get('refined_contour_px',edge['original_contour_px'])
                for point,ok in zip(pts,edge['accepted']):cv2.circle(image,tuple(np.rint(point).astype(int)),1,(0,220,0) if ok else (0,0,255),-1)
                cv2.putText(image,name,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),2);panels.append(image)
            cv2.imwrite(str(out/'lateral_boundary_repair.png'),np.hstack(panels))
    cv2.imwrite(str(out/'old_new_rgb_overlay.png'),np.hstack(combined))
    (out/'edge_evidence_summary.json').write_text(json.dumps(edge_counts,indent=2),encoding='utf-8')
    initpath=run/'length_surface_lossless_start';init=json.loads((initpath/'result.json').read_text())
    initmesh=trimesh.load(initpath/'candidate_mm.obj',force='mesh',process=False)
    sole=np.load((Path(__file__).resolve().parents[1] / 'third_party/FOCUS/FOCUS-runtime/data/find/templ_sole_faces.npy'))
    init_contact={}
    for view in cams:
        obj=trimesh.load(initpath/'view_meshes'/(view+'_mm.obj'),force='mesh',process=False)
        plane=initialize_plantar_plane(obj.vertices,np.unique(obj.faces[sole]))
        heights=_contact_envelope_heights_mm(obj.vertices,plane,np.zeros(3),np.array([0,0,1]),1.)
        init_contact[view]=float(np.sqrt(np.mean(heights**2)))
    init_data=dict(dimensions=init['model_measurements'],final_losses=init['history'][-1]['losses'],
        paper_contact_rms_by_view_mm=init_contact,role='initialization and registration basis ablation; not a statistical confidence interval')
    (out/'initialization_ablation.json').write_text(json.dumps(init_data,indent=2),encoding='utf-8')
    measurements=dict(role='MODEL_DIMENSIONS_ONLY',length_mm=length,width_mm=width,unit='mm',
        definition='complete mesh projected onto recovered A4 plane, minimum area rectangle',
        secondary_estimated_sole_plane_length_mm=new['sole_plane_length_mm'],secondary_estimated_sole_plane_width_mm=new['sole_plane_width_mm'],
        actual_anatomical_dimensions=None,accuracy='UNVERIFIED',formal_measurements='DISABLED',
        original_length_failed_by_user_feedback=True,actual_length_error_mm=None,
        foot_reference_dimensions_used=False,repair_case_selected_after_qualitative_user_feedback=True,
        independent_accuracy_validation=False,mesh_sha256=sha(selected/'candidate_mm.obj'))
    (out/'current_model_measurements.json').write_text(json.dumps(measurements,indent=2),encoding='utf-8')
    rows='\n'.join(f"| {v} | {old['views'][v]['reserved_boundary_median_px']:.2f} | {new['views'][v]['reserved_boundary_median_px']:.2f} | {new['views'][v]['reserved_boundary_p95_px']:.2f} | {new['views'][v]['contact_rms_mm']:.3f} |" for v in cams)
    counts='\n'.join(f"| {v} | {e['original_used']} | {e['current_used']} | {e['all_mask_points']} |" for v,e in edge_counts.items())
    baseline=qc['candidates']['delivery/base'];floatbase=qc['candidates']['length_float_baseline']
    intrinsic=camrecord['source_K'];unc=qc['uncertainty_serialization']
    uri=lambda name:link(name,out/name)
    text=f'''# marka4-1 足长失败复核与修复报告（2026-10-11）

本轮主任务是查明偏短成因。用户保留独立实测足长，只反馈旧足长严重偏短、旧足宽误差在 2 mm 内。本次未读取、猜测或使用任何实测足部尺寸拟合。

## 1. 当前结果与验收结论

| 项目 | 足长 | 足宽 | 含义 |
|---|---:|---:|---|
| 原冻结模型 | {old['planar_length_mm']:.2f} mm | {old['planar_width_mm']:.2f} mm | 用户已指出足长不能验收 |
| 本轮完整重跑候选 | **{length:.2f} mm** | **{width:.2f} mm** | 与原模型使用相同 A4 投影最小外接矩形定义 |
| 变化 | {delta_length:+.2f} mm | {delta_width:+.2f} mm | 由图像拟合得到，未按目标长度缩放 |

补充：在模型估计的下部足底支持平面中，尺寸为 {new['sole_plane_length_mm']:.2f} × {new['sole_plane_width_mm']:.2f} mm；该平面由网格估计，不能当作独立测得的解剖平面。主报告保留与旧结果一致的 A4 平面定义，避免以换定义制造改善。两位小数是数值显示精度。

完整链已运行结束；模型为一个封闭、外向网格，所有视图无穿纸。**真实足长误差仍 UNKNOWN；毫米级准确度尚未验收通过。** 最终总状态是 `NOT_ACCEPTED_FOR_MILLIMETRE_ACCURACY`，正式足部测量保持 `DISABLED`。本例是反馈驱动的修复案例，不能用作独立泛化验证。确认的代码/证据缺陷已修复，但尚不能唯一量化严重偏短的全部真实误差来源。

{link('当前测量数据',out/'current_model_measurements.json')} · {link('毫米 OBJ',selected/'candidate_mm.obj')} · {link('毫米 STL',selected/'candidate_mm.stl')} · {link('米制 GLB',selected/'candidate_metres.glb')}

![候选模型尺寸]({(out/'model_dimensions.png').as_posix()})

## 2. 确认的错误与因果边界

**A. 不确定性 PNG 保存发生整数回绕。** 官方预测将标准差除以 0.05 后乘 255，再直接转 uint8，未保留超出显示范围的值。top/medial/lateral 前景分量中，分别有 {unc['top']['overflow_component_fraction']*100:.2f}% / {unc['medial']['overflow_component_fraction']*100:.2f}% / {unc['lateral']['overflow_component_fraction']*100:.2f}% 超过显示上限；部分低可信预测会被读成小标准差。新入口保存原始 float32 张量，TOC 标准差直接由 `exp(0.5 × log_var)` 计算，并用实际预测的法线浓度，PNG 仅用于可视化。

无损官方输入对照（同时消除了 TOC 量化和不确定性回绕）将官方基线足长从 {baseline['planar_length_mm']:.3f} 改为 {floatbase['planar_length_mm']:.3f} mm，差 {floatbase['planar_length_mm']-baseline['planar_length_mm']:.3f} mm；基线仍穿纸约 16.3 mm。因此不能把严重偏短全部归咎于回绕。此对照不是只改一个字段的单因素实验。

**B. 原精修缺少可信外边缘和端点纠偏。** 逐行核验：原最终精修使用量化 TOC 的对应点和纸面接触，没有外轮廓或法线损失，也未使用 TOC 不确定性。顶视 mask 在小腿内部截断，后跟又被腿部遮挡；完整 mesh 与该 mask 的整体 IoU 不能验证后跟—最长趾跨度。原最终损失并未直接将截断边界拟合成足跟；截断影响的是观测覆盖、QC 以及被否决的完整轮廓外壳对照。

**C. 本轮也修复了边界筛选自身的问题。** 初版线性 Lab 对比度 Otsu 在外侧图只保留 146/758 点，删除大部分较弱后跟边缘；强亮度梯度还可能选到纸上投影。改为沿法线的局部色度变点，结合实际可见 A4 纸的色度样本；阴影色模态保留在经验调色板中。合成回归验证了内部皮肤截断、弱边缘、mask 缩进、灰色投影及多色阴影。实际图逐视图复核如下。绿色是算法支持并使用的边缘，仍属于图像估计。

| 视图 | 初版使用点 | 当前使用点 | 原 mask 边界点 |
|---|---:|---:|---:|
{counts}

![外侧边界筛选修复]({(out/'lateral_boundary_repair.png').as_posix()})

**D. 同相机设置不足以授权固定共同足姿态。** 相机内参共享由用户确认支持；原模型同时固定了足部相对纸面的姿态。新模型保持实测相机不变，估计每视图足部刚体姿态，共享足部形状。这个变化改善图像拟合，但仍不能把拟合出的移动量当作已证实的真实脚移动：网络对应偏差和形状误差也可造成类似残差。

**E. 原验收与报告字段不足。** 原整体 IoU 阈值 0.55 只支持粗几何检查，不能证明毫米级足长。旧最终 JSON 继承了上一接触阶段的 min-z/拟合字段；当前入口从本阶段几何生成独立记录，复核实际导出网格，保留旧冻结结果不覆盖。没有放宽任何原物理验收阈值。

## 3. 已排查的误差点

- 三原图和旧冻结输出哈希未变，未发现输入混用。重跑使用 D:/A4Mark-Foot 当前源码；图片位于 D:/A4Scale-Foot/datasets/MarkA4photos/marka4-1。旧 Codex 工作树不是本次运行源码。
- 原相机坐标到去畸变、旋转、FOCUS 缩放/留边的投影关系通过数值回归。毫米导出乘 297、GLB 转米乘 0.001，逆变换最大误差 {new['glb_roundtrip_max_mm']:.8f} mm。该结果只证明单位保持。
- 非拟合用纸边在原图中的检查，偏移中位数 top/medial/lateral 为 0.35/0.25/0.20 mm，P95 绝对偏移为 1.55/1.975/2.54 mm。未发现大幅整体 A4 缩放错误的证据；这不是离纸面的三维精度证明，也未彻底排除镜头/纸面系统偏差。
- 旧模型 A4 投影足长 222.14 mm、估计足底平面投影 221.46 mm；仅这个平面选择不能解释严重偏短。用户实测的具体端点与测量定义仍未知，尚未验证与模型量的一致性。
- 保留旧 shape/注册而将旧 FIND pose latent 清零，足长仅从 222.14 变为 222.34 mm。此对照不等于证明真实脚没有弯曲，也不涉及跨视图刚体姿态。
- 封盖/颈部组邻接的当前轮廓匹配占比约 top 0、medial 0、lateral 0.31%；未发现当前拟合大规模用封盖替代后跟的证据。
- 提高真实 RGB 特征分辨率后，互相匹配的 SIFT 数仍只有 top–medial 1、top–lateral 3、medial–lateral 0；描述符匹配未经材料点验证。这不足以建立独立足部 SfM 对照，不能据此宣布拍摄失败。

{link('纸边检查',ROOT/'outputs/marka4_20261010/length_audit_v1/independent_paper_edge_check.json')} · {link('足底平面定义检查',ROOT/'outputs/marka4_20261010/length_audit_v1/plantar_plane_definition_audit.json')} · {link('颈部邻接检查',ROOT/'outputs/marka4_20261011_length_repair_v4/cap_association_audit.json')}

## 4. 方法与参数来源

物理输入：A4 210×297 mm；四中心 TL(29.5,30)、TR(181,30)、BL(29.5,267)、BR(181,267) mm；diamond 33 mm，棋盘格 11 mm。TR 的 y=30 以用户澄清为准。未知 ArUco 黑框尺寸不用作尺度约束，未猜传感器尺寸或足部尺寸。实测公差、纸面变形、真实手机 K、真实解剖端点/帧间脚移动仍未测定。

相机 fx/fy/cx/cy/k1/k2 来自三姿态棋盘角点联合拟合与留出角点模型比较。选择 radial2，原始 K 的 fx={intrinsic[0][0]:.6f}、fy={intrinsic[1][1]:.6f}、cx={intrinsic[0][2]:.6f}、cy={intrinsic[1][2]:.6f} px；这些是估计值。零 skew、未启用的切向/更高阶项是模型限制。FOCUS 的居中主点来自有记录的虚拟图像重映射。EXIF 没有用于臆造传感器或裁剪系数。

最终拟合固定相机、板和网络权重，优化 FIND shape/pose latent、注册与逐视图刚体姿态。TOC 标准差由原始预测计算，投影协方差由模型/投影 Jacobian 传播，保留相关项。法线从官方 ours 格式转换到 OpenCV 相机系；方向与协方差转换有单元回归。最低点贴纸是几何约束，未把每个足弓/脚趾都压平。全网格/所有视图在导出后重新检查。

数值配置：seed 20261010、Adam lr 0.001、24×50 步、每视图 TOC 500 个/法线最多 800 个；轮廓 Huber 3 px，色度搜索 ±12 px，纸色调色板匹配半径 3 Lab 码值，色度选择下限 2 码值、背景 a 通道中性带 3 倍稳健 sigma；协方差加入 1 px² 数值定位底限，法线角不确定性下限 0.02 rad。它们是算法配置，均不属于已实测物理参数。垂直平移作为接触后的冗余规范固定，实际抬升量由当前网格最低高度计算。这些配置的全面真实误差敏感性未完成。

方法依据是现有 FOCUS 对应点路线加上不确定性法线/轮廓约束：[FOCUS，3DV 2025，作者项目](https://www.ollieboyne.com/FOCUS/)；[FOUND，WACV 2024，作者项目](https://www.ollieboyne.com/FOUND/)。本次为项目自有适配，没有声称复现整套 FOUND。标定方法与 2020–2026 文献比较见 {link('方法研究报告',ROOT/'docs/MARKED_A4_METHOD_REVIEW_20261010.md')}；关于标定偏差/不确定性的边界参考 [Hagemann 等，2021](https://arxiv.org/abs/2107.13484)。

## 5. 结果复核及未解决阻塞

下面对旧、新模型使用完全相同的当前 RGB 支持边缘，按空间块留出。距离由实际导出网格重新栅格化计算。留出点属于内部图像诊断，不是独立解剖真值。

| 视图 | 旧边界中位数 px | 新边界中位数 px | 新边界 P95 px | 新纸面接触 RMS mm |
|---|---:|---:|---:|---:|
{rows}

![旧新模型叠图]({(out/'old_new_rgb_overlay.png').as_posix()})

叠图：红为旧模型，青为新模型，绿为当前 RGB 支持边缘。新整体 IoU 约 0.648/0.738/0.686，但截断 mask 与完整模型不等价，不能直接拿 IoU 判断足长准确。

初始化/注册基底对照：从无损官方基线直接开始，得到 {init['model_measurements']['foot_length_mm']:.2f} × {init['model_measurements']['foot_width_mm']:.2f} mm；主候选为 {length:.2f} × {width:.2f} mm，足长差 {abs(length-init['model_measurements']['foot_length_mm']):.2f} mm。两者相机与图像约束相同，但初始 latent 和固定注册基底不同，不能把差异严格拆成纯初始化因素。对照三视图纸面接触 RMS 为 {' / '.join(f'{init_contact[v]:.3f}' for v in cams)} mm，通过原 4 mm 检查。主候选末步总图像损失 {sum(record['history'][-1]['losses'].values()):.3f}，对照 {sum(init['history'][-1]['losses'].values()):.3f}；没有按足长大小选结果。损失是带自适应协方差的稳健拟合目标，不是完整统计似然或解剖误差。此差异不是置信区间或实际误差。

此前拉伸到约 248.57、256.31 mm 的候选均未通过既有 4 mm 纸面接触检查，已拒绝。约 233.37 mm 的相似注册候选使用的是初版边界筛选，内侧留出边界中位数残差约 5.46 px；该消融不能与当前目标作严格同条件排名，未以长度更大为理由选用。

**主要剩余阻塞是足部形状/姿态/对应点及端点可验证性。** 内侧图仍有约 {new['views']['medial']['reserved_boundary_p95_px']:.2f} px 的边界 P95 残差，网络 TOC 和法线也不是实际材料点/表面真值；不同初始注册仍给出不同尺寸。边缘输出中的“不使用内部截断”记录表示没有把完整 mask 截断作为硬轮廓，不表示局部色度筛选误检率为零；叠图中少量腿部内部候选仍须核验。后跟顶视受遮挡，足底有不可见区域，逐视图非刚性尚未独立确定。相机/印刷板系统误差仍未完全排除。不能从这些三图拟合数字推导真实足长误差 ≤1 或 ≤2 mm，也未证明全局最优。

下一验收节点应验证后跟/最长趾的可见轮廓和独立材料对应、区分姿态与非刚性/预测偏差，并评估相机与印刷板系统误差。当前继续保持正式尺寸关闭；不通过缩放、放宽阈值或填补未知值制造 PASS。

## 6. 执行与复现

最终新目录：{run.as_posix()}。外层初始化、无损预测、无损基线、表面拟合、只读比较、渲染 6 阶段 exit=0；内层 7 阶段 exit=0。FOCUS/FIND 网络权重未训练，官方源码未修改。

```powershell
& 'D:/Miniconda/envs/a4scale-focus/python.exe' -u scripts/run_marked_a4_length_repair.py --input-dir 'D:/A4Scale-Foot/datasets/MarkA4photos/marka4-1' --output-dir outputs/marka4_length_repair_fresh --capture-confirmed
& 'D:/Miniconda/envs/a4scale-focus/python.exe' -m pytest tests/test_marked_a4.py tests/test_marked_a4_contours.py tests/test_marked_a4_float_evidence.py tests/test_marked_a4_surface_evidence.py -q --basetemp outputs/pytest_length_repair_unique
```

实际验证：**27 passed / 0 failed**；关键新增行为先经历红灯，再实现并通过。所涉 Python 编译检查通过；已有 Git diff 空白检查通过，新文件另查行尾空白。未执行已被先前用户清理的全仓测试，也不收集 upstream 测试。固定迭代完成不等于收敛/全局最优证明。

{link('阶段命令与退出码',run/'stages.json')} · {link('模型生成冻结清单',run/'repair_frozen.json')} · {uri('final_review_frozen.json')} · {link('只读几何与图像比较',run/'comparison/comparison.json')} · {uri('initialization_ablation.json')}

模型 OBJ SHA256：`{sha(selected/'candidate_mm.obj')}`。
旧冻结 32 个输出和原始三照片已核验未变。模型生成后再冻结，未与任何数字足部真值比较。本例已依据用户定性失败反馈做修复，独立准确度验证仍为 NO。

## 7. 本轮项目文件与审查节点

新增/修改的项目自有功能：{link('边缘证据',ROOT/'reconstruction/marked_a4/contour_evidence.py')}、{link('无损预测证据',ROOT/'reconstruction/marked_a4/prediction_evidence.py')}、{link('法线/协方差转换',ROOT/'reconstruction/marked_a4/surface_evidence.py')}。

入口与诊断：predict_marked_a4_float.py、run_marked_a4_float_baseline.py、refit_marked_a4_contours.py、refit_marked_a4_surface.py、check_marked_a4_raw_features.py、audit_marked_a4_length.py、run_marked_a4_length_repair.py、report_marked_a4_length_repair.py。回归：test_marked_a4_contours.py、test_marked_a4_float_evidence.py、test_marked_a4_surface_evidence.py；原 13 项标定测试保留。

执行仓库 D:/A4Mark-Foot，分支 feature/a4-scale-reconstruction，基点 e069b2b。原有用户改动和原结果未覆盖，未提交或推送。建议提交说明：`fix(marked-a4): preserve float evidence and repair visible contour fitting`。
'''
    doc=ROOT/'docs/MARKA4_1_LENGTH_AUDIT_AND_REPAIR_20261011.md'
    doc.write_text(text,encoding='utf-8');(out/doc.name).write_text(text,encoding='utf-8')
    print('REPORT',doc);print('MODEL_DIMENSIONS_MM',length,width)


if __name__=='__main__':main()
