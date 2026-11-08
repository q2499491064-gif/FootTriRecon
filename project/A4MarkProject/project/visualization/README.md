# A4Scale-Foot Universal 3D Viewer

Universal 3D Viewer 是独立于重建算法的模型观察入口。它接收 OBJ、PLY、GLB 或 STL，统一使用 Open3D 读取；OBJ、PLY、STL 会在原文件旁生成同名 GLB，然后由本地 Three.js 页面加载。

## 快速使用

从项目根目录执行：

```powershell
D:\Miniconda\envs\a4scale-foot\python.exe scripts/view_3d_model.py path\to\model.obj
```

也可以传入已有 GLB：

```powershell
D:\Miniconda\envs\a4scale-foot\python.exe scripts/view_3d_model.py path\to\model.glb
```

目录模式会查找已约定的输出文件：

```powershell
D:\Miniconda\envs\a4scale-foot\python.exe scripts/view_3d_model.py outputs\find_demo
D:\Miniconda\envs\a4scale-foot\python.exe scripts/view_3d_model.py outputs\find_foot3d
```

`find_demo` 优先选择 `output_mesh.obj`，`find_foot3d` 优先选择 `fitted.obj`。通用目录依次查找 `annotated_model`、`scaled_model`、`reconstruction`、`fitted` 和 `output_mesh`，格式优先级为 GLB、OBJ、PLY、STL。

默认地址是 `http://127.0.0.1:8000/`。端口占用时可指定其他端口：

```powershell
D:\Miniconda\envs\a4scale-foot\python.exe scripts/view_3d_model.py model.obj --port 8765
```

使用 `--no-browser` 可以只启动服务而不自动打开浏览器。按 Ctrl+C 结束服务。

## 直接打开页面

双击 `visualization/viewer/index.html`，再点击“打开 GLB”选择本地文件。直接打开模式不执行格式转换，因此 OBJ、PLY 和 STL 应先通过统一命令或转换接口生成 GLB。

## 交互

- 鼠标左键拖动：旋转。
- 鼠标滚轮：缩放。
- 鼠标右键拖动：平移。
- 表面：标准不透明材质。
- 网格：三角线框。
- 半透明：双面半透明材质。
- 重置视角：重新居中并完整取景。

侧栏显示文件名、格式、顶点数、面数和 X/Y/Z 轴对齐包围盒尺寸。尺寸保持模型原单位。

## Python 接口

```python
from visualization.converters.mesh_loader import load_mesh
from visualization.converters.obj_to_glb import convert_to_glb
from visualization.utils.mesh_info import get_mesh_info
from visualization.utils.validator import discover_model_path

source = discover_model_path("outputs/find_foot3d")
mesh = load_mesh(source)
glb_path = convert_to_glb(source)
info = get_mesh_info(load_mesh(glb_path), glb_path)
```

`load_mesh` 返回 `open3d.geometry.TriangleMesh`。不存在的文件抛出 `FileNotFoundError`；不支持的格式、损坏或空拓扑抛出 `ValueError`；转换写入或回读失败抛出 `RuntimeError`。OBJ 支持顶点色、逐角点 UV、顶点对齐法向和单一 MTL `Kd` 基础材质；多材质、纹理/透明材质和需要拆分顶点的逐角点法向会明确报错。

## 配置与扩展

配置文件位于 `visualization/configs/viewer_config.yaml`：

```yaml
show_landmarks: false
show_measurements: false
show_wireframe: false
```

页面公开以下扩展接口：

```javascript
window.Universal3DViewer.setLandmarks([
  { position: [0.02, 0.01, 0.03], color: 0xff765f, radius: 0.003 }
]);

window.Universal3DViewer.setMeasurements([
  { start: [0, 0, 0], end: [0.2, 0, 0], color: 0xffd76a }
]);

window.Universal3DViewer.setLayerVisibility("landmarks", true);
window.Universal3DViewer.setLayerVisibility("measurements", true);
```

Landmark 与 measurement 图层和模型各自独立管理，但共享同一个居中坐标根节点。注入坐标使用模型原始坐标系；更换模型会清除旧标注。增加足弓点、拇趾点或足跟中心时不需要改动加载器、相机或显示模式。

本地服务仅允许绑定 `127.0.0.1` 或 `localhost`；CLI 会自动生成短期会话令牌并把它放入打开的 Viewer URL，用于保护模型和配置端点。

## 固定四视角工具

原有 `scripts/visualize_mesh.py` 保留，用于生成 front、side、top、perspective 四张可复现实验 PNG。它现在复用统一 loader，也可直接渲染 PLY、GLB 和 STL；FIND 目录成对渲染与 OBJ 原始记录计数保持不变。
