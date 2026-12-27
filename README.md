# FluxSim 2.0 · Blender 原生物理

在 Blender 5.3 的 **3D 视图 → N → FluxSim** 中操作原生布料、软体和碰撞。扩展只配置修改器、播放和点缓存。没有自定义求解循环、外部运行库或计算后端选择。关闭扩展后，Blender 仍能播放和编辑这些模拟。

## 使用

1. 从磁盘安装 `releases/FluxSim-2.0.0.zip`。在物体模式选择源网格，而不是旧版逐帧烘焙的副本。
2. 裙子选择「添加布料」。点击「打开物理属性」，从原生「布料」标题栏右侧选择预设；在固定组指定腰带。已有原生修改器会直接复用。
3. 人物选择「皮肤模拟」使用原生 Soft Body。需要衣物碰撞时，在人体上添加「碰撞体」。新模拟放在末尾的细分、实体化之前；已有的修改器不会重新排序。
4. 从首帧播放。确认效果后设置缓存范围并点击「烘焙当前模拟」。只处理当前物体对应的点缓存；保存工程后可勾选磁盘缓存。调整已烘焙参数前先按需删除该项烘焙，不使用全场清理。

原生 Cloth 不提供按应变动态断裂，本版不模拟撕裂。早期独立求解器、工具及其测试位于 `research/`，不会导入或打进插件包。旧版自定义缓存不自动转换。

## 开发

使用 Python 3.11+ 打包；Blender 负责验证、安装及运行测试。

```powershell
$blender = 'C:\path\to\blender.exe'
python tools/package.py --blender $blender
python tools/verify_release.py $blender releases/FluxSim-2.0.0.zip
```
