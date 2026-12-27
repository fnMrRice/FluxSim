# 局部软组织 · 体积 FEM 对照

这是独立实验，不会注册 Blender 面板，也不改变 FluxSim 的原生物理工作流。输入为本地的成年运动人台对照工程 `SoftBody-Sequence-Tuned.blend`。右侧 B 版不使用原来的 Hook 或软体缓存作为形变输入，只读取第 1 帧静止几何、手部轨迹、测点和拓扑。左侧 A 版为原工程的逐帧输出。两侧共享同一套手部动画。

## 回放

打开 `参考模型/Tissue-Study.blend`，旁边的 `FluxSim-Vertices/Tissue-Study/` 需一起保留。A、B 各用一条体表 PC2，两只手各用一条共享 PC2。只看效果无需编译器、插件或 DLL。第 47 帧为捏起，103 为轻拍，184 为外拉，196 开始释放。关掉渲染预览、回到实体着色可看顶点色。

## 实现

- `extract.py` 读取 Blender 求值后的参考几何。 `simulate.py` 依据局部表面拟合出两块弯曲的三维代理，每块 17 × 17 × 6 个节点、7,680 个线性四面体。外层、内部和深层使用不同剪切模量，深面和周边跟随静止躯干。外表面的位移通过固定二次插值权重传回原网格。
- `solid.cpp` 使用无对数的稳定 Neo-Hookean 变体。每个单元用变形梯度 F 和体积比 J = det F，能量密度是 `μ/2 (F:F - 3) - μ (J - 1) + λ/2 (J - 1)²`。由一阶 Piola 应力和静止形函数梯度求节点力，配合集中质量、Green 应变率黏性、速度阻尼和小步半隐式欧拉积分。λ 是体积惩罚系数，不是严格不可压约束。每个子步检查单元是否翻转，发现无效状态则终止。
- 夹持由两个分布式柔性接触区驱动，指间距决定横向挤压，测得的两侧初始深度用于贴合；松开时撤掉牵引，之后由材料自行回弹。掌面用局部运动压板近似。动作时窗、两指端点索引和两处代理的位置针对这个样例；没有求手和软组织的双向摩擦、滑脱与自碰撞，可能出现少量分离或穿插。它不是解剖分割或人体实测的材料模型。体积统计只描述仿真代理，不等于整个人物或可见表皮的体积变化。
- `showcase.py` 生成并排工程，重开后检查所有帧的网格缓存，渲染 PNG 和 MP4。 `check.py` 覆盖应力静止、接触撤除、固定端、输入合法性与本例回归。

## 在 Windows 重算

从 FluxSim 仓库根目录运行，使用 Blender 自带的 NumPy 和本机的 Visual Studio C++ x64 工具链。替换 Blender 路径即可。输入文件是单独提供的本地参考工程，不在 git 中。下列命令仅重建实验输出，不会保存覆盖输入文件。

```powershell
$bl = 'E:\SteamLibrary\steamapps\common\Blender\blender.exe'
$infile = '..\参考模型\SoftBody-Sequence-Tuned.blend'
$bg = @('-b','-t','3','--factory-startup','--offline-mode','--disable-autoexec','--python-exit-code','1')
.\research\tissue\build.cmd
if ($LASTEXITCODE) { throw 'build' }
& $bl @bg $infile -P research/tissue/extract.py -- build/tissue/input.npz
if ($LASTEXITCODE) { throw 'extract' }
& $bl @bg -P research/tissue/simulate.py -- build/tissue/input.npz build/tissue/study.npz
if ($LASTEXITCODE) { throw 'simulate' }
& $bl @bg -P research/tissue/check.py -- build/tissue/study.npz
if ($LASTEXITCODE) { throw 'check' }
& $bl @bg $infile -P research/tissue/showcase.py -- build/tissue/study.npz '..\参考模型' --final
if ($LASTEXITCODE) { throw 'export' }
```

调整 `simulate.py` 参数：`--mu` 剪切刚度基准（Pa），`--bulk` 体积惩罚（Pa），`--width` 夹持区横向标准差（m），`--grip` 单位面积弹簧系数（N/m³），`--drag` 速度衰减率（1/s），`--viscosity` 应变率黏性时间（s），`--steps` 每帧子步数。提高刚度后需相应缩小积分步长。局部区间试算从该段第一帧静止起算，不用于最终对照。

## 方法出处

- [Smith, de Goes & Kim, Stable Neo-Hookean Flesh Simulation (2018)](https://www.tkim.graphics/NEO/StableNeoHookean2018.pdf)：稳定超弹性和近不可压形变。这里没有复现其隐式牛顿求解器或 Hessian 投影。
- [Macklin & Müller, A Constraint-based Formulation of Stable Neo-Hookean Materials (2021)](https://matthias-research.github.io/pages/publications/neohookean.pdf) 和[补充推导](https://mmacklin.com/neohookean_supplemental.pdf)：等容形变与体积项的组合。这里直接从能量求力，不是 XPBD 投影。
- [Disney Research, Efficient Elasticity for Character Skinning with Contact and Collisions](https://studios.disneyresearch.com/2011/08/07/efficient-elasticity-for-character-skinning-with-contact-and-collisions/)：角色体积弹性与软约束的相关工作。本实验用的是局部四面体代理，非原论文的完整角色系统。
