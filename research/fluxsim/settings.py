import bpy
from pathlib import Path
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)

HAS_WARP = Path(__file__).with_name('warp_backend.py').is_file()
WARP_BACKENDS = [
    ('WARP_CUDA', 'Warp CUDA', '使用 NVIDIA Warp 的 CUDA 内核', 10),
    ('WARP_CPU', 'Warp CPU', '使用 NVIDIA Warp 的 CPU 内核', 11),
] if HAS_WARP else []

# Keep dynamic enum lists (including all their strings) alive for Blender RNA.
# IDs are persisted in .blend files, independently of which rows are visible.
SURFACE_ALGORITHMS = [
    ('XPBD', 'XPBD', '用柔顺度和子步内累积的约束乘子控制弹性', 0),
    ('PBD', 'PBD', '直接修正位置，刚度随迭代次数而变化', 1),
    ('VERLET', 'Verlet · 轻量', '位置 Verlet 只投影网格边长，适合绳带和简单低模', 5),
    ('MASS_SPRING', 'Mass-Spring', '线隐式质量弹簧网络，适合弹力布与弹性表面', 6),
    ('PD', 'Projective Dynamics', '局部投影和全局稀疏求解，适合高刚度衣料', 7),
]
SKIN_ALGORITHMS = [
    *SURFACE_ALGORITHMS,
    ('FEM', '体积 FEM', '用四面体弹性体求解封闭网格的内部形变', 2),
    ('XPBD_FEM', 'XPBD + FEM', '结合 XPBD 表面约束与三维体积 FEM', 3),
    ('PBD_FEM', 'PBD + FEM', '结合 PBD 表面约束与三维体积 FEM', 4),
]
FEM_ALGORITHMS = frozenset(('FEM', 'XPBD_FEM', 'PBD_FEM'))
SURFACE_BACKENDS = [
    ('CPU', 'CPU · C++', '本机原生求解，适合中小网格', 0),
    ('CUDA', 'CUDA · 原生', '使用预编译的原生 CUDA 内核', 1),
    ('WGPU', 'WebGPU · wgpu', '通过 WebGPU 计算着色器执行距离约束', 2),
    *WARP_BACKENDS,
]
FEM_BACKENDS = [item for item in SURFACE_BACKENDS if item[0] != 'WGPU']
IMPLICIT_ALGORITHMS = frozenset(('PD', 'MASS_SPRING'))
CPU_BACKENDS = SURFACE_BACKENDS[:1]


def algorithm_items(self, context):
    return SKIN_ALGORITHMS if self.mode == 'SKIN' else SURFACE_ALGORITHMS


def backend_items(self, context):
    if self.algorithm in IMPLICIT_ALGORITHMS:
        return CPU_BACKENDS
    return FEM_BACKENDS if self.algorithm in FEM_ALGORITHMS else SURFACE_BACKENDS


def _algorithm_get(self):
    value = self.get('_algorithm_id', 0)
    if self.mode == 'CLOTH' and value in (2, 3, 4):
        return 1 if value == 4 else 0
    return value


def _algorithm_set(self, value):
    self['_algorithm_id'] = value
    # A new algorithm can exclude an existing backend. Normalize the raw ID
    # before Blender tries to look up a now-hidden enum item.
    self['_backend_id'] = _backend_get(self)


def _backend_get(self):
    value = self.get('_backend_id', 0)
    return value if any(value == i[3] for i in backend_items(self, None)) else 0


def _backend_set(self, value):
    self['_backend_id'] = value

# stretch, shear, bend, pose stiffness (Hz), drag, max travel, gravity, follow rest lengths.
PRESETS = {
    "COTTON": ("棉布",     "CLOTH", .94, .70, .16, 0.,  1.6, 0.,   1., 0.),
    "SILK":   ("丝绸",     "CLOTH", .86, .44, .045,0.,  1.0, 0.,   1., 0.),
    "DENIM":  ("牛仔布",   "CLOTH", .99, .89, .52, 0.,  2.2, 0.,   1., 0.),
    "SOFT":   ("弹性皮肤", "SKIN",  .76, .52, .22, 3.5, 9.0, .10,  1., 1.),
    "TISSUE": ("软组织",   "SKIN",  .64, .39, .12, 3.2, 12., .055, 1., 1.),
    "FIRM":   ("紧致皮肤", "SKIN",  .90, .76, .40, 6.5, 18., .025, 1., 1.),
}


def _set_material(s, p):
    (s.stretch, s.shear, s.bend, s.follow_hz, s.damping,
     s.max_offset, s.gravity_scale, s.pose_rest) = p[2:]


def apply_preset(s, ident):
    p = PRESETS[ident]
    s.mode = p[1]
    _set_material(s, p)


def _change_mode(self, context):
    if self.mode == 'CLOTH':
        self['_algorithm_id'] = _algorithm_get(self)
    _set_material(self, PRESETS["SOFT" if self.mode == 'SKIN' else "COTTON"])


def _collider(self, obj):
    return obj.type in {'MESH', 'EMPTY'} and obj != self.id_data and not obj.get('_flux_preview')


class FLUXSIM_PG_Settings(bpy.types.PropertyGroup):
    mode: EnumProperty(name="模式", items=[
        ('CLOTH', '布料', '默认保持初始裁片长度，按顶点权重连接运动中的骨架'),
        ('SKIN', '皮肤', '默认持续跟随变形后的表面，模拟软组织的惯性和回弹')],
        default='CLOTH', update=_change_mode)
    algorithm: EnumProperty(name="实现算法", items=algorithm_items, default=0,
                            get=_algorithm_get, set=_algorithm_set)
    backend: EnumProperty(name="计算后端", items=backend_items, default=0,
                          get=_backend_get, set=_backend_set)
    resolution: IntProperty(name="体网格分辨率", min=4, max=36, default=12,
                            description="沿最长轴的单元数。修改此值将重新划分内部四面体")
    young: FloatProperty(name="杨氏模量 (Pa)", min=10., max=1.e8, soft_max=150000.,
                         default=20000., description="越大越抗形变，软硬组会调节各单元模量")
    poisson: FloatProperty(name="泊松比", min=.05, max=.48, default=.42, precision=3,
                           description="越接近 0.5 越难压缩")
    density: FloatProperty(name="密度 (kg/m³)", min=1., max=30000., soft_max=2500., default=1000.)
    fem_iterations: IntProperty(name="FEM 迭代", default=5, min=1, max=32)
    cpu_isa: EnumProperty(name="CPU 指令集", items=[
        ('AUTO', '自动检测', '按当前处理器与操作系统支持的指令集分派'),
        ('SCALAR', '标量基准', '用于检查结果和测量加速比'),
        ('SSE2', 'SSE2 · 128 位', '每组处理四条距离约束'),
        ('SSE41', 'SSE4.1 · 128 位', '使用 SSE4.1 向量指令，支持 SSE4.2 的处理器也可选用'),
        ('AVX2', 'AVX2 · 256 位', '每组处理八条距离约束'),
        ('AVX512', 'AVX-512 · 512 位', '每组处理十六条距离约束，设备不支持时回退')],
        default='AUTO', description="适用于原生 CPU 表面约束；预览状态显示实际执行路径")
    substeps: IntProperty(name="子步", default=3, min=1, max=24, soft_max=10,
                          description="每次更新的时间细分；大时间步会自动增加子步")
    iterations: IntProperty(name="约束迭代", default=5, min=1, max=40, soft_max=15)
    verlet_iterations: IntProperty(name="边长迭代", default=2, min=1, max=20, soft_max=8)
    cg_steps: IntProperty(name="共轭梯度步数", default=8, min=1, max=64, soft_max=20)
    pd_iterations: IntProperty(name="投影迭代", default=4, min=1, max=32, soft_max=10)
    axial_damping: FloatProperty(name="轴向阻尼比", default=.2, min=0., max=1.,
                                description="抑制弹簧伸缩速度，独立于整体运动阻尼")
    stretch: FloatProperty(name="抗拉伸", default=.94, min=0, max=1)
    shear: FloatProperty(name="抗剪切", default=.70, min=0, max=1, description="四边面双对角线与多边形内部对角线")
    bend: FloatProperty(name="抗弯曲", default=.16, min=0, max=1, description="跨相邻面的二跳距离约束")
    pin_group: StringProperty(name="固定组", description="权重 1 完全跟随动画，0 保留自由运动，中间值平滑过渡")
    pin_strength: FloatProperty(name="固定强度", default=1., min=0, max=1)
    invert_pin: BoolProperty(name="反转固定组", default=False)
    hardness_group: StringProperty(name="软硬组", description="0 软、1 硬。影响局部刚度、回弹频率和最大距离；与固定组独立")
    soft_scale: FloatProperty(name="软端倍率", default=.5, min=.05, max=1,
                              description="软硬组权重 0 的局部刚度倍率")
    hard_scale: FloatProperty(name="硬端倍率", default=2., min=1., max=10)
    paint_weight: FloatProperty(name="赋值", min=0., max=1., default=1.)
    tear_scope: EnumProperty(name="超限撕裂", items=[
        ('OFF', '关闭', '布料仅变形，保持连通'),
        ('ALL', '全布面', '按局部拉伸方向打开裂口，无需标记'),
        ('MARKED', '仅标记边', '只允许沿编辑模式标记的边撕开')], default='OFF')
    max_strain: FloatProperty(name="最大拉伸率", default=20., min=.1, soft_max=100., max=5000.,
                              subtype='PERCENTAGE', precision=2,
                              description="相对约束原长的允许伸长百分比，20% 表示超过原长的 1.2 倍才撕开")
    tear_delay: FloatProperty(name="超限持续时间 (秒)", default=0., min=0., max=5., soft_max=.1,
                              precision=4, description="连续超出上限多久后撕开，0 表示立即撕开")
    strength_group: StringProperty(name="撕裂强度组", description="权重 0 保持最大拉伸率，1 使用指定倍率")
    strength_scale: FloatProperty(name="满权重阈值倍率", default=.5, min=.01, soft_max=3., max=100.,
                                 description="小于 1 制作弱缝，大于 1 加固；断开后保留原顶点的强度")
    follow_hz: FloatProperty(name="回弹频率 (Hz)", description="对变形后目标的回弹，0 表示仅由固定组牵引",
                             min=0., max=40., soft_max=12., default=0.)
    damping: FloatProperty(name="阻尼 (1/s)", description="速度衰减率，增大可减少振荡",
                           min=0., max=100., soft_max=30., default=1.6)
    max_offset: FloatProperty(name="限位距离", min=0., soft_max=.25, default=0., unit='LENGTH',
                              precision=4, description="相对动画目标的活动半径；0 不限位。软硬组会调节局部半径")
    pose_rest: FloatProperty(name="姿态适配", min=0., max=1., default=0.,
                             description="0 保持初始边长，1 跟随当前动画姿态的边长")
    gravity_scale: FloatProperty(name="重力倍率", min=-5., max=5., soft_min=0., soft_max=2., default=1.)
    use_scene_gravity: BoolProperty(name="使用场景重力", default=True,
                                   description="尊重场景的重力开关和方向；关闭后指定独立重力")
    gravity: FloatVectorProperty(name="重力", default=(0., 0., -9.81), subtype='XYZ', unit='ACCELERATION')
    wind: FloatVectorProperty(name="外加速度", subtype='XYZ', unit='ACCELERATION',
                              description="世界空间中的均匀加速度，例如简单侧风")
    impulse: FloatVectorProperty(name="测试速度", default=(0., 0., 1.25), subtype='XYZ', unit='VELOCITY',
                                 description="点击轻推时施加的一次性速度，不写入烘焙")
    floor_enabled: BoolProperty(name="地面", default=False)
    self_collision: BoolProperty(name="自碰撞", default=False,
                                 description="排除一环邻点，在同一网格内求解顶点与三角面的接触")
    contact_radius: FloatProperty(name="接触半径", min=.00001, soft_max=.025, default=.004,
                                  unit='LENGTH', precision=5, description="两侧接触半径相加得到表面间距")
    contact_mass: FloatProperty(name="相对质量", min=.01, max=1000., soft_max=20., default=1.,
                                description="值越大，接触时越难被推动。固定点始终跟随动画")
    floor_z: FloatProperty(name="地面高度", unit='LENGTH', default=0.)
    collider: PointerProperty(name="碰撞体", type=bpy.types.Object, poll=_collider)
    collision_mode: EnumProperty(name="形状", items=[
        ('SPHERE', '包围球', '用物体的包围球，或空物体的显示尺寸'),
        ('MESH', '网格表面', '按动画后网格的最近面推开；使用封闭、法线朝外的网格')])
    margin: FloatProperty(name="间距", min=0., soft_max=.1, default=.008, unit='LENGTH', precision=4)
    friction: FloatProperty(name="摩擦", default=.35, min=0., max=1.)


class FLUXSIM_PG_Playback(bpy.types.PropertyGroup):
    external_bake: BoolProperty(name="写入外部动作库", default=False,
                                description="将逐帧顶点数据保存到工程旁的 FluxSim-Vertices 目录，主文件使用相对链接")
    compact_skin: BoolProperty(name="精简皮肤缓存", default=True,
                               description="只记录与原件动画有偏差的点；更改骨架动作、拓扑或原件修改器后需重新烘焙")
    settle_frames: IntProperty(name="静置预解算帧数", default=0, min=0, max=240, soft_max=72,
                               description="保持起始姿态，先在重力与碰撞下模拟指定帧数，再记录首帧。不会增加缓存帧数")
    mutual: BoolProperty(name="所选网格互撞", default=False,
                         description="使用「全部所选」同步求解，布料和皮肤相互传递接触反力")
    contact_iterations: IntProperty(name="接触迭代", min=1, max=16, default=3)
    compute: EnumProperty(name="碰撞后端", items=[
        ('AUTO', '自动 · 优先 CUDA', '优先使用原生 CUDA，也支持原生 CPU', 0),
        ('CUDA', 'CUDA · 原生', '使用第一张支持 CUDA 的 NVIDIA 显卡', 1),
        ('CPU', 'CPU · C++', '使用原生 C++ 执行接触内核', 2),
        *WARP_BACKENDS], default='AUTO')
    fps: IntProperty(name="目标帧率", default=60, min=10, max=120)
    sync: BoolProperty(name="跟随时间轴", default=False,
                       description="仅在时间轴前进时解算。回退或跳转过多时重置。关闭则持续实时预览")
    speed: FloatProperty(name="时间倍率", default=1., min=.05, max=2.)
    bake_start: IntProperty(name="起始", default=1, min=-100000, max=100000)
    bake_end: IntProperty(name="结束", default=80, min=-100000, max=100000)
