"""RNA for the FluxSim solver, independent of Blender's SoftBodySettings."""
import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)


def number(name, default, low=0., high=1., description="", **kwargs):
    return FloatProperty(name=name, default=default, min=low, max=high,
                         description=description, options=set(), **kwargs)


# The groups match the columns in Blender's Field Weights panel.
FIELD_GROUPS = (
    (("all", "全部"), ("force", "常力"), ("vortex", "涡流")),
    (("magnetic", "磁力"), ("harmonic", "谐振"), ("charge", "电荷"),
     ("lennardjones", "兰纳琼斯分子力")),
    (("wind", "风力"), ("curve_guide", "曲线引导"), ("texture", "纹理"),
     ("smokeflow", "流体流动")),
    (("turbulence", "紊流"), ("drag", "拖拽"), ("boid", "群体")),
)


PROPERTIES = {
    "collision_collection": PointerProperty(
        name="碰撞集合", type=bpy.types.Collection, options=set(),
        description="使用集合中的网格作为接触表面"),
    "friction": number("介质阻力", 0., high=50., description="环境对运动的阻力，与接触摩擦分开计算"),
    "static_friction": number("静摩擦系数", .7, high=5.,
                              description="切向反力在法向压力的这一倍以内时，接触点尽量随表面移动"),
    "sliding_friction": number("滑动摩擦系数", .45, high=5.,
                               description="开始打滑后的摩擦系数，实际值至多为静摩擦系数"),
    "grasp": FloatProperty(name="抓握", default=0., min=0., max=1., subtype='FACTOR',
                           description="接触时由 0 调高并打关键帧以抓住表面；回到 0 松开"),
    "grasp_radius": number("抓握半径 (m)", .018, .001, .25, precision=4),
    "grasp_stiffness": number("抓握刚度 (N/m³)", 4000000., high=1.e8),
    "mass": number("质量倍率", 1., .01, 100., "相对 FEM 材料密度的质量倍率", soft_max=5.),
    "vertex_group_mass": StringProperty(name="质量顶点组", options=set()),

    "use_goal": BoolProperty(name="目标", options=set(), description="让节点跟随动画姿态"),
    "vertex_group_goal": StringProperty(name="目标顶点组", options=set()),
    "goal_default": number("默认", .7, description="未指定顶点组时的跟随权重"),
    "goal_min": number("最小值", 0., description="跟随权重下限"),
    "goal_max": number("最大值", 1., description="跟随权重上限"),
    "goal_spring": number("硬度", .5, description="节点恢复至目标位置的刚度"),
    "goal_friction": number("阻尼", 0., high=50., description="抑制节点相对目标的振荡"),

    "use_edges": BoolProperty(name="边", options=set(),
                              description="在 FEM 代理表面添加 XPBD 边弹簧"),
    "vertex_group_spring": StringProperty(name="弹性顶点组", options=set()),
    "pull": number("拉", .5, description="拉伸时的弹簧刚度"),
    "push": number("推", .5, description="压缩时的弹簧刚度"),
    "damping": number("阻尼", .5, high=50., description="沿弹簧方向衰减相对速度"),
    "plastic": number("塑性", 0., high=100., subtype='PERCENTAGE',
                      description="解算中逐渐保留边的变形，重新解算时复位"),
    "bend": number("弯曲", 0., high=10., description="通过跨点弹簧抵抗弯曲"),
    "spring_length": number("长度", 100., 1., 200., "相对初始边长的弹簧静止长度",
                            subtype='PERCENTAGE'),
    "use_edge_collision": BoolProperty(name="边", default=True, options=set(),
                                       description="沿代理网格的边增加接触采样"),
    "use_face_collision": BoolProperty(name="面", default=True, options=set(),
                                       description="在代理网格的面内增加接触采样"),
    "aerodynamics_type": EnumProperty(name="类型", default='SIMPLE', options=set(), items=[
        ('SIMPLE', "简单", "空气阻力"),
        ('LIFT_FORCE', "升力", "考虑表面朝向产生的升力")]),
    "aero": number("系数", 0., high=30000., soft_max=10.),
    "use_stiff_quads": BoolProperty(name="硬度", options=set(),
                                    description="在表面四边形的对角线上添加弹簧"),
    "shear": number("切变", 1., description="对角弹簧抵抗剪切变形的刚度"),

    "use_self_collision": BoolProperty(name="自碰撞", options=set(),
                                       description="同一局部区域内的非相邻表面节点互相排斥"),
    "collision_type": EnumProperty(name="解算类型", default='AVERAGE', options=set(), items=[
        ('MANUAL', "手动", "直接指定碰撞球尺寸，单位为米"),
        ('AVERAGE', "平均", "按平均边长计算"),
        ('MINIMAL', "最小", "按最短边长计算"),
        ('MAXIMAL', "最大", "按最长边长计算"),
        ('MINMAX', "最小最大值", "按最短边和最长边的平均长度计算")]),
    "ball_size": number("球尺寸", .49, .0001, 10., "手动模式下以米计，其余模式为边长倍率",
                        precision=4, soft_max=1.),
    "ball_stiff": number("硬度", 1., high=100., description="接触时的排斥刚度"),
    "ball_damp": number("阻尼", .5, description="接触时衰减相对速度"),

    "use_auto_step": BoolProperty(name="自动步长", options=set(),
                                  description="比较不同子步数的结果，按误差调整子步数"),
    "step_min": IntProperty(name="最少子步", default=4, min=1, max=64, options=set()),
    "step_max": IntProperty(name="最多子步", default=32, min=1, max=64, options=set()),
    "error_threshold": number("误差限制 (mm)", .1, .001, 10., "减小允许误差可提高精度"),
    "use_diagnose": BoolProperty(name="显示解算统计", options=set()),
    "use_estimate_matrix": BoolProperty(name="计算变换", options=set(),
                                        description="估计首个模拟区域的刚体变换"),
    "choke": number("阻塞", 0., high=100., subtype='PERCENTAGE',
                    description="衰减碰撞时沿法线的速度"),
    "fuzzy": number("模糊", 0., high=100., description="自动步长下，接触时放宽误差限制"),

    "field_collection": PointerProperty(name="效果器集合", type=bpy.types.Collection,
                                        options=set(), description="仅采样集合中的力场"),
    **{"field_" + key: number(name, 1., -200., 200., soft_min=0., soft_max=1.,
                              description="FluxSim 在表面节点近似采样 Blender 力场")
       for group in FIELD_GROUPS for key, name in group},
}
