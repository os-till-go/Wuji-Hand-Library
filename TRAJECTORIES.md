# 连续抓取示教与离线校验

六段录像共 2,530 个采样点。阶段边界来自实测关节、顶视和腕部画面复核。手部 20 维实测角、20 维历史绝对指令、同侧 7 维臂角和 7 维历史绝对关节目标均逐帧与 Parquet 核对。法兰位姿由实测臂角计算。保留调整动作与等待时间，未合成中间手形。

## 查询

```python
from hand_pose_library.recordings import GraspLibrary

library = GraspLibrary()
sample = library.sample("right", "right_01", "close", 0.50)
print(sample["frame"], sample["state"], sample["collisions"])
release = library.sample("right", "right_01", "release", 0.50)
```

这是历史记录查询。允许查看有警告的历史帧，`hardware_enabled` 始终为假。整段检查结果在 `library.entries[side, name]`。旧版 `get_pose` 仍只返回限位内的单帧数据。

| 右手 01 | 0% | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|---:|
| 闭合原帧 | 1685 | 1704 | 1719 | 1729 | 1745 |
| 释放原帧 | 1830 | 1842 | 1851 | 1856 | 1870 |

第 1787 帧是稳定握持参考。两段分别按实测 20 维向量相邻帧的欧氏距离累计归一化。相同进度合并查询，100% 取最后一帧，近零运动量拒绝建表。进度仅供定位，不代表抓力、接触或成功率。原始时间基准独立保留。查询返回的 `action` 和 `arm_action` 分别来自手部、同侧机械臂的历史目标话题，不能据此确认设备实际收到或到达目标。

## 来源与覆盖

点击编号可查看阶段对照图，每行左侧为顶视，右侧为同侧腕部。数据集编号指 `classify_liquid_bottle_<编号>`，EP 与帧号从零开始。原图册右手 01 沿用原编号，其余为补选示教，未重新解释原图册聚类编号。

| 手侧与记录 | 组 / EP | 原帧 | 抓法 | 接近偏角 | 实测 / 指令越界帧 | 网格相交帧 |
|---|---|---|---|---:|---:|---:|
| [右 right_01](hand_pose_library/grasp_templates/right/right_01/review.jpg) | 7 / 11 | 1625–1900 | 矿泉水侧上方 | 38.5° | 0 / 0 | 204 |
| [右 r03_ep06](hand_pose_library/grasp_templates/right/r03_ep06/review.jpg) | 3 / 6 | 1941–2284 | 矿泉水侧上方 | 42.4° | 0 / 0 | 0 |
| [左 l02_ep36](hand_pose_library/grasp_templates/left/l02_ep36/review.jpg) | 2 / 36 | 1053–1468 | 细高瓶斜上方 | 41.0° | 416 / 416 | 2 |
| [左 l02_ep22](hand_pose_library/grasp_templates/left/l02_ep22/review.jpg) | 2 / 22 | 1118–1635 | 细高瓶正上方 | 9.4° | 0 / 0 | 0 |
| [左 l02_ep21](hand_pose_library/grasp_templates/left/l02_ep21/review.jpg) | 2 / 21 | 1202–1745 | 方向待核 | 19.0° | 0 / 0 | 2 |
| [左 l05_ep06](hand_pose_library/grasp_templates/left/l05_ep06/review.jpg) | 5 / 6 | 829–1260 | 细高瓶正上方 | 16.9° | 29 / 32 | 0 |

偏角为接近起点至预抓后第 10 帧的法兰位移相对基座负 Z 轴夹角，结合腕部及顶视视频判断抓法。没有用手指聚类编号推断方向。视频中能观察到瓶身随手抬升、落在支撑面及撤手。接触帧、瓶身实际直径、掌心朝向和力尚无独立测量。右手两类细高瓶和左手矿泉水的合规样本仍缺，左手斜上方只有受限示例。不可跨侧镜像。

## 限位与手形

- [模型参数](hand_pose_library/grasp_templates/limits.json) 按关节名保存两套 URDF、文件摘要、关节轴与零姿态原点。手形库使用 `wuji-hand-description` 的 ROS 模型，重定向对照使用 `wuji-description/hand/body` 模型。两套模型在零姿态转到各自掌根坐标的关节轴夹角小于 0.003°，左手关节原点最大差约 1.63 mm。未验证实际设备零位。
- 左手食指外展关节上限分别为 0.2921 和 0.3700 rad。按重定向模型复查，569,558 帧左手历史指令均落在范围内，仍有 113,287 帧实测角越界。按库内模型则分别为 478,816 帧和 466,850 帧。两套模型不能混用。现场记录显示 2026-12-24 使用一代 SDK 1.8.0 和固件 1.2.1，原始数据未记录足以确认采集时版本、设备内实际下发值或拒绝状态的证据。
- [完整统计](hand_pose_library/grasp_templates/audit.json) 与 [783 段候选](hand_pose_library/grasp_templates/candidates.csv) 使用预抓至释放并向两端各扩 30 帧的窗口。左手 534 段中 3 段、右手 249 段中 230 段满足库内实测和指令限位。候选窗口可与最终人工复核区间不同，尤其撤手可能更晚。候选表的 `_core` 为原窗口越界帧数，`_peak` 为扩展窗口最大越界量 rad。另附 [候选窗口逐关节越界明细](hand_pose_library/grasp_templates/violations.csv.gz)。
- [六段逐帧报告](hand_pose_library/grasp_templates/validation.csv) 每帧至少一行，越界按字段和关节展开。碰撞用 Pinocchio 3.9.0 配合 URDF 碰撞网格检查每帧实测手形，排除同一刚体和相邻铰链连接的刚体，检查 295 对网格。右手 01 的相交主要出现在中指与无名指。模型相交需现场核对，不代表物理碰撞已发生。此检查不覆盖帧间运动、历史指令执行、瓶子、桌面、机械臂或双臂互碰。
- 每侧 `home.npy` 为原图册首帧，左手仍超限。Open 取左 l05_ep06 第 839 帧、右 r03_ep06 第 1970 帧，11 帧窗口内最大关节范围分别为 0.0162 和 0.0268 rad。两帧实测角合规且未检出网格相交，拇指到食指指尖参考点距离约 103 和 112 mm。仅作为对应示教的开口参考，不能替代物体净空验收。Release 取各次松手实录，没有将闭合过程倒放。

## 2026-12-29 设备限位与双模型复核

**左手的越界数量受限位来源影响，右手 01 的主要警告来自手指网格。** 两侧仍仅供回看。推荐对照左手 `l02_ep22`、右手 `r03_ep06` 的完整视频。两段从接近至撤手的实测角与历史指令均通过下列三套范围和两套网格检查。

[设备快照](hand_pose_library/grasp_templates/device_limits.json)保留左右手各 20 个上下限、采集时间和第一帧实测角。设备身份与左右手匹配，一代 SDK 1.8.0、固件 1.2.1。每手只读 15 次，错误码均为零，单关节最大读数跨度左 0.0082、右 0.0076 rad。两手分别读取，未使能、归位或改写设备。静止读数不能验证零位、正方向或机械端点。

| 范围来源 | 左食指 J2 上限 rad | 左中指 J2 上限 rad | 左实测 / 指令越界帧 | 右实测 / 指令越界帧 | 左 / 右双字段通过窗口 |
|---|---:|---:|---:|---:|---:|
| 库内 | 0.2921 | 0.3115 | 466,850 / 478,816 | 238 / 0 | 3 / 230 |
| 重定向对照 | 0.3700 | 0.3700 | 113,287 / 0 | 4,155 / 0 | 146 / 177 |
| 当日设备 | 0.34517 | 0.41496 | 222,608 / 346,589 | 30 / 0 | 41 / 247 |

16 组主数据每侧 569,558 帧。左食指 J2 的历史指令有 266,780 帧距 0.3700 rad 不超过 0.000001 rad，与重定向上限吻合。原图册左手 16 个关键帧按当日设备复核，实测 5 个、指令 11 个越界，右手 19 个均未越界。旧归位脚本按库内范围向内留 5% 后裁剪，左食指和中指 J2 的统计目标从 0.34557、0.34368 变为 0.25702、0.27604 rad。该归位目标与图册 Home 是不同来源。历史话题记录缺少设备接收回执，无法确认示教当时是否执行过相同裁剪，亦无法据此判定抓取失败原因。

[复核报告](hand_pose_library/grasp_templates/review.json)按手侧、片段、实测与指令分别给出设备越界和模型相交区间，帧号含两端。各模型检查同样的 295 对非相邻网格，摘要按模型内网格顺序计算。右手 01 的实测相交区间均为 1625–1704、1706–1711、1713、1719–1835，共 204 帧，均涉及中指与无名指。指令相交区间均为 1625–1711，共 87 帧。右手图册 Home 也有模型相交。两侧 Open 及当日首帧实测均未检出相交。以上结果不证明实际碰撞。

左手斜上抓 `l02_ep36` 按当日设备仍有 269 帧实测、145 帧指令越界，涉及食指、无名指 J2。左手 `l02_ep21` 有 2 帧实测和 261 帧指令发生模型相交。`l05_ep06` 按当日设备未越界，重定向模型在第 1090 帧指令检出相交。原库内检查与禁用标记全部保留。

### 合规候选与抓法缺口

[筛查表](hand_pose_library/grasp_templates/screen.csv)覆盖 783 个原候选和 35 个补充候选。每行对应一个候选窗口，各范围列为越界帧数，`_intersection` 列为有无相交的 1/0 标记，检出首个相交即停止该项检查。实测、指令均须通过三套范围与两套网格。另附[设备逐关节越界明细](hand_pose_library/grasp_templates/device_violations.csv.gz)，相同手侧和字段的重叠窗口只计一次。

补充来源为 `classify_liquid_bottle_bak`、`classify_liquid_bottle_bak1`、`classify_liquid_bottle_test`、`joint_1`、`test_data`。按同侧整段手部实测、手部指令和臂角校验，未发现完全重复的补充记录。未使用不完整的 `classify_liquid_bottle_test1` 或无同侧七关节臂角的旧格式记录。

[六个通过窗口的原图对照](hand_pose_library/grasp_templates/screen.jpg)按下表顺序排列，每行依次为候选预抓、握持、释放与窗口末帧，每对画面为顶视和同侧腕部。候选边界由算法估计，完整撤手及抓法以人工复核片段为准。

| 组 / EP | 手侧 | 窗口 | 物体 | 完整片段 |
|---|---|---|---|---|
| 2 / 22 | 左 | 1138–1505 | 细高蓝瓶 | l02_ep22 |
| 3 / 6 | 右 | 1961–2269 | 绿标水瓶 | r03_ep06 |
| 4 / 3 | 右 | 1389–1633 | 绿标水瓶 | 仅候选 |
| 4 / 7 | 右 | 1584–1905 | 绿标水瓶 | 仅候选 |
| 10 / 13 | 右 | 1755–1996 | 绿标水瓶 | 仅候选 |
| joint_1 / 1 | 右 | 397–736 | 蓝标水瓶 | 仅候选 |

## 文件与时间基准

数据目录为 `hand_pose_library/grasp_templates`。每条记录含完整 `recording.npz`、独立的 `close_trajectory.npz` 与 `release_trajectory.npz`、三个实测关键帧 NPY、`metadata.json`、浏览器索引 `preview.json`、阶段图和配对视频 `evidence.mp4`。视频按原文件显示帧序号解码后缩放并排编码，按记录行同步，无插帧。浏览器索引中的角度为显示精度，完整值在 NPZ。

- `hand_state`、`hand_action` 顺序为 finger1_joint1 至 finger5_joint4，`arm_state` 与 `arm_action` 依次为同侧 fr3_joint1 至 7，单位 rad。
- `frame_index` 为 EP 帧号，`timestamp` 为 EP 时间秒，`sample_time_ns` 与 `action_sample_time_ns` 为采集时钟。两组源时间戳各按臂、手排序。`camera_frame_id` 按顶视、腕部排序。部分原始相机编号重复或跳变，臂与手源时间差最大约 33.36 ms。对应同一记录行不表示硬件同步曝光。
- `eef_position` 和 `eef_quaternion` 表示同侧 fr3_link0 基座下 fr3_link8 法兰位姿，单位 m，四元数 xyzw。尚未引入法兰至掌心或物体变换。
- `metadata.json` 保留阶段边界、角度计算窗口、视频偏移、模型摘要、源时间差、相机重复和跳号计数。沿起止向量投影的最大回撤占净运动比例见 `max_projected_backtrack`。本批各段小于 1.1%。

## 从真实数据重建

使用带 Pinocchio、碰撞网格支持和 NumPy 的 ROS Python 作为几何计算环境。提取环境需安装 `.[rebuild]`，PyAV 应支持 libx264。在仓库根目录执行，模型父目录应同时包含上述两套手部描述。

```bash
models="$HOME/sy/wuji-hand-teleop/src/wujihandros2/external"
fr3="$HOME/franka_ros2_ws/src/franka_ros2/franka_hardware/test/fr3.urdf"
out=$(mktemp -d)
python3 -m hand_pose_library.audit "$WUJI_DATA" "$models" --out "$out"
python3 -m hand_pose_library.build_templates "$WUJI_DATA" "$models" "$fr3" --out "$out" --python /usr/bin/python3
cp hand_pose_library/grasp_templates/device_limits.json "$out/"
python3 -m hand_pose_library.screen "$WUJI_DATA" "$models" --folder "$out" --python /usr/bin/python3
python3 -m unittest discover -v
```

`WUJI_DATA` 指向原始数据父目录。测试默认检查随包提供的记录，设置该环境变量后另逐行比对原始 Parquet。复核命令还需上述五个补充目录和指定日期的快照，全程离线。新一批示教需要重新复核视频与阶段边界。

[双手指间距静态复核](STATIC.md)
