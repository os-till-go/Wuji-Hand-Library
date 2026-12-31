# Wuji 实测手形库

[连续抓取示教与校验结果](TRAJECTORIES.md) · [六段记录清单](hand_pose_library/grasp_templates/manifest.json) · [逐帧报告](hand_pose_library/grasp_templates/validation.csv) · [跨代离线核对](HAND2.md)

连续示教数据包含左右手共 2,530 帧的真实轨迹、同侧臂状态、法兰位姿与配对视频。可按动作进度查回原始帧。所有模板均禁用真机下发。

## 原始关键帧图册

用浏览器直接打开 [index.html](hand_pose_library/index.html) 查看实拍图册。默认显示右手握持，可切换手侧和动作阶段，点击图片放大。离线查看只需要 `index.html`、`previews/` 和 `poses/`。

从 16 组 `classify_liquid_bottle_1` 至 `classify_liquid_bottle_16` 中筛选了 35 个真实示教帧。源数据共 289 条示教、569,558 帧，采样率 30 Hz。每条记录保留同一帧的 20 维实测角和 20 维历史指令，附腕部和顶视实拍截图。没有插值、镜像、裁剪关节角或用聚类中心代替原帧。

| 数据 | 编号 | 画面中的物体 | 超出当前限位的实测帧 |
|---|---|---|---|
| [右手](hand_pose_library/poses/right.json) | 01–06 和 home | 绿标透明瓶 | 0 / 19 |
| [左手](hand_pose_library/poses/left.json) | 01–05 和 home | 02、03 为细长蓝瓶，01、04、05 为蓝标水瓶 | 12 / 16 |

每组的 `pregrasp_01`、`grasp_01`、`release_01` 来自同一次操作，依次表示闭合前、握持中、松开阶段。其他编号同理。左右手分别编号。阶段由动作曲线推断并对照入选帧画面复核，松开帧可能仍靠近瓶身。编号不表示瓶径。每只手的 `home` 是第 4 组某条示教的第 0 帧，保留该帧的原始值。

## 脚本读取

读取接口仅依赖 NumPy，不连接硬件。在仓库根目录可以直接导入。其他项目可以在对应的 Python 环境中运行以下命令安装本地包，后续对源码和数据的更新会同步生效。

```bash
python3 -m pip install -e /home/wang/Wuji-Hand-Library
```

```python
from hand_pose_library import get_pose, load_poses

# 返回 20 维 NumPy 数组，单位 rad
q = get_pose("right", "grasp_01")
cmd = get_pose("right", "grasp_01", field="action")

# 查看完整历史记录，包括超限的原始数据
sample = load_poses("left")["pregrasp_01"]
print(sample["dataset"], sample["episode"], sample["frame"])
print(sample["state"], sample["action"], sample["violations"])
```

- 顺序为 `finger1_joint1..4` 至 `finger5_joint1..4`，详见 JSON 的 `joints`。读取时按源数据字段名匹配。
- `state` 来自 `observation.state`，`action` 来自当帧的绝对关节指令。握持时两者可能差异明显。指令偏差不能单独证明接触或抓取成功。
- `episode` 和 `frame` 从 0 开始。`videos` 记录相对数据集根目录的视频路径和文件内帧号。JPEG 由原视频解码、等比缩小后保存。
- `support` 表示该握持类别的候选片段数，预抓和释放沿用相同计数。初始姿势的计数表示候选首帧数。
- `violations` 分别记录实测和指令相对[项目限位](hand_pose_library/limits.py)的有符号越界量。正值超过上限，负值低于下限。`get_pose` 对所选字段重新检查，越界时抛出 `ValueError`。所有原值可从 `load_poses` 读取。

**仅用于离线选形。** 通过关节限位检查也不能保证当前硬件、物体、接触力或运动路径安全。这里没有真机下发逻辑。

## 从旧数据复现

重建需要 NumPy、SciPy、PyArrow、PyAV 和 Pillow。在仓库根目录执行，输出到新目录，保留现有图册。

```bash
python3 -m pip install -e '.[rebuild]'
export WUJI_DATA=/media/wang/765ce9dc-c700-4a39-bb71-581c5b7c79cb/home/wang/lerobot_data
out=$(mktemp -d)
python3 -m hand_pose_library.extract "$WUJI_DATA" --output "$out"
python3 -m hand_pose_library.previews "$WUJI_DATA" --output "$out"
python3 -m hand_pose_library.gallery --output "$out"
python3 -m unittest -v hand_pose_library.test_library
```

提取器逐条示教寻找手指闭合后重新张开的片段，通过关节稳定性、手臂位移和指令偏差筛选。左右手分别得到 534 和 249 个候选片段。每侧按实测握持角聚成 6 类，选择最接近各类中心的真实帧，保留同次操作的前后帧。视频复核发现左手第 6 类代表帧为撤手，已在 `extract.py` 中按来源排除整组。重新聚类后应重新看图复核。

图册测试始终检查配对、限位和截图清单。设置 `WUJI_DATA` 后还会按示教号和帧号回查仓库内的每一个角度，并通过前序示教长度独立核对视频帧号。
