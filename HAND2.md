# 跨代离线核对

## 抓握参考

`python3 -B -m hand_pose_library.reference --summary` 对照 `gen1.json` 核验原件。去掉 `--summary` 输出左右各一段接近方向、闭指与释放帧号及指尖间距。每侧以同侧 FR3 基座为参考，长度单位 m，角度单位 rad。完整轨迹留在 `grasp_templates/<侧>/<编号>/recording.npz`。历史角度窗口进入闭合后 10 帧，单独比较接近角请读 `approach_only`。两指距离取自存档的模型推算。瓶径、指腹接触和掌瓶变换缺实测。

`history.decode` 仅接受带列名的一代旧协议数据，每帧左右各 27 维。左右两段可通过 `WUJI_DATA` 指向原始数据根目录，再运行 `python3 -B -m unittest -v hand_pose_library.test_reference` 逐帧核查。保留原始反馈和历史指令，禁止将这两段直接用于二代。

## 按模型审查离线手形

从抓瓶仓加载 `hand_profiles.HandSpec` 提供的 URDF、关节名和限位。原始 `limits.py` 只供一代历史数据。使用有 Pinocchio、Coal 的独立环境。将抓瓶仓根目录放入 `PYTHONPATH` 后运行 `python3 -B -m unittest -v hand_pose_library.test_candidates`。该测试覆盖两侧一代和二代 2.3 裸手、cover、glove，并给出完整的合成候选构造示例。

`PoseReview(spec, calibration)` 对照抓瓶仓 `models/SHA256SUMS` 核验所用模型与碰撞网格。`review(candidate)` 检查完整版本、来源片段与帧号、重定向参数、瓶径、20 个具名关节、模型限位和非相邻刚体间的网格相交。报告含候选摘要。调用方只有在独立完成指腹复核后，才可提供匹配同一摘要的 `pad_review`，含 `pose_sha256`、`evidence_id` 和布尔 `passed`。接口只核对关联，证据真实性由提供方负责。任一条件缺失都不能通过离线筛选。

此项检查不含相邻关节、瓶子、环境、支架或整段运动，始终 `hardware_enabled=False`。合成样例使用模拟标定名和 60 mm 测试瓶径，不能当作现场实测。
