# Dex-WBC-Locomotion-Sim 仓库交付

Git 仓库包含源码、网格、ONNX、标定、文档和验收指标。离线依赖位于 `packages/`。

| 用途 | 文件 |
| --- | --- |
| Linux x86_64 / Python 3.11 离线 wheels | `packages/Dex-WBC-Locomotion-Sim-Linux-x86_64-Py311-wheels.tar.zst` |
| 离线 wheels SHA-256 | `packages/Dex-WBC-Locomotion-Sim-Linux-x86_64-Py311-wheels.tar.zst.sha256` |

通过分支或标签定位同一版本的源码和 wheels。完整克隆后可直接按 [README](../README.md#克隆后离线安装) 校验、解压 wheels 和安装。仓库根目录的 `SHA256SUMS` 校验源码、模型资产和文档，离线 wheels 由同目录的校验文件核验。

ROS 2 遥操作源码随仓库交付，系统 ROS 2 Humble 及构建工具按[遥操作安装说明](ROS_MUJOCO_TELEOP.md#安装和首次构建)准备。消息构建产物位于 `out/ros_ws/`。

真机零速入口的源码位于 `run_real.sh`、`real_wbc/` 和 `baseline/src/dex_mimic/deployment/dex_rl_ankle.py`。运行需要另备 Dex-RL 源码、厂商驱动、ROS 2 Jazzy 和 CPython 3.12 版 `sptlib_python`。按 [真机零速入口](DEPLOYMENT_RECOMMENDATIONS.md#6-真机零速入口) 配置本体环境。

MuJoCo 的 .mjb 与 Isaac Sim 的 USD 由运行入口按需生成。生成缓存、解压的 wheels、虚拟环境、原始 MP4 视频和运行输出均由 Git 忽略；由原始视频转换的演示 GIF 位于 `docs/videos/` 并随仓库分发。源文件压缩备份保存在本地备份目录。
