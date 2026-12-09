# shanghai-3d-blender

**由 Gemini 4 Neon 蜂群模式在 Blender 5.2 LTS 中从零生成的上海陆家嘴 & 外滩 3D 城市场景**

> Open-source 3D scene of Shanghai Lujiazui & The Bund built from scratch in Blender 5.2 LTS (Cycles) using a **Gemini 4 Neon Swarm**, featuring a 23-second seamless-loop Day-to-Night FPV camera rig, animated traffic & pedestrians, and headless GPU rendering scripts.

![Shanghai Lujiazui & The Bund Blue Hour](docs/preview_bund_bluehour.jpg)

![Shanghai Three Giants Sunset FPV](docs/preview_fpv_sunset.jpg)

---

## 场景亮点

- **AI 蜂群从零构建**：整座城市（建筑几何、材质节点、灯光系统、动态车流与穿越机运镜）由 **Gemini 4 Neon 蜂群模式**在 Blender 中以纯代码从零程序化搭建。

- **核心地标**：陆家嘴三件套（上海中心、环球金融中心、金茂大厦）、东方明珠、外滩万国建筑群、外白渡桥、人民英雄纪念塔、黄浦江游船与货轮。
- **动态城市（`Living_City`）**：基于 Geometry Nodes 驱动的多车道车流（出租车、公交、双层观光巴士等）与外滩/天桥/滨江步道行人。
- **23 秒无缝循环昼夜穿越机（FPV）**：552 帧 @ 24fps 一镜到底，首尾精确衔接（夜间 `SHANGHAI` 立体字 → 贴车流穿外白渡桥 → 切金色日出冲过黄浦江 → 正中穿过环球金融中心开瓶器 → 粉紫晚霞绕飞三件套 → 夜间盘东方明珠俯冲 → 掠过夜外滩回到桥头）。
- **多机位 & 多通道渲染**：内置 7 个蓝调/白天预设静帧机位，支持一键输出正片（Beauty）、白模 AO（Clay）、蓝图线框（Wireframe）和无光追（No-RT）四套拆解通道。
- **单文件自包含**：34 MB 单个 `.blend` 文件，无外部插件依赖、无需额外安装 Python 包，开箱即用。

---

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `shanghai_lujiazui_bund.blend` | 纯净开源版 3D 场景文件（内置程序化城市地面、去商标 LED 幕墙、CC0 天空 HDRI） |
| `render_colab.py` | 独立命令行 GPU 渲染脚本，自动适配 Apple Metal / NVIDIA OptiX / CUDA / Google Colab / CPU |
| `restore_assets.py` | 可选本地还原脚本，自动拉取对齐坐标的卫星底图并重连材质，用于复现完整视频地面效果 |
| `LICENSE` | 开源协议说明（脚本 MIT / 3D 场景模型 CC BY 4.0） |

---

## 快速开始

### 环境要求

- **Blender 5.2 LTS**（推荐搭配 GPU 使用：macOS Apple Silicon Metal、Windows/Linux NVIDIA RTX OptiX/CUDA 或 Google Colab GPU）
- 无需安装任何第三方 Blender 插件或 `pip` 依赖。

### 1. 一键渲染 23 秒昼夜穿越机视频（开箱直接跑）

**快速预览（720p，16 采样）：**

```bash
blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
  --fpv --res 720p --fps 24 --samples 16 --output ./outputs
```

**高清出片（1080p / 2K，32 采样）：**

```bash
blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
  --fpv --res 1080p --fps 24 --samples 32 --output ./outputs
```

> 提示：如果在 Blender GUI 里直接双击打开 `.blend`，默认激活的是蓝调静帧机位 `Cam_01_Bund_Classic_Hero`（FPV 动画曲线默认处于静音状态，避免影响静帧预览）；运行 `render_colab.py --fpv` 时脚本会自动激活全部 552 帧 FPV 镜头与昼夜灯光。

### 2. 一键渲染 7 个预设机位静帧

```bash
# 蓝调夜景（全部 7 个机位，2K）
blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
  --preset blue_hour --res 2k --samples 128 --cameras all --output ./outputs

# 同时输出蓝调 + 白天两套预设
blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
  --preset both --res 1080p --samples 96 --cameras all --output ./outputs
```

### 3. 一键渲染白模 / 线框 / 无光追拆解通道

```bash
# 纯白模 AO
blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
  --fpv --fpv-pass clay --res 1080p --fps 24 --samples 12 --output ./outputs

# 蓝图线框
blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
  --fpv --fpv-pass wireframe --res 1080p --fps 24 --samples 8 --output ./outputs

# 无光追基础着色（No-RT）
blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
  --fpv --fpv-pass nort --res 1080p --fps 24 --samples 6 --output ./outputs
```

### 4. 可选：一键本地还原真实卫星底图

为遵守第三方影像许可，本仓库**不包含**任何商业卫星瓦片，默认使用 100% 原创的程序化城市地面着色器。如果你想在本地还原出与展示视频完全一致的真实卫星地面，运行一行命令即可：

```bash
blender --background shanghai_lujiazui_bund.blend --python restore_assets.py
```

脚本会自动从公开接口并发下载对齐上海坐标的 Zoom 15 / Zoom 13 瓦片，在系统临时目录拼接并打包生成 `shanghai_lujiazui_bund_restored.blend`（完成后自动清理临时缓存），随后即可用 `render_colab.py` 渲染该还原版文件：

```bash
blender --background shanghai_lujiazui_bund_restored.blend --python render_colab.py -- \
  --fpv --res 1080p --fps 24 --samples 32 --output ./outputs
```

> 请勿将 `shanghai_lujiazui_bund_restored.blend` 重新打包上传或二次分发，下载的卫星影像仅限遵循原影像提供方条款在本地使用。

---

## 开源协议与第三方署名

本项目采用双协议发布，**允许个人与商业使用**：

- **代码脚本**（`render_colab.py`、`restore_assets.py`）：[MIT License](./LICENSE)
- **3D 场景模型**（`shanghai_lujiazui_bund.blend`）：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans)（允许商用、修改与二次创作，需保留原作者署名）

### 第三方开源资产署名与免责说明

- 天空 HDRI（`HDRI_Shanghai_BlueHour`、`HDRI_Shanghai_Daylight`）：来自 [Poly Haven](https://polyhaven.com/)（CC0 公有领域）。
- 外围城市建筑轮廓数据：Map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors（ODbL）。
- **现实地标免责提示**：CC BY 4.0 许可覆盖本作者原创的 3D 网格与材质代码本身；若用于商业广告、游戏或影视发行且涉及现实世界建筑外观、城市地标或第三方商标权，请使用者自行向对应权利人获取许可。

---

## AI 蜂群 3D 造城开源三部曲

本项目属于 **Gemini 4 Neon 蜂群 3D 造城系列**，全部三座城市纯净版均已开源，欢迎 Star 收藏：

- 🏙️ **上海陆家嘴 + 外滩（本仓库）**：[jazzenchen/shanghai-3d-blender](https://github.com/jazzenchen/shanghai-3d-blender)
- 🎆 **新加坡滨海湾烟花灯光秀**：[jazzenchen/singapore-3d-blender](https://github.com/jazzenchen/singapore-3d-blender)
- 🏮 **上海豫园元宵灯会**：[jazzenchen/yuyuan-lantern-festival-3d](https://github.com/jazzenchen/yuyuan-lantern-festival-3d)

---

## 想学会从零造出你自己的 3D 城市？

本仓库开源的是**最终成品 `.blend` 场景与一键渲染脚本**，供大家免费打开学习、拆解结构与直接出片。

如果你希望掌握背后完整的 **AI 蜂群工程化造城方法论**——从零造出属于自己的城市/园区（如北京、杭州、成都、深圳或商业项目），我已将过去数周踩坑复盘沉淀为**模块化实战教程 + 3 套开箱即用 Agent Skill**：

- **全套造城底座 & Skill**：Blender 5.2 避坑兼容层、5 角色蜂群隔离契约、合规公开 GIS/DEM 铺底、实拍工艺手册制度与四档极速低成本预演；
- **三大单城独门绝活深度拆解**：9 层零闪烁街景、24h 太阳反射闭环、7,323 名千人千面哑光人群引擎、零缓存纯代码 3D 烟花；
- **四大高阶影视出片专题**：俯视手绘 FPV 航线与 3D BVH 零穿模、无本地显卡租卡算力与 16-bit EXR 一底多洗、UE 5.8.4 Lumen 提速 25× 跨引擎桥接、3D+V2V Cryptomatte 手术合成与雷暴风格化。

👉 **关注作者 & 获取完整教程 / Skill 套装**：
- **X (Twitter)**：[@Jazzen_Chen](https://x.com/Jazzen_Chen)
- **小红书**：`【填入你的小红书号 / 主页链接】`（主页店铺可直接获取完整教程与 Skill）
- **抖音**：`【填入你的抖音号】`
- **完整深度复盘长文**：`【发布后填入长文链接】`
