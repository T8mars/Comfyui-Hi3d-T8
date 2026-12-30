# Hi3D T8

[English](README.md) | **简体中文**

**By T8star** — Hi3D V1.0 ComfyUI 几何精修节点与独立本地 3D 工作台。

**ComfyUI 节点**只复现官方 Hi3D：输入**同一物体的参考图＋粗网格**，输出精修几何；直接在 ComfyUI 进程内运行，无需独立工作台服务。**独立整合包**另支持单图生成几何、多种建模／PBR 引擎选择，以及同灯光下的历史结果对比。已验证范围见 [roadmap.md](roadmap.md)。

[模型下载](https://huggingface.co/t8star/Hi3d-Comfy) · [画布工作流](examples/Hi3D-Refine.json) · [验证记录](VALIDATION.md) · [Hi3D 原项目](https://github.com/hi3d-official/Hi3Dv1.0)

**[v0.6.1](https://github.com/T8mars/Comfyui-Hi3d-T8/releases/tag/v0.6.1)** 修复 Windows PowerShell 5.1 安装检查。工作台发现 1024 或 1536 档网格严重碎裂时，会检查并复用同次任务的 512 档结果，界面和报告显示实际档位。ComfyUI 节点遇到同类异常会停止输出并提示重试。Windows 社区 UV 改用 Torch 排布，无需卸载 Numba。

**v0.6.0：**独立工作台加入 Idol 高斯建模、资产加工与单人动画。真实生成、离线环境／模型检查、上传加工下载及 EXE 启停已验证；网页实测覆盖百万高斯、网格／PBR、下载导出，以及一份完整的 4 秒 Idol 角色动作。[发行说明](docs/releases/v0.6.0.md) · [操作与质量边界](docs/ASSET_STUDIO.zh-CN.md) · [网页回执](validation/idol-browser-2026-11-08.json)。

工作台新增 **Hunyuan3D-2mv 多视图建模**：正面为主参考，可另上传左侧、背面、右侧，支持三视图；权重独立下载。后续精修和现有 PBR 阶段使用正面参考。[操作与模型说明](docs/MULTIVIEW.zh-CN.md)。

工作台接入 **Idol 单图生成高斯与彩色网格**：保留 PLY／SPZ／KSPLAT，支持独立高斯预览、环绕视频、官方转网格及后续 PBR／资产加工。原始高斯外观与提取网格分别保存，真实生成和加工记录见 [操作说明](docs/IDOL.zh-CN.md)。

```mermaid
flowchart LR
  A[Hi3D Model Loader] --> D[Hi3D Refine]
  B[Upload Image] --> D
  C[Upload Mesh] --> D
  D --> E[SaveGLB]
```

## 下载与自动更新

**GitHub Release 只发布代码：源码包、节点包、程序更新包和小型 Windows 启动器，不包含模型权重、Python 或运行环境。含 Python 与模型的完整版由 T8star 另行提供，下载地址由作者公布。** 完整版包含的具体组件以其 `bundle-manifest.json` 为准。

[GitHub Release](https://github.com/T8mars/Comfyui-Hi3d-T8/releases/latest) · [完整更新说明](docs/UPDATES.zh-CN.md)

**v0.6 运行时变更：**v0.5.x 旧完整版需要换成匹配的 v0.6 完整运行时整合包。更新器会拒绝不兼容的代码覆盖，不会直接替换 Python 依赖；已有模型可继续放在共享目录复用。

独立整合包 v0.4.1 起默认空闲时自动检查并下载程序更新，校验后在下次启动安装；模型、Python、配置与历史任务保留。可在「模型与运行环境 → 程序自动更新」关闭，或关闭工作台后运行 `Update-Workbench.cmd`。旧 v0.4.0 需先手动覆盖一次代码更新包。需要更换 Python 依赖时会提示获取新版完整版，不自动替换环境。源码 Git 目录使用 Git 更新。

### Windows 整合包启动与关闭

**v0.6.0 全模型覆盖：**五个建模选项、四个贴图选项，包含 Idol、Hunyuan3D-2mv，以及 UltraTex **INT8 ConvRot Base 9B** 与 FP8 Base 9B。Hi3D 核心与全部建模／贴图组件约 87.98GB，单独管理的资产加工组件另需 34.91GB。「补齐全部引擎」准备建模／贴图依赖，资产页按操作准备自己的组件；具体完整包内容记录在 `bundle-manifest.json`。[按需下载与各引擎大小](https://huggingface.co/t8star/Hi3d-Comfy/blob/main/README.zh-CN.md#下载方式)。

制作全模型包时，`tools/build_release.py` 需同时使用 `--include-models --include-pipeline --all-engines`。INT8 底座采用 tsolful 发布并固定哈希的社区量化 **Base 9B**，不是蒸馏版或 KV 版；保留原始 FLUX 非商业许可，本项目不重新量化。不同 GPU 上 INT8 不保证比 FP8 更省显存或更快，应以实际报告为准。

**v0.5.0 性能优化：**默认按阶段释放权重、保留推理运行时，另可选「常驻内存复用」或「任务后退出」。增加有内存保护的权重顺序预读、保留原精度的参数加载、同网格表面编码缓存，以及原算法的并行 PBR 补边。可选独立 CUDA 组件加速 TRELLIS.2 贴图体素化；显存不足或不兼容时自动回退官方 CPU。权重与采样设置保持，GPU 浮点计算不承诺逐位一致。详见[性能说明](docs/PERFORMANCE.zh-CN.md)。

**v0.5.1 加载优化：**TRELLIS.2 使用合计 32 MiB 锁页暂存的有界异步显存搬运，并可在下一阶段准备／UV 期间预读其权重。模型、精度和 ComfyUI 独立 Hi3D 范围保持不变；测量范围与回退条件见性能说明。

双击 **Hi3D-Workbench.exe** 或 **Start-Workbench.cmd**，保留启动窗口查看日志。按 **Ctrl+C**、关闭启动窗口、点击网页的**关闭工作台**，或运行 **Stop-Workbench.cmd**，均可停止服务；**只关闭浏览器页面不会退出服务**。EXE 统一管理服务和推理子进程，关闭时释放其工作进程；启动失败时保留错误信息。重复双击会打开本目录已运行的工作台，不重复启动，也不会关闭其他目录的服务。

**v0.4.7 启动器修复：**旧包需同时更新代码与同版本启动器 ZIP，才能恢复 Python 日志显示。启动窗口会显示模型目录、访问地址及确认后的就绪状态，初始化较慢时也会持续提示。

独立的 `Hi3D-Workbench-launcher-<版本>.zip` 仅包含小型 Windows 启动器和启停脚本，**不含 Python 或模型**。先安装对应代码更新，再把启动器解压到 `Start-Workbench.cmd` 同级目录。缺少 EXE 时，启动脚本可调用 `scripts/Build-Launcher.ps1`，使用 Windows 自带的 .NET Framework 4 编译器生成；源码随仓库提供，EXE 未做数字签名。新版完整版直接附带。工作台侧栏与页尾提供作者社媒、教程及资源入口。

## 进度与加速

终端和网页显示当前环节、阶段耗时、真实计数／采样步数、距上次有效进展时间，以及明确报告的 CPU／CUDA 执行位置。UV 排布、文件与模型加载可能主要占用 CPU 或磁盘；这些环节显卡空闲不等于模型推理退回 CPU。

TRELLIS.2 的稀疏注意力可选**自动／原生 FlashAttention／兼容 SDPA**，与 Hi3D 设置独立。自动模式先运行真实 CUDA packed 内核探针，通过才使用原生 Flash；缺少或不兼容时记录具体原因并使用 SDPA。UltraTex 保留其训练时的稀疏注意力。新 UV 优先使用 CuMesh GPU 聚类与 CPU 图集排布，经原索引／法线校验后缓存；固定版本的社区 GPU 算法与分区 CPU 路径按需回退；已有可用 UV 继续保留。生成的 TRELLIS 几何另可选 **10 万／30 万／100 万**面预算，原始几何另存；已有模型贴图不会减面。

代码自动更新保留 Python 环境。旧完整版若要补装可选的 Windows cp312／Torch 2.8 cu128 Flash 轮子，在整合包根目录运行 `runtime/python.exe tools/setup_pipeline_runtime.py --runtime runtime-pipeline --attention-only`。固定 SHA256 校验后以无依赖模式安装，不升级 Torch；其他环境继续使用 SDPA。同一命令改为 `--uv-only` 可补装可选 CPU UV 排布加速（Numba 0.61.2／llvmlite 0.44.0），保留现有 NumPy／Torch；第一次使用含 JIT 编译。实测及限制见[性能说明](docs/PERFORMANCE.zh-CN.md)。

旧完整版在「模型与环境 → 可选 GPU 体素化加速」安装 / 更新组件，也可运行 `runtime/python.exe tools/setup_pipeline_runtime.py --runtime runtime-pipeline --voxel-only`。仅支持 Windows x64、CPython 3.12、Torch 2.8.0+cu128；固定文件大小和 SHA256，安装不解析依赖、不升级 Torch，也不替换 `o_voxel`。组件不影响模型就绪计数，未安装时仍能使用 CPU 路径。

## ComfyUI

1. 在 ComfyUI-Manager 搜索 **Hi3D T8**（节点 ID `hi3d-t8`，Publisher `t8star`），或将本仓库克隆到 `ComfyUI/custom_nodes/Comfyui-Hi3d-T8`，用 **ComfyUI 自身的 Python** 安装 `requirements.txt`，然后重启 ComfyUI。
2. 将核心权重放入 `ComfyUI/models/Hi3D/`，目录下包含 `hi3d/`、`dino/`、`clip/`。加载器支持自定义模型根目录和 `extra_model_paths.yaml` 的 `hi3d` 项，也可开启 `download_missing` 下载固定版本核心。
3. 拖入新版 [Hi3D-Refine.json](examples/Hi3D-Refine.json) **画布工作流**。在 **Load Image** 上传参考图，在 **Hi3D · 上传粗模** 点击文件上传或拖入 GLB / PLY / STL，并从下拉列表选择。
4. 从 **512 / 25 步 / cpu_offload / sdpa** 开始。**Hi3D Refine** 在 ComfyUI 内执行，原生 **SaveGLB** 保存精修几何至 ComfyUI 输出目录。

三个节点为 **Hi3D Model Loader、Hi3D Load Mesh、Hi3D Refine**，使用原生 `MESH`，输出几何与 JSON 报告。节点自带固定版本官方源码，不依赖工作台服务、浏览器页面或其 Python。现有 Torch/CUDA 保留，仅安装必需的推理依赖。节点只复现 Hi3D，不增加图片建模和贴图模型。

**旧桥接工作流需替换为新版画布文件。**新版删除 `Hi3D Backend` 地址节点；参考图、粗模和种子可继续使用。详见[独立节点说明](docs/COMFYUI.md)。

## 模型与两个版本的区别

| 组件 | 用途 | 使用范围 |
|---|---|---|
| Hi3D transformer 512＋VAE | 512 精修 | ComfyUI 和工作台共用 |
| Hi3D transformer 1024＋同一 VAE | 1024、1536 精修；没有独立 1536 权重 | ComfyUI 和工作台共用 |
| DINOv2 Large＋CLIP ViT-L/14 | Hi3D 必需图像编码器，不是额外 3D 模型 | ComfyUI 和工作台共用 |
| Hunyuan3D-2mini-Turbo／Hunyuan3D 2.1／Hunyuan3D-2mv／TRELLIS.2／Idol | 可选的图片建模引擎 | 仅独立整合包 |
| TRELLIS.2 PBR／Hunyuan3D-Paint 2.1／UltraTex | 可选的已有模型 PBR 引擎 | 仅独立整合包 |
| DINOv3、DINOv2 Giant、FLUX.2 Klein 9B 和 Qwen3 | 按所选扩展引擎安装的依赖 | 仅独立整合包 |
| CPU U2Netp | 不透明图片的可选前景提取 | 仅独立整合包 |
| P3-SAM／X-Part／SkinTokens／UniRig／Kimodo | 拆件、补全、绑定与单人动作 | 仅独立整合包 |

[Hugging Face 模型仓库](https://huggingface.co/t8star/Hi3d-Comfy)提供两版共用的 **Hi3D 核心权重与配置**，以及独立工作台的**全部扩展组件**。没有专供 ComfyUI 的另一套 Hi3D 权重；扩展放在 `models/extensions`，各自保留固定版本、校验值与许可。UltraTex 的 fp8 底座沿用上游发布，未由本项目重新量化。Registry / 节点包只包含**代码和画布工作流**；单独下载权重不等于具备推理环境。

工作台使用自己的 `models/`；ComfyUI 默认使用 `ComfyUI/models/Hi3D/`，也可在加载器指定同一套现有权重根目录。下面命令的 `models` 可替换为所需目录：

```bash
hf download t8star/Hi3d-Comfy --local-dir models --include "manifest.json" "hi3d/*" "dino/*" "clip/*" "licenses/*"
```

以上只下载 Hi3D 核心。全部核心、建模／贴图与资产加工模型约 122.89GB，请按[模型仓库](https://huggingface.co/t8star/Hi3d-Comfy#download)中的组件组合下载；建模／贴图位于 `models/extensions/`，资产加工位于 `models/studio/`。清单记录原始版本与哈希；后端也支持直接从上游原仓库下载。

**自定义模型目录：**在「模型与运行环境 → 模型目录」选择根目录，例如 `E:/AI-Models/Hi3D`，也可填相对工作台根目录的路径。目录内放 `hi3d/`、`dino/`、`clip/` 和可选的 `extensions/`。空闲时保存立即生效，无需重启；「恢复默认」回到 `models/`。程序不会自动移动模型，代码更新保留该设置。即使已有核心文件，也需点击「重新完整校验」，通过后才显示就绪。

<details>
<summary>实际贴图样例</summary>

![实际贴图样例](docs/images/quality-fox-v04.png)

独立工作台实测：TRELLIS.2 建模＋UltraTex PBR；本例未启用 Hi3D 精修。

</details>

## 本地工作台

Windows 版双击 **Start-Workbench.cmd**，打开 `http://127.0.0.1:8378`，可脱离 ComfyUI 使用。工作台提供三个入口：图片→基础模型→可选 Hi3D 精修→PBR；参考图＋已有模型→PBR；参考图＋粗模→Hi3D，可选继续贴图。图片模式默认**基础模型＋PBR**，Hi3D 按需勾选：同图卡通对照中，跳过精修的嘴部更干净。各阶段保留模型、日志和报告。建模与贴图引擎独立选择，可在“模型”页按需下载。上传的自包含 GLB 保留材质和可用的单材质 UV；历史结果可在同视角、HDR 灯光与曝光下左右对比。选择建议见[引擎与质量记录](docs/ENGINES.zh-CN.md)。带材质结果使用自包含 **GLB**；**STL/PLY 只包含几何**。

v0.4.8 全模型离线包包含两套隔离运行时、Hi3D 核心及全部 14 个扩展组件，Hunyuan 2.1、Hunyuan Paint、UltraTex FP8／INT8 ConvRot 均包含在内，准确清单见 `bundle-manifest.json`。旧基础包可在“模型”页补齐；所选引擎未就绪时会明确提示。节点包和源码包只含代码，源码部署需另行准备环境与权重。

提供三个起点：**轻量**为 Mini Turbo 256＋TRELLIS PBR 512／2K；**均衡**为 TRELLIS 几何 512＋PBR 1024／4K；**细节**为 TRELLIS 几何 1024＋UltraTex INT8 ConvRot 1024／4K。UltraTex 的 FLUX.2 Klein 9B 底座适用**非商业许可**。调大输出贴图尺寸不会补出生成中缺失的细节。详见[引擎选择](docs/ENGINES.zh-CN.md)和[工作台说明](docs/WORKBENCH.zh-CN.md)。

Windows 源码安装使用 Python 3.10 和独立环境：

```powershell
git clone https://github.com/T8mars/Comfyui-Hi3d-T8.git
cd Comfyui-Hi3d-T8
powershell -ExecutionPolicy Bypass -File scripts/Setup.ps1 -Python C:/Python310/python.exe -DownloadModels
```

独立工作台的图生／贴图阶段还需用 Python 3.12 执行 `C:/Python312/python.exe tools/setup_pipeline_runtime.py`，再执行 `.venv/Scripts/python.exe -m hi3d_workbench.pipeline_models download` 安装基础扩展模型。其他引擎在“模型”页单独下载，见[引擎说明](docs/ENGINES.zh-CN.md)。

Linux Hi3D 精修可执行 `bash scripts/setup-linux.sh`，再运行 `.venv/bin/python -m hi3d_workbench.model_cli download` 和 `.venv/bin/python -m hi3d_workbench --open`。Linux 脚本面向官方 Ampere/Hopper 环境，尚未在本机验收；新增图生／PBR 运行时目前只在 Windows 验证。更多操作见[工作台详细说明](docs/WORKBENCH.zh-CN.md)。

## 验证与限制

实测设备为 **Windows / RTX 5090 Laptop 24GB / 64GB RAM**。本轮多引擎推理、独立运行时检查及待验收项见 [VALIDATION.md](VALIDATION.md)；此前 ComfyUI 512 和独立工作台 512/1024/1536 精修实测保留为历史证据。自动化测试、HTTP 推理与浏览器操作分别记录。尚未验证更小显存设备；张量分配峰值不能作为最低显存要求。

Windows Hi3D 使用明确标识的 **SDPA 兼容适配**；工作台 TRELLIS.2 可独立选择已验证的原生 FlashAttention 轮子，与官方 Linux 环境仍有区别。Hi3D 会归一化尺寸并重建拓扑；不保证结果封闭、可打印或比粗模更准确，导出前应对比检查。

随包 TRELLIS Windows 扩展要求 **CUDA 计算能力≥8.6**，因此该阶段不支持 RTX 20 系列或 A100（8.0）。通过架构检查不代表显存足够或该型号已经验收。

## 许可与署名

原创集成代码使用 [MIT](LICENSE)；派生的社区 GPU UV 适配文件保留 [GPL-3.0](licenses/ComfyUI-GPL-3.0.txt)；UltraTex 在独立工作台运行时内另使用 GPL-3.0 的 Comfy 推理库与 **FLUX 非商业许可**底座，分别保留其许可；Hi3D 代码与权重使用 **Hi3D Open License v1.0** 并保留原始声明，编码器与运行时分别遵循各自许可。本项目为社区集成，详见 [NOTICE.md](NOTICE.md)。[Powered by Hi3D 1.0](https://www.hi3d.ai/)。

## T8star

[B站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线 AI 应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
