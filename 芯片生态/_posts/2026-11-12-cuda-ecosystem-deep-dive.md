---
layout: post
hidden: true
title: "CUDA 完整生态详解:从底层驱动到上层框架的全景梳理"
date: 2026-11-12 11:00:00 +0800
excerpt: "系统梳理 NVIDIA CUDA 生态的每一层:底层 Driver/Runtime API、PTX/SASS 编译链、核心数学库、CUTLASS 等模板库、TensorRT/NCCL 等 AI 推理与通信组件,再到 RAPIDS 数据科学与容器部署,帮助开发者建立完整的 CUDA 知识地图。"
---

> 本文是[国产 AI 芯片生态全景:SDK、框架适配与开发者社区指南]({% post_url 2026-11-12-ai-chip-ecosystem-guide %})的 CUDA 部分展开。总文给出各家芯片的横向速查,本文专注把 NVIDIA CUDA 生态逐模块讲透。

NVIDIA 的 CUDA 生态是当前 AI 训练与推理的事实基准,几乎所有国产 AI 芯片都以"兼容 CUDA 语义"为对齐目标。这篇文章把整个生态按层级拆开,逐个模块讲清楚职责、定位与典型用法,帮开发者建立一张完整的知识地图。

先用一张全景图概览整个软件栈的分层结构与自顶向下的调用链,后面各章再逐层展开:

![CUDA 软件栈架构全景:自顶向下 8 层主栈(高层框架/绑定 → AI 推理训练部署 → 中间库 → 执行内存管理 → Runtime API → Driver API → 内核驱动 → GPU 硬件),右侧为编译工具链、调试分析与编程模型三个旁路模块](/assets/chips/cuda-software-stack.png)

## 生态总览导图

<pre class="eco-map">
CUDA 生态
├── 底层基础     {% include tip.html id="driver-api" %} → {% include tip.html id="ptx" %}/{% include tip.html id="sass" %} → {% include tip.html id="nvvm-ir" %}
├── 编译工具     {% include tip.html id="nvcc" %} / {% include tip.html id="nvrtc" %} / {% include tip.html id="ptxas" %} / {% include tip.html id="nsight" %} / {% include tip.html id="sanitizer" right=true %}
├── 内存管理     {% include tip.html id="streams" %}/{% include tip.html id="events" %}/{% include tip.html id="graphs" %}/{% include tip.html id="vmm" %}/{% include tip.html id="gpudirect" %}
├── 数学库       {% include tip.html id="cublas" %} / {% include tip.html id="cudnn" %} / {% include tip.html id="cufft" %} / {% include tip.html id="cusparse" right=true %} / {% include tip.html id="cusolver" right=true %} / {% include tip.html id="cutensor" right=true %}
├── 模板库       {% include tip.html id="thrust" %} / {% include tip.html id="cub" %} / {% include tip.html id="cutlass" %} / {% include tip.html id="cute" %}
├── AI 推理      {% include tip.html id="tensorrt" %} / {% include tip.html id="tensorrt-llm" %} / {% include tip.html id="transformer-engine" %} / {% include tip.html id="triton-server" right=true %}
├── 多 GPU 通信  {% include tip.html id="nccl" %} / {% include tip.html id="nvshmem" %} / {% include tip.html id="nvlink" %} / {% include tip.html id="gpudirect-rdma" %}
├── 科学计算     {% include tip.html id="amgx" %} / {% include tip.html id="cuquantum" %} / {% include tip.html id="cudss" %} / {% include tip.html id="nvpl" right=true %}
├── 视觉媒体     {% include tip.html id="npp" %} / {% include tip.html id="nvjpeg" %} / {% include tip.html id="nvenc-nvdec" %} / {% include tip.html id="vpi" right=true %} / {% include tip.html id="optix" right=true %}
├── 语言绑定     {% include tip.html id="pycuda" %} / {% include tip.html id="numba" %} / {% include tip.html id="cupy" %} / {% include tip.html id="triton-dsl" %}
├── 数据科学     {% include tip.html id="rapids" %} (cuDF/cuML/cuGraph/RAFT)
└── 部署         {% include tip.html id="ngc" %} / {% include tip.html id="container-toolkit" %} / {% include tip.html id="triton-server" %}
</pre>

## 硬件架构发展历程

本文从支持tensor core 的Volta系列开始进行介绍芯片的发展历程

注: 表中 **SM 数写成"可用/物理"**: 如“SM 80/84”， 前者是用户实际会读出的数量，后者是整颗{% include tip.html id="die" %}上的数量（即实际物理数量），没有实际意义。 实际的使用上以前者为准 

| 架构 | 发布 | 代表产品 | 关键规格 |
|------|------|---------|---------|
| Volta (sm_70) | 2017.5 | V100 SXM2 | 支持 Tensor Core 1.0(FP16)、HBM2 16/32GB(900GB/s)、NVLink 2.0(300GB/s)、SM 80/84 |
| Turing (sm_75) | 2018.9 | T4 | 支持 Tensor Core 2.0(FP16/INT8/INT4)、GDDR6 16GB(320GB/s)、无 NVLink、SM 40/48 |
| Ampere (sm_80/86) | 2020.5 | A100 SXM | 支持 Tensor Core 3.0(TF32/BF16)、HBM2e 80GB(2039GB/s)、NVLink 3.0(600GB/s)、SM 108/128 |
| Hopper (sm_90) | 2022.3 | H100 SXM | 支持 Tensor Core 4.0(FP8)、HBM3 80GB(3350GB/s)、NVLink 4.0(900GB/s)、SM 132/144 |
| Blackwell (sm_100) | 2024.3 | B200 | 支持 Tensor Core 5.0(FP4/FP6)、HBM3e 192GB(8TB/s)、NVLink 5.0(1.8TB/s)、SM 148/160 |
| Blackwell Ultra (sm_103) | 2025.3 | B300 | 支持 Tensor Core 5.0 + 第二代 Transformer Engine(NVFP4)、HBM3e 288GB(8TB/s)、NVLink 5.0(1.8TB/s)、SM 148/160 |

规格均取各代**数据中心旗舰的 SXM 版本**,PCIe 版本会明显低一档——例如 H100 PCIe 是 HBM2e、2TB/s、SM 114/144。NVLink 带宽按官方口径算双向总和。

### 官方架构图

**Hopper(H100 / GH100,2022)**

![NVIDIA GH100 完整芯片框图:8 组 GPC、每 GPC 含多个 TPC/SM,中间 L2 Cache,两侧 HBM3 控制器,底部 NVLink](/assets/chips/nvidia-h100-full-gpu.png)

> 图:GH100 完整芯片框图(满配 144 个 SM)。顶部 PCIe 5.0 主机接口 + GigaThread 引擎,8 个 {% include tip.html id="gpc" %}(每个含多个 {% include tip.html id="tpc" %} 与 SM)环绕中央 L2 Cache,两侧为 HBM3 显存控制器,底部 High-Speed Hub 接 18 条 NVLink。来源:NVIDIA 官方博客 [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。

![NVIDIA H100 SM 内部架构:4 个处理块,每块含 Warp Scheduler、寄存器文件、INT32/FP32/FP64 单元与第四代 Tensor Core,底部 TMA + 256KB L1/Shared Memory](/assets/chips/nvidia-h100-sm.png)

> 图:H100 的 SM(流多处理器)内部结构。4 个处理块各含 Warp Scheduler/Dispatch、16K×32bit 寄存器文件、INT32/FP32/FP64 CUDA 核与第四代 Tensor Core;底部是后文「编程模型核心概念」一节介绍的 **TMA(Tensor Memory Accelerator)** 与 256KB L1/Shared Memory。来源:同上 NVIDIA 官方博客。

**Blackwell Ultra(B300 代,2025)**

![NVIDIA Blackwell Ultra GPU 芯片框图:双 die 经 10TB/s Die-to-Die 互联,每侧含多个 GPC 与 L2,外围 HBM3E 控制器,两侧 NVLink 与 NVLink-C2C](/assets/chips/nvidia-blackwell-ultra-chip.png)

> 图:Blackwell Ultra GPU 芯片框图。两颗 reticle 极限大小的 die 通过 10 TB/s 的 Die-to-Die 互联合成一颗逻辑 GPU,每侧多个 GPC + L2,外围 288GB HBM3E;左侧第五代 NVLink(1.8 TB/s),右侧 NVLink-C2C(900 GB/s 连 Grace CPU)。来源:NVIDIA 官方博客 [Inside NVIDIA Blackwell Ultra](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/)。

![NVIDIA Blackwell Ultra SM 内部架构:4 个处理块,每块含 64KB Tensor Memory(TMEM)与第五代 Tensor Core,底部 TMA + 256KB L1/Shared Memory](/assets/chips/nvidia-blackwell-ultra-sm.png)

> 图:Blackwell Ultra 的 SM 结构。相比 H100,每个处理块新增 **64KB Tensor Memory(TMEM)**,Tensor Core 升级到第五代(支持 NVFP4)。来源:同上 NVIDIA 官方博客。

---

## 一、驱动与编程模型

### 1. 驱动

驱动是整个 CUDA 生态里**唯一直接操作硬件**的软件。无论上层走 PyTorch、cuBLAS 还是 Runtime API,最终都收敛到 `libcuda.so` → 内核模块 → GPU硬件 这一条路。可以理解成驱动是连通软硬件之间的桥梁。
ps:对于硬件设备来说,操作系统下发的所有指令最终都要落到对设备寄存器的读写上。即使是有些免驱的设备,这条路径同样要经过内核里的驱动,只是不需要单独安装了，这种情况下，驱动要么已随内核一起发行,要么由一类设备共用的通用驱动承担。

#### 用户态与内核态

用户态的进程能够访问的资源受到了极大的控制，而运行在内核态的进程可以任意访问。一个进程可以运行在用户态也可以运行在内核态，那它们之间肯定存在用户态和内核态切换的过程。例如：C库接口malloc申请动态内存，malloc的实现内部最终还是会调用brk（）或者mmap（）系统调用来分配内存。

| | 用户态 | 内核态 |
|---|-------|-------|
| 谁在跑 | 应用程序、普通动态库 | 操作系统内核、驱动模块 |
| 能否直接访问硬件 | 不能 | 能({% include tip.html id="mmio" right=true %} 寄存器、中断、DMA) |
| 可见内存 | 只有本进程的虚拟地址空间 | 任意物理内存 |
| 崩溃后果 | 段错误,只死本进程 | kernel oops / panic,整机挂掉 |
| 如何进入 | 系统调用、`ioctl`、`mmap` 陷入内核 | — |

#### 驱动组成

**内核态模块**(Linux):

| 模块 | 核心职责 | 详细说明 |
|------|---------|---------|
| `nvidia.ko` | 驱动核心，内含 Resource Manager | **设备初始化**: 枚举 PCIe 上的 GPU，加载 GSP 固件，初始化硬件寄存器<br>**显存分配**: 管理 HBM/GDDR 物理内存池，维护空闲页链表，响应 `cuMemAlloc`<br>**通道与引擎**: 为每个进程分配硬件通道，绑定到 Compute/Copy/NVDEC 引擎，负责多进程调度<br>**中断处理**: 处理 GPU 中断，更新 event 状态，唤醒等待进程<br>**ECC 管理**: 读取 ECC 计数器，退役损坏显存页<br>**电源时钟**: 动态调整频率、功耗上限、P-State 切换<br>模块大小 30-50 MB，开源版 `nvidia-open.ko` 从 Turing 起可选，Blackwell 起主推 |
| `nvidia-uvm.ko` | 统一虚拟内存(UVM)，托管内存的按需页迁移 | **Page Fault 处理**: CPU/GPU 访问不在当前侧的托管内存时捕获 fault，启动页迁移<br>**迁移策略**: 按访问频率决定页归属，支持 `cudaMemPrefetchAsync` 预取<br>**Coherence 维护**: 保证 CPU 与 GPU 数据一致，多 GPU 跨卡同步<br>**显存超额**: 允许托管内存 oversubscribe，冷页换出到系统内存<br>依赖 `nvidia.ko`，数据中心高性能场景常禁用以避免 page fault 开销 |
| `nvidia-modeset.ko` | 显示模式设置(KMS) | **显示输出**: 控制 DP/HDMI 输出，设置分辨率/刷新率，处理热插拔<br>**Framebuffer**: 为控制台和桌面分配 framebuffer，管理 TTY 画面<br>**多显示器**: 处理扩展/镜像拓扑，与 X11/Wayland 协作<br>**数据中心**: 训练推理不需要，但发行版默认加载，可用 `modprobe.blacklist` 禁用 |
| `nvidia-drm.ko` | 对接 Linux DRM 框架 | **GEM/TTM**: 实现 DRM 显存管理接口，让 Mesa/Wayland 能分配显存、提交渲染<br>**PRIME**: 支持 NVIDIA 渲染 + Intel iGPU 输出（笔记本混合显卡）<br>**Wayland**: Wayland 合成器需要 DRM 才能直接操作显卡<br>数据中心不需要，但容器部署时为兼容性一起挂载 |
| `nvidia-peermem.ko` | GPUDirect RDMA 对等内存注册 | **显存注册**: 把 GPU 显存物理地址注册到 Linux RDMA 子系统(IB Verbs)<br>**Pin 页**: 防止已注册显存页被换出或移动，保证 RDMA 传输地址有效<br>**IB 协作**: 对接 Mellanox/Broadcom IB 驱动，实现 GPU→网卡→对端 GPU 零拷贝<br>**使用场景**: 多节点分布式训练(NCCL over IB)，需 IB 驱动 + 交换机支持，单机/NVLink 不需要 |

**用户态组件**:

| 组件 | 核心职责 | 详细说明 |
|------|---------|---------|
| `libcuda.so` | Driver API 实现，CUDA 入口 | **API 实现**: 实现所有 `cu*` 开头的 Driver API 函数（`cuInit`、`cuMemAlloc`、`cuLaunchKernel` 等）<br>**ioctl 转发**: 用户态调用经此库转为 ioctl 系统调用，陷入 `nvidia.ko`<br>**上下文管理**: 维护进程的 GPU 上下文句柄、设备指针映射表<br>**命令缓冲**: kernel launch 走快路径时，在用户态填充命令缓冲区后直接敲 doorbell<br>**版本检查**: 启动时检查驱动版本兼容性，不匹配则报 `driver version insufficient`<br>Runtime API (`libcudart.so`) 底层依赖此库，所有 CUDA 程序最终都要加载它 |
| `libnvidia-ptxjitcompiler.so` | PTX → SASS 运行时编译 | **JIT 编译**: 当 fatbin 中没有当前架构的 SASS 时，驱动调用此库把 PTX 编译成 SASS<br>**优化管道**: 包含寄存器分配、指令调度、循环展开等 GPU 专有优化 pass<br>**缓存管理**: 编译结果写入 `~/.nv/ComputeCache/<hash>/`，下次启动复用<br>**架构适配**: 支持所有 compute capability (sm_35 到 sm_100+)，同一份 PTX 可在不同代 GPU 上编译<br>体积 ~100 MB，包含完整的编译器后端。这是首次运行慢的根源——第一次编译需要几秒到几十秒 |
| `libnvidia-ml.so` | NVML 管理库，监控数据源 | **硬件监控**: 读取温度、功耗、风扇转速、时钟频率、GPU 利用率、显存占用<br>**进程查询**: 列出当前使用 GPU 的进程 PID、显存占用、运行时长（`nvidia-smi` 的进程表来自此）<br>**配置管理**: 设置功耗上限、时钟锁定、持久化模式、ECC 开关<br>**拓扑查询**: NVLink 连接状态、PCIe 拓扑、NUMA 亲和性<br>**事件通知**: 注册回调监听 ECC 错误、温度告警、XID 事件<br>Python 绑定: `pynvml` / `py3nvml`，Prometheus 等监控系统通过此库采集指标 |
| `libnvidia-encode.so`<br>`libnvidia-decode.so` | NVENC/NVDEC 硬件编解码 | **NVENC (编码)**: H.264/H.265/AV1 硬件编码，视频录制、推流、转码场景<br>**NVDEC (解码)**: 视频解码到 GPU 显存，避免 CPU 解码后再拷贝<br>**零拷贝路径**: 解码后直接送 CUDA kernel 处理（视频分析、CV 预处理），编码前直接从 kernel 输出取数据<br>**多流并发**: 单卡支持多路编解码（H100 支持 5 路 4K 编码），共享编解码引擎<br>FFmpeg 通过 `nvenc`/`cuvid` 滤镜调用，PyTorch 视频读取也可走此路径（`torchvision.io` + GPU decode） |
| `nvidia-persistenced` | 持久化模式守护进程 | **避免冷启动**: 未开启时，第一次 `cudaSetDevice` 需要初始化硬件、加载 GSP 固件，耗时 1-5 秒<br>**驻留上下文**: 守护进程启动后持有一个空上下文，保持 GPU 初始化状态，后续进程秒开<br>**适用场景**: 推理服务、交互式开发、频繁启停的任务。训练任务通常长运行不需要<br>**启动命令**: `sudo nvidia-persistenced --user <user>`，或在 `/etc/systemd/system/` 配置 service<br>代价: 每张卡占 ~200 MB 显存。多租户环境建议按需开启，避免空闲卡也被占用 |
| `nvidia-fabricmanager` | NVSwitch Fabric 配置管理 | **NVSwitch 初始化**: 配置 NVSwitch 交换芯片的路由表、链路训练、拓扑发现<br>**多 GPU 互联**: DGX/HGX 系统中，8 卡通过 NVSwitch 全互联（每对卡 900 GB/s），它不起来卡间通信会失败<br>**Fabric 健康监控**: 检测 NVLink 链路错误、带宽降级、重训练事件<br>**必需场景**: NVL72 (72 卡机柜)、DGX H100/B200、HGX 服务器。普通 PCIe 卡或 2-4 卡 NVLink 直连不需要<br>启动: `sudo nv-fabricmanager`，或 systemd service。日志在 `/var/log/fabricmanager.log`，启动失败看这里排查 |

用户态到硬件之间并非两段,中间还隔着一层 {% include tip.html id="gsp" %}。Blackwell 起官方主推开源内核模块,也是以它为前提:

```
用户态 libcuda.so  →  内核态 nvidia.ko  →  GPU 上的 GSP 固件  →  硬件
```

#### 驱动的核心功能

**调度、隔离与错误处理。** 通道到各引擎(Compute / Copy / NVDEC)的分派、进程间的时间片轮转与抢占、MPS 与 MIG 的隔离,以及 ECC、XID 上报、显存页退役,和不可纠正错误之后的 context 作废语义。

**监控。** NVML 提供温度、功耗、时钟、利用率与进程清单,`nvidia-smi` 的全部数据来自这里。

**多卡互联。** P2P 建链与地址互映射、GPUDirect RDMA 的显存注册、与 Fabric Manager 协同配置 NVSwitch,详见后文"十、多 GPU / 多节点并行"章节。

驱动的其他核心职能(上下文管理、显存分配、代码加载、工作提交)在后续章节展开:编译工具链讲代码加载与 JIT,Runtime 讲 API 封装与执行模型。

#### nvidia-smi

最底层的接口,直接与 GPU 驱动交互。
- 获取到芯片基本信息，如内存，功率，温度等等
- PCIe 实时吞吐:TX/RX 带宽(nvidia-smi dmon)
- NVLink / NVSwitch （nvidia-smi nvlink -s）;H800 8 卡机经 NVSwitch 全互联,由 Fabric Manager 管理
- MIG(Multi-Instance GPU)把一张卡硬件分区成多个隔离实例(SM/L2/显存/带宽物理隔离)；nvidia-smi mig -lgip
- ECC（Error-Correcting Code）：纠错码。显存(以及片上 SRAM)在高温、高负载等因素下,偶尔会有某个 bit 莫名翻转(0→1 或 1→0),叫"软错误/位翻转"，分为两类：    
          0、用法nvidia-smi -q -d ECC(看可纠正/不可纠正错误计数);nvidia-smi --query-gpu=ecc.errors.uncorrected.aggregate.total --format=csv      
          1、Correctable(可纠正):自动修好了,任务照跑,但计数一直涨说明这张卡显存开始不稳,要留意。     
          2、Uncorrectable(不可纠正):纠不了,通常直接让任务崩/报错,甚至 Xid error。（可能是硬件问题）
- 虚拟化：核心目的:让一张(或多张)物理 GPU 被多个虚拟机/多个租户/多个任务共享或隔离使用。NVIDIA 有四条路线,从"整卡给一个"到"一卡切多份",按隔离强弱和场景:    
1. Passthrough(直通)—— 最简单

整张物理 GPU 通过 VFIO 直接"穿透"给一个 VM,VM 里装正常驱动,就像物理机独占。
- 场景:一个 VM 要整卡算力,不共享。
- 不要 License,配置简单。

2. vGPU(软件切分)—— 需要 License

在 hypervisor(KVM/ESXi 等)装 vGPU 宿主驱动,把一张卡按 profile(如 A100-10C,数字是显存 GB)时间片轮转分给多个 VM。
- 场景:云桌面(VDI)、多租户共享一张卡做轻量推理。
- 要付费 License,VM 里的 guest 驱动要连 License Server。

3. SR-IOV(硬件级直通切分)

PCIe 硬件特性,把一张物理卡(PF)在硬件上拆成多个 VF(虚拟功能),每个 VF 直通给一个 VM。是 vGPU 和 MIG-backed vGPU 的底层硬件基础(Ampere 及以后数据中心卡)。

4. MIG-backed vGPU

MIG 硬件分区 + vGPU 虚拟化结合,每个 vGPU 绑一个 MIG 实例 → 既虚拟化又硬件隔离。

- MIG：MIG = Multi-Instance GPU,多实例 GPU。把一张物理卡在硬件上切成多个互相隔离的"小 GPU",每个实例有自己独享的 SM(计算单元)、L2 缓存、显存、显存带宽——物理隔离,互不干扰。

和"用 CUDA_VISIBLE_DEVICES 让多个进程共用一张卡"的本质区别:
- 共用一张卡:进程互相抢 SM 和带宽,一个跑飞会拖慢别的,性能不确定。
- MIG:每个实例是硬切分的,A 实例的任务完全影响不到 B 实例,性能确定、故障隔离。

H800(Hopper)支持 MIG,一张卡最多切 7 份。profile 用 "计算单元数 g + 显存 GB" 表示,比如:
- 1g.10gb(1/7 算力 + 10GB)
- 2g.20gb、3g.40gb、7g.80gb(整卡)

常用命令:
nvidia-smi -mig 1                 # 开启 MIG 模式(需重置 GPU)
nvidia-smi mig -lgip              # 列出可用的 GPU 实例 profile
nvidia-smi mig -cgi 1g.10gb -C    # 创建一个 1g.10gb 实例
nvidia-smi                        # MIG 开启后,每个实例显示成独立"设备"

### 2. 编程模型核心概念

### 线程层次

```
Grid → Block → Warp(32 线程)→ Thread
```

- **Thread**:最小执行单元
- **Warp**:32 个 thread 的调度单位,同一 warp 内 SIMT 执行
- **Block**:共享 Shared Memory 和 `__syncthreads()`
- **Grid**:一次 kernel launch 的全部 blocks

这套层次在代码里的样子:

```cpp
__global__ void saxpy(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // 算出全局线程号
    if (i < n) y[i] = a * x[i] + y[i];               // 边界判断不能省
}

// host 侧
int block = 256;                       // 每 block 的线程数,取 32 的整数倍
int grid  = (n + block - 1) / block;    // 向上取整,保证覆盖 n 个元素
saxpy<<<grid, block>>>(n, 2.0f, d_x, d_y);
```

这几行里藏着四条规则:

**全局线程号要自己算。** CUDA 只给你 `blockIdx`(当前 block 的编号)、`blockDim`(每 block 多少线程)和 `threadIdx`(block 内的编号),拼成全局索引是你的事。

**边界判断必须写。** `grid` 是向上取整的,最后一个 block 多半有线程越界,少了 `if (i < n)` 就是写坏内存。

**block 大小取 32 的倍数。** warp 是 32 线程的调度粒度,取 100 这种数会让最后一个 warp 只有 4 个线程干活,其余 28 个空转。常用 128/256/512,具体最优值要实测。

**一个 block 整体驻留在一个 SM 上。** 所以 `__syncthreads()` 只能同步 block 内部,跨 block 没有同步原语(Hopper 的 cluster 是例外)。block 大小同时决定了每 SM 能驻留几个 block,也就决定了 occupancy。

还有一条不在代码里但更要紧的:**同一个 warp 里的 32 个线程共用一个程序计数器**。如果它们走进了不同的 `if` 分支,硬件只能把两条分支**串行**执行一遍,各自屏蔽不参与的线程,这就是 warp divergence。所以条件判断尽量让整个 warp 走同一侧——按 `threadIdx.x / 32` 分支比按 `threadIdx.x % 2` 分支快得多。

延伸阅读:[CUDA C++ Programming Guide — Programming Model](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)。

### 内存层次

| 层级 | 访问范围 | 延迟 | 容量 |
|------|---------|------|------|
| Register | 单 thread | ~1 cycle | 有限(sm_90: 255/thread) |
| Shared Memory / L1 | Block 内 | ~32 cycle | 164KB/SM (H100) |
| L2 Cache | 全 GPU | ~200 cycle | 50MB (H100) |
| Global Memory (HBM) | 全 GPU | ~600 cycle | 80GB (H100 SXM) |
| Constant Memory | 全 GPU(只读) | 广播时=register | 64KB |
| Texture Memory | 全 GPU(只读,空间局部性缓存) | 同 L1 | — |

各层在代码里怎么声明,一个 3 点 stencil 就能全用上:

```cpp
__constant__ float coeff[3];                 // constant memory,host 侧用 cudaMemcpyToSymbol 写入

__global__ void stencil(const float* in, float* out, int n) {
    __shared__ float tile[258];              // shared memory,block 内共享
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int lid = threadIdx.x + 1;
    float acc = 0.0f;                        // register,每个线程私有一份

    tile[lid] = in[gid];                     // global → shared
    if (threadIdx.x == 0) {                  // 由 0 号线程补齐左右halo
        tile[0]   = in[gid - 1];
        tile[257] = in[gid + blockDim.x];
    }
    __syncthreads();                         // 等 block 内所有写入完成

    for (int k = 0; k < 3; ++k) acc += coeff[k] * tile[lid + k - 1];
    out[gid] = acc;
}
```

写 kernel 时真正影响性能的是下面三条,每一条都对应内存层次里的一个硬件细节:

**合并访存(coalescing)。** 同一个 warp 的 32 个线程如果访问连续地址,硬件能合并成少数几个事务;如果地址跳着走,就退化成 32 次独立访存,带宽直接掉一个数量级。上面 `in[gid]` 是连续的,所以这一步是合并的;把它改成 `in[gid * 2]` 性能立刻减半。

**bank conflict。** Shared Memory 分成 32 个 bank,同一 warp 内若有多个线程访问同一 bank 的不同地址,访问会被串行化。典型触发场景是二维数组按列访问,常见解法是给每行多padding 一个元素(`tile[32][33]`)把访问错开。

**动态共享内存。** 上面 `tile` 的大小是编译期常量。如果要运行时决定,用 `extern __shared__ float tile[];` 声明,并在启动时通过第三个参数给出字节数:`kernel<<<grid, block, bytes>>>()`。超过默认 48KB 的话还要先调 `cudaFuncSetAttribute` 提高上限。

延伸阅读:[CUDA C++ Best Practices Guide — Memory Optimizations](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#memory-optimizations)。

### 执行模型新特性(Hopper/H100)

- **TMA(Tensor Memory Accelerator)**:专用异步 bulk 数据搬运引擎,从 global → shared,无需 thread 参与地址计算
- **warpgroup MMA**:4 个 warp 协作完成 wgmma 指令,吞吐是 Ampere 的 2×
- **Thread Block Cluster**:多个 block 组成 cluster,共享 Distributed Shared Memory(DSMEM),跨 SM 低延迟通信

Cluster 是这三者里唯一改变了编程模型的——它在 Grid 和 Block 之间插进了一层新的层次,也第一次让**跨 block 通信**成为可能:

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void __cluster_dims__(2, 1, 1) kernel(float* out) {
    __shared__ float smem[256];
    cg::cluster_group cluster = cg::this_cluster();

    smem[threadIdx.x] = threadIdx.x;
    cluster.sync();                                   // 同步整个 cluster,而非单个 block

    // 直接读另一个 block 的 shared memory
    unsigned peer = cluster.block_rank() ^ 1;
    float* remote = cluster.map_shared_rank(smem, peer);
    out[threadIdx.x] = remote[threadIdx.x];
}
```

在此之前,两个 block 想交换数据只能绕道 global memory,现在可以直接映射到对端 SM 的 shared memory 上读写,延迟低一个量级。代价是一个 cluster 内的 block 必须被调度到同一个 GPC 内,所以 cluster 不能开太大(可移植的上限是 8)。

TMA 和 wgmma 则相反,**基本不出现在手写 CUDA C++ 里**。它们没有对应的 C++ intrinsic,要用就得内联 PTX(`cp.async.bulk.tensor`、`wgmma.mma_async`),而且必须用 `-arch=sm_90a` 这个带 `a` 后缀的架构目标才能编译。实际工程里它们几乎总是通过 CUTLASS/CuTe 或 Triton 间接用上——这也是为什么 Hopper 时代"手写 kernel 打不过模板库"的说法开始成立。

延伸阅读:NVIDIA 官方博客 [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。

---

### Cooperative Groups

CUDA 9 引入的编程模型扩展，把同步边界从固定的 block 级推广到灵活的"协作组"抽象，支持 warp、block、grid 乃至多 kernel 范围的同步。

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void kernel(float* data) {
    auto block  = cg::this_thread_block();   // 等价于传统 __syncthreads()
    auto warp   = cg::tiled_partition<32>(block);
    auto tile16 = cg::tiled_partition<16>(block);

    // warp 内规约
    float val = data[threadIdx.x];
    for (int offset = warp.size()/2; offset > 0; offset >>= 1)
        val += warp.shfl_down(val, offset);

    block.sync();   // 显式 block 同步
}
```

Grid 级同步需要用 `cudaLaunchCooperativeKernel` 启动，且对 SM 数量有限制（kernel 必须能同时驻留所有 SM）。Persistent Kernel、动态并行、以及第二章 Hopper 节提到的 Thread Block Cluster，底层都依赖 Cooperative Groups 的同步语义。

延伸阅读：[Cooperative Groups 官方文档](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups)。

---

## 二、编译工具链

#### 导读：编译流程

![NVCC 编译流程：.cu 源代码分为 Host Code 和 Device Code 两路，Host Code 经 X86 汇编生成 Object，Device Code 经 PTX → cubin(SASS) → Fat Binary，两路最终合并成 Object 再链接为 Executable ELF](/assets/chips/nvcc-compilation-flow.svg)

**编译（Compilation）**是把人写的源代码变成机器能执行的二进制的过程。如上图，`nvcc` 把一个 `.cu` 文件拆成两路并行处理：

- **Host Code（蓝色）**：CPU 侧代码，转交系统编译器（g++/clang），走普通的 C++ 编译路径，产出 x86 Object 文件。
- **Device Code（绿色）**：GPU 侧 kernel，经过 `cicc` → PTX → `ptxas` → cubin(SASS) → Fat Binary 这条链，产出包含 GPU 机器码的 Fat Binary。图中红框标出了 PTX 这一层，因为它是整条链里最关键的中间站：PTX 是与具体硬件无关的虚拟 GPU 汇编，可以在运行时 JIT 编译为任意新架构的 SASS，这正是 CUDA 能跨代兼容的根本原因。

两路产物最后合并成一个 Object，再链接为最终的 Executable ELF。整条编译流水线抽象层次逐步降低：C++ 语义 → 虚拟寄存器的 PTX → 物理寄存器的 SASS，越靠后越贴近硬件，也越难改动。

**反汇编（Disassembly）**是编译的逆向，但只能逆到汇编层：把二进制机器码翻译回人类可读的汇编文本。对 CUDA 来说，就是把 cubin 里的 SASS 机器码还原成带助记符的指令序列。这个过程几乎无损——汇编与机器码之间一一对应，信息没有丢失。

它和**反编译（Decompilation）**不是一回事。反编译要从机器码还原回高层语言（比如 C++），需要重建变量名、控制流、数据类型，信息损失大，GPU 代码更是如此。CUDA 生态里的 `cuobjdump` 和 `nvdisasm` 做的都是**反汇编**，产物是 SASS 汇编文本或 PTX 文本，不是 `.cu` 源代码。反汇编的典型用途：排查 occupancy 瓶颈（数寄存器数量）、验证编译器是否生成了预期的向量化或异步拷贝指令、对比优化前后的指令差异。

#### 中间表示层：NVVM IR、PTX、SASS

编译链中有三个关键的中间层，从高到低分别是：

```
.cu  →[cicc]→  NVVM IR  →[libNVVM]→  PTX  →[ptxas]→  SASS
```

**NVVM IR** 是基于 LLVM IR 的中间表示，也是 `libNVVM` 编译器后端的输入格式。它在整条编译链里的位置比 PTX 更靠前：`nvcc` 内部的设备端前端 `cicc` 先把 `.cu` 降到 NVVM IR，再由 libNVVM 生成 PTX。

它的意义在于**给第三方编译器留了一个接入点**。任何已经基于 LLVM 的语言或框架——Numba、Julia、MLIR、Triton 的早期后端——都不必自己生成 PTX 文本，只要产出符合 NVVM 规范的 LLVM IR，剩下的交给 libNVVM。这也是为什么 Python 写的 kernel 能编译成 GPU 代码：Numba 的 `@cuda.jit` 走的正是这条路。

NVVM IR 不是任意的 LLVM IR，而是一个**受约束的子集加一组约定**：地址空间有固定编号(1 是 global、3 是 shared、4 是 constant、5 是 local)，GPU 专有能力通过 `llvm.nvvm.*` intrinsic 暴露，kernel 入口靠 `nvvm.annotations` 元数据标记。

**PTX（Parallel Thread Execution）** 是 CUDA 的虚拟机指令集架构，可以把它视为 NVIDIA GPU 计算平台的汇编语言。

- 类似 LLVM IR，跨 GPU 架构可移植
- 可用 NVRTC 在运行时从 PTX JIT 编译为 SASS
- 是 `nvcc` 中间产物，也可手写嵌入 `.cu` 文件

一个 `out[i] = in[i] + 1.0f` 的 kernel，PTX 大致是这样：

```ptx
.visible .entry _Z3addPf(
    .param .u64 _Z3addPf_param_0
)
{
    .reg .f32       %f<3>;
    .reg .b64       %rd<3>;

    ld.param.u64    %rd1, [_Z3addPf_param_0];
    cvta.to.global.u64      %rd2, %rd1;
    ld.global.f32   %f1, [%rd2];
    add.f32         %f2, %f1, 0f3F800000;
    st.global.f32   [%rd2], %f2;
    ret;
}
```

自己生成一份：`nvcc -ptx kernel.cu -o kernel.ptx`

**SASS（Shader Assembly）** 是 GPU 真正执行的原生机器码，由 `ptxas` 从 PTX 编译而来，与具体架构绑定（`sm_80`、`sm_90` 等）。如果说 PTX 是 CUDA 的"汇编语言"，那 SASS 才是这颗芯片的汇编语言——PTX 还要再翻译一次，SASS 直接送进 SM 执行。

同一个 kernel 编到 `sm_80` 之后大致是：

```
        /*0000*/     MOV R1, c[0x0][0x28] ;
        /*0010*/     S2R R0, SR_CTAID.X ;
        /*0020*/     ULDC.64 UR4, c[0x0][0x118] ;
        /*0030*/     IMAD R0, R0, c[0x0][0x0], R3 ;
        /*0040*/     IMAD.WIDE R2, R0, R5, c[0x0][0x160] ;
        /*0050*/     LDG.E R0, [R2.64] ;
        /*0060*/     FADD R0, R0, 1 ;
        /*0070*/     STG.E [R2.64], R0 ;
        /*0080*/     EXIT ;
```

和 PTX 对照着看，三处差别最明显：

**寄存器是实的。** `R0`、`R1` 是编号固定的物理寄存器，不再是 PTX 里数量无限的 `%f1`。所以**只有看 SASS（或 `ptxas -v`）才知道一个 kernel 真实用了多少寄存器、会不会限制 occupancy**。

**多了常量存储访问。** `c[0x0][0x28]`、`c[0x0][0x160]` 是 constant bank，kernel 参数、grid 维度这些都由驱动预先放在这里，kernel 启动时不是"传参"而是读常量存储。

**指令是这一代硬件专有的。** `LDG`（global load）、`STG`、`S2R`（读特殊寄存器）、`ULDC`（uniform 常量加载，Turing 起才有）。每代架构的指令集都会变，NVIDIA 也不提供完整的 SASS 指令手册，只在 CUDA Binary Utilities 里列出助记符。

实际调优时最常从 SASS 里找这几样东西：`HMMA` / `IMMA` 确认 Tensor Core 指令有没有真的生成；`LDG.E.128` 确认访存有没有被向量化；**`STL` / `LDL` 则是坏消息——它们是 local memory 访问，意味着寄存器不够用、发生了 spill**。

生成和查看命令：

```bash
# PTX
nvcc -ptx kernel.cu -o kernel.ptx

# SASS
nvcc -cubin -arch=sm_80 kernel.cu -o kernel.cubin
cuobjdump -sass kernel.cubin      # 反汇编
nvdisasm -c kernel.cubin          # 带控制流的反汇编

# NVVM IR (通过 Numba)
from numba import cuda
@cuda.jit
def add(out):
    i = cuda.grid(1)
    out[i] += 1.0
print(add.inspect_llvm())   # NVVM IR
print(add.inspect_asm())    # PTX
```

延伸阅读：[Understanding PTX](https://developer.nvidia.cn/blog/understanding-ptx-the-assembly-language-of-cuda-gpu-computing/)、[CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/)、[NVVM IR Specification](https://docs.nvidia.com/cuda/nvvm-ir-spec/)。

#### cubin 与 fatbinary

**cubin（CUDA Binary）**是针对**单一具体架构**的 device 机器码，本质上是 ELF 格式，里面是 SASS 指令。

特点：
- **架构绑定**：sm_80 的 cubin 只能在 Ampere 上跑，拿到 Hopper 上直接报错
- **不可移植**：SASS 指令集随架构变化，没有向后兼容承诺
- **加载即执行**：驱动拿到 cubin 不需要再编译，直接加载，启动延迟最低

**fatbinary** 是把**多份 cubin + 可选的 PTX** 打包在一起的容器，格式私有。

```
fatbinary 内部结构：
├── cubin  sm_80  (Ampere SASS)
├── cubin  sm_90  (Hopper SASS)
└── PTX    compute_80  (兜底，供未来架构 JIT)
```

NVCC 内部用 `fatbinary` 工具合并这些产物，最终把 fatbinary 以数据段（`.nv_fatbin`）形式嵌入 host 的 ELF 可执行文件。

**运行时选择逻辑**

CUDA Driver 在 `cuModuleLoad` 时扫描 fatbinary，选择逻辑：

```
当前 GPU 是 sm_89?
  ├─ fatbinary 里有 sm_89 cubin? → 直接用
  ├─ 有 PTX (compute_80)? → JIT 编译成 sm_89 SASS，缓存到 ~/.nv/ComputeCache
  └─ 什么都没有 → CUDA_ERROR_NO_BINARY_FOR_GPU
```

注意：cubin **不能向下兼容**（sm_90 的 cubin 不能跑在 sm_80 上），PTX **可以向前兼容**（compute_80 的 PTX 可以 JIT 成 sm_90 的 SASS，只是用不上新架构特性）。

**什么时候会生成 cubin / fatbinary**

| 场景 | cubin | fatbinary |
|------|-------|-----------|
| 普通 `nvcc` 编译 | 内部中间产物，不落盘 | 嵌入最终 ELF，不单独落盘 |
| 显式标志 | `nvcc -cubin` 或 `ptxas` 直接调用 | `nvcc -fatbin` |
| 保留中间产物 | `nvcc --keep` | `nvcc --keep` |
| 典型用途 | 反汇编/分析 SASS、自定义加载 | 多架构分发、手动设备代码加载 |

实际开发中大多数人从不直接接触这两种文件——`nvcc` 把整个流程封装好，cubin 和 fatbinary 都作为内部产物被消化掉，最终只看到一个可执行文件或 `.so`。只有做底层分析（性能调优看 SASS）或自定义运行时加载时才会显式操作它们。

### 1. NVCC
NVIDIA 的 CUDA 编译器驱动,不是真正的编译器前端。
- 拆分 host 代码(转给 g++/clang)和 device 代码(转给 `cicc`/`ptxas`)
- 核心流程:`.cu` → `cicc`(NVVM IR)→ `ptxas`(SASS/cubin)→ fatbinary → 嵌入可执行文件
- 重要参数:`-arch=sm_90`(实体架构)、`-gencode`(多架构 fatbin)、`--ptxas-options=-v`(寄存器/shared mem 用量)

日常用到的四条命令:

```bash
nvcc -arch=sm_90 -o app main.cu                    # 只为 Hopper 生成

nvcc -gencode arch=compute_80,code=sm_80 \
     -gencode arch=compute_90,code=sm_90 \
     -gencode arch=compute_90,code=compute_90 \
     -o app main.cu                                # 两份 SASS + 一份 PTX 兜底

nvcc --ptxas-options=-v -arch=sm_90 -c kernel.cu   # 打印寄存器与 shared mem 用量
nvcc --dryrun -arch=sm_90 main.cu                  # 只打印它内部会调哪些程序,不真编译
```

第二条里 `code=sm_90` 与 `code=compute_90` 的区别前面讲过:前者产出 SASS,后者产出 PTX。**最后那行 PTX 是给未来架构兜底的**,少了它,换新卡就是 `no kernel image is available for execution on the device`。PyTorch 源码编译时写的 `TORCH_CUDA_ARCH_LIST="9.0+PTX"`,那个 `+PTX` 就是在加这一行。

`--dryrun` 是理解 `nvcc` 最直接的办法,它会把内部的每一步原样打印出来:

```
#$ cicc ... -o kernel.ptx                     # .cu → NVVM IR → PTX
#$ ptxas -arch=sm_90 kernel.ptx -o kernel.cubin  # PTX → SASS
#$ fatbinary --create=kernel.fatbin ...        # 打包多架构产物
#$ gcc ... -c kernel.cpp1.ii                   # host 代码交给系统编译器
#$ nvlink / g++ ...                            # 链接
```

可以看到 `nvcc` **本身不编译任何代码**,它只是按顺序调用 `cicc`、`ptxas`、`fatbinary` 和系统编译器——所谓"编译器驱动"就是这个意思。

延伸阅读:[NVCC 官方文档](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)。

### 2. NVRTC(NVIDIA Runtime Compilation)
在运行时把 CUDA C++ 字符串编译为 PTX 或 cubin。
- TensorRT、Triton、JAX XLA 等框架的 JIT 编译依赖它
- 支持 C++17,可在运行时根据 shape/dtype 特化 kernel

典型用法是"拼字符串 → 编译 → 加载":

```cpp
const char* src = R"(
extern "C" __global__ void scale(float* y, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= a;
})";

nvrtcProgram prog;
nvrtcCreateProgram(&prog, src, "scale.cu", 0, nullptr, nullptr);
const char* opts[] = {"--gpu-architecture=compute_90", "-std=c++17"};
nvrtcCompileProgram(prog, 2, opts);               // 失败时用 nvrtcGetProgramLog 取错误

size_t sz; nvrtcGetPTXSize(prog, &sz);
std::vector<char> ptx(sz);
nvrtcGetPTX(prog, ptx.data());                    // 产物是 PTX 文本

CUmodule mod; CUfunction fn;                      // 加载只能走 Driver API
cuModuleLoadData(&mod, ptx.data());
cuModuleGetFunction(&fn, mod, "scale");
```

三个要点。**产物是 PTX 或 cubin,不是可执行文件**,所以加载必须用 Driver API 的 `cuModuleLoadData`——这正是前面说"框架为什么还要直接用 Driver API"的典型场景。**kernel 必须加 `extern "C"`**,否则 C++ name mangling 会让 `cuModuleGetFunction` 按名字找不到它(或者用 `nvrtcAddNameExpression` 查出 mangled name)。**编译是在进程内完成的**,不需要机器上装 `nvcc`,这是 NVRTC 相对"调用 nvcc 落盘"方案的根本优势。

延伸阅读:[NVRTC 官方文档](https://docs.nvidia.com/cuda/nvrtc/)。

### 3. ptxas
PTX → SASS 汇编器,`nvcc` 内部调用,也可独立使用。
- `--verbose` 输出寄存器数、shared mem 占用、spill 量

**寄存器分配和指令调度都发生在这一步**,所以它的输出是判断 kernel 资源占用的第一手依据:

```
ptxas info    : Compiling entry function '_Z6stencilPKfPfi' for 'sm_90'
ptxas info    : Function properties for _Z6stencilPKfPfi
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 1032 bytes smem, 380 bytes cmem[0]
```

四个数字的读法:

| 字段 | 含义 | 看它干什么 |
|------|-----|-----------|
| `Used N registers` | 每线程寄存器数 | 决定 occupancy。每 SM 寄存器总量固定(通常 64K 个),用得越多能驻留的 warp 越少 |
| `spill stores / loads` | 寄存器溢出到 local memory 的字节数 | **非 0 就是警告信号**,说明寄存器不够,访存退化到显存,对应 SASS 里的 `STL`/`LDL` |
| `N bytes smem` | 静态 shared memory 占用 | 同样限制 occupancy,与寄存器是两条独立的约束 |
| `cmem[0]` | 常量存储占用 | 主要是 kernel 参数,一般不用管 |

寄存器压力太大时有两种压法:编译期加 `-maxrregcount=N` 全局限制,或者在 kernel 上写 `__launch_bounds__(256, 4)` 告诉编译器"每 block 256 线程、每 SM 至少驻留 4 个 block",让它按这个目标分配。两者都是用更多 spill 换更高 occupancy,**哪个划算必须实测**。

延伸阅读:[NVCC 文档 — ptxas 选项](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#ptxas-options)。

### 4. cuobjdump / nvdisasm
反汇编工具,查看 fatbin 内的 PTX 和 SASS。

两者分工不同:**`cuobjdump` 处理的是可执行文件或库这类"容器"**,能列出里面打包了哪些架构的产物;**`nvdisasm` 只认 cubin**,但反汇编能力更强,能输出控制流图。

```bash
cuobjdump -lelf -lptx app          # 列出 fatbin 里有哪些架构的 SASS 和 PTX
cuobjdump -sass app                # 反汇编其中的 SASS
cuobjdump -ptx  app                # 导出其中的 PTX
cuobjdump -xelf all app            # 把每个架构的 cubin 抽出来存成文件

nvdisasm -c kernel.cubin           # 带控制流标注的反汇编
nvdisasm -cfg kernel.cubin | dot -Tpng -o cfg.png   # 直接出控制流图
```

最常用的其实是第一条。排查"换卡跑不起来"时,先看二进制里到底带了什么:

```
$ cuobjdump -lelf -lptx libmylib.so
ELF file    1: mylib.sm_80.cubin
ELF file    2: mylib.sm_90.cubin
PTX file    1: mylib.compute_90.ptx
```

这个输出说明它能在 sm_80、sm_90 上直接跑,在更新的架构上则靠那份 `compute_90` 的 PTX 做 JIT。如果某张卡两样都对不上,就会报 `no kernel image is available`。

延伸阅读:[CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/)。

### 5. Nsight 性能分析工具(ncu / nsys)
NVIDIA 的两款性能分析器,层级互补:nsys 先做系统级定位,ncu 再做单 kernel 下钻。

**ncu 与 nsys**

- Nsight Systems(nsys)—— 系统级时间线分析器
- CPU + GPU 时间线,CUDA stream、kernel、memcpy、NVTX range 全景,适合分析 CPU-GPU overlap 问题、stream 并发度、kernel 启动/通信瓶颈,开销低,可近实时采集整个应用
- 命令行:`nsys profile --trace=cuda,nvtx ./app`

- Nsight Compute(ncu)—— 逐 kernel 硬件性能分析器(替代旧版 nvprof)
- 采集 HW counter:SM occupancy、memory throughput、warp stall 分布、L1/L2 hit rate,Roofline 分析、Source Correlation(SASS ↔ 源码行),开销高,单 kernel 常需重放上百次
- 命令行:`ncu --set full -o profile.ncu-rep ./app`

**核心区别**

| 维度 | **nsys** (Nsight Systems) | **ncu** (Nsight Compute) |
|------|---------------------------|--------------------------|
| 定位 | 系统级 timeline 分析 | 单 kernel 微观分析 |
| 粒度 | 整个应用的时间线 | 单个 CUDA kernel 内部 |
| 关注点 | CPU/GPU 协同、调度、数据流 | SM 占用率、访存、指令、warp 效率 |
| 开销 | 低(可近实时采集) | 高(单 kernel 常需重放上百次) |
| 输出 | timeline (.nsys-rep) | kernel 指标报告 (.ncu-rep) |

**nsys 看什么(宏观)**

- kernel / memcpy / API 调用的时间线和先后关系
- CPU 和 GPU 之间的空隙(GPU 是否被喂饱、是否在等 CPU)
- H2D/D2H 拷贝与计算是否重叠、stream 并发情况
- NCCL 通信、CUDA API 阻塞、同步等待
- 回答"时间花在哪、瓶颈在哪个阶段"

**ncu 看什么(微观)**

- 单个 kernel 的 SM / 显存带宽利用率(Roofline)
- compute-bound 还是 memory-bound
- warp stall 原因、寄存器/shared memory 占用、occupancy
- 访存合并、L1/L2 命中率、指令吞吐
- 回答"这个 kernel 为什么慢、怎么优化"

**配合用法**:先用 nsys 跑全程找出耗时最多/调用最频繁的 kernel,再用 ncu 单独深挖那几个热点 kernel 定位具体瓶颈,避免一上来就对所有 kernel 做高开销的 ncu 采集。

#### nsys 输出字段说明

nsys 生成 `.nsys-rep`,常用 `nsys stats report.nsys-rep` 导出几张表。

**CUDA GPU Kernel Summary(`gpukernsum`)—— 看哪个 kernel 耗时:**

| 字段 | 含义 |
|------|------|
| `Time(%)` | 该 kernel 占 GPU 总时间百分比 —— **先看这列找热点** |
| `Total Time` | 累计耗时 |
| `Instances` / `Calls` | 调用次数 |
| `Avg / Med / Min / Max` | 单次耗时的均值/中位/极值(抖动大说明有 shape 不均或竞争) |
| `StdDev` | 耗时标准差 |
| `Name` | kernel 名(Triton 生成的名字带 `_kernel` 后缀) |

**CUDA API Summary(`cudaapisum`)—— 看 CPU 侧 API 开销:**
`cudaMalloc`、`cudaMemcpyAsync`、`cudaLaunchKernel` 等每个 API 的总耗时/次数。`cudaLaunchKernel` 占比高 = kernel 启动太频繁(融合不够);`cudaMalloc` 频繁 = 没用显存池。

**Memory Operation Summary(`gpumemtimesum` / `gpumemsizesum`):**
`[CUDA memcpy HtoD]` / `[DtoH]` / `[DtoD]` 的耗时和字节数。H2D/D2H 占比高 = CPU-GPU 数据搬运是瓶颈。

**判读逻辑**:GPU Kernel 总时间 ÷ 墙钟时间 = GPU 利用率。利用率低但 API/memcpy 高 → GPU 在等 CPU 喂数据,不是算力瓶颈。

#### ncu 输出字段说明

ncu 生成 `.ncu-rep`,核心是几个 section。

**GPU Speed Of Light(SOL)—— 最该先看的总览:**

| 字段 | 含义 |
|------|------|
| `Compute (SM) Throughput [%]` | SM 计算单元利用率 |
| `Memory Throughput [%]` | 显存带宽利用率 |
| `DRAM Throughput [%]` | 对 HBM 的实际带宽占比 |
| `Duration` | 本 kernel 执行时间 |
| `Achieved Occupancy` | 实际达到的 occupancy |

判读:Memory% 远高于 Compute% → **memory-bound**(优化访存/融合);反之 **compute-bound**(优化指令/用 Tensor Core);两个都低 → 延迟瓶颈(occupancy 或 stall 问题)。

**Launch / Occupancy Statistics:**

| 字段 | 含义 |
|------|------|
| `Grid Size` / `Block Size` | 启动配置 |
| `Registers Per Thread` | 每线程寄存器数 —— 太高会限制 occupancy |
| `Shared Memory Per Block` | 每 block 共享内存用量 |
| `Theoretical / Achieved Occupancy [%]` | 理论 vs 实际活跃 warp 占比;差距大说明负载不均或尾部效应 |
| `Waves Per SM` | 波数,<1 说明 SM 没喂满(grid 太小) |

**Memory Workload Analysis:**

| 字段 | 含义 |
|------|------|
| `L1/TEX Cache Hit Rate` / `L2 Hit Rate` | 缓存命中率 |
| `Memory Throughput [GB/s]` | 实际访存带宽 |
| `Global Load/Store` 的 `Sectors/Req` | 每次请求的 sector 数 —— **反映访存是否合并**,理想值小,大说明 stride 布局导致非合并访存 |

**Scheduler / Warp State Statistics(找 stall 原因):**

| 字段 | 含义 |
|------|------|
| `Warp Cycles Per Issued Instruction` | 每发射指令平均等待周期 |
| `Stall [原因]` | warp 停顿原因分布:`Long Scoreboard`(等显存,memory-bound 信号)、`Barrier`(等同步)、`MIO Throttle`、`Not Selected` |
| `Issued Warp Per Scheduler` | 调度器每周期发射的 warp 数 |

**Compute Workload Analysis:**
`Executed IPC`(每周期指令数)、各 pipe(FMA/ALU/Tensor)利用率。Tensor pipe 高 = 在用 Tensor Core。

**判读路线:**
1. 先看 SOL 判 compute-bound 还是 memory-bound
2. memory-bound → 查 L2 命中率 + `Sectors/Req`(访存是否合并)
3. compute-bound → 查 IPC + Tensor pipe 利用率
4. 两个都低 → 查 Occupancy + Warp Stall 原因(通常是 `Long Scoreboard` 等显存,或寄存器溢出限制 occupancy)

### 6. Compute Sanitizer(原 cuda-memcheck)
运行时错误检测套件:
- `memcheck`:越界/未初始化内存访问
- `racecheck`:Shared Memory race condition
- `synccheck`:`__syncthreads()` 死锁检测
- `initcheck`:全局内存未初始化读取

### 7. cuda-gdb
GPU 调试器,支持在 device kernel 内设断点、查看寄存器/shared mem。

要能调试,编译时必须带设备端调试信息:

```bash
nvcc -g -G -arch=sm_90 kernel.cu -o app     # -g 是 host,-G 是 device
cuda-gdb ./app
```

常用命令都是在 gdb 基础上加了"线程选择"这一层:

```
(cuda-gdb) break kernel.cu:42
(cuda-gdb) run
(cuda-gdb) cuda thread                  # 当前停在哪个 block/thread
(cuda-gdb) cuda block 2 thread 33       # 切换到指定线程的上下文
(cuda-gdb) info cuda warps              # 看各 warp 的状态与 PC
(cuda-gdb) print tile[threadIdx.x]      # 查 shared memory
```

**`-G` 会关掉几乎所有设备端优化**,性能可能差几倍,而且**优化开关本身会改变 bug 的表现**——竞态和未初始化内存这类问题常常一加 `-G` 就不复现了。所以它适合定位逻辑错误和越界,不适合排查性能问题。

**内存越界和竞态优先用 compute-sanitizer**,它不需要重编译、开销也小得多;cuda-gdb 留给"需要逐线程看变量值"的场合。

延伸阅读:[cuda-gdb 官方文档](https://docs.nvidia.com/cuda/cuda-gdb/)。

---

### 8. NVTX（NVIDIA Tools Extension）

在代码里插入命名区间，让 nsys/ncu 的 timeline 显示自定义标注，是性能分析的标配辅助工具。

```cpp
#include <nvtx3/nvToolsExt.h>

nvtxRangePush("forward_pass");   // 开始标注
// ... kernel 调用 ...
nvtxRangePop();                  // 结束标注
```

nsys 录制后，timeline 上出现 `forward_pass` 色块，可精确定位每阶段耗时与 GPU 活动的对应关系。PyTorch 的 `torch.cuda.nvtx.range_push` / `range_pop` 是对它的 Python 封装，`torch.profiler` 内部也依赖 NVTX 做层标注。NVTX3 是当前维护版本，header-only，零运行时依赖。

延伸阅读：[NVTX 官方文档](https://nvidia.github.io/NVTX/)。

---

## 三、CUDA Runtime

CUDA Runtime API (`libcudart.so`) 是 CUDA 编程的主要入口，封装了底层 Driver API 的复杂性，提供更简洁的 C++ 接口。几乎所有 CUDA 程序（包括 PyTorch、TensorFlow）都通过 Runtime API 与 GPU 交互。

### 1. Runtime 与 Driver 的关系

```
应用代码 → libcudart.so (Runtime API) → libcuda.so (Driver API) → nvidia.ko → GPU
```

| | Runtime API | Driver API |
|---|------------|-----------|
| 头文件 | `cuda_runtime.h` | `cuda.h` |
| 库文件 | `libcudart.so` | `libcuda.so` (驱动自带) |
| 函数前缀 | `cuda...` (如 `cudaMalloc`) | `cu...` (如 `cuMemAlloc`) |
| 上下文管理 | 隐式 primary context，自动创建 | 显式 `cuCtxCreate`，手动管理 |
| 错误处理 | 返回 `cudaError_t`，可用 `cudaGetLastError` | 返回 `CUresult`，需 `cuGetErrorString` |
| 模块加载 | 编译时 `__global__` 自动链接 | 运行时手动 `cuModuleLoad` |
| 使用场景 | 常规 CUDA 编程，框架集成 | 多上下文管理，JIT 编译，驱动级优化 |

Runtime 本质上是 Driver API 的**薄封装层** + **自动资源管理**。编译时 nvcc 会把 `.cu` 里的 `__global__` 函数编译成 fatbinary 嵌入可执行文件，Runtime 启动时自动加载，省去手动 `cuModuleLoad` 的繁琐。

### 2. 核心函数分类

#### 设备管理

```cpp
int deviceCount;
cudaGetDeviceCount(&deviceCount);        // 枚举 GPU 数量
cudaSetDevice(0);                        // 设置当前设备
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);       // 查询设备属性(SM 数、显存、算力等)
```

#### 显存分配与拷贝

```cpp
float *d_data;
cudaMalloc(&d_data, size);                           // 分配设备内存
cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice);  // Host → Device
cudaMemcpyAsync(d_data, h_data, size, cudaMemcpyHostToDevice, stream);  // 异步拷贝
cudaFree(d_data);                                    // 释放设备内存

// 托管内存(自动在 CPU/GPU 间迁移)
float *managed;
cudaMallocManaged(&managed, size);
```

#### 驱动层的显存与虚拟地址空间管理

Runtime API 的 `cudaMalloc` 背后，驱动负责分配物理显存、维护 GPU 侧页表、管理 BAR 窗口，并提供统一虚拟寻址(UVA)。

**Driver API 对应操作**：

```cpp
CUdeviceptr d_ptr;
cuMemAlloc(&d_ptr, size);           // 分配显存
cuMemcpyHtoD(d_ptr, h_data, size);  // Host → Device 拷贝
cuMemFree(d_ptr);                   // 释放显存
```

驱动在 `cuMemAlloc` 时会：
1. **分配物理显存**：在 GPU 的 HBM/GDDR 上分配连续或分散的物理页
2. **维护 GPU 侧页表**：建立虚拟地址到物理地址的映射
3. **管理 BAR 窗口**：CPU 通过 PCIe BAR（Base Address Register）访问显存的窗口
4. **提供 UVA（统一虚拟寻址）**：让 CPU 与 GPU 的指针落在同一地址空间，`cudaMemcpy` 可以自动识别指针位置

**托管内存的底层实现**：

`cudaMallocManaged` 分配的托管内存由 `nvidia-uvm.ko`（统一虚拟内存模块）管理。工作机制：

- 初次分配时内存可能在 CPU 或 GPU 侧
- 访问时若数据不在当前侧，触发 **page fault**
- UVM 驱动捕获 fault，将页迁移到需要的位置
- 按需迁移策略：频繁访问的页会固定在最常用的位置

对应 Driver API：`cuMemAllocManaged` / `cuMemPrefetchAsync`（预取到指定设备）。

#### Kernel 启动

```cpp
// 三重尖括号语法，编译器展开为 cudaLaunchKernel
myKernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args...);

// 等价的显式调用(很少手写)
cudaLaunchKernel((void*)myKernel, gridDim, blockDim, args, sharedMemBytes, stream);
```

#### Stream 与同步

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);               // 创建流
kernel<<<grid, block, 0, stream>>>(...); // 提交到流
cudaStreamSynchronize(stream);           // 等待流完成
cudaDeviceSynchronize();                 // 等待设备所有工作完成
cudaStreamDestroy(stream);
```

#### 驱动层的工作提交与同步

Runtime API 的 stream 操作背后，驱动负责把 kernel launch 与拷贝命令写进命令缓冲区、维护 stream 顺序语义、处理 event 时间戳与跨流依赖。

**关键机制**：

1. **命令缓冲区与 doorbell**：kernel launch 和 memcpy 命令先写入用户态的命令缓冲区，然后"敲 doorbell"通知 GPU 有新工作。这是**快路径**——提交在用户态完成，不陷入内核。

2. **Stream 顺序语义**：同一 stream 内的操作严格按提交顺序执行；不同 stream 可以并发。驱动维护每个 stream 的依赖链与执行状态。

3. **Event 机制**：`cudaEventRecord` 在 stream 中插入一个时间戳标记，GPU 执行到该点时记录时间。`cudaEventSynchronize` 等待 event 完成，`cudaEventElapsedTime` 计算两个 event 间的 GPU 时间。

4. **CUDA Graph**：把整张计算图（多个 kernel + memcpy）一次性提交，减少 launch 开销。驱动在 `cudaGraphLaunch` 时把整张图的命令队列批量下发。

**快慢路径对比**（驱动层视角）：

| 操作类型 | 路径 | 是否陷内核 | 典型耗时 |
|---------|-----|----------|---------|
| kernel launch (stream 提交) | 快路径 | 否 | ~1-2 μs |
| cudaMemcpy (同步拷贝) | 慢路径 | 是 | ~10-50 μs |
| cudaMalloc (显存分配) | 慢路径 | 是 | ~100-500 μs |
| cuModuleLoad (模块加载) | 慢路径 | 是 | ~1-10 ms |

**工程启示**：初始化、显存分配、模块加载应在启动阶段一次做完，热循环里只留 kernel launch 和异步拷贝。

#### Event 计时

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start, stream);
kernel<<<...>>>(...);
cudaEventRecord(stop, stream);
cudaEventSynchronize(stop);

float ms;
cudaEventElapsedTime(&ms, start, stop);  // 获取 kernel 耗时(毫秒)
```

#### 错误处理

```cpp
cudaError_t err = cudaMalloc(&ptr, size);
if (err != cudaSuccess) {
    printf("CUDA error: %s\n", cudaGetErrorString(err));
}

// 获取上次异步操作的错误
cudaError_t last = cudaGetLastError();
```

### 3. Runtime 的两种链接模式

| | 静态链接 | 动态链接 |
|---|---------|---------|
| 库文件 | `libcudart_static.a` | `libcudart.so` |
| 编译选项 | `-lcudart_static -ldl -lrt -lpthread` | `-lcudart` (默认) |
| 可执行文件大小 | 大(~2MB) | 小(~200KB) |
| 部署依赖 | 无需 `libcudart.so` | 需要 Toolkit 或容器挂载 |
| 适用场景 | 独立部署，避免版本冲突 | 常规开发，容器化部署 |

PyTorch 等框架默认动态链接，依赖宿主机或容器的 `libcudart.so`。静态链接适合嵌入式或不想依赖 Toolkit 安装的场景。

### 4. 版本兼容性

Runtime 与驱动遵循**向后兼容**规则:

- **新驱动 + 老 Runtime**: 总是可以。如驱动 535.x 可以跑 Runtime 11.8 编译的程序。
- **老驱动 + 新 Runtime**: 不行。Runtime 12.0 需要驱动 ≥525，否则 `cudaGetDeviceCount` 返回错误。

容器部署时常见错误 `CUDA driver version is insufficient for CUDA runtime version` 就是后者导致的。解决方案:

1. 升级宿主机驱动(推荐)
2. 降级容器内 Runtime 版本(修改 base image)
3. 使用 NVIDIA Container Toolkit 自动挂载兼容的 Runtime

### 5. Primary Context 机制

Runtime API 的**核心简化**在于自动管理 primary context:

- 首次调用 `cudaSetDevice(0)` 或任何需要设备的 API 时，Runtime 自动在该设备上创建一个 context。
- 进程内所有 Runtime API 调用共享这个 context，无需手动 `cuCtxCreate` / `cuCtxDestroy`。
- 进程退出或调用 `cudaDeviceReset()` 时自动销毁。

这解释了为什么简单的 CUDA 程序不需要写任何上下文管理代码——Runtime 已经帮你做了。但多进程共享 GPU、或需要多个独立上下文时，就必须用 Driver API 显式管理。

#### 驱动层的设备与上下文管理

在 Driver API 层，上下文管理是完全显式的。Context 是**一切资源的归属单位**：一个进程在一块卡上拥有独立的虚拟地址空间、通道与资源句柄，两个进程的设备指针互不相干。

**Driver API 显式管理流程**：

```cpp
CUdevice device;
CUcontext ctx;

cuInit(0);                          // 初始化 Driver API
cuDeviceGet(&device, 0);            // 获取设备句柄
cuCtxCreate(&ctx, 0, device);       // 创建上下文
// ... 使用 GPU ...
cuCtxDestroy(ctx);                  // 销毁上下文
```

驱动在 `cuCtxCreate` 时会：
1. 枚举 GPU 并加载 GSP 固件（GPU System Processor）
2. 建立该进程在该 GPU 上的独立虚拟地址空间
3. 分配通道（channel）与资源句柄
4. 初始化页表，使设备指针对该进程有效

Runtime 的 primary context 本质上就是驱动替你隐式调用了 `cuCtxCreate`，并在进程生命周期内复用它。对比：

| | Runtime Primary Context | Driver Explicit Context |
|---|------------------------|------------------------|
| 创建 | 自动，首次 API 调用时 | 手动 `cuCtxCreate` |
| 生命周期 | 进程级，自动管理 | 手动 `cuCtxDestroy` |
| 多上下文 | 不支持（单进程单设备只有一个） | 支持，可创建多个独立上下文 |
| 适用场景 | 常规 CUDA 编程 | 多上下文隔离、MPS 服务、JIT 编译器 |

### 6. Runtime 与框架的集成

**PyTorch** 通过 `torch/csrc/cuda/Module.cpp` 调用 Runtime API:

```python
import torch
torch.cuda.is_available()       # 内部调用 cudaGetDeviceCount
x = torch.randn(100, device='cuda')  # 内部调用 cudaMalloc
```

**TensorFlow** 类似，通过 `tensorflow/core/common_runtime/gpu/` 封装。

**CuPy** 是 NumPy 的 GPU 版，直接暴露 Runtime API:

```python
import cupy as cp
arr = cp.zeros(100)             # 对应 cudaMalloc + cudaMemset
```

这些框架都在底层自动管理 stream、event 与同步，用户很少需要直接写 Runtime API，但理解它的运作机制有助于调优与排错。

---

## 四、核心数学库

### 1. cuBLAS
稠密线性代数,BLAS Level 1/2/3。
- `cublasSgemm`:单精度矩阵乘,底层调 Tensor Core
- **cuBLASLt**:轻量级版本,支持自定义 epilogue(如 bias+ReLU 融合)、混合精度(FP8 on H100)
- **cuBLASMp**:多 GPU/多节点 BLAS,基于 NCCL+cuBLAS

```cpp
cublasHandle_t h;
cublasCreate(&h);
const float alpha = 1.0f, beta = 0.0f;

// 注意:cuBLAS 是列主序。要算行主序的 C = A×B,
// 最省事的办法是交换 A、B 的位置并对调 m、n
cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K,
            &alpha, dB, N, dA, K,
            &beta,  dC, N);
```

**列主序是第一个坑。** cuBLAS 沿袭 Fortran 的 BLAS 约定,而 C/C++ 和 PyTorch 都是行主序。直接按直觉传参,算出来的是转置的结果。上面那种交换 A/B 的写法等价于利用 `(AB)ᵀ = BᵀAᵀ`,不需要真的转置数据。

**第二个坑是精度模式。** Ampere 起默认允许把 FP32 输入降到 TF32 在 Tensor Core 上算,速度快数倍但尾数只有 10 位。要严格 FP32 得显式关掉:

```cpp
cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH);   // 禁用 TF32
```

PyTorch 里对应的开关是 `torch.backends.cuda.matmul.allow_tf32`。对精度敏感的科学计算必须确认这一项,训练场景一般开着。

**handle 要复用。** `cublasCreate` 会分配 workspace 并触发初始化,属于慢路径,应该每个线程/每张卡建一次长期持有,不能每次调用都建。

延伸阅读:[cuBLAS 官方文档](https://docs.nvidia.com/cuda/cublas/)。

### 1b. cuBLASLt（cuBLAS Lightweight）

cuBLAS 的轻量化变体，提供更灵活的 GEMM 接口，支持自定义 epilogue（融合 bias、激活函数、量化缩放）、任意 layout 组合以及混合精度（FP16/BF16/INT8/FP8）。

相比 cuBLAS，cuBLASLt 的核心优势是**可组合性**：通过 `cublasLtMatmulDescCreate` 描述运算语义，`cublasLtMatmulPreferenceCreate` 设置约束，`cublasLtMatmulAlgoGetHeuristic` 自动选最优算法。LLM 推理引擎（vLLM、TensorRT-LLM）普遍直接调 cuBLASLt 而非 cuBLAS，原因正是它能在一次 GEMM 调用里融合后处理，减少显存往返。

> 占位：待补充完整 API 示例与 epilogue 配置说明。

延伸阅读：[cuBLASLt 官方文档](https://docs.nvidia.com/cuda/cublas/#using-the-cublaslt-api)。

---

### 2. cuDNN
深度学习算子库,最核心的 AI 基础库。
- Conv(前向/反向)、Pooling、BatchNorm、LayerNorm、Softmax、Attention
- **cuDNN Flash Attention**:从 v8.9 起支持 MHA fused kernel(FlashAttention-2 风格)
- Graph API(v8+):描述算子图,让 cuDNN 自动融合和选 algo
- 支持 FP32/TF32/FP16/BF16/INT8/FP8(Hopper)

cuDNN 的 API 风格和别的库不同:**v8 之后主推 Graph API,不再是"一个函数算一个算子"**,而是先把计算描述成图,再交给它选实现:

```
创建张量描述符 → 描述算子节点(如 Conv + Bias + ReLU)
    → 组成 operation graph → 查询 heuristics 拿候选 plan
    → 挑一个 execute
```

这样做是为了**让 cuDNN 有融合的空间**:Conv+Bias+ReLU 作为一张图提交,它可以生成一个融合 kernel,而不是跑三趟显存。手写调用三个独立算子就拿不到这个收益。

实际工程里很少直接写这套 C API,通常经由 PyTorch。两个与之相关、经常要调的开关:

```python
torch.backends.cudnn.benchmark = True       # 首次遇到新 shape 时实测各算法,之后复用最优解
torch.backends.cudnn.deterministic = True   # 强制可复现,但会排除部分非确定性算法
```

`benchmark` 对固定 shape 的训练很值,但**如果输入 shape 一直变(变长序列、动态 batch),它会反复试跑、反而更慢**。

延伸阅读:[cuDNN 官方文档](https://docs.nvidia.com/deeplearning/cudnn/)。

### 3. cuFFT
快速傅里叶变换。
- 1D/2D/3D,实数/复数,单/双精度
- `cufftPlanMany` 支持批量 FFT(信号处理、科学计算)
- **cuFFTMp**:多 GPU 分布式 FFT

```cpp
cufftHandle plan;
cufftPlan1d(&plan, nx, CUFFT_C2C, batch);          // 建计划:长度、类型、批量数
cufftExecC2C(plan, d_in, d_out, CUFFT_FORWARD);    // 执行
cufftDestroy(plan);
```

**plan 必须复用。** 建计划会做算法选择并分配 workspace,开销远大于一次变换本身。正确做法是启动时建好、循环里只调 `cufftExec*`。

**R2C 的输出长度是 `n/2+1` 而不是 `n`。** 实数输入的频谱共轭对称,cuFFT 只存一半。按 `n` 分配输出缓冲区不会报错,但会读到越界数据——这是实际工程中最常见的 cuFFT bug。

**cuFFT 不做归一化。** 正变换后再逆变换,结果会放大 `n` 倍,要自己除回去。

延伸阅读:[cuFFT 官方文档](https://docs.nvidia.com/cuda/cufft/)。

### 4. cuSPARSE
稀疏矩阵运算。
- SpMM(稀疏×稠密)、SpGEMM(稀疏×稀疏)、SpSV(稀疏三角求解)
- 支持 CSR/CSC/COO/BSR 格式
- Ampere 起支持结构化稀疏(2:4 sparsity)加速

新版 cuSPARSE 统一成了泛型 API,调用是两段式的——先问要多大缓冲区,再执行:

```cpp
cusparseSpMatDescr_t matA;  cusparseDnMatDescr_t matB, matC;
cusparseCreateCsr(&matA, rows, cols, nnz,
                  d_offsets, d_cols, d_vals,
                  CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                  CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);

size_t bufSize;
cusparseSpMM_bufferSize(h, opA, opB, &alpha, matA, matB, &beta, matC,
                        CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &bufSize);
cudaMalloc(&buf, bufSize);                       // 自己管 workspace
cusparseSpMM(h, opA, opB, &alpha, matA, matB, &beta, matC,
             CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, buf);
```

**两段式调用是这一类库的通用模式**,cuSolver、cuTENSOR 也一样:库不替你分配显存,workspace 由调用方管理,好处是可以复用同一块缓冲区、避免热路径里 `cudaMalloc`。

**格式选择比算法选择更影响性能。** CSR 适合按行访问的 SpMV/SpMM,COO 适合构造阶段,BSR 在块状稀疏上能用上 Tensor Core。格式转换本身也有开销,所以应该在数据准备阶段就定好格式,而不是每次运算前转一次。

延伸阅读:[cuSPARSE 官方文档](https://docs.nvidia.com/cuda/cusparse/)。

### 5. cuSolver
线性代数求解器,分三个子库:
- **cuSolverDN**:稠密矩阵(LU/QR/SVD/Cholesky)
- **cuSolverSP**:稀疏直接解法(基于 cuSPARSE)
- **cuSolverRF**:稀疏矩阵重因子化(适合同一稀疏结构多次求解)

以 LU 分解为例,同样是"问缓冲区 → 执行 → 查状态"三步:

```cpp
int lwork; cusolverDnSgetrf_bufferSize(h, m, n, dA, lda, &lwork);
cudaMalloc(&work, lwork * sizeof(float));
cusolverDnSgetrf(h, m, n, dA, lda, work, dIpiv, dInfo);   // 原地分解
cusolverDnSgetrs(h, CUBLAS_OP_N, n, nrhs, dA, lda, dIpiv, dB, ldb, dInfo);
```

**`info` 返回码必须检查。** 它不是通过函数返回值给的,而是写在设备内存里:`info = 0` 正常,`info > 0` 表示第 `info` 个主元为零(矩阵奇异),`info < 0` 表示第 `-info` 个参数非法。忽略它的话,奇异矩阵会悄悄给出垃圾结果。

**分解是原地的**,`dA` 的内容会被覆盖成 L 和 U。需要保留原矩阵就得自己先拷一份。

**同一稀疏结构反复求解用 cuSolverRF。** 符号分析(确定填充模式)的开销往往比数值分解还大,RF 把这步的结果缓存下来复用,这在迭代求解、时间推进类仿真里收益很大。

延伸阅读:[cuSOLVER 官方文档](https://docs.nvidia.com/cuda/cusolver/)。

### 6. cuRAND
随机数生成。
- XORWOW、MRG32k3a、Philox、MTGP32 等多种 RNG
- Host API(CPU 控制)+ Device API(kernel 内直接生成)

两套 API 的用法完全不同。Host API 一次生成一大片:

```cpp
curandGenerator_t gen;
curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_PHILOX4_32_10);
curandSetPseudoRandomGeneratorSeed(gen, 1234ULL);
curandGenerateUniform(gen, d_data, n);        // 直接填满设备数组
```

Device API 则在 kernel 内部逐个取,**每个线程必须持有自己的状态**:

```cpp
__global__ void mc(float* out, unsigned long seed) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    curandStatePhilox4_32_10_t st;
    curand_init(seed, id, 0, &st);            // 第二个参数是 subsequence,必须按线程区分
    out[id] = curand_uniform(&st);
}
```

**`curand_init` 的第二个参数给线程号,不是给种子加偏移。** 所有线程用同一个 seed、不同 subsequence,才能保证序列互不重叠。常见错误是写成 `curand_init(seed + id, 0, 0, &st)`,这样不同线程的序列可能重叠,蒙特卡洛结果会有偏。

**Philox 比 XORWOW 更适合大规模并行**:它是基于计数器的,`curand_init` 几乎不花时间;XORWOW 的初始化要跑一段预热,线程多时开销明显。

延伸阅读:[cuRAND 官方文档](https://docs.nvidia.com/cuda/curand/)。

### 7. cuTENSOR
通用张量收缩库(爱因斯坦求和)。
- `cutensorContraction`:任意维度张量收缩,自动利用 Tensor Core
- 比手写 cuBLAS reshape 更优雅,TensorFlow/PyTorch 后端有使用
- **cuTENSORMg**:多 GPU 版本

cuTENSOR 用**模式下标**描述运算,和 `einsum` 是一个思路。比如 `C[m,n] = Σ_k A[m,k] · B[k,n]`:

```cpp
std::vector<int32_t> modeA{'m','k'}, modeB{'k','n'}, modeC{'m','n'};
// 流程:创建张量描述符 → 创建 contraction 描述 → 查询并选 plan → 执行
```

重复出现在输入、但不出现在输出的下标(这里的 `k`)就是被收缩掉的维度。这个表示法的价值在于**任意维度、任意顺序都能直接写出来**:`A[b,h,s,d] × B[b,h,d,t] → C[b,h,s,t]` 这种注意力里的批量矩阵乘,用 cuBLAS 需要先 reshape、permute、再调 strided batched GEMM,用 cuTENSOR 只要写对下标。

**plan 要缓存。** 它的算法选择阶段开销不小,官方提供 plan cache 机制;形状固定的场景应当建一次反复用。

延伸阅读:[cuTENSOR 官方文档](https://docs.nvidia.com/cuda/cutensor/)。

### 8. cuSPARSELt
结构化稀疏(2:4 sparsity)专用加速库,Ampere/Hopper 上 SpMM 吞吐是稠密的 2×。

用法是固定的三步——**剪枝、压缩、计算**:

```cpp
cusparseLtSpMMAPrune(&handle, &matmul, dA, dA_pruned, CUSPARSELT_PRUNE_SPMMA_TILE, stream);
cusparseLtSpMMACompress(&handle, &plan, dA_pruned, dA_compressed, dA_buffer, stream);
cusparseLtMatmul(&handle, &plan, &alpha, dA_compressed, dB, &beta, dC, dD, workspace, &stream, 1);
```

**2:4 的含义是每连续 4 个权重里必须有 2 个为零**,这是硬件写死的模式,不是任意稀疏度。所以它不能直接用在训练好的稠密模型上——剪完精度通常会掉,需要按 2:4 约束重新微调。NVIDIA 给的流程是"稠密训练 → 2:4 剪枝 → 微调恢复精度"。

**2× 是 Tensor Core 的理论吞吐比,端到端很难拿满。** 实际收益取决于模型里 GEMM 占比、以及压缩后的元数据访存开销。上线前必须同时验精度和实测端到端加速,不能只看算子基准。

延伸阅读:[cuSPARSELt 官方文档](https://docs.nvidia.com/cuda/cusparselt/)。

---

## 五、高性能模板库

### 1. Thrust

Thrust 是一个强大的并行算法和数据结构库。Thrust 提供了一个灵活且高级的 GPU 编程接口，大大提升了开发者的工作效率。使用 Thrust，C++ 开发者只需编写少量代码，就可以执行 GPU 加速的排序、扫描、变换和归约操作，速度比最新的多核 CPU 快数十倍。例如，thrust::sort 算法的排序性能比 STL 和 TBB 快 5 至 100 倍。
类似 C++ STL 的并行算法库。
但是相对来说大家会经常用到torch，对THrust的使用已经变得很少了（据说torch的底层还是有用到thrust的）
- `thrust::sort`、`thrust::reduce`、`thrust::transform`、`thrust::scan`
- 后端可切换(CUDA/TBB/OpenMP),与 STL 无缝互操作
- 现随 CCCL(CUDA Core Compute Libraries)维护

```cpp
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>

thrust::device_vector<float> d(h.begin(), h.end());   // host→device 拷贝就一行
thrust::sort(d.begin(), d.end());
float total = thrust::reduce(d.begin(), d.end(), 0.0f);
```

**写起来像 STL,代价是隐式同步。** `thrust::reduce` 返回的是 host 上的值,意味着内部有一次设备同步;`device_vector` 的构造和析构则隐含 `cudaMalloc`/`cudaFree`。这些放在热循环里就是前面说的慢路径。要避免可以指定执行策略并显式给流:

```cpp
thrust::sort(thrust::cuda::par_nosync.on(stream), ptr, ptr + n);
```

**能和裸指针互操作**,不必为了用 Thrust 就改数据结构:

```cpp
thrust::device_ptr<float> p(raw_ptr);          // 裸指针包一层
thrust::sort(p, p + n);
```

定位上,Thrust 适合"几行搞定一个标准操作"的场合,追求极致性能时换 CUB。

延伸阅读:[CCCL 文档](https://nvidia.github.io/cccl/)。

### 2. CUB(CUDA UnBound)
Block/Warp/Device 级别的 collective primitives,是 Thrust 的底层。可以提供block、warp级别的接口。手写kernel的开发者会有使用到的
- `cub::BlockReduce`、`cub::WarpScan`、`cub::DeviceRadixSort`
- 高性能 kernel 开发者直接用 CUB,比自己写 reduction 快且正确
- 现随 CCCL 维护(GitHub: nvidia/cccl)

CUB 的特点是**按层级提供原语**,block 级的用法长这样:

```cpp
#include <cub/cub.cuh>

__global__ void sum_per_block(const float* in, float* out) {
    using BlockReduce = cub::BlockReduce<float, 256>;
    __shared__ typename BlockReduce::TempStorage temp;   // 必须给它一块 shared memory

    float val = in[blockIdx.x * 256 + threadIdx.x];
    float agg = BlockReduce(temp).Sum(val);              // 整个 block 规约成一个值
    if (threadIdx.x == 0) out[blockIdx.x] = agg;         // 只有 0 号线程拿到结果
}
```

两个必须记住的约束。**`TempStorage` 要自己声明**,而且不同 CUB 原语的 TempStorage 如果想复用同一块 shared memory,中间必须插 `__syncthreads()`,否则前一个原语还没读完就被覆盖。**规约结果只在 0 号线程有效**,其他线程拿到的是中间值。

device 级原语则沿用两段式缓冲区模式:

```cpp
void* d_temp = nullptr; size_t bytes = 0;
cub::DeviceRadixSort::SortKeys(d_temp, bytes, d_in, d_out, n);   // 第一次只问大小
cudaMalloc(&d_temp, bytes);
cub::DeviceRadixSort::SortKeys(d_temp, bytes, d_in, d_out, n);   // 第二次真排
```

自己手写 block reduction 很容易在 warp 边界、非 2 的幂次长度上出错,CUB 的实现既正确又针对各架构调过,**没有理由自己重写**。

延伸阅读:[CUB 文档](https://nvidia.github.io/cccl/cub/)。

### 3b. libcu++（CUDA C++ Standard Library）

CCCL 三件套（Thrust / CUB / libcu++）里的第三个，提供 GPU 侧可用的 C++ 标准库原语：`cuda::atomic`、`cuda::barrier`、`cuda::pipeline` 等。

```cpp
#include <cuda/atomic>

__global__ void atomic_add(cuda::atomic<int, cuda::thread_scope_device>* counter) {
    counter->fetch_add(1, cuda::memory_order_relaxed);
}
```

`cuda::memory_order` 与 `cuda::thread_scope` 的组合让你能在 warp / block / device / system 四个粒度上精确控制原子操作的可见性范围，比 `atomicAdd` 更安全也更可移植。第二章 Cooperative Groups 节的跨 block 同步，底层依赖的就是 `cuda::barrier`。

> 占位：待补充 pipeline 异步拷贝示例。

延伸阅读：[libcu++ 官方文档](https://nvidia.github.io/cccl/libcudacxx/)。

---

### 3. CUTLASS(CUDA Templates for Linear Algebra Subroutines)(重点了解，重要)
GEMM 的模板化实现,可定制 epilogue、tile size、数据类型。
- 覆盖 Volta/Turing/Ampere/Hopper 所有 Tensor Core 变体
- **CUTLASS 3.x**:引入 CuTe(Cute Tensor)抽象,用 `Layout`/`Tensor` 描述 tiling,大幅简化 Hopper TMA + wgmma 编程
- TensorRT、vLLM、FlashAttention 等都在 CUTLASS 之上构建
- GitHub: NVIDIA/cutlass

CUTLASS 3.x 的 GEMM 由一组模板参数拼出来,骨架大致是:

```cpp
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<
  cutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int>,                 // 问题规模
    CollectiveMainloop,                 // 主循环:分块、流水级数、用 TMA 还是 cp.async
    CollectiveEpilogue                  // 尾声:累加、bias、激活、量化缩放
  >>;

Gemm gemm;
gemm.initialize(args, workspace);
gemm.run(stream);
```

**模板参数就是调优空间。** tile 大小、流水线级数(stage)、warp 排布、数据布局、epilogue 组合,每一项都影响性能,而且最优解随 GPU 架构和矩阵形状变化。所以 CUTLASS 自带一个 profiler 用来扫参数:

```bash
./cutlass_profiler --operation=gemm --m=4096 --n=4096 --k=4096 --A=f16:row --B=f16:col
```

**它是取 Hopper 新硬件能力的实际途径。** 前面说过 TMA 和 `wgmma` 在 CUDA C++ 里没有 intrinsic,CUTLASS 把它们封装在 CollectiveMainloop 里——这就是 FlashAttention、vLLM、TensorRT 都建在 CUTLASS 之上的原因。

**代价是编译时间。** 重模板导致单个 kernel 编译几十秒很常见,实例化多个配置时编译时间以分钟计,CI 里要特别注意。

延伸阅读:[CUTLASS 仓库与文档](https://github.com/NVIDIA/cutlass)。

### 4. CuTe(CUTLASS 3.x 子库)
描述 tensor layout 和 tiling 的元编程框架,不是独立库,是 CUTLASS 3.x 的核心抽象层。可单独 include 用于自定义 kernel。

CuTe 的核心概念只有一个:**Layout = Shape + Stride**,用它把"逻辑坐标 → 内存偏移"这件事变成可计算、可组合的代数对象。

```cpp
using namespace cute;

auto layout = make_layout(make_shape(Int<8>{}, Int<4>{}),
                          make_stride(Int<4>{}, Int<1>{}));   // 8×4 行主序
print_layout(layout);        // 直接打印出坐标到偏移的映射表

auto tiled = tiled_divide(layout, make_shape(Int<4>{}, Int<2>{}));  // 切块
```

价值在于**把索引计算从手写算术变成布局运算**。手写 kernel 做 shared memory 的 swizzle、线程到数据的映射时,最容易出错的就是那一堆 `tid / 32 * stride + ...`;CuTe 让这些变成 layout 的组合与除法,编译期就能 `print` 出来核对。

它可以脱离 CUTLASS 的 GEMM 单独使用,只 include CuTe 头文件来写自定义 kernel——Hopper 上想手工用 TMA 的人通常都是这么做的。

延伸阅读:[CuTe 官方教程](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/00_quickstart.md)。

---

## 六、AI / 推理生态

### 1. TensorRT
NVIDIA 的推理优化引擎。
- 解析 ONNX/TF/PyTorch 模型 → 图优化(算子融合、常量折叠)→ 生成优化后的引擎文件
- 自动选 kernel(cuBLASLt algo / cuDNN algo / 自定义 plugin)
- 支持 FP32/FP16/INT8/FP8 量化,Sparsity 加速
- **TensorRT-LLM**:专为 LLM 推理设计,内置 PagedAttention、TP/PP 并行、inflight batching

使用流程是"离线构建 engine,在线只做推理":

```bash
trtexec --onnx=model.onnx --saveEngine=model.plan \
        --fp16 --builderOptimizationLevel=3 \
        --minShapes=input:1x3x224x224 \
        --optShapes=input:8x3x224x224 \
        --maxShapes=input:32x3x224x224
```

**engine 文件和硬件强绑定。** 它里面存的是为具体 GPU 型号、具体 TensorRT 版本选好的 kernel,换卡或升级 TensorRT 都必须重新构建。把 `.plan` 当成可分发产物是常见的误用——它更像编译缓存,不是模型格式。

**动态 shape 要靠 optimization profile 显式声明。** 上面三个 `*Shapes` 参数就是在定义范围,TensorRT 会针对 `optShapes` 那一档调优。实际请求超出 `maxShapes` 会直接失败,而贴着 `minShapes` 跑则拿不到最优性能。

**INT8 需要校准数据。** FP16 基本是开关式的,INT8 则要跑一遍校准集统计激活值分布(或者使用 QAT 训练出来的量化模型),否则精度会明显下滑。

延伸阅读:[TensorRT 官方文档](https://docs.nvidia.com/deeplearning/tensorrt/)。

### 1b. TensorRT-LLM

NVIDIA 专为大语言模型推理设计的高性能推理库，与通用的 TensorRT 是独立产品。

核心特性：
- **PagedAttention**：KV cache 分块管理，解决长序列显存碎片问题
- **FMHA（Fused Multi-Head Attention）**：融合 attention 计算，减少显存往返
- **Weight-only Quantization**：INT4/INT8 权重量化，推理时动态反量化
- **In-flight Batching**：请求级动态 batch，提升吞吐
- **Tensor Parallelism / Pipeline Parallelism**：内置多卡并行支持

底层大量使用 cuBLASLt 和自定义 CUTLASS kernel，是目前生产环境 LLM 推理的主流方案之一，与 vLLM 在架构思路上高度对应但实现路线不同（TensorRT-LLM 偏静态编译图，vLLM 偏动态调度）。

> 占位：待补充 Python API 快速上手示例与与 vLLM 的横向对比。

延伸阅读：[TensorRT-LLM 官方文档](https://nvidia.github.io/TensorRT-LLM/)。

---

### 2. cuDNN(已在数学库中提及)
AI 框架(PyTorch/TF/JAX)的算子底层。

### 3. NCCL(NVIDIA Collective Communications Library)
多 GPU / 多节点集合通信。
- AllReduce、AllGather、ReduceScatter、Broadcast、Send/Recv
- 自动选通信路径:NVLink(机内)> NVSwitch(NVLink fabric)> InfiniBand RDMA > PCIe
- DDP(PyTorch DistributedDataParallel)、Megatron-LM、DeepSpeed 的通信底层

```cpp
ncclComm_t comm;
ncclCommInitRank(&comm, nranks, uniqueId, rank);          // 每个进程一个 rank
ncclAllReduce(sendbuf, recvbuf, count, ncclFloat, ncclSum, comm, stream);
cudaStreamSynchronize(stream);                            // NCCL 调用是异步的,挂在流上
```

**NCCL 操作是流上的异步操作**,提交后立刻返回,真正完成要靠流同步。这也意味着通信可以和计算重叠——把通信放在独立的流上,是数据并行训练里掩盖通信开销的标准做法。

**所有 rank 必须以相同顺序调用相同的集合操作**,否则会死锁。实际排查时最常见的现象就是训练卡住不动:某个 rank 走了不同的分支(比如按条件跳过了一次 AllReduce),其余 rank 永远等不到它。

调试用这两个环境变量:

```bash
export NCCL_DEBUG=INFO          # 打印拓扑探测结果与实际选用的通道
export NCCL_DEBUG_SUBSYS=ALL
```

`NCCL_DEBUG=INFO` 的输出会明确写出用的是 NVLink 还是 PCIe、是否走了 IB——**怀疑多卡通信慢时,第一件事就是看这个,确认它没有退化到 PCIe 或主机内存中转**。

延伸阅读:[NCCL 官方文档](https://docs.nvidia.com/deeplearning/nccl/)。

### 4. NVSHMEM
基于 OpenSHMEM 的 GPU 间 PGAS(分区全局地址空间)通信。
- 允许 device kernel 直接 `nvshmem_put`/`nvshmem_get` 到其他 GPU 内存
- 适合细粒度、不规则的 GPU-to-GPU 通信模式(如稀疏通信)

它和 NCCL 的根本区别是**通信由 kernel 内部发起**,而不是由 host 提交集合操作:

```cpp
__global__ void exchange(float* local, float* remote_sym, int peer) {
    int i = threadIdx.x;
    nvshmem_float_p(remote_sym + i, local[i], peer);   // 直接写对端 GPU 的内存
    nvshmem_quiet();                                   // 确保写入对对方可见
}
```

用于通信的内存必须由 `nvshmem_malloc` 分配——这类内存在所有 PE(processing element)上具有**对称地址**,所以一个 rank 可以用自己的指针算出对端的地址。

**适用场景很窄但很关键**:MoE 的专家路由、图神经网络的邻居聚合这类"谁跟谁通信在运行时才知道"的模式。用 NCCL 表达它们需要先算出完整的通信矩阵再做 AllToAll,而 NVSHMEM 可以在 kernel 里边算边发,把通信藏进计算。代价是编程复杂度高得多,且需要显式管理同步与可见性。

延伸阅读:[NVSHMEM 官方文档](https://docs.nvidia.com/nvshmem/)。

### 5. Triton Inference Server(Triton)
生产级模型推理服务框架。
- 支持 TensorRT、ONNX Runtime、PyTorch TorchScript、TF SavedModel 等多后端
- gRPC/HTTP 接口,动态 batching,模型集成(ensemble)
- 配套 Perf Analyzer 做性能基准测试

它靠目录结构和配置文件组织模型,不需要写服务代码:

```
model_repository/
└── resnet50/
    ├── config.pbtxt
    └── 1/
        └── model.plan
```

```protobuf
# config.pbtxt
platform: "tensorrt_plan"
max_batch_size: 32
dynamic_batching {
  max_queue_delay_microseconds: 1000      # 最多等 1ms 凑批
}
instance_group [{ count: 2, kind: KIND_GPU }]   # 同一张卡上起 2 个实例
```

**动态批处理是吞吐的主要来源。** `max_queue_delay` 是典型的延迟换吞吐:等得越久凑的批越大、GPU 利用率越高,但单请求延迟上升。这个值要按业务的 P99 延迟预算来定。

**多实例解决的是另一个问题。** 单个实例在做前后处理、等待拷贝时 GPU 是闲的,同卡起多个实例可以把这些空隙填上。但实例数乘以显存占用,要先确认显存放得下。

**注意和写 kernel 的 Triton 没有任何关系**,只是重名。

延伸阅读:[Triton Inference Server 官方文档](https://docs.nvidia.com/deeplearning/triton-inference-server/)。

### 6. TransformerEngine
针对 Transformer 的混合精度训练库(FP8 on Hopper)。
- 提供 `te.Linear`、`te.LayerNorm`、`te.MultiheadAttention` 等 FP8 感知模块
- 与 Megatron-LM、NeMo 深度集成

```python
import transformer_engine.pytorch as te

model = te.Linear(hidden, 4 * hidden, bias=True)

with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
    out = model(x)          # 内部以 FP8 计算,外部仍是 BF16/FP16 张量
```

**FP8 真正难的不是算,是缩放。** FP8 的动态范围很窄(E4M3 的尾数只有 3 位),直接存激活值会大面积溢出或下溢。TransformerEngine 的做法是为每个张量维护一个缩放因子,并按历史最大值滚动更新(delayed scaling)——`fp8_recipe` 配的就是这套策略的窗口长度和更新方式。自己用 FP8 而不借助这类库,99% 的工作量会花在调缩放上。

**不是所有层都该用 FP8。** 库默认只对 GEMM 密集的线性层启用,LayerNorm、Softmax 这类对数值敏感的仍用高精度。这个取舍是经验性的,改动它需要实测收敛曲线。

延伸阅读:[TransformerEngine 文档](https://docs.nvidia.com/deeplearning/transformer-engine/)。

---

## 七、科学计算 & 领域库

### 1. AmgX
代数多重网格求解器,用于 CFD/FEA 中大规模稀疏线性系统。
- OpenFOAM、ANSYS Fluent 等 CFD 软件的 GPU 加速后端

它解决的是**迭代法在大规模问题上收敛变慢**这件事。共轭梯度这类方法的迭代次数随网格规模增长,多重网格通过在粗网格上快速消除低频误差、细网格上消除高频误差,把收敛次数压到几乎与规模无关。

用法上它是个配置驱动的求解器:给出 CSR 格式的矩阵和右端项,再用 JSON 描述求解器配置(多重网格层数、光滑器类型、收敛阈值),调用 `AMGX_solver_solve` 即可。调参的重心在配置文件而非代码。

**对 CFD/FEA 之外的场景意义有限。** 它假设矩阵来自偏微分方程离散,具有特定的谱性质;拿它解一般稀疏系统往往不如直接法或预条件 CG。

延伸阅读:[AmgX 仓库](https://github.com/NVIDIA/AMGX)。

### 2. cuQuantum
量子计算模拟加速库,两个子组件:
- **cuStateVec**:状态向量模拟(全振幅量子电路模拟)
- **cuTensorNet**:张量网络收缩(适合更大量子比特数,近似模拟)
- Qiskit Aer、PennyLane GPU 后端基于此

两个子组件的分界线是**量子比特数**:

| | cuStateVec | cuTensorNet |
|---|-----------|-------------|
| 原理 | 显式存储全部 2ⁿ 个振幅 | 把电路表示成张量网络再收缩 |
| 显存 | 随比特数指数增长 | 取决于电路的纠缠结构 |
| 适用 | 约 30 多比特以内,任意电路 | 更多比特,但要求电路纠缠度不高 |

**显存墙是硬的。** 单精度复数每个振幅 8 字节,30 比特就要 8GB,每多一个比特翻一倍——这就是为什么 40 比特以上的全振幅模拟需要多节点,以及为什么张量网络路线存在。

实际使用基本都通过 Qiskit 或 PennyLane 的 GPU 后端,很少直接写它的 C API。

延伸阅读:[cuQuantum 官方文档](https://docs.nvidia.com/cuda/cuquantum/)。

### 3. HPC-X / OpenMPI GPU-Aware
MPI 实现,支持 GPU buffer 直接作为 MPI send/recv 缓冲区(需 GPUDirect RDMA)。

所谓 GPU-aware,就是**可以直接把设备指针传给 MPI**:

```c
float* d_buf;  cudaMalloc(&d_buf, n * sizeof(float));
MPI_Allreduce(MPI_IN_PLACE, d_buf, n, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
```

不支持的实现会直接段错误,因为它把设备指针当主机指针解引用了。支持的实现则会走 GPUDirect RDMA,让网卡直接读写显存,省掉"显存→主机内存→网卡"这两次拷贝。

验证当前 MPI 是否支持:

```bash
ompi_info --parsable --all | grep mpi_built_with_cuda_support
```

**HPC 场景用 MPI,AI 训练用 NCCL。** 两者不是替代关系:MPI 擅长点对点和复杂通信模式、生态成熟;NCCL 的集合通信针对 GPU 拓扑做过深度优化,AllReduce 性能通常更好。混用时要注意它们可能争抢同一块网卡资源。

### 4. NVPL(NVIDIA Performance Libraries)
针对 Grace(ARM)CPU 的性能库套件,包含 BLAS/LAPACK/FFT/SPARSE,与 CUDA 生态配合用于 Grace-Hopper 超级芯片。

**要点是它跑在 CPU 上,不是 GPU 上。** 名字里的 NVIDIA 容易让人误以为是 CUDA 库,实际它对标的是 Intel MKL 和 OpenBLAS——只不过目标平台是 Grace 这类 Arm 服务器 CPU。

它的用武之地在 Grace-Hopper 这种 CPU-GPU 紧耦合的机型上:数据经 NVLink-C2C 以 900GB/s 相连且保持一致性,于是"小规模或串行的部分交给 CPU、大规模并行的交给 GPU"变得现实,不必为了避免拷贝而把所有计算都塞进 GPU。这时 CPU 侧的数学库性能就直接影响端到端表现。

延伸阅读:[NVPL 官方文档](https://docs.nvidia.com/nvpl/)。

### 5. cuDSS(CUDA Direct Sparse Solver)
直接稀疏求解器,2023 年推出,补充 cuSolver 在大规模稀疏直接法上的能力。

直接法与迭代法的取舍是这样的:**直接法(分解 + 回代)给出精确解、不需要调预条件子,但分解过程会产生填充(fill-in),内存和计算量可能远超原矩阵的非零元数;迭代法内存可控,但收敛性依赖矩阵性质和预条件子,病态问题上可能根本不收敛。**

cuDSS 的典型价值场景是**同一个矩阵结构、多个右端项**:符号分析和数值分解只做一次,之后每个右端项只需一次回代。电路仿真、结构力学里的多工况分析都是这种形态,用迭代法则每个右端项都要重新迭代一遍。

延伸阅读:[cuDSS 官方文档](https://docs.nvidia.com/cuda/cudss/)。

---

## 八、图像 / 视觉 / 媒体

### 1. NPP(NVIDIA Performance Primitives)
图像处理原语库。
- 色彩空间转换、几何变换、滤波、形态学操作、统计
- 对标 OpenCV,但更底层、性能更高

```cpp
NppiSize roi = {width, height};
nppiResize_8u_C3R(src, srcStep, srcSize, srcRoi,
                  dst, dstStep, dstSize, dstRoi, NPPI_INTER_LINEAR);
```

函数命名有严格规则,读懂了就能自己查:`nppi` 是图像类(`npps` 是信号类),`_8u` 是数据类型(8 位无符号),`_C3` 是 3 通道,`R` 表示支持 ROI。所以 `nppiResize_8u_C3R` = 图像缩放、8 位、3 通道、带 ROI。

**和 OpenCV 的真实分工**:OpenCV 的 `cv::cuda` 模块很多实现就是在调 NPP。直接用 NPP 的理由通常只有两个——不想引入 OpenCV 依赖,或者需要在自己的 stream 上精确控制执行顺序(NPP 支持 `nppSetStream`)。否则 OpenCV 的接口友好得多。

延伸阅读:[NPP 官方文档](https://docs.nvidia.com/cuda/npp/)。

### 2. nvJPEG / nvJPEG2000
JPEG/JPEG2000 的 GPU 加速编解码。
- 训练数据 pipeline 的解码瓶颈常用此优化

**它要解决的是一个真实瓶颈**:视觉模型训练时,CPU 解码 JPEG 往往比 GPU 前向还慢,GPU 大半时间在等数据。把解码搬到 GPU 上,ImageNet 这类数据集的吞吐能提升数倍。

批量解码是用它的正确姿势——逐张解码拿不到并行度:

```cpp
nvjpegDecodeBatchedInitialize(handle, state, batch_size, 1, NVJPEG_OUTPUT_RGB);
nvjpegDecodeBatched(handle, state, data_ptrs, lengths, outputs, stream);
```

实际工程里很少直接用它,而是通过 **DALI**(NVIDIA Data Loading Library)——DALI 把解码、缩放、归一化、增强串成 GPU 上的流水线,内部调的就是 nvJPEG 和 NPP,并且能直接对接 PyTorch 的 DataLoader。自己从 nvJPEG 搭一套等于重写 DALI。

延伸阅读:[nvJPEG 官方文档](https://docs.nvidia.com/cuda/nvjpeg/)。

### 3. Video Codec SDK(NVENC / NVDEC)
硬件视频编解码。
- NVENC:H.264/HEVC/AV1 编码(专用硬件引擎,不占 CUDA core)
- NVDEC:解码,支持 4K/8K
- FFmpeg GPU 加速后端基于此

最常用的形态其实是 FFmpeg 命令行:

```bash
ffmpeg -hwaccel cuda -hwaccel_output_format cuda \
       -i input.mp4 -c:v h264_nvenc -preset p4 -tune hq output.mp4
```

`-hwaccel_output_format cuda` 这个参数是关键:**加了它,解码结果留在显存里直接送去编码,全程不下主机内存**;不加的话每帧都要显存↔主机来回拷,转码速度可能只有前者的几分之一。

两个硬件层面的事实。**编解码用的是独立硬件单元,不占 SM**,所以视频解码可以和模型推理真正并行,这是视频分析流水线的基础。但**消费级显卡有并发编码会话数限制**(常见是 3 到 5 路),数据中心卡才解除这个限制——拿游戏卡搭转码服务会撞上这堵墙。

延伸阅读:[Video Codec SDK](https://developer.nvidia.com/video-codec-sdk)。

### 4. VPI(Vision Programming Interface)
计算机视觉算法库,统一 CPU/GPU/NVDLA 后端。
- 多目标追踪、光流(TVL1/Farneback)、特征检测、stereo disparity
- 主要面向 Jetson 嵌入式平台

VPI 的卖点是**同一份代码切换后端**:

```cpp
vpiStreamCreate(VPI_BACKEND_CUDA | VPI_BACKEND_PVA, &stream);
vpiSubmitGaussianFilter(stream, VPI_BACKEND_PVA, input, output, 5, 5, 1.7, VPI_BORDER_ZERO);
```

把 `VPI_BACKEND_PVA` 换成 `VPI_BACKEND_CUDA` 或 `VPI_BACKEND_CPU`,算法逻辑不用改。这在 Jetson 上有实际意义:PVA(可编程视觉加速器)和 VIC 是独立的硬件单元,把滤波、光流这类固定算法卸载到它们上面,能把 GPU 完整留给神经网络推理。

**在数据中心 GPU 上意义不大**,因为那里只有 CUDA 后端可用,等于退化成一个普通视觉库。它的定位就是嵌入式与机器人。

延伸阅读:[VPI 官方文档](https://docs.nvidia.com/vpi/)。

### 5. OptiX
光线追踪 SDK。
- 基于 NVIDIA RT Core(Turing+)的 BVH 加速光线遍历
- 用于离线渲染(Blender Cycles GPU)、科学可视化

OptiX 的编程模型和 CUDA 不同:你不写"遍历光线"的循环,而是**提供一组回调式的着色程序**,由硬件和 SDK 驱动整个遍历过程。

| 程序类型 | 何时被调用 |
|---------|-----------|
| Ray Generation | 为每个像素/样本发射光线 |
| Intersection | 判断光线与自定义图元是否相交 |
| Any Hit | 命中任意一个物体时(用于透明、剔除) |
| Closest Hit | 确定最近命中点后着色 |
| Miss | 光线什么都没打中 |

这种结构的原因是**遍历加速结构(BVH)这一步跑在 RT Core 上**,不是 SM 上,所以必须由硬件调度你的着色程序,而不是反过来。

**除了渲染还有一类用法常被忽略**:任何"查询几何关系"的问题都能映射成光线求交——碰撞检测、点云最近邻、可见性判断、粒子-网格耦合。把这些问题写成 OptiX 程序,等于白捡 RT Core 这块平时闲置的硬件。

延伸阅读:[OptiX 官方文档](https://raytracing-docs.nvidia.com/optix8/index.html)。

### 6. CUDA-X Rendering(EGL / OpenGL / Vulkan 互操作)
CUDA 与图形 API 的 interop,共享 GPU buffer,零拷贝。

模式是固定的三步——**注册、映射、用完解映射**:

```cpp
cudaGraphicsGLRegisterBuffer(&res, glBuffer, cudaGraphicsMapFlagsWriteDiscard);
cudaGraphicsMapResources(1, &res, stream);
void* ptr; size_t size;
cudaGraphicsResourceGetMappedPointer(&ptr, &size, res);   // 拿到可在 kernel 里用的指针
// ... 启动 kernel 写这块 buffer ...
cudaGraphicsUnmapResources(1, &res, stream);              // 还给 OpenGL 去渲染
```

**映射期间图形 API 不能碰这块资源**,反之亦然,所有权必须显式交接——这是 interop 最容易出错的地方,忘记 unmap 会导致渲染读到不完整的数据。

典型用途是实时可视化:仿真结果算在显存里,直接被 OpenGL/Vulkan 拿去渲染,不经过主机内存。Vulkan 侧则走 `cudaImportExternalMemory` 这套外部内存接口,比 OpenGL 的注册方式更通用,也是跨进程共享显存的途径。

延伸阅读:[CUDA C++ Programming Guide — Graphics Interoperability](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#graphics-interoperability)。

---

## 九、内存管理进阶

### 1. Unified Memory(统一内存)
`cudaMallocManaged` 分配,CPU 和 GPU 共享同一虚拟地址空间。
- 按需迁移(page fault 驱动),开发方便但性能不可预测
- Hopper 上支持 `cudaMemAdvise` 预取策略优化

```cpp
float* data;
cudaMallocManaged(&data, n * sizeof(float));
for (int i = 0; i < n; ++i) data[i] = i;      // CPU 直接写,不需要 cudaMemcpy
kernel<<<grid, block>>>(data, n);              // GPU 直接读,同一个指针
cudaDeviceSynchronize();
printf("%f\n", data[0]);                      // CPU 再直接读
```

**方便的代价是页错误。** 第一次 GPU 访问某页时会触发 fault,驱动把该页从主机迁移过来,这个过程是同步的、以 4KB 或 2MB 为粒度。访问模式不规则时,一次 kernel 可能触发成千上万次迁移,性能比显式 `cudaMemcpy` 差一个数量级,而且**慢得不稳定**——同样的代码换个访问顺序性能就变了。

所以生产代码用它时必须加提示:

```cpp
cudaMemAdvise(data, bytes, cudaMemAdviseSetPreferredLocation, device);
cudaMemPrefetchAsync(data, bytes, device, stream);   // 提前整块搬过去,避免运行时 fault
```

**真正适合它的场景有两类**:一是数据集大于显存、需要自动换页(靠它比手写分块简单得多);二是指针结构复杂、手工深拷贝成本高(链表、树)。常规的"算完一批搬一批"仍应老老实实用显式拷贝。

延伸阅读:NVIDIA 官方博客 [Unified Memory for CUDA Beginners](https://developer.nvidia.com/blog/unified-memory-cuda-beginners/)。

### 2. CUDA Streams
异步执行队列,实现 kernel + memcpy overlap。
- `cudaStreamCreate`、`cudaStreamSynchronize`
- 多 stream 并发执行需满足依赖无关性

典型的三段流水:把数据分块,让第 N 块的计算和第 N+1 块的拷贝重叠。

```cpp
for (int i = 0; i < nchunks; ++i) {
    int s = i % nstreams;
    cudaMemcpyAsync(d + off, h + off, bytes, cudaMemcpyHostToDevice, stream[s]);
    kernel<<<grid, block, 0, stream[s]>>>(d + off, len);
    cudaMemcpyAsync(h + off, d + off, bytes, cudaMemcpyDeviceToHost, stream[s]);
}
cudaDeviceSynchronize();
```

**重叠的前提是锁页内存。** `cudaMemcpyAsync` 作用在普通 `malloc` 内存上时会退化成同步拷贝——因为可分页内存随时可能被操作系统换出,DMA 引擎不敢直接读。必须用 `cudaMallocHost` 或 `cudaHostAlloc` 分配主机缓冲区,这是这段代码能不能真正并行的分水岭。

**默认流有隐式同步语义。** 在默认流上的操作会和其他流互相阻塞(除非编译时加 `--default-stream per-thread`)。所以要并发就显式创建流,不要把任何一段留在默认流里。

**验证重叠有没有发生只能看 timeline。** 用 `nsys profile` 抓一段,在 Nsight Systems 里看拷贝和计算的条带是否错开——猜是猜不出来的,很多"写了多流但没快"的案例都是重叠压根没发生。

延伸阅读:[CUDA C++ Programming Guide — Asynchronous Concurrent Execution](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution)。

### 3. CUDA Events
精确 GPU 计时和 stream 间同步点。
- `cudaEventRecord` / `cudaEventSynchronize` / `cudaEventElapsedTime`

```cpp
cudaEvent_t beg, end;
cudaEventCreate(&beg); cudaEventCreate(&end);

cudaEventRecord(beg, stream);
kernel<<<grid, block, 0, stream>>>(...);
cudaEventRecord(end, stream);
cudaEventSynchronize(end);                     // 等到 end 这个点真的执行到

float ms; cudaEventElapsedTime(&ms, beg, end); // 毫秒,精度约 0.5 微秒
```

**这是给 GPU 计时的唯一正确方式。** 用 CPU 的 `chrono` 去量,量到的是"提交命令花了多久",因为 kernel 启动是异步的,返回时 GPU 可能还没开始跑。Event 是插在 GPU 命令流里的时间戳,记录的是设备上的真实时刻。

**计时必须跳过第一次迭代。** 前面讲过,首次调用会触发 context 创建和模块加载;此外 GPU 还有时钟爬升过程。正确的测法是 warmup 几十次、再测几十次取平均或中位数。

Event 的另一个用途是**跨流依赖**,比同步整个设备精细得多:

```cpp
cudaEventRecord(evt, stream1);
cudaStreamWaitEvent(stream2, evt, 0);   // stream2 等 stream1 到这个点,但 host 不阻塞
```

延伸阅读:NVIDIA 官方博客 [How to Implement Performance Metrics in CUDA C/C++](https://developer.nvidia.com/blog/how-implement-performance-metrics-cuda-cc/)。

### 4. CUDA Graphs
将一系列 kernel 和 memcpy 记录为 DAG,一次性 launch,消除 CPU launch overhead。
- 对小 kernel 密集型工作负载(如 LLM decode 阶段)提升显著
- PyTorch `torch.cuda.CUDAGraph` 封装此功能

录制靠的是"流捕获":把一段流上的操作录下来,而不是真的执行。

```cpp
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
for (int i = 0; i < 50; ++i) kernel<<<grid, block, 0, stream>>>(...);  // 只录不跑
cudaStreamEndCapture(stream, &graph);

cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
for (int step = 0; step < 1000; ++step)
    cudaGraphLaunch(exec, stream);        // 一次提交整张图
```

PyTorch 里的对应写法:

```python
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    static_out = model(static_input)      # 录制
static_input.copy_(new_data)              # 必须复用同一块输入缓冲区
g.replay()
```

**收益来自消除 CPU 提交开销。** 50 个小 kernel 逐个提交,每个几微秒的 CPU 开销累积起来可能比 GPU 执行还久——LLM 解码阶段每步都是这种形态,所以它几乎是必选项。

**两条硬约束。** 一是**张量地址必须固定**:图里记录的是具体显存地址,所以输入输出都得用预分配的静态缓冲区,靠 `copy_` 填数据,不能每步新建张量。二是**捕获期间不能有同步、不能有依赖 CPU 的控制流**:形状必须固定,`if` 不能依赖 GPU 算出来的值。动态 shape 的办法是为每档 shape 各录一张图。

延伸阅读:NVIDIA 官方博客 [Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/)。

### 5. VMM(Virtual Memory Management)
细粒度虚拟内存管理 API(CUDA 10.2+)。
- `cuMemCreate` / `cuMemMap`:物理内存分配与虚拟地址映射分离
- PagedAttention(vLLM)的 GPU KV Cache 内存管理基于此实现

它把 `cudaMalloc` 这一个动作拆成了四步,每一步都可以单独控制:

```cpp
CUmemGenericAllocationHandle handle;
cuMemCreate(&handle, size, &prop, 0);          // ① 只要物理显存,不给地址
CUdeviceptr ptr;
cuMemAddressReserve(&ptr, size, 0, 0, 0);      // ② 只占虚拟地址区间
cuMemMap(ptr, size, 0, handle, 0);             // ③ 把物理页映射到这段地址
cuMemSetAccess(ptr, size, &desc, 1);           // ④ 设置访问权限
```

**解耦带来的能力是"原地扩容"。** 预留一大段连续虚拟地址,物理页按需挂上去——显存池可以长大而不用搬数据、不用让已有指针失效。PyTorch 的 expandable segments 正是这么实现的。

**vLLM 的 PagedAttention 用它做 KV Cache。** 每个序列的 KV 占用随生成长度增长且不可预测,传统做法要么按最大长度预分配(浪费)、要么反复重分配搬数据(昂贵)。VMM 让它可以像操作系统管理内存页一样,按块挂载物理显存、在序列之间共享与回收。**这是 vLLM 吞吐优势的底层来源之一**,不只是调度算法的功劳。

延伸阅读:NVIDIA 官方博客 [Introducing Low-Level GPU Virtual Memory Management](https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/)。

### 6. GPUDirect 技术家族
- **GPUDirect RDMA**:网卡/InfiniBand 直接与 GPU 内存交换数据,绕过 CPU
- **GPUDirect Storage(GDS)**:NVMe SSD 直接 DMA 到 GPU 内存(`cuFile` API)
- **GPUDirect Video**:视频帧捕获设备直接送入 GPU

这三者的共同点是**绕开"设备 → 主机内存 → GPU"这条弯路**,让第三方设备直接 DMA 进显存。

GDS 的接口是 `cuFile`,用法接近普通文件读写,只是目标缓冲区在显存:

```cpp
cuFileHandleRegister(&fh, &descr);
cuFileBufRegister(d_buf, size, 0);                  // 注册显存缓冲区
cuFileRead(fh, d_buf, size, file_offset, 0);        // NVMe 直接写进显存
```

**它们都对环境有硬要求**,不是装个库就能用:GPUDirect RDMA 需要 `nvidia-peermem` 内核模块、网卡与 GPU 挂在同一个 PCIe switch 下最佳;GDS 需要文件系统和存储栈支持、要装 `nvidia-fs`;两者都会被主板的 ACS 设置、跨 NUMA 拓扑削弱甚至禁用。

所以上线前一定要实测验证,不能假设"配了就生效"。GDS 可以用它自带的工具核对:

```bash
/usr/local/cuda/gds/tools/gdscheck -p     # 检查当前环境是否满足 GDS 条件
```

延伸阅读:[GPUDirect Storage 官方文档](https://docs.nvidia.com/gpudirect-storage/)。

---

## 十、多 GPU / 多节点并行

### 1. NVLink & NVSwitch
GPU 间高带宽互联。
- NVLink 4.0(Hopper):单向 900 GB/s(双向 1.8 TB/s,8 卡 NVSwitch fabric)
- NVSwitch:机箱内全互联交换芯片,所有 GPU 以全带宽通信

判断一台机器的实际拓扑只看这一条命令:

```bash
$ nvidia-smi topo -m
        GPU0    GPU1    GPU2    GPU3
GPU0     X      NV18    NV18    SYS
GPU1    NV18     X      NV18    SYS
GPU2    NV18    NV18     X      NV18
GPU3    SYS     SYS     NV18     X
```

| 标记 | 含义 | 相对带宽 |
|------|-----|---------|
| `NV#` | 经 NVLink 相连,数字是链路条数 | 最高 |
| `PIX` | 同一个 PCIe switch 下 | 中 |
| `PXB` | 跨多个 PCIe switch | 较低 |
| `SYS` | 跨 CPU socket(经 UPI/QPI) | 最低 |

**出现 `SYS` 就要警惕**:这两张卡通信要跨 NUMA 节点,带宽和延迟都是最差一档。排并行组时应当让通信最密集的维度落在 `NV#` 的卡之间,通信稀疏的才放到 `SYS` 上。

NVSwitch 机型(DGX、HGX)上所有卡之间都是全互联,不用操心这件事——这也是它们贵的原因。

延伸阅读:[NVLink 与 NVSwitch 产品页](https://www.nvidia.com/en-us/data-center/nvlink/)。

### 2. NCCL(已在 AI 生态提及)

### 3. MPI + NVSHMEM(已提及)

### 4. 并行策略(框架层)
- **Data Parallelism**:DDP(PyTorch),每卡完整模型,AllReduce 梯度
- **Tensor Parallelism**:Megatron-LM,矩阵按列/行分割到多卡
- **Pipeline Parallelism**:模型按层切分,micro-batch 流水
- **Sequence Parallelism**:序列维度切分(DeepSpeed Ulysses / Ring Attention)
- **Expert Parallelism**:MoE 模型的 expert 分布到多卡

这五种策略的**通信量与切分对象完全不同**,选择取决于模型放不放得下,以及机器的互联拓扑:

| 策略 | 切什么 | 每步通信 | 对互联的要求 |
|------|-------|---------|------------|
| 数据并行 | 批次 | 梯度 AllReduce(≈ 参数量) | 中,可用梯度累积摊薄 |
| 张量并行 | 单层的权重矩阵 | 每层两次 AllReduce,频次极高 | **必须 NVLink**,跨机基本不可行 |
| 流水线并行 | 层 | 相邻 stage 间传激活,量小 | 低,适合跨机 |
| 序列并行 | 序列维度 | 注意力处的 AllGather / Ring 通信 | 中到高 |
| 专家并行 | MoE 的专家 | AllToAll 路由 token | 高,且负载不均衡 |

**实际大模型训练是几种叠加的**,常见组合是"机内张量并行 + 机间流水线并行 + 外层数据并行"。这个组合不是随意的,正是按上表的通信要求与拓扑匹配出来的:张量并行通信最密集,关在 NVLink 域内;流水线并行通信最稀疏,放到跨机那一层。

**排布顺序错了性能会差很多。** 把张量并行组跨机器排,每层两次 AllReduce 全走网络,训练速度可能掉到几分之一——这是多机训练最常见的配置错误,而且程序表面上能正常跑,只是慢。

延伸阅读:[Megatron-LM 仓库](https://github.com/NVIDIA/Megatron-LM)。

---

## 十一、语言绑定 & 高层框架

### 1. PyCUDA
Python 直接操作 CUDA,`pycuda.driver` 对应 Driver API,`pycuda.compiler` 包装 NVRTC。

```python
import pycuda.autoinit                      # 这一行替你做了 cuInit 和建 context
from pycuda.compiler import SourceModule
import pycuda.driver as cuda, numpy as np

mod = SourceModule(r'''
__global__ void twice(float* a) { a[threadIdx.x] *= 2; }
''')
twice = mod.get_function("twice")

a = np.arange(16, dtype=np.float32)
d_a = cuda.mem_alloc(a.nbytes)
cuda.memcpy_htod(d_a, a)
twice(d_a, block=(16, 1, 1), grid=(1, 1))
cuda.memcpy_dtoh(a, d_a)
```

**它是"用 Python 写 host 代码、kernel 仍用 CUDA C"**,设备侧语言没有变。

定位上适合教学和快速实验——想验证一段 kernel 又不想搭 CMake 工程时很顺手。但它不参与任何框架生态,数组还得自己在 numpy 和设备指针之间搬,**日常数值计算用 CuPy 更合适**。

延伸阅读:[PyCUDA 文档](https://documen.tician.de/pycuda/)。

### 2. Numba CUDA
Python JIT 编译器,用 `@cuda.jit` 装饰器写 GPU kernel,底层生成 PTX。

```python
from numba import cuda
import numpy as np

@cuda.jit
def add_one(x):
    i = cuda.grid(1)                 # 等价于 blockIdx.x * blockDim.x + threadIdx.x
    if i < x.size:                   # 边界判断同样不能省
        x[i] += 1.0

d = cuda.to_device(np.zeros(1024, dtype=np.float32))
add_one[(1024 + 127) // 128, 128](d)     # [grid, block](args),对应三尖括号
print(d.copy_to_host()[:4])
```

**它是真的在编译,不是解释执行。** Python 函数被降到 LLVM IR,再经 NVVM 生成 PTX——正是前面 NVVM IR 那节说的第三方接入点。`add_one.inspect_asm()` 能直接把 PTX 打印出来。

**代价是只支持 Python 的一个子集。** kernel 里不能用列表、字典、异常,只能用 numba 支持的标量运算与 `cuda.*` 内建。可以用 `cuda.shared.array` 开共享内存、`cuda.syncthreads()` 同步,但更底层的能力(TMA、异步拷贝)一概没有。

**和 Triton 的分界**:Numba 仍是 thread 级思维(自己算索引、自己管同步),只是把语言换成 Python;Triton 换掉的是编程模型本身(block 级)。要极致性能用 Triton,要把现有 numpy 循环快速搬上 GPU 用 Numba。

延伸阅读:[Numba CUDA 文档](https://numba.readthedocs.io/en/stable/cuda/index.html)。

### 3. CuPy
NumPy 兼容的 GPU 数组库,底层调 cuBLAS/cuFFT/cuSPARSE。
- `import cupy as cp`,API 几乎与 NumPy 一致

```python
import cupy as cp

x = cp.random.rand(4096, 4096, dtype=cp.float32)
y = x @ x.T                      # 直接落到 cuBLAS
z = cp.fft.fft2(x)               # 直接落到 cuFFT
print(cp.asnumpy(y[0, :4]))      # 拿回主机
```

**迁移成本低到只换 import**,这是它最大的价值。但有两处要注意。

**同步点藏在类型转换里。** `cp.asnumpy()`、`float(arr)`、`print(arr)` 都会触发设备同步,放在循环里会把异步执行的优势抹平。计时也要先 `cp.cuda.Stream.null.synchronize()` 再量,否则量到的只是提交时间。

**显存由它自己的内存池管理。** 和 PyTorch 同进程混用时两个池互不相让,容易一起撞 OOM;必要时可以让 CuPy 改用 PyTorch 的分配器。

它也支持自定义 kernel(`cp.RawKernel` 走 NVRTC、`cp.ElementwiseKernel` 自动生成),不必为一个算子退回 CUDA C++ 工程。

延伸阅读:[CuPy 文档](https://docs.cupy.dev/)。

### 4. PyTorch
最主流的深度学习框架,CUDA 集成最深。
- ATen 算子库 → 调 cuBLAS/cuDNN/CUTLASS
- `torch.compile`(TorchDynamo + TorchInductor):Python 代码 → Triton kernel JIT
- `torch.distributed`:封装 NCCL

PyTorch 几乎对本文前面每一层都做了封装,对照看能把整条链路串起来:

| 你写的 | 实际落到 |
|-------|---------|
| `torch.matmul` | cuBLAS / cuBLASLt |
| `nn.Conv2d` | cuDNN(或 CUTLASS 实现) |
| `F.scaled_dot_product_attention` | cuDNN fused MHA / FlashAttention,按条件自动择一 |
| `torch.compile` | TorchInductor 生成 **Triton** kernel,再经 NVRTC / ptxas |
| `tensor.to("cuda")` | `cudaMemcpyAsync` + 缓存分配器 |
| `dist.all_reduce` | NCCL |

**显存不是直接向驱动要的。** PyTorch 自建缓存分配器:`cudaMalloc` 来的大块显存被切分复用,`del tensor` 只还给池子、不还给驱动。所以 `nvidia-smi` 看到的占用常常远大于 `torch.cuda.memory_allocated()`——这正是前面"慢路径"逻辑的产物。排查 OOM 看这两个:

```python
print(torch.cuda.memory_summary())                 # 分配器内部状态
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True # 用 VMM 做可扩展段,缓解碎片
```

**`torch.compile` 是现在最该先试的优化手段。** 它把一串算子融成 Triton kernel,省掉的正是中间那些显存往返,很多场景比手写融合算子更省事、效果也接近。

延伸阅读:[PyTorch CUDA 语义](https://pytorch.org/docs/stable/notes/cuda.html)。

### 5. JAX
Google 的函数式 ML 框架,XLA 编译器后端,CUDA 支持通过 XLA+NVPTX。

```python
import jax, jax.numpy as jnp

@jax.jit                                  # 整个函数编译成一张 XLA 计算图
def loss(w, x, y):
    return jnp.mean((x @ w - y) ** 2)

grad = jax.jit(jax.grad(loss))            # 自动微分之后再编译
```

**和 PyTorch 的根本差别是编译粒度。** PyTorch 默认逐算子执行,`torch.compile` 才做图编译;JAX 是 `jit` 优先,整个函数被追踪成图交给 XLA 做融合、布局选择与内存规划。好处是融合彻底,代价是**形状必须静态**——shape 一变就重新编译,动态长度的负载要靠分档填充回避。

**它最终也落到 PTX。** XLA 的 GPU 后端经 LLVM 的 NVPTX target 生成 PTX,再由 ptxas 编译,和 Numba 殊途同归——这再次说明 PTX 是整个生态真正的汇聚点。

延伸阅读:[JAX 文档](https://jax.readthedocs.io/)。

### 6. OpenAI Triton(非 Triton Inference Server)
Python DSL,编写高效 GPU kernel,自动处理 tiling/vectorization。
- 比 CUDA C++ 开发更快,性能接近手写 CUTLASS
- PyTorch Inductor 生成 Triton kernel

Triton 介于 PyTorch(太高层,难控制)和 CUDA C++(太底层,开发慢)之间。关键差异:CUDA 要你管理**单个 thread**,Triton 让你管理 **block(一组数据)**,thread 内部的调度、访存合并、shared memory 分配交给编译器自动做。

| 方案 | 开发成本 | 性能 | 控制粒度 |
|------|---------|------|---------|
| PyTorch 算子组合 | 低 | 一般(kernel 启动多、访存冗余) | 低 |
| CUDA C++ | 高(要管线程/shared mem/同步) | 高 | 全部手动 |
| **Triton** | 中 | 接近手写 CUDA | block 级 |

**算子实例:`fused_add_rms_norm`(残差加 + RMSNorm 融合)**

这是 vLLM 里最常见的融合模式:本来「残差相加」+「RMSNorm」两步、两个 kernel、两趟显存读写,融合成一个 kernel 一趟搞定。基础的 whole-row kernel(一行一个 program):

```python
@libentry()
@triton.jit(do_not_specialize=["eps"])
def fused_add_rms_norm_kernel(
    input_ptr, residual_ptr, w_ptr,
    in_stride_r, in_stride_c, r_stride_r, r_stride_c,
    N, eps, BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)                  # 我是第几行
    input_ptr    += pid * in_stride_r        # 指针移到这一行
    residual_ptr += pid * r_stride_r

    cols = tl.arange(0, BLOCK_SIZE)          # 这一行的列 [0..BLOCK_SIZE)
    mask = cols < N                          # 边界保护(N 不一定是 2 的幂)

    x        = tl.load(input_ptr    + cols*in_stride_c, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(residual_ptr + cols*r_stride_c, mask=mask, other=0.0).to(tl.float32)

    added = x + residual                     # ① 残差相加
    tl.store(residual_ptr + cols*r_stride_c, added, mask=mask)   # residual 原地写回

    sum_sq   = tl.sum(added*added, axis=0)   # ② 行内归约求平方和
    variance = sum_sq / N
    rrms     = 1.0 / tl.sqrt(variance + eps) # RMS 的倒数

    weight = tl.load(w_ptr + cols, mask=mask, other=0.0)
    output = (added * rrms * weight).to(compute_dtype)          # ③ 归一化 * 权重
    tl.store(input_ptr + cols*in_stride_c, output, mask=mask)   # input 原地写回
```

对应 Triton 编程模型要点:

| 代码 | 含义 |
|------|------|
| `program_id(0)` + `grid=(M,)` | 启动 M 个 program,每个负责张量的**一整行**(一个 token 的 hidden_dim)。block 级思维:不管 thread,只管「这一块数据」 |
| `cols = tl.arange(0, BLOCK_SIZE)` | 对**整行向量**一次性操作,编译器负责拆成 thread 做访存合并 |
| `mask = cols < N` | 用 mask 代替 `if` 处理边界,`BLOCK_SIZE = next_power_of_2(N)` 可能比 N 大 |
| `.to(tl.float32)` | fp16/bf16 输入**升到 fp32 累加**,避免归约精度损失,最后再降回去 |
| `tl.sum(..., axis=0)` | 行内归约,Triton 自动用 shared memory + warp shuffle 实现 |
| 两次 `tl.store` 原地写 | 融合的价值:`added` 算一次,既写回 residual 又喂给归一化,省掉中间 tensor 和一趟显存往返 |

**一个算子三个 kernel —— host dispatch 是关键**

同一个算子文件里有**三份 kernel**,host 函数按 shape 选最快的:

| kernel | 适用 shape | 为什么 |
|--------|-----------|--------|
| **whole-row** | 普通中小 N(N ≤ 16384) | 一行一 program,整行放进寄存器,最简单最快 |
| **2D persistent** | N≤128 且 M≥262144(短行、超多行) | 行太短太多,一行一 program 会启动几百万个 program 开销爆炸。改成固定 4096 个常驻 program,每个循环吃多行(`BLOCK_M=4`),一次归约 4 行 |
| **tiled 两趟** | 超大 N(>32768) | 一行放不进寄存器/shared mem,分块:第一趟累加平方和,第二趟再读一遍做归一化 |

```python
def fused_add_rms_norm(x, residual, normalized_shape, weight, eps=1e-5):
    M = math.prod(x.shape[:dim])    # 行数
    N = math.prod(normalized_shape) # 行宽
    x = x.contiguous(); residual = residual.contiguous()  # 规整 layout
    if _prefer_2d_persistent(M, N):  ...  # 按 shape 路由到三条路径之一
    elif _prefer_whole_row(x, M, N): ...
    else:                            ...  # tiled
    return x, residual
```

生产级 Triton 算子的真实样子:kernel 只是计算核,**host 的 shape 路由 + autotune 才决定性能**。单个 `@triton.jit` 好写,难的是针对不同 shape 维持高性能。FlashAttention、FlagGems、PyTorch Inductor 生成的 kernel 都是这个范式。

### 7. Triton 算子如何派发到 vLLM(以 FlagGems-vllm / vllm-plugin-fl 为例)

Triton 写的算子库要接入推理框架,vLLM 的调用链是:

```
vLLM  →  vllm-plugin-fl  →  flag_gems.enable()  +  flaggems_vllm.<op>()
```

派发分两条完全不同的路。

**路径 A:通用算子 —— 劫持 PyTorch dispatch(`flag_gems.enable()`)**

「偷梁换柱」式派发,模型代码一行不用改。

1. **vLLM 加载插件**:启动时扫描 entry points 组 `vllm.general_plugins`。插件在 `pyproject.toml` 注册入口,vLLM 调 `load_general_plugins()` 时执行插件注册函数。`VLLM_PLUGINS=fl` 控制只加载哪个插件。
2. **插件调 `enable()` 注册到 aten 库**:把算子注册进 `torch.library.Library("aten", "IMPL")`,核心一句 `lib.impl(key, fn, "CUDA")` —— 把 `aten::<op>` 在 CUDA dispatch key 上的实现替换成 Triton 实现。之后模型里 `torch.rms_norm` / `torch.matmul` 等调用被 PyTorch dispatcher 自动路由到 Triton kernel,调用方无感知。
3. **按设备/vendor 过滤**:用 `DeviceDetector` 拿 `dispatch_key`,非 NVIDIA vendor 剔掉本芯片没实现的算子;支持 `only_enable(include=[...])` 白名单和 `exclude` 黑名单。

**路径 B:vLLM 专用融合算子 —— 直接调用 / CustomOp**

像 `fused_add_rms_norm`、`fused_experts_impl`、`grouped_topk` 这种大融合 kernel 不走 aten 劫持(PyTorch 没有对应 aten 算子),直接 import 函数替换:

```python
import flaggems_vllm
flaggems_vllm.fused_experts_impl(...)   # 插件/模型层显式调用
```

vLLM 侧用 **CustomOp 多后端分发**。每个算子是 `CustomOp` 子类,有 `forward_native`(torch 参考)、`forward_cuda`、`forward_oot`(out-of-tree,给第三方后端)等。`dispatch_forward` 按平台一次性选定实现:

```python
def dispatch_forward(self, compile_native):
    enabled = self._enforce_enable or self.enabled()
    if not enabled:
        return self.forward_native          # 回退到 torch 原生
    if current_platform.is_out_of_tree():
        return self.forward_oot             # 第三方后端走这里
    else:
        return self.forward_cuda
```

out-of-tree 插件通过 `register_oot` 把实现注册进 `op_registry_oot`;`enabled()` 查 `CompilationConfig` 的 `enabled_custom_ops`/`disabled_custom_ops` 决定是否启用。

**两条路对比**

| | 路径 A(通用算子) | 路径 B(vLLM 融合算子) |
|--|------|------|
| 机制 | `torch.library` 劫持 aten dispatch key | 直接函数调用 / CustomOp 后端选择 |
| 入口 | `flag_gems.enable()` / `flaggems_vllm.enable()` | `import flaggems_vllm; flaggems_vllm.<op>()` |
| 模型是否改代码 | 不改,PyTorch 自动路由 | 需显式调用或注册 CustomOp |
| 粒度 | 整库算子批量替换 | 单个高价值融合 kernel |
| 选择/过滤 | `include`/`exclude` YAML + vendor 过滤 | `VLLM_PLUGINS` + CompilationConfig 开关 |

一句话:通用算子靠劫持 PyTorch dispatch 无感替换;vLLM 专用融合 kernel 靠显式调用 + CustomOp 后端分发。vllm-plugin-fl 在 vLLM 启动时把这两条路都接上。

### 8. RAPIDS(cuDF / cuML / cuGraph)
GPU 加速数据科学套件。
- **cuDF**:GPU DataFrame(pandas 兼容)
- **cuML**:GPU 机器学习(sklearn 兼容,KMeans/DBSCAN/PCA 等)
- **cuGraph**:GPU 图分析(PageRank/BFS/社区检测)
- 底层大量使用 Thrust/CUB/RAFT

```python
import cudf, cuml

df = cudf.read_parquet("data.parquet")           # 直接解析到显存
agg = df.groupby("key").agg({"value": "mean"})   # pandas 风格,GPU 执行

km = cuml.KMeans(n_clusters=8).fit(df[["x", "y"]])
```

**收益集中在"数据量大 + 操作可向量化"的场景**:groupby、join、排序这类在 pandas 上单线程跑的操作,GPU 上能快一到两个数量级。但要注意三件事。

**数据要进得去显存。** 超出显存就得靠 Dask-cuDF 做分区,复杂度立刻上升;几百 MB 的数据则往往加速不明显,因为传输和启动开销摊不掉。

**API 兼容是"几乎",不是"完全"。** 不支持的方法会抛异常而不是静默降级,迁移时要逐个验证。`cudf.pandas` 这个加速器模式可以自动回退到 pandas,是更平滑的迁移路径。

**不要在流水线里反复跨设备。** `to_pandas()` 一次就是一次全量拷贝加同步,整条链路都应该留在 GPU 上才划算。

延伸阅读:[RAPIDS 文档](https://docs.rapids.ai/)。

### 9. RAFT
Rapids 的基础机器学习原语库(ANN、距离计算、矩阵操作),供 cuML/cuVS 使用。

它的定位类似"机器学习界的 CUB":提供距离计算、近邻搜索、矩阵分解、随机投影这类被反复用到的底层构件,自己不是面向最终用户的库。

**真正该知道它的理由是向量检索。** RAFT 里的 ANN 实现(IVF-Flat、IVF-PQ、CAGRA)现已独立成 **cuVS**,是 Milvus、FAISS-GPU 等向量数据库的 GPU 后端。其中 CAGRA 是为 GPU 重新设计的图索引算法,在召回率相同的条件下吞吐显著高于把 CPU 的 HNSW 直接搬到 GPU。

所以做 RAG 系统选型时,这一层是实际会碰到的:**选择哪种索引类型,决定了显存占用、构建时间和查询吞吐之间的取舍**。

延伸阅读:[cuVS 文档](https://docs.rapids.ai/api/cuvs/stable/)。

---

## 十二、容器 & 部署

### 1. NGC(NVIDIA GPU Cloud)
NVIDIA 官方容器镜像仓库(ngc.nvidia.com)。
- 提供预装 CUDA/cuDNN/TensorRT/PyTorch/TF 的优化容器
- 每月更新,是生产部署的推荐起点

```bash
docker run --gpus all -it --rm \
  --shm-size=16g --ulimit memlock=-1 \
  nvcr.io/nvidia/pytorch:24.10-py3
```

**镜像标签是年月,不是框架版本。** `24.10-py3` 指 2024 年 10 月那一版,里面的 CUDA、cuDNN、NCCL、PyTorch 版本已由 NVIDIA 对齐测试过——自己拼这套版本矩阵是出了名的耗时,这正是用 NGC 的主要理由。

**那两个参数不是可选项。** `--shm-size` 不够会让 PyTorch DataLoader 的多进程通信失败(报 bus error);`memlock` 不解除会让 NCCL 与 GPUDirect RDMA 无法锁页,多卡训练直接起不来。这两个坑几乎人人踩过一次。

延伸阅读:[NGC 容器目录](https://catalog.ngc.nvidia.com/)。

### 2. NVIDIA Container Toolkit(nvidia-docker)
使容器内可访问 GPU,`--gpus all` 参数背后的实现。

它做的事是**在容器启动时把宿主机的驱动组件注入进去**:设备节点 `/dev/nvidia*`、用户态库 `libcuda.so` 与 `libnvidia-ml.so`、以及 `nvidia-smi` 这类工具。

这就解释了本文开头那条边界:**镜像里只能装 Toolkit,驱动必须由宿主机提供**。所以容器里 `nvidia-smi` 显示的永远是宿主机的驱动版本,而 `nvcc --version` 显示的才是镜像里的 Toolkit 版本,两者不匹配的报错根源都在这里。

```bash
nvidia-ctk --version                          # 确认工具链装好
docker run --rm --gpus all ubuntu nvidia-smi  # 最小验证:能看到卡就说明注入成功
docker run --gpus '"device=0,1"' ...          # 只暴露指定的卡
```

**`--gpus` 的隔离不是硬隔离。** 它本质上只是控制注入哪些设备节点,容器内进程仍共享同一块卡的 SM 和显存,彼此会抢资源。要真正隔离得用 MIG 或 vGPU。

延伸阅读:[NVIDIA Container Toolkit 文档](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/)。

### 3. Triton Inference Server(已提及)

## 十三、推理与训练框架

### vLLM（大模型推理引擎）

vLLM 是目前生产环境最主流的大模型推理框架，核心创新是 **PagedAttention**：借鉴操作系统虚拟内存的分页思路，把 KV Cache 切成固定大小的 block（默认 16 token/block），按需分配，不再预留连续显存。这让并发请求的 KV Cache 可以真正共享物理显存，显存碎片从 60-80% 降到 4% 以下，同等显存能跑的并发量提升数倍。

```
请求到来 → Scheduler 分配 block table → Worker 执行 attention 时查 block table 映射物理地址
                                          ↓
                               block_manager 按需申请 / 释放 block（和 OS page fault 类似）
```

**整体架构**：

| 层 | 组件 | 职责 |
|----|------|------|
| 接入层 | AsyncLLMEngine / OpenAI-compatible API | HTTP 请求接收、流式输出 |
| 调度层 | Scheduler | 连续批处理（continuous batching）、抢占、前缀共享 |
| 执行层 | Worker / ModelRunner | 实际跑 forward、管 KV cache |
| 算子层 | vLLM kernels / FlashAttention / CUTLASS | fused attention、GEMM |

**连续批处理（Continuous Batching）** 是另一个关键：传统批处理等一批请求都结束才出结果；vLLM 在每个 decoding step 结束后检查哪些序列已生成 EOS，立刻替换进新请求，吞吐比静态批处理高出 2-5 倍。

**前缀缓存（Prefix Caching）**：相同的系统提示 / few-shot 前缀对应的 KV block 可以在请求间复用，第二次请求直接命中缓存跳过 prefill。对多用户共享同一 system prompt 的场景（如 RAG 检索到同一段上下文）效果显著。

```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-3.1-8B-Instruct", tensor_parallel_size=2)
outputs = llm.generate(
    ["介绍一下 CUDA 生态", "vLLM 的 PagedAttention 是什么"],
    SamplingParams(temperature=0.8, max_tokens=256),
)
for o in outputs:
    print(o.outputs[0].text)
```

**张量并行**：`tensor_parallel_size=N` 把每层的权重矩阵按列/行切到 N 张卡，`nn.Linear` 的 GEMM 在每张卡上只算一部分，之后 all-reduce 合并。底层用 NCCL；单机多卡走 NVLink，多机走 InfiniBand。

延伸阅读：[vLLM 文档](https://docs.vllm.ai/)、[PagedAttention 论文](https://arxiv.org/abs/2309.06180)。

---

### sglang（结构化生成推理框架）

sglang（Structured Generation Language）是面向**复杂多轮、工具调用、结构化输出**场景的推理框架，核心是 **RadixAttention**：用基数树（radix tree）管理 KV Cache，共享前缀自动复用而不用手动指定。

和 vLLM 的对比：

| | vLLM | sglang |
|--|------|--------|
| KV Cache 管理 | PagedAttention（block 表） | RadixAttention（radix tree，自动前缀共享） |
| 适合场景 | 通用推理、高吞吐 | 多轮对话、多步推理、工具调用、结构化输出 |
| 结构化输出 | 外挂 guidance/outlines | 原生支持 `constrained_decoding` |
| API 风格 | OpenAI 兼容 HTTP | Python DSL + HTTP |

**RadixAttention 的核心思路**：每段已计算的 KV Cache 对应树上一条路径，新请求先从根走，匹配最长公共前缀后复用已有节点，只对新增部分做 prefill。对 agent 多步调用、同一 prompt 衍生多条链的场景，prefill 重复计算几乎消失。

```python
import sglang as sgl

@sgl.function
def qa_chain(s, question):
    s += sgl.system("你是一个 CUDA 专家")
    s += sgl.user(question)
    s += sgl.assistant(sgl.gen("answer", max_tokens=512))
    s += sgl.user("用一句话总结上面的回答")
    s += sgl.assistant(sgl.gen("summary", max_tokens=64))

sgl.set_default_backend(sgl.RuntimeEndpoint("http://localhost:30000"))
state = qa_chain.run(question="解释 PTX 和 SASS 的区别")
print(state["summary"])
```

**原生结构化输出**：sglang 内置 JSON schema 约束解码，不需要外部库；对函数调用（tool call）的 JSON 格式保证 token 级合法，不会生成非法 JSON。

延伸阅读：[sglang 文档](https://sglang.readthedocs.io/)、[RadixAttention 论文](https://arxiv.org/abs/2312.07104)。

---

### FlashAttention

FlashAttention 是目前 Transformer 推理和训练最重要的单算子优化，解决的是 attention 的**显存带宽瓶颈**。

**原始 attention 的问题**：`softmax(QK^T/√d)V` 要把 N×N 的注意力矩阵存到 HBM，对长序列（N=4096+）这张矩阵本身就很大，而且要多次读写 HBM，计算本身反而不是瓶颈。

**FlashAttention 的解法**：online softmax + tiling。把 Q、K、V 切成 tile，每次只把一小块搬到 SRAM，在片上算完部分结果再累加到最终输出，整个过程 N×N 矩阵**从不写到 HBM**。

```
HBM 读写次数：
  原始 attention：O(N² * d)
  FlashAttention：O(N * d²/M)   M = SRAM 大小
```

对 N=4096、d=128、M=100KB，FlashAttention 的 HBM 读写量约是原始的 1/40。

**版本演进**：
- **v1**：基础 tiling，支持 causal mask，显存从 O(N²) 降到 O(N)
- **v2**：重写 thread block 分配，提升并行度，A100 上达到理论带宽的 70%
- **v3**：专为 Hopper 架构（H100）设计，使用 TMA 异步传输 + wgmma 指令，吞吐进一步提升约 2 倍

PyTorch 2.0 起的 `F.scaled_dot_product_attention` 在条件满足时自动调用 FlashAttention：

```python
import torch, torch.nn.functional as F

q = torch.randn(2, 8, 4096, 128, device="cuda", dtype=torch.float16)
k = torch.randn_like(q)
v = torch.randn_like(q)

# 自动选 FlashAttention / cuDNN fused / math backend
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

用 `torch.backends.cuda.flash_sdp_enabled()` 可以查当前是否启用了 Flash 路径。

延伸阅读：[FlashAttention-3 论文](https://arxiv.org/abs/2407.08608)。

### 训练框架

#### DeepSpeed

微软开源的大模型训练加速库，核心是 **ZeRO（Zero Redundancy Optimizer）** 显存优化。

传统数据并行每张卡都存一份完整的模型状态（参数 + 梯度 + 优化器状态），显存随模型变大线性增长。ZeRO 把这三类状态切片分布到所有卡上：

| ZeRO 阶段 | 分片内容 | 显存节省（举例，16 卡） |
|-----------|---------|----------------------|
| Stage 1 | 优化器状态 | ~4× |
| Stage 2 | 优化器状态 + 梯度 | ~8× |
| Stage 3 | 优化器状态 + 梯度 + 参数 | ~16×，接近线性 |

Stage 3 每张卡只存 1/N 的参数，前向/反向时用 all-gather 临时拿到完整参数，计算完立刻释放。代价是通信量增加；NVLink 场景下影响不大，跨节点 InfiniBand 场景需要权衡。

**ZeRO-Infinity** 进一步把参数 offload 到 CPU 内存甚至 NVMe，让单机能训练万亿参数级模型，代价是 PCIe 带宽成为瓶颈。

```python
# ds_config.json（Stage 2 典型配置）
{
  "zero_optimization": {
    "stage": 2,
    "allgather_partitions": true,
    "reduce_scatter": true,
    "overlap_comm": true,
    "contiguous_gradients": true
  },
  "bf16": { "enabled": true },
  "gradient_clipping": 1.0
}
```

```bash
deepspeed --num_gpus 8 train.py --deepspeed ds_config.json
```

DeepSpeed 还提供 **DeepSpeed-MoE**（专家并行）、**DeepSpeed-Inference**（量化推理内核）和 **DeepSpeed-Chat**（RLHF 流水线）。

延伸阅读：[DeepSpeed 文档](https://www.deepspeed.ai/)。

---

#### Megatron-LM

NVIDIA 研究院开发的大模型训练框架，三维并行的标杆实现：**数据并行 × 张量并行 × 流水线并行**。

| 并行类型 | 切分对象 | 适合场景 |
|---------|---------|---------|
| 数据并行（DP） | 输入数据 batch | 任何规模，基础 |
| 张量并行（TP） | 单层权重矩阵按行/列切分 | 单层太大，多卡在同一节点内（走 NVLink） |
| 流水线并行（PP） | 层间切分，不同节点负责不同层 | 模型层数多，跨节点（走 InfiniBand） |

**张量并行细节**：`nn.Linear(H, 4H)` 的权重矩阵按列切到 N 张卡，每张卡只存 `H × (4H/N)` 的部分，输入广播，输出 all-reduce 合并。对 Transformer 的 MLP 和 self-attention 均有对应的切分方案。

**流水线并行**使用 1F1B（one forward one backward）调度减少 bubble，但 bubble 率随流水线级数 P 增加：`bubble_rate ≈ (P-1)/(m+P-1)`，m 是 micro-batch 数。生产中 P 通常不超过 8。

Megatron-LM 是训练 GPT-3、LLaMA 系列等超大模型的主要工具，代码库同时是研究流水线调度和显存优化的参考实现。

延伸阅读：[Megatron-LM 仓库](https://github.com/NVIDIA/Megatron-LM)。

---

#### PyTorch FSDP（Fully Sharded Data Parallel）

PyTorch 原生的参数分片数据并行，对标 DeepSpeed ZeRO Stage 3，从 PyTorch 1.12 起内置。

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

model = MyTransformer()
wrapped = FSDP(
    model,
    auto_wrap_policy=transformer_auto_wrap_policy,   # 按 Transformer block 分片
    mixed_precision=MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
    ),
    sharding_strategy=ShardingStrategy.FULL_SHARD,   # 对应 ZeRO Stage 3
)
```

FSDP 的优势是与 `torch.compile`、`torch.distributed.checkpoint` 等 PyTorch 生态无缝衔接；代价是 API 比 DeepSpeed 配置更底层，调试时需要理解 all-gather / reduce-scatter 的时机。

**FSDP2**（PyTorch 2.4+）重写了内部实现，支持 per-parameter 分片粒度，与 `torch.compile` 的集成更稳定，是新项目的推荐选择。

---

#### torchrun / `torch.distributed`

PyTorch 分布式训练的启动器和通信原语。

```bash
# 单机 8 卡
torchrun --nproc_per_node=8 train.py

# 多机：每台机器各跑一次，指定 master 节点
torchrun --nproc_per_node=8 --nnodes=2 \
         --node_rank=0 --master_addr="10.0.0.1" --master_port=29500 train.py
```

`torchrun` 替代了旧的 `python -m torch.distributed.launch`，自动处理进程启动、SIGTERM 信号和弹性扩缩容（Elastic Training，节点失败时自动重组）。

**通信原语**：`dist.all_reduce`、`dist.all_gather`、`dist.reduce_scatter` 底层走 NCCL（NVIDIA）或其他后端（Gloo 用于 CPU / 调试）。操作默认同步，`async_op=True` 返回 `Work` 对象可以用来做计算通信重叠：

```python
work = dist.all_reduce(tensor, async_op=True)
# 在等待通信的同时做其他计算
local_compute(other_tensor)
work.wait()   # 确保 all_reduce 完成
```

---

#### torch.compile

PyTorch 2.0 引入的图编译系统，三层组成：

```
Python 代码
  → TorchDynamo（字节码捕获，提取静态计算图）
  → AOTAutograd（提前生成反向图，联合优化前向+反向）
  → TorchInductor（代码生成：CUDA 生成 Triton kernel，CPU 生成 C++/OpenMP）
```

```python
model = MyModel().cuda()
opt_model = torch.compile(model, mode="max-autotune")  # 离线 autotune 最快
# 或 mode="reduce-overhead"（减少框架开销，适合小 batch）
# 或 mode="default"（平衡编译时间和运行时性能）
```

**`max-autotune` 会在第一次运行时枚举多种 kernel 配置**，耗时较长（几十秒到几分钟），之后缓存复用。生产部署建议提前 warmup 或持久化编译缓存（`TORCHINDUCTOR_CACHE_DIR`）。

**动态 shape**：默认 `dynamic=False`，shape 变了就重新编译；`dynamic=True` 生成符号化 shape 的 kernel，兼容多种 shape，性能略低但不重编译。推理服务常用 `dynamic=True` 或固定几种常见 shape 分别编译。

---

#### torch.distributed.tensor（DTensor）与 DeviceMesh

PyTorch 2.0+ 引入的张量并行原语，让你直接在张量上声明分片策略，不用手写 all-gather / reduce-scatter：

```python
from torch.distributed.tensor import DeviceMesh, Shard, Replicate, distribute_tensor

mesh = DeviceMesh("cuda", [[0, 1, 2, 3]])   # 4 张卡组成 1D mesh

# 把权重矩阵按列分片到 4 张卡
weight = distribute_tensor(torch.randn(1024, 4096), mesh, [Shard(dim=1)])
# Replicate() 表示每张卡都有完整副本
bias   = distribute_tensor(torch.randn(4096),       mesh, [Replicate()])
```

DTensor 是 FSDP2 和 Tensor Parallel 的底层基础，也是将来统一 TP / PP / DP 三维并行的抽象层。

延伸阅读：[PyTorch 分布式文档](https://pytorch.org/docs/stable/distributed.html).


### DALI（Data Loading Library）

NVIDIA GPU 加速数据预处理管线，解决训练时 CPU 数据 pipeline 成为瓶颈的问题。图像解码、数据增强、格式转换全部在 GPU 上完成，消除 CPU→GPU 拷贝瓶颈。

```python
from nvidia.dali.pipeline import pipeline_def
import nvidia.dali.fn as fn

@pipeline_def(batch_size=64, num_threads=4, device_id=0)
def image_pipeline(file_root):
    jpegs, labels = fn.readers.file(file_root=file_root)
    images = fn.decoders.image(jpegs, device='mixed')   # GPU 解码
    images = fn.random_resized_crop(images, size=224)
    images = fn.crop_mirror_normalize(images,
                 mean=[0.485*255, 0.456*255, 0.406*255],
                 std=[0.229*255, 0.224*255, 0.225*255])
    return images, labels
```

与 PyTorch DataLoader 通过 `DALIGenericIterator` 对接，训练代码改动极小。在高分辨率图像、视频场景下提速明显；纯文本/向量场景收益有限。

> 占位：待补充多 GPU 场景下的 shard 配置说明。

延伸阅读：[DALI 官方文档](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/)。

## 十四、其他待合入的内容

### JIT（Just-In-Time Compilation，即时编译）

JIT 是"在需要执行的那一刻才做编译"，而不是提前把所有代码都编译好。

**对比三种编译时机：**

| 方式 | 编译时机 | 典型例子 |
|------|----------|----------|
| AOT（Ahead-of-Time） | 发布前，开发者机器上 | `nvcc` 编译出可执行文件 |
| JIT（Just-in-Time） | 运行时，第一次用到时 | PTX → SASS，Python `@jit` |
| 解释执行 | 每次执行都逐行翻译 | 早期 Python、Shell |

JIT 介于两者之间：代码以某种"半成品"形式分发，到目标机器上运行时才最终编译成机器码。

#### CUDA 里的 JIT 在做什么

CUDA 的 JIT 核心是 **PTX → SASS** 这一步。fatbin 里打包了 PTX（虚拟 GPU 汇编），当程序跑在一张编译时没有对应 SASS 的卡上，驱动会在第一次加载 kernel 时把 PTX 实时编译成那张卡的 SASS：

```
程序启动
  → cuModuleLoad 加载 fatbin
  → 驱动发现没有当前架构的 SASS
  → libnvidia-ptxjitcompiler.so 把 PTX 编译成 SASS   ← 这就是 JIT
  → 结果缓存到 ~/.nv/ComputeCache
  → 后续启动直接用缓存，不再重编
```

这就是为什么某些程序**第一次运行特别慢**，之后就正常了。

#### 为什么需要 JIT

NVIDIA 每隔几年出一代新架构（Ampere、Hopper、Blackwell……），SASS 指令集每代都变。如果只发 SASS，软件包每出一代新卡就要重新编译发布。有了 PTX，软件包发布时打一份 PTX 兜底，新卡上驱动 JIT 编译，用户不需要等新版软件包。PyTorch 源码里 `TORCH_CUDA_ARCH_LIST="9.0+PTX"` 那个 `+PTX` 就是在加这个兜底的 PTX。

#### CUDA 生态里 JIT 的几个层次

**1. Driver JIT（PTX → SASS）**
最底层，驱动自动完成，开发者无感知。

**2. NVRTC（NVIDIA Runtime Compilation）**
TensorRT、Triton、JAX XLA 用这个：在进程里把一段 CUDA C++ 字符串编译成 PTX，再加载执行。好处是可以根据运行时才知道的信息（shape、dtype、tile size）生成定制化 kernel，比预编译的通用 kernel 快很多。

**3. `torch.compile` / Triton**
PyTorch 2.0 引入，Python 写的算子经 TorchInductor 生成 Triton kernel，再经 NVRTC/ptxas 编译。第一次跑某个 shape 会有编译延迟（warmup），之后缓存复用。

**4. Numba `@cuda.jit`**
Python 函数经 LLVM NVVM IR → PTX 这条路编译，第一次调用时触发，产物可以用 `.inspect_asm()` 打印出来看。

#### JIT 的代价

- **首次延迟**：第一次执行该 kernel 时需要等编译完成，对延迟敏感的场景（推理服务）要做 warmup。
- **缓存管理**：缓存占磁盘，换驱动版本后缓存失效需要重建。
- **调试难度**：出错时调用栈里多了一层编译器，报错信息有时指向 PTX 而非原始代码。

#### 驱动层的代码加载与 JIT 实现

Runtime API 的 `cudaLaunchKernel` 背后，驱动层负责把 cubin/fatbin 载入 GPU、解析符号、返回函数句柄。当二进制里没有当前架构的 SASS 时，驱动会用其中的 PTX 现场编译——这正是上面讲的 JIT 的底层实现机制。

**加载流程**（Driver API 视角）：

```cpp
CUmodule module;
cuModuleLoad(&module, "kernel.cubin");        // 加载 cubin 或 fatbin
CUfunction kernel;
cuModuleGetFunction(&kernel, module, "myKernel");  // 获取函数句柄
```

驱动在 `cuModuleLoad` 时会：
1. 解析 fatbin 容器，查找匹配当前 GPU 架构的 SASS 二进制
2. 若找到匹配的 cubin，直接加载到 GPU 代码段
3. 若没有匹配的 SASS 但有 PTX，调用 `libnvidia-ptxjitcompiler.so` 即时编译
4. 编译结果缓存到 `~/.nv/ComputeCache/<hash>/`，下次启动直接复用

这解释了两个常见现象：
- **首次运行慢**：某些程序第一次运行特别慢，就是因为在做 PTX → SASS 编译并建缓存。
- **换驱动后又变慢**：驱动版本变化导致缓存失效，需要重新编译。

**缓存路径示例**：

```bash
~/.nv/ComputeCache/
├── 3a2f1b8c/   # 某个 kernel 的编译缓存
│   └── compute_90.bin  # H100 (sm_90) 的 SASS
└── 7d4e9a1f/
    └── compute_80.bin  # A100 (sm_80) 的 SASS
```

清空缓存会让所有 JIT 编译重新触发：`rm -rf ~/.nv/ComputeCache`。

### 各芯片算力数据对比

以下数据来自 FlagGems 实测，单位 TFLOPS（FP 类型）/ TOPS（INT8），显存带宽单位 GB/s。`—` 表示该精度无实测数据。

#### 显存与 Tensor 算力

| 芯片 | 厂商 | 显存(GiB) | 带宽(GB/s) | BF16 | FP16 | FP32 | TF32 | INT8 | FP8 | FP64 |
|------|------|----------:|----------:|-----:|-----:|-----:|-----:|-----:|----:|-----:|
| H100 | NVIDIA | 79.1 | 3230.0 | 958.7 | 935.5 | 48.6 | 480.6 | 1908.9 | 1864.8 | 61.8 |
| H800 | NVIDIA | 79.1 | 3230.0 | 958.7 | 896.8 | 48.6 | 498.4 | 1931.9 | 1778.9 | 1.1 |
| BW1000 | 海光 | 63.7 | 1529.5 | 473.9 | 472.1 | 60.9 | 236.9 | 947.7 | 477.4 | 30.5 |
| MTT-S5000 | 摩尔线程 | 79.7 | 1369.1 | 449.3 | 448.3 | 28.5 | 224.1 | 895.3 | 897.5 | 14.2 |
| C550 | 沐曦 | 63.0 | 1526.3 | 274.0 | 267.4 | 39.7 | 132.5 | 562.2 | — | — |
| BI-V150 | 天数智芯 | 32.0 | 595.4 | 117.9 | 122.5 | 32.7 | — | 360.4 | 103.4 | — |
| S60 | 燧原 | 48.0 | 485.6 | 129.8 | 129.8 | 32.7 | — | 259.6 | — | — |
| PPU-ZW810E | 平头哥 | 95.6 | 2139.1 | 127.7 | 127.9 | 27.3 | 59.8 | 218.2 | — | 6.9 |
| Ascend 910B4 | 昇腾 | 61.0 | 1257.8 | 33.7 | 33.6 | 20.3 | — | 67.3 | — | — |
| P800 | 昆仑芯 | 96.0 | 667.6 | 31.0 | 31.0 | — | 31.0 | — | — | — |

#### Vector 算力

| 芯片 | 厂商 | BF16 | FP16 | FP32 | INT8 | FP64 |
|------|------|-----:|-----:|-----:|-----:|-----:|
| H100 | NVIDIA | 66.7 | 66.7 | 65.9 | 133.5 | 30.8 |
| H800 | NVIDIA | 66.7 | 66.7 | 66.4 | 133.5 | 1.1 |
| BW1000 | 海光 | 7.3 | 30.3 | 15.2 | 15.2 | 15.1 |
| MTT-S5000 | 摩尔线程 | 19.0 | 19.0 | 17.0 | 12.7 | — |
| C550 | 沐曦 | 2.8 | 9.1 | 36.0 | 9.1 | 2.3 |
| BI-V150 | 天数智芯 | 30.8 | 31.3 | 15.3 | 16.0 | — |
| PPU-ZW810E | 平头哥 | 54.6 | 55.3 | 27.7 | 26.5 | 6.4 |
| S60 | 燧原 | 1.8 | 1.8 | 2.0 | 1.8 | — |
| Ascend 910B4 | 昇腾 | 1.7 | 2.1 | 1.7 | 0.6 | — |
| P800 | 昆仑芯 | 1.2 | 2.4 | 2.5 | 0.1 | — |

> Tensor 算力走矩阵乘加单元（MMA/Tensor Core），适合 GEMM、注意力等密集计算；Vector 算力走 SIMD/向量单元，适合逐元素激活、归一化等操作。两者差距大的芯片（如 H100、BW1000）意味着瓶颈更可能在 Tensor 路径上，Vector 单元相对空闲。

