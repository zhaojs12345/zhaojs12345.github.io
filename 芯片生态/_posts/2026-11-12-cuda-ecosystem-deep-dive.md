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

## 一、底层基础层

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

| 模块 | 职责 |
|------|-----|
| `nvidia.ko` | 核心,内含 Resource Manager:设备初始化、显存分配、通道与引擎管理、中断、ECC |
| `nvidia-uvm.ko` | 统一虚拟内存。`cudaMallocManaged`、page fault、按需页迁移都在这里 |
| `nvidia-modeset.ko` | 显示模式设置(KMS),数据中心卡用不上但通常仍加载 |
| `nvidia-drm.ko` | 对接 Linux DRM 框架,用于 PRIME、Wayland |
| `nvidia-peermem.ko` | GPUDirect RDMA 的对等内存注册,让 IB 网卡能直接注册显存 |

**用户态组件**:

| 组件 | 职责 |
|------|-----|
| `libcuda.so` | Driver API 的实现,整个 CUDA 的入口 |
| `libnvidia-ptxjitcompiler.so` | PTX → SASS 的运行时编译 |
| `libnvidia-ml.so` | NVML,`nvidia-smi` 的后端,也是各类监控系统的数据源 |
| `libnvidia-encode/decode.so` | NVENC/NVDEC 的接口层 |
| `nvidia-persistenced` | 持久化模式守护进程,避免驱动反复初始化带来的秒级延迟 |
| `nvidia-fabricmanager` | NVSwitch 系统的 fabric 配置,DGX/NVL72 上它不起来多卡就不通 |

用户态到硬件之间并非两段,中间还隔着一层 {% include tip.html id="gsp" %}。Blackwell 起官方主推开源内核模块,也是以它为前提:

```
用户态 libcuda.so  →  内核态 nvidia.ko  →  GPU 上的 GSP 固件  →  硬件
```

#### 驱动的核心职能

按实际承担的工作分,**五个核心职能 + 三个管理面**。核心的五项缺一不可,管理面是运维要用但程序本身不依赖的。

**一、设备与上下文管理。** 枚举 GPU、加载 {% include tip.html id="gsp" %}、建立 context。Context 是一切资源的归属单位:一个进程在一块卡上拥有独立的虚拟地址空间、通道与资源句柄,两个进程的设备指针互不相干。Runtime API 所说的 primary context,就是驱动替你隐式建的那一个。对应 `cuInit` / `cuDeviceGet` / `cuCtxCreate`。

**二、显存与虚拟地址空间。** 分配物理显存、维护 GPU 侧页表、管理 BAR 窗口,并提供统一虚拟寻址(UVA)让 CPU 与 GPU 的指针落在同一地址空间;托管内存的 page fault 与按需迁移也在这一层,由 `nvidia-uvm.ko` 承担。对应 `cuMemAlloc` / `cuMemcpy` / `cuMemCreate`。

**三、代码加载与 JIT 编译。** 把 cubin/fatbin 载入 GPU、解析符号、返回函数句柄;当二进制里没有当前架构的 SASS 时,用其中的 PTX 现场编译。编译结果缓存在 `~/.nv/ComputeCache`,这正是某些程序第一次运行格外慢的原因。对应 `cuModuleLoad` / `cuModuleGetFunction`。

**四、工作提交与同步。** 把 kernel launch 与拷贝命令写进命令缓冲区并敲 doorbell;维护 stream 的顺序语义、event 的时间戳与跨流依赖、host 侧的等待。CUDA Graph 则是把整张图一次提交。**五项里只有这一项有快路径**——提交在用户态完成,不陷内核。对应 `cuLaunchKernel` / `cuStreamSynchronize` / `cuEventRecord`。

**五、调度、隔离与错误处理。** 通道到各引擎(Compute / Copy / NVDEC)的分派、进程间的时间片轮转与抢占、MPS 与 MIG 的隔离,以及 ECC、XID 上报、显存页退役,和不可纠正错误之后的 context 作废语义。

三个管理面分别是:**监控**,即 NVML 提供的温度、功耗、时钟、利用率与进程清单,`nvidia-smi` 的全部数据来自这里;**多卡互联**,包括 P2P 建链与地址互映射、GPUDirect RDMA 的显存注册、与 Fabric Manager 协同配置 NVSwitch;**版本兼容**,即驱动与 Toolkit 之间的版本契约,它不是运行时功能,却决定了容器能不能起来。

回到前面那条快慢路径的划分:**第一、二、三项全是慢路径**,每次调用都要陷内核;**只有第四项有快路径**。这解释了工程上那条经验——初始化、显存分配、模块加载都应在启动阶段一次做完,热循环里只留 launch。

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

### 2. CUDA Runtime

Runtime API 是 CUDA Toolkit 提供的高层封装,头文件 `cuda_runtime.h`,链接库 `libcudart.so`。绝大多数开发者和深度学习框架实际用的都是它——写 `cudaMalloc`、写三尖括号启动 kernel,走的就是这一层。

#### 定位:它不绕过驱动,而是坐在驱动上面

调用链是三段:

```
你的代码  →  libcudart.so (Runtime API)  →  libcuda.so (Driver API)  →  内核模块  →  GPU
```

Runtime API 没有任何绕过 Driver API 的特权通道,**它能做的事 Driver API 都能做**,区别只在谁来管理那些琐碎的状态。这里有一条关键的版本边界:

| | 跟谁走 | 谁提供 |
|---|-------|-------|
| `libcudart.so` | CUDA Toolkit 版本 | Toolkit,可随应用一起分发,也可静态链接(`cudart_static`) |
| `libcuda.so` | **驱动版本** | 驱动安装包,只能由宿主机提供 |

容器里绝大多数"CUDA 版本不匹配"的报错都出在这条线上:镜像里带的是 Toolkit(`libcudart`),宿主机提供的是驱动(`libcuda`),两者的兼容关系由驱动版本决定,不是由镜像里的 CUDA 版本决定。

#### 与 Driver API 的关系

两套 API 功能基本对等,差别在抽象层级:

| | Driver API | Runtime API |
|---|-----------|------------|
| Context | 显式 `cuCtxCreate`,自己管压栈出栈 | 隐式,首次调用时惰性创建 primary context |
| 模块加载 | 显式 `cuModuleLoad` + `cuModuleGetFunction` | 由 `nvcc` 把 fatbinary 嵌进可执行文件并自动注册 |
| 启动 kernel | `cuLaunchKernel`,参数打包成指针数组 | `kernel<<<grid, block>>>(args)`,由 `nvcc` 翻译 |
| 错误类型 | `CUresult` | `cudaError_t`(与前者一一对应但枚举值不同) |
| 典型使用者 | 框架、JIT 编译器、运行时库 | 应用代码、算子实现 |

**primary context 是两者的交汇点。** Runtime 为每个设备维护一个 primary context,进程内所有 host 线程共享它;而 `cuCtxCreate` 创建的是独立 context。如果一个进程里既有 Runtime 代码又有 Driver API 代码(用 CuPy 或 Triton 时很常见),应当用 `cuDevicePrimaryCtxRetain` 拿到 Runtime 在用的那一个,而不是另建一个——否则两边的显存指针互不可见。

**什么时候仍然需要直接用 Driver API**:运行期动态加载 cubin 或 PTX(Triton、CuPy 这类 JIT 路线必须如此)、部署环境不装 Toolkit、需要精细控制 context 的创建与销毁、需要多 context 做隔离。

#### 核心功能

| 类别 | 主要接口 |
|------|---------|
| 设备管理 | `cudaSetDevice`、`cudaGetDeviceProperties`、`cudaDeviceReset` |
| 显存管理 | `cudaMalloc` / `cudaFree`、`cudaMemcpy`、`cudaMallocManaged`(托管内存)、`cudaHostAlloc`(锁页内存) |
| 流序分配器 | `cudaMallocAsync` / `cudaFreeAsync` 与内存池 `cudaMemPool` |
| 启动 kernel | `kernel<<<...>>>`、`cudaLaunchKernel`、`cudaFuncSetAttribute`(调整动态共享内存上限等) |
| 流与事件 | `cudaStreamCreate`、`cudaEventRecord`、`cudaStreamWaitEvent`、流优先级 |
| 图 | stream capture、`cudaGraphInstantiate`、`cudaGraphLaunch` |
| 同步 | `cudaStreamSynchronize`、`cudaDeviceSynchronize` |
| 错误处理 | `cudaGetLastError`、`cudaPeekAtLastError` |
| 占用率计算 | `cudaOccupancyMaxActiveBlocksPerMultiprocessor` |

有两处值得单独记住,它们都直接接着上一节的快慢路径:

**惰性初始化的代价集中在第一次调用。** 第一次 CUDA 调用会触发 primary context 创建,耗时在百毫秒量级并吃掉数百 MB 显存。CUDA 12 起默认 `CUDA_MODULE_LOADING=LAZY`,模块按需加载而非启动时全量注册,显著缩短启动时间、也减少无谓的显存占用。测性能时第一次迭代必须排除在外,原因就在这里。

**`cudaMallocAsync` 是驱动层面的显存池。** 它基于 VMM 接口实现,分配与释放挂在流的时序上,复用已有显存而不每次陷内核。这正是前面说的"慢路径"的官方解法——在它出现之前,各框架只能自己造显存池。

### 3. PTX(Parallel Thread Execution)

并行线程执行(PTX)是一种虚拟机指令集架构,从一开始就是 CUDA 的一部分。可以把 PTX 视为 NVIDIA CUDA GPU 计算平台的汇编语言。

- 类似 LLVM IR,跨 GPU 架构可移植
- 可用 NVRTC 在运行时从 PTX JIT 编译为 SASS
- 是 `nvcc` 中间产物,也可手写嵌入 `.cu` 文件

#### PTX 长什么样

一个 `out[i] = in[i] + 1.0f` 的 kernel,PTX 大致是这样:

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

自己生成一份看看:

```bash
nvcc -ptx kernel.cu -o kernel.ptx
```

一眼区分 PTX 与 SASS 的办法是看寄存器:PTX 里的 `%f1`、`%rd2` 是**虚拟寄存器,数量无限**,`.reg .f32 %f<3>` 只是声明这段代码要用几个;真实硬件每线程最多 255 个寄存器,**寄存器分配是 `ptxas` 在 PTX → SASS 这一步才做的**。所以单看 PTX 判断不了 occupancy,得用 `ptxas -v` 或直接看 SASS。

延伸阅读:NVIDIA 官方博客 [Understanding PTX, the Assembly Language of CUDA GPU Computing](https://developer.nvidia.cn/blog/understanding-ptx-the-assembly-language-of-cuda-gpu-computing/)。

### 4. SASS(Shader Assembly)

SASS 是 GPU 真正执行的原生机器码,由 `ptxas` 从 PTX 编译而来,与具体架构绑定(`sm_80`、`sm_90` 等)。如果说 PTX 是 CUDA 的"汇编语言",那 SASS 才是这颗芯片的汇编语言——PTX 还要再翻译一次,SASS 直接送进 SM 执行。

- `cuobjdump --dump-sass` 可反汇编查看
- 调优极致性能时需阅读 SASS 确认 stall / bank conflict

#### SASS 长什么样

还是那个 `out[i] = in[i] + 1.0f`,编到 `sm_80` 之后大致是:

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

自己生成一份:

```bash
nvcc -cubin -arch=sm_80 kernel.cu -o kernel.cubin
cuobjdump -sass kernel.cubin      # 反汇编
nvdisasm -c kernel.cubin          # 带控制流的反汇编
```

和 PTX 对照着看,三处差别最明显:

**寄存器是实的。** `R0`、`R1` 是编号固定的物理寄存器,不再是 PTX 里数量无限的 `%f1`。所以**只有看 SASS(或 `ptxas -v`)才知道一个 kernel 真实用了多少寄存器、会不会限制 occupancy**。

**多了常量存储访问。** `c[0x0][0x28]`、`c[0x0][0x160]` 是 constant bank,kernel 参数、grid 维度这些都由驱动预先放在这里,kernel 启动时不是"传参"而是读常量存储。

**指令是这一代硬件专有的。** `LDG`(global load)、`STG`、`S2R`(读特殊寄存器)、`ULDC`(uniform 常量加载,Turing 起才有)。每代架构的指令集都会变,NVIDIA 也不提供完整的 SASS 指令手册,只在 CUDA Binary Utilities 里列出助记符。

实际调优时最常从 SASS 里找这几样东西:`HMMA` / `IMMA` 确认 Tensor Core 指令有没有真的生成;`LDG.E.128` 确认访存有没有被向量化;**`STL` / `LDL` 则是坏消息——它们是 local memory 访问,意味着寄存器不够用、发生了 spill**。

延伸阅读:NVIDIA 官方文档 [CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/)。

### 5. NVVM IR

NVVM IR 是基于 LLVM IR 的中间表示,也是 `libNVVM` 编译器后端的输入格式。它在整条编译链里的位置比 PTX 更靠前:`nvcc` 内部的设备端前端 `cicc` 先把 `.cu` 降到 NVVM IR,再由 libNVVM 生成 PTX。

```
.cu  →[cicc]→  NVVM IR  →[libNVVM]→  PTX  →[ptxas]→  SASS
```

它的意义在于**给第三方编译器留了一个接入点**。任何已经基于 LLVM 的语言或框架——Numba、Julia、MLIR、Triton 的早期后端——都不必自己生成 PTX 文本,只要产出符合 NVVM 规范的 LLVM IR,剩下的交给 libNVVM。这也是为什么 Python 写的 kernel 能编译成 GPU 代码:Numba 的 `@cuda.jit` 走的正是这条路。

NVVM IR 不是任意的 LLVM IR,而是一个**受约束的子集加一组约定**:地址空间有固定编号(1 是 global、3 是 shared、4 是 constant、5 是 local),GPU 专有能力通过 `llvm.nvvm.*` intrinsic 暴露,kernel 入口靠 `nvvm.annotations` 元数据标记。

#### NVVM IR 长什么样

同一个 `out[i] = in[i] + 1.0f`,NVVM IR 大致是:

```llvm
define void @add(float addrspace(1)* %out) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %idx = zext i32 %tid to i64
  %ptr = getelementptr inbounds float, float addrspace(1)* %out, i64 %idx
  %val = load float, float addrspace(1)* %ptr, align 4
  %res = fadd float %val, 1.000000e+00
  store float %res, float addrspace(1)* %ptr, align 4
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()

!nvvm.annotations = !{!0}
!0 = !{void (float addrspace(1)*)* @add, !"kernel", i32 1}
```

三处 NVVM 特有的痕迹:`addrspace(1)` 标明这是全局内存指针;`llvm.nvvm.read.ptx.sreg.tid.x` 这类 intrinsic 对应 PTX 里的特殊寄存器 `%tid.x`;末尾的 `nvvm.annotations` 把 `@add` 标记为 kernel 而非普通设备函数——没有这条元数据,它编出来只是个 `.func`,不是可启动的 `.entry`。

用 Numba 可以直接把它打印出来:

```python
from numba import cuda

@cuda.jit
def add(out):
    i = cuda.grid(1)
    out[i] += 1.0

print(add.inspect_llvm())   # NVVM IR
print(add.inspect_asm())    # 生成的 PTX
```

**和 PTX 的分工**:NVVM IR 仍是编译器世界的通用表示,带类型系统、SSA、可做各种 LLVM 优化 pass;PTX 已经是面向 GPU 执行模型的虚拟汇编。所以优化主要发生在 NVVM 这一层,PTX 之后只剩寄存器分配和指令调度。

延伸阅读:NVIDIA 官方文档 [NVVM IR Specification](https://docs.nvidia.com/cuda/nvvm-ir-spec/)。

---

## 二、编程模型核心概念

### 线程层次

```
Grid → Block → Warp(32 线程)→ Thread
```

- **Thread**:最小执行单元
- **Warp**:32 个 thread 的调度单位,同一 warp 内 SIMT 执行
- **Block**:共享 Shared Memory 和 `__syncthreads()`
- **Grid**:一次 kernel launch 的全部 blocks

### 内存层次

| 层级 | 访问范围 | 延迟 | 容量 |
|------|---------|------|------|
| Register | 单 thread | ~1 cycle | 有限(sm_90: 255/thread) |
| Shared Memory / L1 | Block 内 | ~32 cycle | 164KB/SM (H100) |
| L2 Cache | 全 GPU | ~200 cycle | 50MB (H100) |
| Global Memory (HBM) | 全 GPU | ~600 cycle | 80GB (H100 SXM) |
| Constant Memory | 全 GPU(只读) | 广播时=register | 64KB |
| Texture Memory | 全 GPU(只读,空间局部性缓存) | 同 L1 | — |

### 执行模型新特性(Hopper/H100)

- **TMA(Tensor Memory Accelerator)**:专用异步 bulk 数据搬运引擎,从 global → shared,无需 thread 参与地址计算
- **warpgroup MMA**:4 个 warp 协作完成 wgmma 指令,吞吐是 Ampere 的 2×
- **Thread Block Cluster**:多个 block 组成 cluster,共享 Distributed Shared Memory(DSMEM),跨 SM 低延迟通信

---

## 三、编译工具链

### 1. NVCC
NVIDIA 的 CUDA 编译器驱动,不是真正的编译器前端。
- 拆分 host 代码(转给 g++/clang)和 device 代码(转给 `cicc`/`ptxas`)
- 核心流程:`.cu` → `cicc`(NVVM IR)→ `ptxas`(SASS/cubin)→ fatbinary → 嵌入可执行文件
- 重要参数:`-arch=sm_90`(实体架构)、`-gencode`(多架构 fatbin)、`--ptxas-options=-v`(寄存器/shared mem 用量)

### 2. NVRTC(NVIDIA Runtime Compilation)
在运行时把 CUDA C++ 字符串编译为 PTX 或 cubin。
- TensorRT、Triton、JAX XLA 等框架的 JIT 编译依赖它
- 支持 C++17,可在运行时根据 shape/dtype 特化 kernel

### 3. ptxas
PTX → SASS 汇编器,`nvcc` 内部调用,也可独立使用。
- `--verbose` 输出寄存器数、shared mem 占用、spill 量

### 4. cuobjdump / nvdisasm
反汇编工具,查看 fatbin 内的 PTX 和 SASS。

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

---

## 四、核心数学库

### 1. cuBLAS
稠密线性代数,BLAS Level 1/2/3。
- `cublasSgemm`:单精度矩阵乘,底层调 Tensor Core
- **cuBLASLt**:轻量级版本,支持自定义 epilogue(如 bias+ReLU 融合)、混合精度(FP8 on H100)
- **cuBLASMp**:多 GPU/多节点 BLAS,基于 NCCL+cuBLAS

### 2. cuDNN
深度学习算子库,最核心的 AI 基础库。
- Conv(前向/反向)、Pooling、BatchNorm、LayerNorm、Softmax、Attention
- **cuDNN Flash Attention**:从 v8.9 起支持 MHA fused kernel(FlashAttention-2 风格)
- Graph API(v8+):描述算子图,让 cuDNN 自动融合和选 algo
- 支持 FP32/TF32/FP16/BF16/INT8/FP8(Hopper)

### 3. cuFFT
快速傅里叶变换。
- 1D/2D/3D,实数/复数,单/双精度
- `cufftPlanMany` 支持批量 FFT(信号处理、科学计算)
- **cuFFTMp**:多 GPU 分布式 FFT

### 4. cuSPARSE
稀疏矩阵运算。
- SpMM(稀疏×稠密)、SpGEMM(稀疏×稀疏)、SpSV(稀疏三角求解)
- 支持 CSR/CSC/COO/BSR 格式
- Ampere 起支持结构化稀疏(2:4 sparsity)加速

### 5. cuSolver
线性代数求解器,分三个子库:
- **cuSolverDN**:稠密矩阵(LU/QR/SVD/Cholesky)
- **cuSolverSP**:稀疏直接解法(基于 cuSPARSE)
- **cuSolverRF**:稀疏矩阵重因子化(适合同一稀疏结构多次求解)

### 6. cuRAND
随机数生成。
- XORWOW、MRG32k3a、Philox、MTGP32 等多种 RNG
- Host API(CPU 控制)+ Device API(kernel 内直接生成)

### 7. cuTENSOR
通用张量收缩库(爱因斯坦求和)。
- `cutensorContraction`:任意维度张量收缩,自动利用 Tensor Core
- 比手写 cuBLAS reshape 更优雅,TensorFlow/PyTorch 后端有使用
- **cuTENSORMg**:多 GPU 版本

### 8. cuSPARSELt
结构化稀疏(2:4 sparsity)专用加速库,Ampere/Hopper 上 SpMM 吞吐是稠密的 2×。

---

## 五、高性能模板库

### 1. Thrust
类似 C++ STL 的并行算法库。
- `thrust::sort`、`thrust::reduce`、`thrust::transform`、`thrust::scan`
- 后端可切换(CUDA/TBB/OpenMP),与 STL 无缝互操作
- 现随 CCCL(CUDA Core Compute Libraries)维护

### 2. CUB(CUDA UnBound)
Block/Warp/Device 级别的 collective primitives,是 Thrust 的底层。
- `cub::BlockReduce`、`cub::WarpScan`、`cub::DeviceRadixSort`
- 高性能 kernel 开发者直接用 CUB,比自己写 reduction 快且正确
- 现随 CCCL 维护(GitHub: nvidia/cccl)

### 3. CUTLASS(CUDA Templates for Linear Algebra Subroutines)
GEMM 的模板化实现,可定制 epilogue、tile size、数据类型。
- 覆盖 Volta/Turing/Ampere/Hopper 所有 Tensor Core 变体
- **CUTLASS 3.x**:引入 CuTe(Cute Tensor)抽象,用 `Layout`/`Tensor` 描述 tiling,大幅简化 Hopper TMA + wgmma 编程
- TensorRT、vLLM、FlashAttention 等都在 CUTLASS 之上构建
- GitHub: NVIDIA/cutlass

### 4. CuTe(CUTLASS 3.x 子库)
描述 tensor layout 和 tiling 的元编程框架,不是独立库,是 CUTLASS 3.x 的核心抽象层。可单独 include 用于自定义 kernel。

---

## 六、AI / 推理生态

### 1. TensorRT
NVIDIA 的推理优化引擎。
- 解析 ONNX/TF/PyTorch 模型 → 图优化(算子融合、常量折叠)→ 生成优化后的引擎文件
- 自动选 kernel(cuBLASLt algo / cuDNN algo / 自定义 plugin)
- 支持 FP32/FP16/INT8/FP8 量化,Sparsity 加速
- **TensorRT-LLM**:专为 LLM 推理设计,内置 PagedAttention、TP/PP 并行、inflight batching

### 2. cuDNN(已在数学库中提及)
AI 框架(PyTorch/TF/JAX)的算子底层。

### 3. NCCL(NVIDIA Collective Communications Library)
多 GPU / 多节点集合通信。
- AllReduce、AllGather、ReduceScatter、Broadcast、Send/Recv
- 自动选通信路径:NVLink(机内)> NVSwitch(NVLink fabric)> InfiniBand RDMA > PCIe
- DDP(PyTorch DistributedDataParallel)、Megatron-LM、DeepSpeed 的通信底层

### 4. NVSHMEM
基于 OpenSHMEM 的 GPU 间 PGAS(分区全局地址空间)通信。
- 允许 device kernel 直接 `nvshmem_put`/`nvshmem_get` 到其他 GPU 内存
- 适合细粒度、不规则的 GPU-to-GPU 通信模式(如稀疏通信)

### 5. Triton Inference Server(Triton)
生产级模型推理服务框架。
- 支持 TensorRT、ONNX Runtime、PyTorch TorchScript、TF SavedModel 等多后端
- gRPC/HTTP 接口,动态 batching,模型集成(ensemble)
- 配套 Perf Analyzer 做性能基准测试

### 6. TransformerEngine
针对 Transformer 的混合精度训练库(FP8 on Hopper)。
- 提供 `te.Linear`、`te.LayerNorm`、`te.MultiheadAttention` 等 FP8 感知模块
- 与 Megatron-LM、NeMo 深度集成

---

## 七、科学计算 & 领域库

### 1. AmgX
代数多重网格求解器,用于 CFD/FEA 中大规模稀疏线性系统。
- OpenFOAM、ANSYS Fluent 等 CFD 软件的 GPU 加速后端

### 2. cuQuantum
量子计算模拟加速库,两个子组件:
- **cuStateVec**:状态向量模拟(全振幅量子电路模拟)
- **cuTensorNet**:张量网络收缩(适合更大量子比特数,近似模拟)
- Qiskit Aer、PennyLane GPU 后端基于此

### 3. HPC-X / OpenMPI GPU-Aware
MPI 实现,支持 GPU buffer 直接作为 MPI send/recv 缓冲区(需 GPUDirect RDMA)。

### 4. NVPL(NVIDIA Performance Libraries)
针对 Grace(ARM)CPU 的性能库套件,包含 BLAS/LAPACK/FFT/SPARSE,与 CUDA 生态配合用于 Grace-Hopper 超级芯片。

### 5. cuDSS(CUDA Direct Sparse Solver)
直接稀疏求解器,2023 年推出,补充 cuSolver 在大规模稀疏直接法上的能力。

---

## 八、图像 / 视觉 / 媒体

### 1. NPP(NVIDIA Performance Primitives)
图像处理原语库。
- 色彩空间转换、几何变换、滤波、形态学操作、统计
- 对标 OpenCV,但更底层、性能更高

### 2. nvJPEG / nvJPEG2000
JPEG/JPEG2000 的 GPU 加速编解码。
- 训练数据 pipeline 的解码瓶颈常用此优化

### 3. Video Codec SDK(NVENC / NVDEC)
硬件视频编解码。
- NVENC:H.264/HEVC/AV1 编码(专用硬件引擎,不占 CUDA core)
- NVDEC:解码,支持 4K/8K
- FFmpeg GPU 加速后端基于此

### 4. VPI(Vision Programming Interface)
计算机视觉算法库,统一 CPU/GPU/NVDLA 后端。
- 多目标追踪、光流(TVL1/Farneback)、特征检测、stereo disparity
- 主要面向 Jetson 嵌入式平台

### 5. OptiX
光线追踪 SDK。
- 基于 NVIDIA RT Core(Turing+)的 BVH 加速光线遍历
- 用于离线渲染(Blender Cycles GPU)、科学可视化

### 6. CUDA-X Rendering(EGL / OpenGL / Vulkan 互操作)
CUDA 与图形 API 的 interop,共享 GPU buffer,零拷贝。

---

## 九、内存管理进阶

### 1. Unified Memory(统一内存)
`cudaMallocManaged` 分配,CPU 和 GPU 共享同一虚拟地址空间。
- 按需迁移(page fault 驱动),开发方便但性能不可预测
- Hopper 上支持 `cudaMemAdvise` 预取策略优化

### 2. CUDA Streams
异步执行队列,实现 kernel + memcpy overlap。
- `cudaStreamCreate`、`cudaStreamSynchronize`
- 多 stream 并发执行需满足依赖无关性

### 3. CUDA Events
精确 GPU 计时和 stream 间同步点。
- `cudaEventRecord` / `cudaEventSynchronize` / `cudaEventElapsedTime`

### 4. CUDA Graphs
将一系列 kernel 和 memcpy 记录为 DAG,一次性 launch,消除 CPU launch overhead。
- 对小 kernel 密集型工作负载(如 LLM decode 阶段)提升显著
- PyTorch `torch.cuda.CUDAGraph` 封装此功能

### 5. VMM(Virtual Memory Management)
细粒度虚拟内存管理 API(CUDA 10.2+)。
- `cuMemCreate` / `cuMemMap`:物理内存分配与虚拟地址映射分离
- PagedAttention(vLLM)的 GPU KV Cache 内存管理基于此实现

### 6. GPUDirect 技术家族
- **GPUDirect RDMA**:网卡/InfiniBand 直接与 GPU 内存交换数据,绕过 CPU
- **GPUDirect Storage(GDS)**:NVMe SSD 直接 DMA 到 GPU 内存(`cuFile` API)
- **GPUDirect Video**:视频帧捕获设备直接送入 GPU

---

## 十、多 GPU / 多节点并行

### 1. NVLink & NVSwitch
GPU 间高带宽互联。
- NVLink 4.0(Hopper):单向 900 GB/s(双向 1.8 TB/s,8 卡 NVSwitch fabric)
- NVSwitch:机箱内全互联交换芯片,所有 GPU 以全带宽通信

### 2. NCCL(已在 AI 生态提及)

### 3. MPI + NVSHMEM(已提及)

### 4. 并行策略(框架层)
- **Data Parallelism**:DDP(PyTorch),每卡完整模型,AllReduce 梯度
- **Tensor Parallelism**:Megatron-LM,矩阵按列/行分割到多卡
- **Pipeline Parallelism**:模型按层切分,micro-batch 流水
- **Sequence Parallelism**:序列维度切分(DeepSpeed Ulysses / Ring Attention)
- **Expert Parallelism**:MoE 模型的 expert 分布到多卡

---

## 十一、语言绑定 & 高层框架

### 1. PyCUDA
Python 直接操作 CUDA,`pycuda.driver` 对应 Driver API,`pycuda.compiler` 包装 NVRTC。

### 2. Numba CUDA
Python JIT 编译器,用 `@cuda.jit` 装饰器写 GPU kernel,底层生成 PTX。

### 3. CuPy
NumPy 兼容的 GPU 数组库,底层调 cuBLAS/cuFFT/cuSPARSE。
- `import cupy as cp`,API 几乎与 NumPy 一致

### 4. PyTorch
最主流的深度学习框架,CUDA 集成最深。
- ATen 算子库 → 调 cuBLAS/cuDNN/CUTLASS
- `torch.compile`(TorchDynamo + TorchInductor):Python 代码 → Triton kernel JIT
- `torch.distributed`:封装 NCCL

### 5. JAX
Google 的函数式 ML 框架,XLA 编译器后端,CUDA 支持通过 XLA+NVPTX。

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

### 9. RAFT
Rapids 的基础机器学习原语库(ANN、距离计算、矩阵操作),供 cuML/cuVS 使用。

---

## 十二、容器 & 部署

### 1. NGC(NVIDIA GPU Cloud)
NVIDIA 官方容器镜像仓库(ngc.nvidia.com)。
- 提供预装 CUDA/cuDNN/TensorRT/PyTorch/TF 的优化容器
- 每月更新,是生产部署的推荐起点

### 2. NVIDIA Container Toolkit(nvidia-docker)
使容器内可访问 GPU,`--gpus all` 参数背后的实现。

### 3. Triton Inference Server(已提及)
