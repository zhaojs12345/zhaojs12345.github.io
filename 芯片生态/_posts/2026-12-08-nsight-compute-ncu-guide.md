---
layout: post
title: "Nsight Compute(ncu)使用指南:背景、原理与实战用法"
date: 2026-12-08 10:00:00 +0800
excerpt: "从背景讲到落地:为什么 nvidia-smi 和框架计时不够用、ncu 读的硬件计数器从哪来、kernel replay 与锁时钟为什么让 Duration 不等于真实耗时,再到 kernel 过滤、set/section/metrics 分级采集、源码级 stall 归因,以及从 Speed Of Light 出发的完整判读路径与常见坑。"
---

> 适用版本：CUDA 11.0 及以后随 Toolkit 分发的 Nsight Compute（2020.1+）。各版本选项略有差异，命中不确定时以 `ncu --help` 和 `ncu --list-sets` 的实际输出为准。

---

## 一、背景

### 1.1 为什么需要 ncu

拿到一个慢的 GPU 程序，能直接观察到的信息非常有限：

- `nvidia-smi` 只给出卡级别的利用率、功耗、显存占用。它的 "GPU-Util" 是**采样窗口内有 kernel 在跑的时间占比**，不是算力利用率——一个只用了 3% 算力的 kernel 占满时间轴，这个数字照样是 100%。
- 框架侧的计时（`torch.cuda.Event`、`time.perf_counter` 加同步）只能告诉你某段代码耗时多少，不解释为什么。
- 日志里的吞吐（tokens/s、samples/s）是端到端结果，瓶颈可能在任何一层。

这些都停在"哪里慢"。要回答"**为什么慢、改什么能快**"，必须进到 kernel 内部，看 SM 的计算单元有没有吃满、访存请求是否合并、warp 停在哪类依赖上、occupancy 被什么限制住。这些量只存在于 GPU 内部的硬件性能计数器里，而 ncu（Nsight Compute）就是读取并解释这些计数器的工具。

一句话定位：**ncu 是逐 kernel 的硬件级性能剖析器，回答"这个 kernel 为什么慢"。**

### 1.2 工具谱系：从 nvprof 到 nsys + ncu

| 时期 | 工具 | 状态 |
|---|---|---|
| CUDA 10 之前 | `nvprof` + `nvvp`（Visual Profiler） | 既做时间线又做 counter，一个工具全包 |
| CUDA 10 起 | 拆成 `nsys` + `ncu` | nvprof/nvvp 进入弃用，Ampere（sm_80）起不再支持新架构 |
| 现在 | `nsys`（系统级）+ `ncu`（kernel 级） | 底层统一基于 CUPTI / PerfWorks 重写 |

拆分的原因是两类需求的开销差了两个数量级：时间线追踪可以近实时跑完整个应用，而 counter 采集需要把同一个 kernel 反复重放几十上百次。强行放在一个工具里，必然是"要么不准，要么跑不完"。

### 1.3 ncu 与 nsys 的分工

> 两者的字段级对照与 nsys 侧的输出说明,见[CUDA 完整生态详解]({% post_url 2026-11-12-cuda-ecosystem-deep-dive %})的「Nsight 性能分析工具」一节,本文专注把 ncu 讲透。

| 维度 | nsys (Nsight Systems) | ncu (Nsight Compute) |
|---|---|---|
| 粒度 | 整个应用的时间线 | 单个 kernel 内部 |
| 看什么 | CPU/GPU 协同、stream 并发、H2D/D2H 拷贝、NCCL 通信、API 阻塞 | SM/显存吞吐、访存合并、warp stall、occupancy、指令组成 |
| 开销 | 低，可跑完整训练 step | 高，单 kernel 常需上百次重放 |
| 输出 | `.nsys-rep` 时间线 | `.ncu-rep` 指标报告 |
| 回答 | 时间花在哪个阶段 | 这个 kernel 为什么慢 |

**正确的使用顺序是先 nsys 后 ncu**：用 nsys 跑一遍找出占总时间最多、或调用最频繁的那几个 kernel，再用 ncu 只对这几个下钻。一上来就 `ncu ./app` 全量采集，大模型训练脚本能跑几个小时甚至跑不完。

### 1.4 组件构成

- `ncu`：命令行工具，采集 + 导出 + 文本输出。服务器上基本只用这个。
- `ncu-ui`：图形界面，看 Roofline 图、Source 页的 SASS/源码对照、多报告 baseline 对比。可以在本地装一份，把服务器上生成的 `.ncu-rep` 拷回来看。
- `.ncu-rep`：报告文件，自包含（可带源码），能用 `ncu --import` 或 ncu-ui 打开。
- section / rule 文件：安装目录下的 `sections/` 目录（典型路径 `/opt/nvidia/nsight-compute/<版本>/sections/` 或 `$CUDA_HOME/nsight-compute-<版本>/sections/`），`.section` 定义采集哪些 metric 和怎么展示，`.py` 是分析规则，都是明文可读、可自定义。

---

## 二、原理

理解原理不是学术兴趣，而是直接决定你会不会误读数据——尤其是 2.4 节讲的那件事。

### 2.1 硬件性能计数器从哪来

GPU 的各个功能单元内部都埋了一组计数器（performance monitor，PM）：

```
GPC / SM          → 指令发射数、各流水线活跃周期、warp 活跃数、stall 原因分布
L1TEX（L1/纹理）  → 请求数、sector 数、命中数、shared memory bank conflict
LTS（L2 slice）   → 读写请求、命中、与 DRAM 的流量
DRAM / FBPA       → 实际读写字节数
NVLink / PCIe     → 链路流量
```

ncu 通过 **CUPTI 的 Profiling API**（底层是 NVIDIA 的 PerfWorks 库）配置这些计数器：在 kernel 启动前让计数器归零并开始计数，kernel 结束后读回数值。这是硬件直接计数，不是采样估计，所以 `dram__bytes.sum` 这类量是精确值。

关键限制：**每个单元的计数器数量是有限的**（物理寄存器），一次 pass 只能同时配置其中一小部分。`--set full` 要上百个 metric，远超一次能配置的数量——这直接导致了 2.3 节的 replay。

### 2.2 metric 命名体系

ncu 的 metric 名字很长，但结构严格，读懂构造法就不用背：

```
         l1tex__t_sectors_pipe_lsu_mem_global_op_ld . sum
         └─单元─┘ └──────── 计数的对象 ────────────┘  └聚合┘
```

**单元前缀**（在哪测的）：

| 前缀 | 含义 |
|---|---|
| `sm__` | 流多处理器整体 |
| `smsp__` | SM sub-partition（调度器级，warp 相关指标多在这层） |
| `l1tex__` | L1 / 纹理单元（global、local、shared 访存都经过它） |
| `lts__` | L2 cache slice |
| `dram__` | 显存（HBM/GDDR） |
| `gpu__` | 整卡聚合 |
| `launch__` | 启动配置（grid/block/寄存器数，非计数器，来自启动参数） |
| `sass__` / `derived__` | SASS 指令级、派生量 |

**聚合后缀**（怎么汇总的）：

| 后缀 | 含义 |
|---|---|
| `.sum` | 所有实例求和（要总量用这个） |
| `.avg` / `.min` / `.max` | 实例间的均值/极值（看负载均衡用） |
| `.per_second` | 除以时间，得到速率 |
| `.pct_of_peak_sustained_elapsed` | 占理论峰值的百分比，分母用 elapsed 周期 |
| `.pct_of_peak_sustained_active` | 同上，但分母只算单元活跃的周期 |
| `.ratio` | 比值 |

注意 `_elapsed` 和 `_active` 的差别：前者分母是 kernel 全程，后者分母只有该单元真正工作的周期。**判断整体瓶颈要用 `_elapsed`**，用 `_active` 会把"大部分时间闲着、偶尔满载"的单元看成利用率很高。

**几个必须认识的 metric**：

| metric | 报告里的名字 | 用途 |
|---|---|---|
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | Compute (SM) Throughput | 算力利用率 |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` | DRAM Throughput | 显存带宽利用率 |
| `dram__bytes.sum` | — | 实际读写显存字节数，算真实 AI 用 |
| `sm__warps_active.avg.pct_of_peak_sustained_active` | Achieved Occupancy | 实际活跃 warp 占比 |
| `launch__waves_per_multiprocessor` | Waves Per SM | < 1 说明 grid 太小喂不满 |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` | — | global load 的 sector 数 |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` | — | global load 的请求数，与上一行相除判断访存合并 |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` | — | shared memory bank conflict 次数 |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` | — | Tensor Core 有没有真的用上 |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` | Stall Long Scoreboard | 等显存的停顿，memory-bound 的直接证据 |

查询命令：`ncu --query-metrics` 列出当前芯片支持的全部 metric，`ncu --query-metrics-mode suffix --metrics <名字>` 看某个 metric 支持哪些后缀。

### 2.3 kernel replay：开销从哪来

既然一次 pass 配不下所有 metric，ncu 的做法是：**把同一个 kernel 反复执行多次，每次采集一批不同的 metric，最后拼成一份报告。**

问题在于 kernel 会改写显存，第二次跑的输入就不对了。所以 ncu 在每次 replay 前会保存、之后恢复 kernel 可能写到的显存区域。这既是开销的来源，也是若干限制的来源。

四种 replay 模式（`--replay-mode`）：

| 模式 | 做法 | 适用 / 代价 |
|---|---|---|
| `kernel`（默认） | 单个 kernel 原地重放，保存/恢复其可写显存 | 通用。开销高；kernel 间若有隐式依赖会失真 |
| `application` | 重跑整个应用，每轮采不同 metric | kernel 不能原地重放时（如依赖主机侧状态）。要求应用可重复、确定性 |
| `range` | 重放一段区间（由 `cudaProfilerStart/Stop` 或 NVTX 界定）内的所有 API | 要分析并发 kernel、CUDA Graph 等整体行为时。区间内指标是**合并**的，不再区分单个 kernel |
| `app-range` | 区间 + 重跑应用 | 上两者的组合 |

配套选项：
- `--graph-profiling node|graph`：CUDA Graph 是按节点逐个剖析（默认 `node`），还是把整张图当一个整体。
- `--app-replay-match name|grid|all`：application 模式下，靠什么把多轮之间的 kernel 对上。
- `--range-replay-options`：如 `disable-host-save`、`disable-host-restore`，在确定区间不依赖主机内存状态时省掉保存/恢复，提速。

**实践含义**：`--set full` 对一个 kernel 可能触发几十到上百次 replay。所以"先用 nsys 定位、再用 ncu 配合 `-k` 和 `-c` 只打几个 kernel"不是建议，是必须。

### 2.4 时钟与缓存控制：为什么 ncu 的 Duration 不等于真实耗时

这是最常见的误读来源。为了让多轮 replay 的数据可比，ncu 默认会改变 GPU 的运行环境：

- **锁时钟**（`--clock-control`，默认 `boost`）：把 GPU 锁在固定的 boost 频率，消除 DVFS 抖动。真实运行时频率会因为功耗墙、温度墙而波动，所以 ncu 测出的时间通常比真实场景**偏乐观**。
  - 取值：`base`（基础频率）、`boost`（默认）、`force-boost`、`none`（不干预）、`reset`。
  - 想测贴近真实的时间，用 `--clock-control none`，但多轮之间的可比性会变差。
- **刷缓存**（`--cache-control`，默认 `all`）：每轮 pass 前清空 L1/L2。这保证每轮面对同样的冷缓存，但真实连续执行时 kernel 往往能吃到上一个 kernel 留下的热缓存。所以 ncu 报的命中率和耗时对"流水线中的第 N 次调用"是偏保守的。
  - 想看热缓存行为用 `--cache-control none`。
- **串行化**：剖析期间 kernel 被串行执行，多 stream 并发、kernel 重叠全部消失。

结论要记牢：

> **ncu 的 `Duration` 用于同一条件下的横向比较（改前 vs 改后），不能当作程序真实运行时的 kernel 耗时。真实耗时看 nsys 时间线。**

### 2.5 两类采样

除了精确计数，ncu 还有两套统计采样机制：

- **Warp sampling（PC sampling）**：SM 周期性地抽查当前 warp 停在哪条指令、因为什么原因停（等显存、等同步、等指令依赖……）。Warp State Statistics 和 Source 页的 stall 归因都来自这里。因为是采样，样本少时数字会抖，循环执行次数极少的 kernel 要当心。相关选项 `--warp-sampling-interval`（实际频率是 `2^(5+value)` 周期）、`--warp-sampling-max-passes`。
- **PM sampling**：周期性采样性能计数器，得到指标**随时间变化**的曲线，而不是整个 kernel 的一个总数。对长 kernel（如大 attention、persistent kernel）很有用——能看出前半段 memory-bound、后半段 compute-bound 这类相位差异。选项 `--pm-sampling-interval`、`--pm-sampling-buffer-size`，metric 用 `pmsampling:` 前缀指定。

### 2.6 section 与 rule 机制

- **section**：一组相关 metric 加展示方式的打包。报告里的 "GPU Speed Of Light Throughput"、"Memory Workload Analysis" 这些标题块就是 section。定义在 `sections/*.section`，纯文本。
- **set**：若干 section 的集合，用 `--set` 选。常见有 `basic`、`full`、`roofline` 等（**各版本不完全一致，以 `ncu --list-sets` 为准**；不指定 `--set`/`--section`/`--metrics` 时采集的是一组轻量默认 section）。
- **rule**：用 Python 写的启发式分析脚本（NvRules API），读取 metric 后输出结论，就是报告里那些绿色/黄色的建议文字，例如 "This kernel is bound by memory bandwidth" 或 "Occupancy is limited by register usage"。`--list-rules` 列出，`--apply-rules no` 关闭，`--print-rule-details` 展开细节。

两者都可自定义：把自己写的 `.section`/`.py` 放一个目录，用 `--section-folder` 指过去，就能把团队内部的判读经验固化成工具输出。对算子库这类反复做同类优化的场景，很值得做。

### 2.7 SOL 与 Roofline 怎么算

**Speed Of Light (SOL)** 的逻辑很简单：把每个单元的实测吞吐除以该芯片该单元的理论峰值，取百分比。报告顶部的 Compute Throughput 和 Memory Throughput 分别是计算流水线和访存路径上**各子单元的最大值**——所以它回答的是"离硬件极限还有多远"，而不是"平均用了多少"。

**Roofline** 把 kernel 画成一个点：

```
横轴 Arithmetic Intensity = 浮点运算数 / 访存字节数 (FLOP/Byte)
纵轴 达成的 FLOP/s
屋顶 = min(峰值算力, AI × 峰值带宽)
```

点落在斜线段（带宽屋顶）下方 → memory-bound，继续优化指令没意义，要减少访存或提高复用；落在平台段下方 → compute-bound，该考虑 Tensor Core、降精度、减少冗余计算。离屋顶很远 → 既没打满算力也没打满带宽，通常是延迟问题（occupancy 不足、stall 严重）。

ncu 的 AI 用 `dram__bytes.sum` 作分母（真实到显存的流量，已经体现了 cache 的收益），用各精度的 FLOP 计数作分子，所以它是**实测 AI，不是理论 AI**。这点很重要：理论上 AI 很高的算子，若 cache 命中差，在图上会左移成 memory-bound。

---

## 三、安装、权限与环境

### 3.1 获取

- 随 CUDA Toolkit 安装，可执行文件在 `$CUDA_HOME/bin/ncu`（或 `/opt/nvidia/nsight-compute/<版本>/ncu`）。
- 也可从 NVIDIA 官网单独下载，**不需要**和 CUDA Toolkit 版本一致。
- 版本规则：ncu 必须**不低于**首次支持目标架构的版本。老版本 ncu 遇到新卡会直接报不支持该 chip。遇到 `ERR_NVGPUCTRPERM` 之外的"不支持"类报错，先查版本。
- 验证：`ncu --version`，`ncu --list-chips` 看支持哪些芯片。

### 3.2 权限：ERR_NVGPUCTRPERM

最常见的拦路错误：

```
==ERROR== ERR_NVGPUCTRPERM: The user running <tool> does not have
permission to access NVIDIA GPU Performance Counters on the target device.
```

原因不是 ncu 装错了，而是 NVIDIA 在 2018 年 GPU 侧信道攻击公开后（驱动 Linux 418.43+ / Windows 419.17+）默认限制了非特权用户读取性能计数器。

**Linux 永久放开（需要 root 和重启）**：

```bash
# 1. 写入内核模块参数
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | \
  sudo tee /etc/modprobe.d/nvidia-profiling.conf

# 2. 重建 initramfs（视发行版）
sudo update-initramfs -u -k all          # Debian / Ubuntu
sudo dracut --regenerate-all -f          # RHEL / CentOS / Rocky

# 3. 重启后验证（RmProfilingAdminOnly 应为 0）
grep RmProfilingAdminOnly /proc/driver/nvidia/params
```

**不想重启的临时办法**（会断开所有正在用卡的进程，生产机慎用）：

```bash
sudo systemctl isolate multi-user
sudo modprobe -rf nvidia_uvm nvidia_drm nvidia_modeset nvidia-vgpu-vfio nvidia
sudo modprobe nvidia NVreg_RestrictProfilingToAdminUsers=0
# 卸载失败时查谁在占用：
sudo lsof /dev/nvidia*
```

**其他路径**：
- 直接用 root 跑 `sudo ncu ...`——最省事，但注意报告文件的 owner 会变成 root。
- 驱动 R610+ 引入了 `profiler-context` / `profiler-device` / `trace-device` 三个独立能力（device node 在 `/dev/nvidia-caps/`），可以用文件权限或 ACL 只放给特定用户或用户组，比全局开关更细。`NVreg_RestrictProfilingToAdminUsers` 这个老开关 NVIDIA 已声明未来会移除。

### 3.3 容器里剖析

两种办法：

1. 在宿主机上按 3.2 放开权限（容器内继承）；
2. 启动容器时加能力：

```bash
docker run --gpus all \
  --cap-add=SYS_ADMIN \
  --security-opt seccomp=unconfined \
  -it <image>
```

`CAP_SYS_ADMIN` 一直有效；驱动 R565 起 `CAP_PERFMON` 也可以（权限更小，优先用它）。`--privileged` 能跑通但给得太多，不推荐。

### 3.4 受限与不支持的场景

| 场景 | 情况 |
|---|---|
| MIG 实例 | 计数器采集受限，部分 metric 不可用；需在完整 GPU 上剖析 |
| MPS | 需显式用 `--mps client` / `--mps-primary-client` 等选项配合 |
| vGPU / 云虚拟化实例 | 多数不开放性能计数器，直接拿不到数据 |
| 与 nsys 同时跑 | 计数器资源冲突，会失败。两者分开跑 |
| 多卡 | 默认全卡可见，用 `--devices` 限定 |

---

## 四、基本用法

### 4.1 最小命令

```bash
# 直接跑，结果打到终端（默认一组轻量 section）
ncu ./my_app

# 存成报告文件（推荐；-f 允许覆盖）
ncu -f -o report ./my_app          # 生成 report.ncu-rep

# 采全量 section（慢，务必配合 kernel 过滤）
ncu -f --set full -o report ./my_app
```

`-o` 支持占位符：`%p`（进程号）、`%i`（自增序号）、`%h`（主机名）、`%q{VAR}`（环境变量）。多进程/多节点场景很有用：

```bash
ncu -f -o "rep_%q{RANK}_%p" --target-processes all python train.py
```

### 4.2 看报告

```bash
# 文本形式打开报告
ncu --import report.ncu-rep

# 展开所有细节（包含每个 section 的完整表格）
ncu --import report.ncu-rep --page details --print-details all

# 原始 metric 全量，转 CSV 做脚本分析
ncu --import report.ncu-rep --page raw --csv > report.csv

# 只要一张汇总表
ncu --import report.ncu-rep --print-summary per-kernel

# 在图形界面里打开（需本机有 ncu-ui）
ncu --import report.ncu-rep --open-in-ui
```

`--page` 可选 `details`（默认）、`raw`、`source`、`session`。
`--print-metric-name name` 让输出显示 metric 的原始名字而不是友好标签——写脚本时需要。

### 4.3 命令速查

| 目的 | 命令 |
|---|---|
| 查版本/支持芯片 | `ncu --version` / `ncu --list-chips` |
| 看有哪些 set | `ncu --list-sets` |
| 看有哪些 section | `ncu --list-sections` |
| 看有哪些 rule | `ncu --list-rules` |
| 查本卡支持的 metric | `ncu --query-metrics` |
| 查某 metric 的后缀 | `ncu --query-metrics-mode suffix --metrics sm__throughput` |
| 把常用选项固化 | 放进 `config.ncu-cfg`，或用响应文件 `ncu @opts.txt ./app` |

---

## 五、精准锁定目标 kernel

因为 replay 开销大，**过滤是 ncu 使用的核心技能**，不是可选项。

### 5.1 按名字过滤

```bash
# 精确名（默认按 function 名匹配）
ncu -k my_kernel ./app

# 正则
ncu -k regex:"gemm|attention" ./app

# 按 demangled 名匹配（C++ 模板 kernel 常需要）
ncu -k regex:"void\s+flash_fwd" --kernel-name-base demangled ./app
```

`--kernel-name-base` 取 `function`（默认）、`demangled`、`mangled`。模板实例化出来的 kernel 名字很长，先用 nsys 或 `ncu --list-sections` 之外的一次轻量采集拿到准确名字再写正则。

### 5.2 按调用次序过滤

```bash
# 跳过前 100 次匹配的启动，只采 3 次
ncu -k my_kernel -s 100 -c 3 ./app

# 采够了就杀掉进程，不等应用跑完
ncu -k my_kernel -c 3 --kill yes ./app
```

- `-s/--launch-skip`：跳过前 N 次（只数匹配过滤条件的）。
- `-c/--launch-count`：最多采 N 次。
- `--launch-skip-before-match`：跳过前 N 次启动，**不管**是否匹配过滤条件。
- `--filter-mode`：`global`（默认，全局计数）/ `per-gpu` / `per-launch-config`（每种 grid/block 配置各采 N 次——分析动态 shape 时很实用）。

**为什么要 skip**：前几次调用包含 autotune、cuBLAS 算法选择、cache 冷启动、JIT 编译，数据不代表稳态。一般跳过前几十次。

### 5.3 用 kernel-id 精确定位

格式 `context:stream:[name-operator:]name:invocation`：

```bash
ncu --kernel-id ::my_kernel:2 ./app        # 第 2 次调用
ncu --kernel-id ::regex:^gemm.*$: ./app    # 正则匹配名字
ncu --kernel-id 1:7:: ./app                # context 1、stream 7 上的全部
```

### 5.4 用 NVTX 区间过滤

给代码打上标记，只剖析关心的阶段：

```python
import torch
with torch.cuda.nvtx.range("attention"):
    out = attn(q, k, v)
```

```bash
ncu --nvtx --nvtx-include "attention" -o rep python model.py
```

注意 `--nvtx-include` / `--nvtx-exclude` **必须**配合 `--nvtx` 才生效。区间语法支持 push/pop 限定符（`/`、`[`、`]`、`+`、`*`、`@`），`@` 指定 domain，也支持 `regex:` 前缀。

### 5.5 用 cudaProfilerStart/Stop 划定范围

最可靠的方式——程序自己说什么时候开始采：

```python
import torch

for step, batch in enumerate(loader):
    if step == 50:
        torch.cuda.cudart().cudaProfilerStart()
    train_step(batch)
    if step == 51:
        torch.cuda.cudart().cudaProfilerStop()
        break
```

```bash
ncu --profile-from-start off --target-processes all -f -o rep python train.py
```

`--profile-from-start off` 让 ncu 启动时处于不采集状态，直到程序调用 `cudaProfilerStart()`。这样能精确跳过所有 warmup 和数据加载阶段。

### 5.6 Python / 多进程 / 分布式

- `--target-processes all`（默认值就是 `all`）：剖析子进程。`python` 启动器、`torchrun`、DataLoader 多 worker 都需要它。
- `--target-processes-filter`：只要某些进程，支持 `regex:`、`exclude:`、`exclude-tree:`。
- 分布式场景的实践：**只在一个 rank 上开采集**，否则报告混在一起且极慢：

```bash
# 包一层 shell，只让 rank 0 走 ncu
if [ "$LOCAL_RANK" = "0" ]; then
  exec ncu --profile-from-start off -f -o rep_rank0 python train.py "$@"
else
  exec python train.py "$@"
fi
```

- Python 调用栈归因（新版本支持）：`--call-stack --call-stack-type python`，能把 kernel 关联回 Python 行，排查"这个 kernel 是哪句代码发出来的"很省事（需 CPython 3.9+）。

### 5.7 Triton kernel

Triton 生成的 kernel 名通常是 `<函数名>` 或带后缀的形式，可直接用 `-k regex:` 匹配。要看 Triton 的源码关联，需保留中间产物：

```bash
export TRITON_CACHE_DIR=/tmp/triton_cache    # 保留生成的 ptx/cubin
ncu -k regex:"my_triton_kernel" --set full \
    --import-source yes -f -o rep python bench.py
```

---

## 六、控制采集量：set / section / metrics

三个层次，粒度由粗到细，**pass 数依次减少**：

```bash
# 1. set —— 一组 section
ncu --set full -o rep ./app

# 2. section —— 只要特定几块
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis -o rep ./app
ncu --section regex:"SpeedOfLight.*" -o rep ./app

# 3. metrics —— 精确到指标，pass 最少、最快
ncu --metrics \
  sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active \
  -o rep ./app
```

`--metrics` 支持的前缀（互斥，不能组合）：

| 前缀 | 作用 |
|---|---|
| `regex:` | 正则批量选取 |
| `group:` | 按 metric 组选取 |
| `breakdown:` | 展开某个汇总 metric 的构成——**排查瓶颈神器** |
| `pmsampling:` | 采 PM sampling 的时间序列 |

`breakdown:` 的用法值得单独记：

```bash
# 把 "Compute Throughput 是 60%" 拆成到底哪个流水线占的
ncu --metrics breakdown:sm__throughput.avg.pct_of_peak_sustained_elapsed ./app
```

**推荐的两段式工作流**：

```bash
# 第一段：轻量过筛，一次 pass，看 bound 类型
ncu -k regex:"候选kernel" -s 50 -c 5 --section SpeedOfLight -f -o scan ./app

# 第二段：对确认的热点做全量深挖
ncu -k 确认的kernel -s 50 -c 1 --set full --import-source yes -f -o deep ./app
```

---

## 七、源码级定位

ncu 能把 stall、访存等指标归因到**具体的源码行和 SASS 指令**，这是它比任何计时工具都强的地方。

### 7.1 前提：编译时带行号信息

```bash
# CUDA C++
nvcc -lineinfo -o app app.cu            # 必须加 -lineinfo

# CMake
target_compile_options(tgt PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
```

`-lineinfo` 只加行号映射，**不影响优化等级**，和 `-G`（设备端 debug，会严重降性能、改变代码生成）完全不同。剖析时绝不要用 `-G`。

### 7.2 采集与查看

```bash
# 采集时把源码嵌进报告（方便拷到别的机器看）
ncu --set full --import-source yes -f -o rep ./app

# 命令行看 CUDA 源码与 SASS 对照
ncu --import rep.ncu-rep --page source --print-source cuda,sass

# 只看 SASS / 只看 PTX
ncu --import rep.ncu-rep --page source --print-source sass
ncu --import rep.ncu-rep --page source --print-source ptx
```

源码不在原路径时用 `--source-folders` 或 `--resolve-source-file` 指定搜索目录。

Source 页里最有价值的几列：

| 列 | 含义 |
|---|---|
| `Instructions Executed` | 该行执行了多少条指令——找热点行 |
| `Warp Stall Sampling` | 该行采样到的停顿数——**哪一行在等** |
| `Memory L1/L2 Access` | 该行产生的访存量 |
| `Sectors / Request` | 该行的访存合并情况 |
| `Bank Conflicts` | 该行的 shared memory 冲突 |

这些列来自 `SourceCounters` section，`--set full` 会带上。用法是：先在 SOL 判断 bound 类型，再到 Source 页找出**是哪几行**造成的，然后直接改那几行。

---

## 八、判读：从 SOL 到可执行结论

### 8.1 判读顺序

```
① GPU Speed Of Light
   ├─ Memory% 高、Compute% 低 ──→ memory-bound  → 走 ②
   ├─ Compute% 高、Memory% 低 ──→ compute-bound → 走 ③
   └─ 两个都低（<50%）        ──→ 延迟/占用问题 → 走 ④

② Memory Workload Analysis
   ├─ Sectors/Request 偏大     → 访存不合并，改布局或访问模式
   ├─ L2 命中率低              → 数据复用差，考虑 tiling / shared memory
   ├─ Bank Conflicts 高        → shared memory 加 padding 或换 swizzle
   └─ DRAM 吞吐已接近峰值      → 带宽打满了，只能减少总访存量（融合算子、降精度）

③ Compute Workload Analysis + Instruction Statistics
   ├─ Tensor Core 周期占比低   → 没走 Tensor Core，检查 dtype / 对齐 / 库版本
   ├─ ALU/FMA 占比高           → 真算力瓶颈，减冗余计算或降精度
   └─ 整数/地址计算占比异常高  → 索引计算太重，预算好偏移或用更简单的 layout

④ Launch Statistics + Occupancy + Warp State Statistics
   ├─ Waves Per SM < 1         → grid 太小，SM 没喂满，加大 batch 或改并行划分
   ├─ Theoretical Occupancy 低 → 看是寄存器还是 shared memory 限制的
   ├─ Achieved ≪ Theoretical   → 负载不均或尾部效应（tail effect）
   └─ Stall 分布 → 查下表
```

### 8.2 Stall 原因对照表

Warp State Statistics 里的停顿原因，是定位的最后一公里：

| Stall 原因 | 含义 | 典型动作 |
|---|---|---|
| `Long Scoreboard` | 等 global/local 访存返回 | memory-bound 的直接证据。提高复用、合并访存、预取、增大 ILP |
| `Short Scoreboard` | 等 shared memory 或较近的依赖 | 查 bank conflict，减少 shared 往返 |
| `Barrier` | 等 `__syncthreads()` | 减少同步点，或均衡各 warp 的工作量 |
| `MIO Throttle` | 访存指令队列满（shared/surface 等） | 访存指令太密，考虑向量化（`float4`）减少指令数 |
| `LG Throttle` | local/global 指令队列满 | 同上，合并或向量化访存 |
| `Math Pipe Throttle` | 计算流水线满 | 已是 compute-bound，换更高效的指令或精度 |
| `Not Selected` | 有资格但调度器选了别的 warp | 健康信号，说明 warp 够多 |
| `No Instruction` | 等指令取回（I-cache miss） | kernel 代码太大或循环展开过度，减少展开 |
| `Wait` | 等固定延迟指令的结果 | 指令级并行不足，调整指令顺序增加 ILP |
| `Drain` / `Dispatch Stall` | 收尾 / 发射冲突 | 通常不是主因 |

### 8.3 几个容易误判的点

- **Achieved Occupancy 高 ≠ 性能好**。占用率只是隐藏延迟的手段之一。一个 occupancy 25% 但访存完全合并、ILP 充足的 kernel，可以比 occupancy 75% 的版本快。**不要把提高 occupancy 当目标**，它是手段。
- **Memory Throughput 100% 不一定是好事**。要看 `dram__bytes.sum` 的绝对量——如果读写的字节数远超算法理论需求，说明在搬无用数据，该减少访存总量而不是庆祝带宽打满。
- **小 kernel 的数据可信度低**。执行只有几微秒的 kernel，启动开销和采样噪声占比大，Warp 采样样本也少。这类 kernel 的优化方向通常不是内部优化，而是**融合掉它**。
- **一次采集只是一个 shape**。动态 shape 的算子要对代表性的几个 shape 分别采（配合 `--filter-mode per-launch-config`），单个结论不要外推。

### 8.4 对比改前改后

ncu-ui 里可以 **Add Baseline** 叠加多份报告，直接看每个 metric 的变化百分比，这是最直观的方式。

命令行侧没有 `--baseline` 选项，脚本化对比的做法是导出 CSV 自己比：

```bash
ncu -i before.ncu-rep --page raw --csv > before.csv
ncu -i after.ncu-rep  --page raw --csv > after.csv
# 然后用 pandas / csvdiff 比关心的几列
```

**对比的前提是条件一致**：同一台机器、同样的 `--clock-control`、同样的 `-s/-c`、同样的输入 shape。时钟策略不同的两份报告之间比 Duration 没有意义。

---

## 九、常见坑

| 现象 | 原因 / 处理 |
|---|---|
| `ERR_NVGPUCTRPERM` | 权限未放开，见 3.2 |
| 报告里 kernel 为 0 | 过滤条件没匹配上。去掉 `-k` 先跑一次看真实 kernel 名；注意 C++ mangled 名 |
| 采集卡住跑不完 | 没加过滤，`--set full` 对成千上万次启动做 replay。加 `-k`、`-s`、`-c`、`--kill yes` |
| ncu 报的时间比实测慢很多 | 正常。剖析有保存/恢复显存、串行化的开销，`Duration` 只用于同条件比较 |
| ncu 报的时间比实测快 | 时钟被锁在 boost（默认），真实运行会降频。要贴近真实用 `--clock-control none` |
| 多 stream 并发消失了 | 剖析会串行化 kernel。要看并发行为用 nsys，或 `--replay-mode range` |
| CUDA Graph 下看不到单个 kernel | 用 `--graph-profiling node`（默认）按节点剖析；想看整图用 `graph` |
| Source 页只有 SASS 没有源码行 | 编译时漏了 `-lineinfo`；或源码路径找不到，用 `--source-folders` |
| 和 nsys 同时跑报错 | 计数器被占用。分开跑 |
| 子进程没被采到 | 确认 `--target-processes all`（默认是 all，但被 config 覆盖时要显式写） |
| 容器内失败 | 加 `--cap-add=SYS_ADMIN`（R565+ 可用 `CAP_PERFMON`），见 3.3 |
| 不支持该 chip | ncu 版本太老，升级到支持该架构的版本 |
| 虚拟机/vGPU 里拿不到数据 | 多数虚拟化环境不开放性能计数器，换裸金属 |
| 报告巨大 | `--import-source yes` 会嵌源码，`--set full` 带全部 metric。日常用轻量 section |

---

## 十、速查模板

```bash
# A. 快速过筛：某个 kernel 是 memory-bound 还是 compute-bound
ncu -k regex:"kernel名" -s 50 -c 3 --section SpeedOfLight ./app

# B. 深挖单个热点
ncu -k kernel名 -s 50 -c 1 --set full --import-source yes -f -o deep ./app
ncu -i deep.ncu-rep --page details --print-details all | less

# C. PyTorch 训练脚本，只采第 50 个 step
#    （代码里在 step 50 调 cudaProfilerStart，step 51 调 cudaProfilerStop）
ncu --profile-from-start off --target-processes all \
    --set full -f -o step50 python train.py

# D. 只要几个关键指标，最快
ncu -k kernel名 -c 1 --metrics \
  sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__waves_per_multiprocessor ./app

# E. 看访存合并（sectors/request，理想 global load 为 4）
ncu -k kernel名 -c 1 --metrics \
  l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum ./app

# F. 导 CSV 做回归对比
ncu -i rep.ncu-rep --page raw --csv --print-metric-name name > rep.csv

# G. 定位是哪一行在 stall
ncu -k kernel名 -c 1 --set full --import-source yes -f -o src ./app
ncu -i src.ncu-rep --page source --print-source cuda,sass
```

---

## 十一、参考

- [Nsight Compute CLI 文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) —— 选项的唯一权威来源
- [Nsight Compute 用户手册](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html) —— section、rule、报告各页的说明
- [Kernel Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) —— metric 体系、Roofline、SOL 的定义
- [ERR_NVGPUCTRPERM 官方说明](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters) —— 权限问题
- [CUPTI 文档](https://docs.nvidia.com/cupti/) —— 底层采集接口，要自己做剖析工具时看
