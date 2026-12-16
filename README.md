# Attention 硬件协同设计计算器 (Attention Hardware Co-Design Calculator)

面向现代大语言模型超长上下文 (`4K - 2M`) 注意力机制的全栈离线硬件协同分析工具, 完整覆盖 **MHA**, **GQA**, **SWA Hybrid (3:1 滑窗混合 / 纯 SWA)**, **MLA (DeepSeek-V3)**, **DSA (DeepSeek-V3.2)**, **MSA v1 (109B 41L)**, **MSA2 (MiniMax-M4 + MFlashKV SSD 卸载)**, **DeepSeek-V4 CSA**, **DeepSeek-V4 HCA** 与 **CSA2 (DeepSeek-V4.1-Flash)** 等 **10 大内置注意力范式 + Custom (`11` 套预设)**, 并内置 **23 款真实校准 GPU/NPU** 与自定义芯片覆盖面板.

---

## 1. 项目概述与核心能力

随着大语言模型上下文窗口从 `4K` 跃迁至 `128K`, `1M` ($2^{20} = 1,048,576$) 乃至 `2M`, 传统仅靠纸面 FLOPs 估算注意力效率的方法已彻底失效. 本工具基于第一性原理构建确定性微架构物理模型, 解决工程选型与架构设计中的两大核心盲区:

1. **前向 (Prefill / Decode) 与训练反向 (Backward) 联合协同评估**:
   - 仅优化推理前向极易在训练反向触发灾难性硬件悬崖. 例如 **MLA 吸收态** (`576/512, G=128`) 在 `128K` FP8 Decode 下算术强度高达 `482.25 FLOPs/B` (`1M` 下 `483.39 FLOPs/B`) 且免疫 SFU 墙, 但在训练反向 `(Br=128, Bc=64)` 双缓冲下需 `432 KiB` 片上 SMEM, 远超 Hopper/Blackwell `228 KiB` 物理上限, 迫使训练退回非吸收态 (`192/128`) 导致训推路径割裂.
   - 反之, **MSA v1** (`G=16, B_k=128, k=16`) 在 1M Prefill 下将计算量压低 `28.55x`, 却因 $G$ 远低于前向 Q-Outer 临界值 $G^*$ 被迫采用 KV-Outer 两阶段内核, 在 1M 上下文产生高达 `256 GiB` (BF16) / `512 GiB` (FP32) 的中间部分输出缓冲 $O_{\mathrm{buf}}$, 同时在 `M=128` 张量核心上浪费 `87.5%` 零填充算力.
   - 本工具在同一工作区同步输出 **Fwd Decode**, **Fwd Prefill**, **Train Bwd (FLOPs, 遍历临界点, 原子写竞争, SMEM/RF, Fake Accumulator, VO-RoPE 稳定性)** 与 **存储/互联约束**, 杜绝"修好一面墙, 撞碎另一面墙"的局部最优陷阱.
2. **旗舰卡与受限卡三象限分化建模**:
   - 真实部署环境覆盖从次世代机柜旗舰 (`Vera Rubin NVL72 / Rubin HGX NVL8 / GB300 NVL72 / B300 / GB200 NVL72 / B200 / MI355X / H200 / MI300X / H800 / H100 / Ascend 950DT`) 到各类受限推理与工作站卡. 依据 Roofline 拐点 $I^* = P_{\mathrm{peak}} / B_{\mathrm{mem}}$, 显存容量, 片上 SMEM/LDS (`328 / 256 / 228 / 164 / 160 / 100 / 64 KiB`) 与原生低精度指令 (FP8/FP4) 支持, 非旗舰卡呈现截然不同的**三大硬件象限**:
     - **象限 I (高带宽极低算力, 如 NVIDIA H20)**: `4,000 GB/s` 带宽配仅 `148/296 TFLOPS`, 拐点低至 `37/74 FLOPs/B`, 极易算力受限; 仅在**共享前缀 Key (Shared-K)** 条件下扩批 `BS=1 -> 8` 填满索引器 `M=128` Tile 可获 **`7.31x`** 综合解码吞吐增益 (仅索引子项 `8.0x`; 独立 Key 请求默认无跨请求拼行红利).
     - **象限 II (工作站/消费级 GDDR PCIe, 如 RTX PRO 6000/5000/4500 Blackwell / L40S / RTX 5090 / RTX 4090)**: GDDR 带宽偏窄 (`864 - 1,792 GB/s`), 高配 FP8/FP4 拐点达 `384 - 1,125 FLOPs/B`, 且仅 `100 KiB` SMEM (无 TMEM) 与无 NVLink, 极度依赖高 AI, 紧凑 KV 显存与免重型 TP.
     - **象限 III (传统无 FP8 或极端双低, 如 A100 80GB / Ascend 910B2 / A10 / L4)**: 面临无原生 FP8 回退 (`A100 / 910B2 / A10`), 显存/带宽 (`300 - 2,039 GB/s`) 或中间/低档 SMEM (`164 / 100 KiB`) 挤压, 必须依靠原生稀疏, 有界索引池与跨层复用破局.

### 核心工程特性

- **100% 本地离线零 CDN + 出版级 LaTeX 排版**: 纯原生 HTML5 + CSS3 + ES5/ES6 经典脚本 + 原生矢量 SVG 图表, 内置本地化 **KaTeX `0.16.11`** (`vendor/katex/`, 仅 WOFF2 字体, `544.4 KiB`, 零外部 CDN) 与自研纯 JS **LaTeX -> MathML Core** 降级渲染器 (`js/latex.js`), 支持 `file://` 协议直接双击打开并离线渲染全站数学公式与符号.
- **清晰分层建模与确定性回归**: 明确区分**公开芯片规格/论文实测输入** (如稠密标称 TFLOPS, MFlashKV 特定实验 `93.8%` 热命中率与多查询折叠率), **确定性第一性原理公式** (可见边计数, 三墙 Roofline, 分层拓扑与并行通信时间线) 与**工程策略阈值** (如 `85%` 显存策略线, 前瞻隐藏窗口), 所有时延与吞吐输出均为条件解析估算而非实机微基准测量; 内置 **758 项核心引擎回归与不变量断言** (`tests/verify_engine.js`, Node / `jsc` 均 `758/758 PASSED`), 并配套 Node.js VM 端到端真实表格/DOM/SVG/KaTeX 集成回归套件 (`tests/verify_ui.js`, `216/216 PASSED`).
- **严格单位约定**: 容量采用二进制单位 (`1 KiB = 1,024 B`, `1 MiB = 2^{20} B`, `1 GiB = 2^{30} B`), 显存带宽/PCIe 带宽与十进制传输量采用十进制 SI 单位 (`1 GB/s = 10^9 B/s`, `1 TFLOPS = 10^{12} FLOPs/s`), 矩阵乘按 `1 MAC = 2 FLOPs` 计.

---

## 2. 快速启动与测试

### 方式一: 浏览器直接离线打开 (`file://` 协议)

项目采用经典 `<script defer>` 与 `globalThis.AttnCodesign` 命名空间设计, 无 ES Module CORS 限制. 直接在文件管理器双击或用浏览器打开:

```text
attn_codesign/index.html
```

或从终端直接拉起默认浏览器 (macOS):

```bash
open attn_codesign/index.html
```

### 方式二: 本地静态 HTTP 服务

若希望在团队内网共享或体验完整剪贴板 API (`navigator.clipboard` 分享链接):

```bash
cd attn_codesign
python3 -m http.server 8080
```

随后在浏览器访问 `http://localhost:8080`.

### 方式三: 运行核心引擎与 UI 回归测试 (`758` 项引擎断言 + `216` 项真实表格/DOM/SVG/KaTeX UI 套件)

`tests/verify_engine.js` 同时兼容 **macOS 系统内置 JavaScriptCore (`jsc`)** 与 **Node.js**, 无需安装任何 npm 依赖.

- **使用 macOS 原生 `jsc` 运行 (推荐, 零额外环境依赖)**:

```bash
cd attn_codesign
/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc \
  -e "var __DIR__='./';" \
  tests/verify_engine.js
```

- **使用 Node.js 运行引擎与 UI/图表全量套件**:

```bash
cd attn_codesign
node tests/verify_engine.js
node tests/verify_ui.js
```

- **引擎套件预期输出**:

```text
=== AttnCodesign Core Physics Engine Verification Suite ===
---------------------------------------------------------
TOTAL PASSED: 758 | FAILED: 0
```

- **758 项核心引擎校准与不变量断言覆盖范围**:
  1. 预设完整性 (`23` 款内置 GPU/NPU + `1` 个自定义模板, `11` 套 `ARCH_PRESETS` 规范五族顺序与 `d_model`, `csa2` `layer_topology` 逐层角色表与动态继承 `index_topk`/`local_swa`, `getHardwareById` 回退 `h800_sxm` 与 `getArchById` 按 ID 回退 `msa2` 稳定性, `short_name <= 12` 及全部 7 项 Wave-2 SWA/压缩字段校验).
  2. `1M` / `128K` 显存与并发上限校准 (`1,920 / 136 / 34.40 / 34.31 / 46.94 / 92.25 / 18.20` 逻辑 / `2.211` MFlashKV 常驻 + `16.500` SSD 备份含 `0.516` 热池 / `15.984` 纯冷 / `9.714 / 0.276 / 0.8717 GiB`, `85%` 策略封顶 $B_{\max}$ 与无原生 FP8 逐流回退核算).
  3. Decode 精确/渐近 AI, MMA 填充率 (`m/gcd(m,G)` 整倍数判定), SFU 截断上限, 投机解码 $N_q=4/8$ 复用 (含 `<= N` 上限保护), 253/253 严格 `attainable_tflops = sum(F)/sum(t)`, Ascend 950DT 主核理论吞吐比 `8.00x` (`1000 vs 125 TF`), 6 款芯片 `BS=1 -> BS=8` 同层耗时 (区分 H20 独立 Key 默认 `470.7 us` 与 Shared-K 理论拼行 `64.4 us` / `7.31x`) 及 `DeepSeek-V4.1-Flash` CSA2 分层拓扑 (`H_q=64, H_I=32, 512/512 Shared-KV VO-RoPE, 263.20 / 455.11 AI, 40L 完整主干 0.0926 ms / 仅解码器 0.0388 ms`, 整步索引带宽占比 `93.75%`).
  4. 精确离散可见边 Prefill FLOPs (`1,225 / 313.4 / 2,747 / 585.9 / 25.87 / 54.95 / 156.6 / 70.82 / 8.373 PFLOPs`), 索引占比, 相对稠密加速比, 渐近天花板 (`4x / 5x / 32x / 64x / 112x / 128x / 426.7x` 及非稀疏 `layer_topology` `40/9 = 4.44x`), 整批 `B` 口径一致, 三墙 Roofline 时延 (`t_total_eff_ms`, 含前向 KV-Outer 部分 $O_{\mathrm{buf}}$ HBM 流量与 CSA2 局部 SWA `528 B` $B_r$-摊销) vs 纯算力下界 (`t_comp_lower_ms`) 与 CSA2 单调无悬崖校验.
  5. 训练反向 Bwd (`3.60x` 算力密度比, 前反向同图共享可见边, `recompute_p=false` 最重层峰值 $P$ 显存 `p_saved_layer_peak_gib` 核验, 前向/反向独立遍历决策与精确块配对 $S$, 精度感知 FP8 $(G/B_k)^*$, Shared-KV `-42.86%` 原子写, Sink Block 0 `7.0x` 理想指令削减, $O_{\mathrm{buf}}$ 显存与反事实标注, `MLA V3` 训练非吸收态 `176-192 KiB` vs 吸收反事实 `432-448 KiB`, 精确 Shared-KV SMEM 斜率 `1 + m*B_c/B_r`, `hw.has_tma` 门控 `Fake Accumulator`, 非局部支撑 Sparse KL `22.13%`, $d_R=0$ 旋转校验与 VO-RoPE 门控).
  6. MFlashKV SSD 卸载回归: `4 KiB` 按独立 KV 组页对齐 RAF (`1.00x / 1.333x / 6.244x / 7.014x / 16.0x`) 与紧凑随机偏移期望 RAF (`DSA 7.220x`), 物理热命中率上限 (`min(h_LRU, Q_hot/working_set)`, 稠密 1M 封顶 `3.125%`), `ssd_offload=false` 实际 PCIe/NVMe/DWPD 归零且反事实字段 (`*_if_offloaded_*`) 与开启态严格同条件一致 (`2.145 MB`, `0.891 DWPD`), `N <= Q_hot (32,768)` 零未命中 (0% miss 仍求解纯索引零停顿并发上限, 如 `36`; 同步 `m=0` 返 `null`), 全判据 `b_max_prefetch_zero_stall` (`H800: 78 独立 K / 115 共享 K`, `L40S: 30`; 纯取数 `1,125 / 547`), 5 年 TLC Host `0.594` vs Media `0.891 DWPD` (`WAF=1.5`), 以及 `CP=8 + SSD` 热池线性切分 (`0.2764 GiB`).
  7. 全部 11 套预设的 7 条硬件约束逻辑 (含 C6 Prefill/Decode 解耦与每请求 FLOPs 统一, C1/C7 绑定活跃并行分片与 `lookahead_active`) 与文案半角标点校验, `sweepContext` 双 KV/SWA 字段 (`kv_gib_full / kv_gib_resident / kv_gib_swa / kv_gib_global`), 畸形输入零 `NaN/Infinity` 防护.
  8. 8 款扩充微架构专项回归 (`B300 / RTX PRO 6000/5000/4500 Blackwell / H200 / A100 / MI300X / MI355X`), 微架构包络与 2D 可行多胞体回归 (`24` 条硬件 16 项微架构与 Scale-Out 元数据, H800 定理 2.1 空集 vs Shared-KV 四边形 `4,481` / 无旋转 `2,024`, B300 2-CTA 解锁 `DSA V3.2 / V4 CSA` 及自定义 `cta2_*` 联合池校验, `sweepEnvelopeDim` RF+SMEM 双封顶, 边界零面积点/线段 `dim=0/1` 保留与 `recommended_tile` 回代验证).
  9. 增强七重约束字段回归与推理并行 (`TP/CP/Hybrid` 硬约束 `world_size <= p_ref` 与精确因子对 + `Scale-Up vs PCIe-Only` + 行并行 `d_model` TP AllReduce + 拆分 Q/O vs 复制 KV 的 TP Prefill 带宽缩放 + 步级 `R_hide_step = min_j(c_j/d_j)` + 全不可行方案返回 `feasible: false` 与精确峰值分片 `solveMinCpForVram` / 非显存 `fail_reasons` + 多区间 SWA 与 CP 分片绑定 C1/C6/C7).
  10. **Wave-2 新范式全量校准**: `swa_hybrid` (3:1 混合 + 纯 SWA + 居中对称非因果滑窗 + `W=128..8192`), `dsa_v32` (`48,068 B/tok`, `46.941 GiB`, `98.91%` Idx BW, `6.244x` 对齐 / `7.220x` 随机偏移 RAF), `v4_csa` (`9,943 B/tok`, `9.714 GiB`, `156.64 PF`), `v4_hca` (`278.3 B/tok`, `0.276 GiB`, `B_max=57`, `124.1x`), 及 `DeepSeek-V4-Pro` (`30 CSA + 31 HCA = 4.918 GiB`) 与 `V4-Flash` (`21 CSA + 20 HCA = 3.432 GiB` global) 精确组合验证.
  11. **Wave-3 次世代机柜旗舰专项回归**: `vera_rubin_nvl72` (`sm_107`, `288G HBM4 / 19.2 TB/s`, `4/17.5/35 PF` 稠密, `FA4+` / `tcgen05+ UMMA`, `328K SMEM + 288K TMEM` 首破定理 2.1 Sep-KV 空集 `area=34,998` 并 1-CTA 容纳 MSA2 Sep-KV `272 KiB`, NVLink 6 `1,275 GB/s` 有效单向 / `5.33 us` AR@8 / `1.5 us` P2P), `rubin_sxm` (`252G / 16.25 TB/s`, FP8/FP4 脊点 `1,000 / 2,076.9`), `gb300_nvl72` (`1400W`, `2.5/5/15 PF`, 2x SFU `11.9 TExp/s`, MSA2 FP4 SFU 上限 `62.22%`), `gb200_nvl72` (`1200W`, `2.5/5/10 PF`, 1x SFU `5.5 TExp/s`, 维持 Blackwell 定理 2.1 空集).
  12. **Wave-4 全站离线 LaTeX 排版与安全回归**: 对 `11` 套架构 x `23` 款全量 GPU (`253` 组全量组合 + `15` 组 Wave-7 + `23` 组 Wave-8 + C4 多阶段 SFU 与 `45` 组 `CC1..CC6` 通信墙用例) 与 `index.html` 全部 `95` 处静态 `data-latex` 属性执行本地 KaTeX `strict: true, throwOnError: true` 严格解析校验; 验证 MathML Core 离线降级, `renderAuto` XSS 转义, `renderProse` 零误伤与 `stripLatex` 纯文本剥离.
  13. **Wave-5/6/7/8 理论复核反例, 独立暴力边核验与全量闭环回归**: 覆盖 `review.md` / `review2.md` / `review3.md` / `review4.md` 全部已确认反例 (注: 回归抽样用于核验校准点与关键边界, 不宣称有限样本构成无界参数域的形式证明): `6` 架构 x `20` 边界长度独立 `i=1..N` 暴力可见边直算 (`360/360`), 全量 253 组 `CP=8` Ring `n_hide` (`246/246`) 与 Decode `n_breakeven` (`183/183`) 精确 `(n-1, n)` 括区校验, 同余类精确过渡带多区间求解 (`v4_hca CP=8 W=7936 C=6 B=64` 精确 6 段 `{34,800} U [34,806,34,807] U ... U [34,830, ∞)`, `[34,780, 34,870]` 91 点零遗漏; `dsa_v32 B=9 CP=2 packed_32bit_topk` 双区间 `[[64,317, 65,536], [66,726, ∞)]`), 空安全 `Engine.validateLayerTopology` (`groups[1]=null` 结构化 `TOPO_INVALID_GROUP`, 跨组 `kv_source_group` 顺序/压缩率一致性校验 `TOPO_INCOMPATIBLE_KV_SOURCE_COMPRESS`, 校验失败强制 `diagnostic_preview_only` 阻断 C1 与并行推荐), 活跃域 HSI 门控 (`hsi_applicable=false` 时 Full-only `packed_32bit` 65,536 块 PASS, `indexer_enabled=false` 停用 HSI 截断, 非拓扑 Prefill `full_scan_pool_build` `38.28 PF`), 逐 rank 峰值显存守恒 $M_{\mathrm{peak}} = \max_r \sum_j M_{j,r}$ (`msa_v1 H_q=48 H_kv=3 H_I=1 N=1.5M TP=4`: `[46.125, 61.5, 61.5, 30.75]` -> `61.5 GiB` PASS, `B_max=1`), 逐 KV 组独立 MMA 填充与逐 rank 最大 Decode 延迟 (256/256 H20 `1x1===1.0` 零偏差, `H_q=3 H_kv=1 TP=2 -> 0.7935 us`), 唯一 `candidate_id` 跨互联身份对齐 (1,056 组合测试与 2,904 组合扫描零碰撞) + 存储 C7 FAIL 向并行 `deployment_pass` / `blocking_constraints` 传播 + Ulysses $\min_r q_r \ge \mathrm{CP}$ (`H_q=7 TP=2 CP=4` 判不可行), 稳定 `source_key` 区分持久容量与活跃阶段回捞 (`decode_stages=['decoder']` `0.1475 MB / 82.95 us / crit=0.11954 ms`), 统一 TPxCP 每卡 PCIe/DMA (`msa_v1 TP=4 SSD`: `20.45 MB/卡`, `DMA 10.49 us/L`, `170.64 <= 180 us` 隐藏), 整数热池槽位封顶 (`kv_seq_compress=3 -> 67.9855 GiB` PASS), 四态 `lookahead_state` (`L=1, m=2 -> no_lookahead_layers`, `b_max_joint=null`), 逐层组分块 Bwd 与 Fwd Roofline 严格可加性 (`swa_hybrid N=65536`: `2.991 MiB`, `794.736 ms`, `17L+51L===68L`), 非因果尾块精确边 (`N=4096, B_k=192, k=1 -> 778,240 / 39.707 GiB` WARN), 仅对活跃 `prefill_groups` 计 `partial_buf_active_gib` (`32.125` vs `64.25 GiB`), SWA 下忽略 `ced_prefill_ratio` (`L_pre=68`), 残差 `local_swa_window` 无压缩 Ring CP 光环通信 (`v4_hca W=1024`: 7 跳 `1.705 >= 1.595 ms`), 空可见集 `speedup_vs_dense_flops=null` 与零 `NaN` 防护, 以及 `tests/verify_ui.js` (6 张真实表格非零行渲染, 74 键无损往返, 显式 `hsi_block_size` 下 `inp-k` 往返, 子阶段 `未评估` 文案, 矩阵/A-B 活跃布局时延, 统一每卡 SSD / 三态包络 / 独立 SU-PCIe 混合柱与阶梯多区间 SVG XML 校验).
  14. **训练并行, PD 分离, Scale-Out 域溢出与 6 大通信约束墙回归 (`Section 21` & UI `Section 7.6`)**: 校验全部 24 条 `HARDWARE_PRESETS` 携带 `scale_up_domain_size` (`72/8/1`), `scale_out_gbs`, `scale_out_lat_us`, `scale_out_proto`; `normalizeConfig({})` 精确输出 `74` 项规范键且 `constraints_check.length === 7` 不变; 训练并行 (`mha_64` Ulysses vs ZigZag 与 1M `CP=64` H800 Ring RDMA 域溢出 vs USP `8u x 8r` 恢复 `>60x`, `gqa_8` TP+SP / `swa_hybrid` 1 跳光环, `mla_v3` Latent Ring 较 Ulysses 省 `>10x` + `DP-Attention` 零 Attention TP 通信, `msa2` MagiSparse 3-Stage 分层去重 `f_eff=0.147` 恢复 $R_{\mathrm{hide,bwd}} > 1$ / `TopK-Union <100K` 饱和守卫 / KL 反向预取重叠 / `gb300_nvl72` 72 卡域内免溢出); PD 分离 1M 单调阶梯 (`mha_64 1,920 GiB FAIL >> gqa_8 136 GiB WARN >> mla_v3 34.31 GiB PASS > msa2 18.20 GiB PASS & MFlashKV <= 512 MiB > v4_csa 9.71 GiB > csa2 0.87 GiB`), Eq. 28 Prefix-Cache 读带宽律 (`h90 > h80 > h50`) 与 opt-in `pd_disagg_enabled` C7 挂钩; `comm_constraints` (`CC1..CC6`) 270 张卡严格 KaTeX 零 `NaN/Infinity`; `sweepParallelContext` 27 键全有限校验; Tab 5 3-Lens 切换 (`inference`/`training`/`pd_comm`), Tab 3 `#bwd-parallel-bridge` 与 4 模式 `#chart-parallel-scaling` (`decode`/`prefill`/`train_bwd`/`pd_disagg`) 20/20 严格 XML 校验.

---

## 3. 工程目录与模块化架构

```text
attn_codesign/
├── index.html             # 响应式双栏 HTML5 主页面, data-latex 标注与 .formula-strip 公式参考栏
├── styles.css             # 工程仪表盘样式系统 (浅色/深色主题, KaTeX/MathML 排版与 SVG 变量)
├── README.md              # 完整使用手册, 物理数学公式全解与校准文档
├── vendor/
│   └── katex/             # 本地化 KaTeX 0.16.11 (katex.min.js, WOFF2-only CSS, MIT LICENSE, 20 fonts/*.woff2)
├── js/
│   ├── latex.js           # KaTeX 优先 + 纯 JS 递归下降 LaTeX -> MathML Core 降级渲染与 Prose 符号升级引擎
│   ├── presets.js         # 23 款校准 GPU/NPU (含 16 项微架构包络与 Scale-Out 元数据) + 11 套注意力架构预设
│   ├── engine.js          # 前向/反向/SWA/序列压缩/MFlashKV SSD/硬件包络/2D 多胞体/训推并行/PD/C1-C7 & CC1-CC6 物理引擎
│   ├── charts.js          # 7 套原生交互式主题感知 SVG 渲染器 (含 4-模式并行/训练/PD 图表与 LaTeX 悬浮窗)
│   └── app.js             # 74 键状态同步, DOM LaTeX 水合, 6-Tab / Tab 5 3-Lens 视图渲染, MFlashKV 驻留条与 A/B 控制器
└── tests/
    ├── verify_engine.js   # 跨 jsc / Node.js 758 项核心引擎回归校准, 暴力边核验与严格 KaTeX 测试套件
    └── verify_ui.js       # Node.js VM 端到端 6 张真实表格/DOM 状态机, 74 键往返, 3-Lens/CC1-CC6 与 SVG XML 回归套件
```

### 模块职责与接口契约

| 文件路径 | 命名空间导出 (`globalThis.AttnCodesign`) | 核心职责说明 |
| :--- | :--- | :--- |
| `index.html` | 无 (入口页) | 定义顶部工具栏, 6 组侧边栏参数表单 (`#param-form`, `#group-train-comm` 9 项训练/PD/Scale-Out 控件, `#hw-su-domain`/`#hw-scaleout-gbs`, `#inp-lookahead` 支持 `0..4`, `#hint-Cidx` 层表接管旁注), 6 张顶部 KPI 卡片 (`#kpi-strip`), `#topology-override-notice` 持久拓扑降级/校验提示条, **6 个分析 Tab 面板** (`#main-tabs`, 含 Tab 3 `#bwd-parallel-bridge`, Tab 5 3-Lens 工作台 `#par-lens-bar`/`#par-comm-wall-summary`/`#train-strategy-table`/`#pd-disagg-panel`/`#comm-constraints-grid`, Tab 2-5 动态 `.formula-strip` 公式栏与 95 处 `data-latex` 静态标注), `#constraint-detail-modal` 与 `#svg-tooltip`, 按严格顺序加载 `vendor/katex/katex.min.css` -> `styles.css` 及 6 个 `<script defer>` 模块 |
| `styles.css` | CSS 变量 (`:root`, `[data-theme="dark"]`) | 提供最高 `1920px` 宽屏响应式双栏布局, 移动端抽屉侧边栏, 硅片能力条, 宽版七重约束大卡 (`.constraint-eq-math` / `.constraint-eq-live`), Tab 5 3-Lens / 3 列训练互联对比卡 / PD 分离面板与 6 大通信约束卡片 (`.comm-card`), `.formula-strip` 公式参考条, 浅/深色 `.katex` / `math` 排版规则, 模态框及 SVG 主题变量 |
| `vendor/katex/` | `globalThis.katex` | 100% 本地离线 KaTeX `0.16.11` 发行包 (`544.4 KiB`, 剔除 `.woff`/`.ttf` 仅保留 20 个 `.woff2` 字体 + MIT `LICENSE`), 零外部 CDN 请求与零 404 控制台警告 |
| `js/latex.js` | `Latex` | 导出 `isKatexAvailable`, `renderTex`, `renderInline`, `renderDisplay`, `renderAuto`, `renderProse`, `hydrateDom`, `onKatexReady`, `stripLatex`; 带 `1,024` 项有界缓存, `trust: false` 安全配置, 纯 JS 递归下降 LaTeX -> MathML Core 离线降级与不误伤 `H800*`/`attn_bound.md`/`cta_group::2` 的单遍 Prose 数学升级 |
| `js/presets.js` | `PRESETS`, `HARDWARE_PRESETS`, `ARCH_PRESETS` | 存储 23 款 GPU/NPU + `custom_hw` 模板 (每项含 16 项微架构包络与 Scale-Out/域元数据: 新增 `scale_up_domain_size`, `scale_out_gbs`, `scale_out_lat_us`, `scale_out_proto`, 含 Vera Rubin / Rubin / GB300 / GB200 机柜旗舰) 与 11 套架构预设 (含校准 `d_model`, CSA2 `layer_topology` 动态继承, 默认 `cp_scheme` / `scale_up_mode` 与 7 项 SWA/序列压缩/物理记录字段); 导出 `getHardwareById(id)` (回退 `h800_sxm`) 与 `getArchById(id)` (按 ID 回退 `msa2`), 同时支持 `module.exports` |
| `js/engine.js` | `Engine` | 纯函数确定性物理计算引擎 (导出 74 键 `normalizeConfig`, `resolveScaleOutProfile`, `validateLayerTopology`, `computeAll`, `computeHwEnvelope`, `sweepParallelContext` 27 键, `compareConfigs` 等), 涵盖前向/反向/SWA/SSD/2D 包络, `training_parallel` (TP+SP / Ring / ZigZag / Ulysses / USP / MagiSparse 2-3 Stage / TopK-Union), `pd_disagg` (单请求 KV 迁移 + MFlashKV 尾块热启动 + Eq. 28 Prefix-Cache 读带宽律 + opt-in C7), `comm_constraints` (`CC1..CC6` 6 大通信约束墙) 与 `inference_parallel` (`DP-Attention` + `USP` + 唯一 `candidate_id` 跨互联枚举) |
| `js/charts.js` | `Charts` | 零外部库 SVG 渲染器, 导出 `renderRoofline` (含空可见集 `N/A` 守卫), `renderWallsSmem` (`hw.has_tma` 门控), `renderTileSsd` (解耦 SSD 卸载开关与 C1 HBM 适配, 消费统一活跃每卡 TPxCP PCIe/DMA/Fetch 遥测), `renderBwdCrossover` (前向 KV-Outer `O_buf` 反事实标注), `renderScaling` (`85%` 策略线 + `单卡 1x1 KV 基准` 与活跃 `TPxCP` 每卡菱形点), `renderHardwareEnvelope` (活跃 `TPxCP` 边界 + 四态 `lookahead_state` 区分 `无后续层` 与 `同步`), `renderParallelScaling` (4 模式统一渲染: `decode` / `prefill` / `train_bwd` 域内 vs 跨机 RDMA 堆叠条与 4K-2M 净加速 / `pd_disagg` 跨互联迁移条与 4K-2M RDMA/SU/TTFT 曲线); `#svg-tooltip` 接入 `Latex.renderProse` |
| `js/app.js` | `App` 控制器 | 挂载 DOM 事件与 `Latex.hydrateDom(document)`, 维护 74 键规范 `state.baseCfg` 与自定义硬件 (`scale_up_domain_size`/`scale_out_*` 等) 无损往返, 持久 `#topology-override-notice` 与非法拓扑红标阻断, Tab 3 `#bwd-parallel-bridge`, Tab 5 3-Lens 控制器 (`switchParallelLens`: `inference`/`training`/`pd_comm`), `#par-comm-wall-summary`, `#train-strategy-table`, `#pd-disagg-panel` 与 6 张 `#comm-constraints-grid` KaTeX 通信墙卡片, Tab 6 硬件矩阵与 A/B 快照同步活跃 `TPxCP` Decode/Prefill 时延与单卡基线 |
| `tests/verify_engine.js` | CLI 引擎测试 | 独立加载 `vendor/katex/katex.min.js`, `latex.js`, `presets.js` 与 `engine.js`, 在 `jsc` 或 `node` 下执行 758 项工程数值, 暴力边校验, 253 组精确括区, 同余阶梯多区间, C4 多阶段/多精度 SFU, 训练并行/PD/CC1..CC6 与全量严格 KaTeX 断言 |
| `tests/verify_ui.js` | CLI UI 测试 | 在 Node.js VM DOM 沙箱中端到端验证 `app.js` + `charts.js` + `index.html` 的 216 项断言: 6 张真实表格非零行渲染, 非法拓扑阻断, 74 键与自定义硬件往返, Tab 5 3-Lens / `#bwd-parallel-bridge` / `#pd-disagg-panel` / 6 张 `.comm-card` KaTeX 与 4 模式 SVG XML 解析, 动态公式栏严格 KaTeX 与零全角中文标点 |

### `globalThis.AttnCodesign` 离线命名空间设计

为保证在无打包器, 无 HTTP 服务的本地 `file://` 协议下零报错运行, 同时兼容 CLI (`jsc` / Node.js) 自动化测试, 所有 JS 模块均采用统一的 UMD 风格 IIFE 封装:

1. 浏览器环境下按 `vendor/katex/katex.min.js -> latex.js -> presets.js -> engine.js -> charts.js -> app.js` 顺序挂载到 `globalThis.katex` 与 `globalThis.AttnCodesign.{Latex, PRESETS, Engine, Charts}`.
2. Node.js 环境下自动通过 `if (typeof module !== 'undefined' && module.exports)` 导出对应对象.
3. macOS `jsc` 环境下通过 `load(base + 'js/...')` 注入 `globalThis.AttnCodesign`, 无需任何构建或转译步骤.

---

## 4. 界面功能与完整参数配置指南

### 4.1 顶部工具栏与便捷功能

- **目标硬件选择 (`#hw-select`) + 自定义覆盖 (`#btn-custom-hw`)**: 按硬件象限分组 (`<optgroup>`) 一键在 23 款校准芯片间切换; 点击"自定义硬件"立即展开并高亮左侧第 06 组硬件参数面板.
- **架构预设 Pills (`#preset-pills`)**: 按 5 大架构族 (`.preset-group-sep` 分隔) 一键加载全部 **11 套预设**: `MHA-64`, `GQA-8`, `SWA Hybrid` | `MLA V3`, `DSA V3.2` | `MSA v1`, `MSA2 M4` | `V4 CSA`, `V4 HCA`, `CSA2 Flash` | `Custom`; 侧边栏摘要栏同步显示可点击 `#meta-chip-ssd` (`MFlashKV HBM 2.21G`, 跳转至 Group 05 驻留条) 与 `#meta-chip-swa` (`SWA W=512..8K`); 手动修改任意参数时自动高亮 `Custom` 同时保留当前修改值.
- **A/B 快照对比 (`#btn-snapshot`)**: 冻结当前模型+硬件组合为"基准方案 A", 随后切换预设或微调任意超参, 即可在 **Tab 6 (`#tab-matrix`)** 查看所有核心指标的并排 Delta 与加速倍数.
- **JSON 导出 / 导入 (`#btn-export-json` / `#btn-import-json`)**: 一键导出 `attn_codesign_config.json` 归档当前全部 **74 项** 规范引擎配置键 (含 `65` 项原有配置键 + `9` 项训练并行/PD/Scale-Out 配置键, 如 `out_prec`, `comm_prec`, `idx_selection_groups`, `shared_prefix_k`, `packed_32bit_topk`, `layer_topology`, `workload_mode`, `train_tp_size`, `train_cp_size`, `train_cp_scheme`, `train_usp_ulysses`, `train_sp_enabled`, `dp_attn_enabled`, `pd_disagg_enabled`, `scale_out_bw_gbs` 及未修改的精确 `lru_hit_rate`) 与自定义硬件完整覆盖 (含 `tmem_kib`, `cta2_*`, `has_tma`, `has_2cta_mma`, `scale_up_lat_us`, `pcie_lat_us`, `sfu_texps`, `scale_up_domain_size`, `scale_out_gbs`, `scale_out_lat_us`, `scale_out_proto` 等元数据), 从本地 JSON 无损还原且不污染内置预设.
- **URL 分享 (`#btn-share-url`)**: 将全部 74 项配置与自定义硬件覆写紧凑编码写入 `location.hash` 并复制到剪贴板, 打开链接即可无损复现同一视图与物理计算结果.
- **浅色 / 深色主题 (`#btn-theme`)**: 实时切换 `[data-theme="dark"]` 并持久化至 `localStorage`, 所有原生 SVG 图表与表格配色无缝联动.

### 4.2 左侧 6 大参数配置组详表

#### 第 01 组: 模型与注意力维度 (`#group-arch`)

| 参数控件 | 物理符号 | 含义说明 | 建议范围与联动逻辑 |
| :--- | :--- | :--- | :--- |
| 注意力架构模式 (`#inp-mode`) | `mode` | 按 4 组 `<optgroup>` 覆盖全部 **11 种模式** (`MHA`, `GQA`, `MQA`, `SWA`, `MLA`, `DSA`, `MSA_v1`, `MSA2`, `CSA`, `HCA`, `CSA2`) | 切换模式路径无关地联动头数, 吸收态与 SWA/稀疏/压缩开关并清理残留标志 (如切至 `MQA` 强制重置 `sparse/indexer=false`, 切至 `MSA_v1` 守卫 `H_kv <= 1 || H_kv >= H_q` 不继承前序 `H_kv`) |
| 层数 (`#inp-L`) | $L$ | 模型总 Transformer 注意力层数 | `1 - 256` (典型 `40 - 68` 层) |
| 查询头数 (`#inp-Hq`) | $H_q$ | Query 注意力头总数, 与 $H_{kv}$ 共同决定分组比 $G = H_q / H_{kv}$ | `1 - 256` (推荐 `64` 或 `128`) |
| KV 头数 (`#inp-Hkv`) | $H_{kv}$ | Key/Value 头数 (自动钳位 $\le H_q$) | `1` (MQA/MLA/DSA/MSA2/CSA/HCA/CSA2), `4 - 8` (GQA/SWA) |
| Key 维度 (`#inp-dk`) | $d_k$ | 单头 Key 维度 (Shared-KV 下即为共享潜向量总维) | `32 - 1024` (典型 `128`, `256`, `512`, MLA/DSA `576`) |
| Value 维度 (`#inp-dv`) | $d_v$ | 单头 Value 维度 (Shared-KV 无旋转值须满足 $d_v \le d_k - d_R$) | `32 - 1024` (典型 `128`, MSA2 `192`, `512`) |
| RoPE 维度 (`#inp-dR`) | $d_R$ | 施加旋转位置编码的维度数 ($0 \le d_R \le d_k$) | `0 - 256` (通常 `64`; Shared-KV 关闭 VO-RoPE 时若 $d_v > d_k - d_R$ 触发 C5 警告) |
| Shared-KV (`#inp-shared-kv`) | `shared_kv` | 是否单份缓存共享键值潜向量 ($d_{\mathrm{kv\_store}} = d_k$) | 开启后 Decode AI 增 $1+d_v/d_k$ 倍, 反向原子写削减 $d_v/(d_k+d_v)$ |
| MLA 矩阵吸收 (`#inp-mla-absorbed`) | `mla_absorbed` | 对 `MLA`/`DSA` 生效: 开启评估吸收态 (`576/512`), 关闭评估非吸收展开态 (`192/128`) | `DSA` 稀疏主核强制 MQA 吸收态, 稠密参考基线保留 `192/128` |
| VO-RoPE (`#inp-vo-rope`) | `vo_rope` | 开启模拟旋转值向量 + 输出逆旋转 (`V4 CSA / V4 HCA / CSA2`); 关闭为无旋转值 (`MSA2`) | 开启将在 C5 与 Tab 3/4 暴露低精度离群通道误差放大风险 |
| Causal Mask (`#inp-causal`) | `causal` | 因果下三角掩码 (稠密 Prefill/Bwd 算力折半 `0.5x`) | 自回归 LLM 保持开启 |
| 滑窗 SWA 开关与窗口 (`#inp-swa-enabled`, `#inp-swa-window`, `#inp-swa-window-range`, `#swa-window-presets`) | $W, r_{\mathrm{SWA}}$ | 启用层间混合/纯滑窗 (`#inp-swa-ratio` 控制 `0.0 - 1.0`, 如 `0.75` 为 3:1, `1.0` 为纯 SWA); 滑窗 $W$ 支持 `128 - 8192` 滑块与 `512/1024/2048/4096/8192` 一键快捷选择 (引擎钳位 `[16, 8192]`) | 滑窗层 KV 恒定 $O(W)$, 纯 SWA 在 1M/2M 下保持平坦平台 (高并发 $B$ 下中段上下文存在有限 CP Decode 盈利区间如 `B=8, CP=8` 为 `[2,643, 14,267]`, 超长渐近不可达; 高比例混合 SWA 如 `95%` 可出现双盈利区间) |
| 序列压缩 / 局部 SWA / 物理附加字节 (`#inp-kv-seq-compress`, `#inp-local-swa-window`, `#inp-kv-extra-bytes`) | $C_{\mathrm{kv}}, W_{\mathrm{loc}}, \Delta b_{\mathrm{rec}}$ | 主 KV 序列压缩倍率 (`1 - 512`, 如 `V4 CSA` `4x` / `V4 HCA` `128x`), 叠加独立无压缩局部残差滑窗 (`0 - 8192`, 如 `128` tok; 稠密全局 `sparse=false, C_kv=1` 开启局部残差窗时前向/反向/容量/Ring 统一累加该独立流), 以及单条物理记录额外字节 (`DSA` `+80 B` -> `656 B`, `V4 CSA/HCA` `+72 B` -> `584 B`) | 精确建模 DeepSeek-V3.2 / V4 / V4.1-Flash 真实字节布局, 独立残差流与 SSD 4 KiB RAF |

#### 第 02 组: 上下文, 批大小与精度 (`#group-context`)

| 参数控件 | 物理符号 | 含义说明 | 建议范围与联动逻辑 |
| :--- | :--- | :--- | :--- |
| 上下文长度 (`#inp-N`) | $N$ | 序列总 token 数 (配对数滑块 `2^{12}..2^{21}` 与 `4K/32K/128K/512K/1M/2M` 快捷按钮) | `1,024 - 4,194,304` (`1M = 1,048,576`) |
| 批大小 (`#inp-B`) | $B$ | 并发独立请求数 (默认独立 Key 口径不共享历史 KV, 索引器每请求独立 GEMM 行数 $N_q H_I$; 仅开启 `shared_prefix_k` 共享前缀时合批拼满 $B N_q H_I$ 行) | `1 - 256` (在 H20 上测 `B=1` vs `B=8`: 默认独立 Key 线性缩放 `1.00x`, 共享前缀 Key 反事实获 `7.31x` 吞吐红利) |
| Decode 步数 (`#inp-Nq`) | $N_q$ | 单步投机解码或多 token 验证数 (跨查询复用 KV 提升 AI 与 MMA 利用率) | `1 - 16` (`1` 为自回归单步; `4/8` 为典型投机解码) |
| 前向计算精度 (`#inp-fwd-prec`) | `fwd_prec` | `BF16`, `FP8`, `FP4` (芯片不支持原生 FP4/FP8 时自动回退并在横幅提示) | 旗舰/Ada/CDNA 推荐 `FP8`; Vera Rubin/Rubin/GB300/B300/GB200/B200/MI355X/950DT/RTX PRO Blackwell/5090 可测 `FP4` |
| KV Cache 精度 (`#inp-kv-prec`) | `kv_prec` | `BF16` (`2 B`), `FP8` (`1 B`), `FP4s` (`0.5625 B`, E2M1 + per-16 E4M3) | 无原生 FP8 卡的 FP8 KV 读回退 `BF16`; 无原生 FP4 卡的 FP4s 标记软件反量化 |
| 反向计算精度 (`#inp-bwd-prec`) | `bwd_prec` | 训练反向主矩阵乘精度 (`BF16`, `FP8`), 同时决定反向片上 SMEM 字节系数 | 默认稳定训练选 `BF16`; 探索低精度训练可选 `FP8` |
| `O_buf` 累加精度 (`#inp-obuf-prec`) | `obuf_prec` | KV-Outer 两阶段前向中间部分输出缓冲 $O_{\mathrm{buf}}$ 累加精度 (`BF16` `2 B` / `FP32` `4 B`; 最终前向输出精度由配置键 `out_prec` 独立控制, 默认 `BF16`, 原生 FP8 硬件支持 `FP8` 写出) | 直接影响前向临界值 $G^*$, KV-Outer $O_{\mathrm{buf}}$ 峰值显存及两阶段 HBM 写回/重读时延 |

#### 第 03 组: 稀疏注意力与索引器 (`#group-sparse`)

| 参数控件 | 物理符号 | 含义说明 | 建议范围与联动逻辑 |
| :--- | :--- | :--- | :--- |
| 启用稀疏注意力 (`#inp-sparse`) | `sparse_enabled` | 开关块级原生稀疏; 关闭时退化为全稠密 $T = N$ | 长上下文 ($\ge 128\text{K}$) 推荐开启 |
| 块大小 (`#inp-Bk` + `#hint-Bk`) | $B_k$ | 每个稀疏 KV 块包含的 token 数 (旁注 `#hint-Bk` 实时警示 `B_k=1` 亚页撕裂) | `1 - 256` (MSA2 `16` 对齐 `4 KiB`; MSA v1 `128`; CSA2 `8`; DSA/V4 CSA `1`) |
| Top-k 选中块数 (`#inp-k`) | $k$ | 活跃历史全局条目预算 $T_{\mathrm{glob}} = \min(N / C_{\mathrm{kv}}, k \cdot B_k)$ (仅在 `indexer_enabled = true` 时对 Reindex 挂靠层施加 `hsi_pool` 候选池截断 `min(P_HSI, k*B_k)` 并检出 `topk_exceeds_hsi_pool`; 修改 `#inp-k` 严格按 `k * B_k` 同步 `index_topk`, 绝不覆写拓扑显式 `hsi_block_size`) | `1 - 16,384` (MSA2 `k=128 -> 2,048`; DSA `k=2048`; V4 CSA `k=1024`; CSA2 `k=64 -> 512`) |
| 启用独立索引器 (`#inp-indexer`) | `indexer_enabled` | 开关独立动态打分选块分支 (关闭时同步停用 HSI 池截断与 TopK 打包检查) | 仅在开启稀疏时生效 |
| 索引头数 / 维度 (`#inp-HI`, `#inp-dI`) | $H_I, d_I$ | 索引分支查询头数 (`0..128`) 与单头维度 (键头固定 $H_{Ik}=1$) | MSA v1 `(4, 128)`; MSA2 `(16, 128)`; CSA2 `(32, 128)`; DSA/V4 CSA `(64, 128)` |
| 索引 Key 压缩比 (`#inp-Cidx` + `#hint-Cidx`) | $C_{\mathrm{idx}}$ | 索引键序列维度压缩倍率 (`1x`, `2x`, `4x`, `8x`) | MSA2 / V4 CSA 采用 `4x` 压缩; 显式 `layer_topology` 下由各层组 `kv_compress` 接管, 控件自动禁用并显示旁注 `由层表压缩接管` |
| 索引器精度 (`#inp-idx-prec`) | `idx_prec` | 索引键存储精度 (`BF16`, `FP16`, `FP8`, `FP4s` `0.5625 B`, **`MXFP4` `0.53125 B`**); `Full` 与 `Reindex` 两类角色按 `indexer.role_prec.{full, reindex}` 独立解析硬件原生支持与回退, 互不串扰 | MSA2 采用 `FP4s` (`18 B/tok/L`); V4 CSA / CSA2 采用 `MXFP4` (`68 B/entry`); `FP8` 在 `hsi_pool` 切换时 Full 扫描严格不变 |
| 前瞻层数 (`#inp-lookahead`) | $m_{\mathrm{LA}}$ | 提前触发下层索引与异步预取的层数 (`0`, `1`, `2`, `3`, `4`, 控件与引擎完全一致); 规范四态 `lookahead_state`: `'sync_disabled'` (`m=0`), `'no_lookahead_layers'` (`L <= m`), `'hidden'`, `'spill'` | MSA2 默认 `2` 层 pre-MoE 前瞻 (`406 / 812 / 1624 us` for `m=1/2/3`, 前 $m$ 层无前瞻窗; `m=0` 显示 `N/A (同步)`, `L <= m` 显示 `N/A (无后续层)` 且不误报溢出) |
| HSI 有界候选池 (`#inp-hsi-pool`) | $P_{\mathrm{HSI}}$ | 深层 Reindex 单查询最大扫描候选上限 (`0` 全量, `8K`, `16K`, `32K`; 显式拓扑下按 `per_group_role` 仅对活跃 Reindex 层生效; 非拓扑同质模型因无独立 Full 生产层, Prefill 索引统一按 `full_scan_pool_build` 全量扫描建池如 `38.28 PF`) | CSA2 默认 `layer_topology` (`3 Enc Full + 1 Dec Full + 4 Reindex 16K + 30 Reuse`) |
| 跨层 KV 唯一比例 (`#inp-cl-kv`) | $\alpha_{\mathrm{kv}}$ | 需要独立存储主 KV 的层占比 (`0.05 - 1.0`) | 独立层为 `1.0`; 真实 CSA2 为 `0.125` ($20 \times 0.125 = 2.5$ 等效全局层) |
| 跨层索引复用比例 (`#inp-cl-idx`) | $\beta_{\mathrm{idx}}$ | 直接复用前层 Top-k 索引而跳过打分的层占比 (`0.0 - 0.98`) | MSA2 为 `0.0`; CSA2 为 `0.8` |
| CED Prefill 层比例 (`#inp-ced-ratio`) | $\gamma_{\mathrm{CED}}$ | Prefill 仅执行的编码器层占比 (`0.1 - 1.0`; 当 `swa_enabled = true` 时自动忽略并保持 $L_{\mathrm{pre}} = L$, 导出 `meta.ced_ignored_under_swa = true`) | 标准 Decoder-Only 为 `1.0`; CSA2 20E+20D 为 `0.5` |

#### 第 04 组: 训练反向算子与 Tile 配置 (`#group-backward`)

| 参数控件 | 物理符号 | 含义说明 | 建议范围与联动逻辑 |
| :--- | :--- | :--- | :--- |
| Query Tile / KV Tile (`#inp-Br`, `#inp-Bc`) | $B_r, B_c$ | 反向 FlashAttention 片上分块尺寸 (`64/128` $\times$ `32/64/128`) | 旗舰 `228 KiB` 卡用 `(128, 64)`; 低端 `100 KiB` 卡缩至 `(64, 32)` |
| 遍历调度策略 (`#inp-traversal`) | `traversal` | `auto` (前向直接对比实际预测 Q-Outer vs 含部分写回+LSE 的 KV-Outer HBM 字节择优, 同时保留解析 $G^*$ 启发式参考; 反向按精确 $(G/B_k)^*$ / 内层 IO 择优), `Q-Outer`, `KV-Outer` | 强制切换可对比反例 IO 与 $O_{\mathrm{buf}}$ 显存暴涨 |
| KV-Outer 分块 (`#inp-chunk-Nc`) | $N_c$ | KV-Outer 外层查询分块大小 (`0` 不分块, `16K`, `32K`) | 设 `32768` 可将 MSA v1 1M `O_buf` 从 `256 GiB` 压至 `8 GiB` |
| 双缓冲流水线 (`#inp-double-buf`) | `double_buffer` | 片上 KV 缓冲是否采用双缓冲异步预取 ($m_{\mathrm{buf}} = 2$ vs $1$) | 关闭可省 KV SMEM 但牺牲流水线掩盖 |
| `QK^T` 重算 (`#inp-recompute`) | `recompute_p` | FlashAttention 反向重算注意力权重 $\boldsymbol{P}$ (5 GEMM vs 4 GEMM) | 标准 FlashAttention 开启 (`3 d_k + 2 d_v`) |
| Fake Accumulator (`#inp-fake-acc`) | `fake_accumulator` | 绕过 `64 KiB` TMA reduce SMEM 缓冲, 使用 4-FP32 向量化全局累加 | 仅在具备硬件 TMA 单元 (`hw.has_tma = true`) 且 SMEM 余量 $< M_{\mathrm{TMA}}$ 时建议启用 (如 MSA2 在 `228 KiB` 卡上; Ascend 950DT 等无 TMA 卡不触发) |
| 独立 Sparse KL 反向 (`#inp-kl-bwd`) | `kl_bwd_enabled` | 计入独立索引器稀疏 KL 对齐反向的额外重算开销 (因果与非因果均扣除强制当前块支撑, $k=1$ 空非局部支撑严格归零) | 开启后按独立 compute/SFU Roofline 核算 KL 耗时, MSA2 算力占比 `22.13%` (`recompute_p=false` 为 `28.45%`) |

#### 第 05 组: 系统显存, 并行与 MFlashKV SSD 卸载 (`#group-system`, 默认展开)

| 参数控件 | 物理符号 | 含义说明 | 建议范围与联动逻辑 |
| :--- | :--- | :--- | :--- |
| 单卡 KV 显存预算 (`#inp-kv-budget`) | $M_{\mathrm{budget}}$ | 扣除模型权重与激活后留给 KV Cache 的单卡显存预算 (GiB) | `1 - 512 GiB` (低端卡校准基准为 `16 GiB`) |
| 张量并行 / 上下文并行 (`#inp-tp`, `#inp-cp`) | $\mathrm{TP}, \mathrm{CP}$ | 多卡切分并行度 (`1, 2, 4, 8`), 与 Tab 5 `#parallel-control-bar` 双向实时同步 | 当 $\mathrm{TP} > H_{kv}$ 时自动计算集群 KV 复制冗余与本地 $G_{\mathrm{loc}}$ MMA 坍塌; 点击侧边栏摘要 chip `#meta-chip-par` 可直达 Tab 5 |
| CP 协议方案 (`#inp-cp-scheme`) | `cp_scheme` | 上下文并行通信与解码协同策略: `ring_splitkv` (Prefill Ring + Decode Split-KV), `magisparse` (稀疏 KV 裁剪 Ring), `ulysses` (All-to-All Head 切分), `usp` (2D 混合 Ulysses x Ring) | 决定 Prefill 隐藏比 $R_{\mathrm{hide}}$, Decode 盈亏点 $N_{\mathrm{breakeven}}$ 与 Ulysses 逐 rank 最小头约束 $\min_r q_r \ge \mathrm{CP}$ (`h_q_loc_min >= cp`, 杜绝空卡) |
| 互联拓扑模式 (`#inp-scaleup-mode`) | `scale_up_mode` | `auto` (按当前硬件原生 Scale-Up 能力), `force_on` (强制启用 Scale-Up 对比), `force_off` (强制退化 PCIe-Only 模拟) | 用于同卡一键模拟"有 NVLink/HCCS/IF vs 仅 PCIe"的带宽/延迟悬崖 |
| 启用 MFlashKV SSD 卸载 (`#inp-ssd-offload`) | `ssd_offload` | 开启 MFlashKV `4 KiB Page` 分层卸载 (MSA2 默认开启; 常驻 `L0-L1` + 全量索引 + `Q=32K` LRU 热池) | 同步渲染 `#ssd-residency-card` 4 段堆叠驻留条 (L0-L1 / Idx / LRU / SSD Cold + NVMe+PCIe 延迟 + DWPD), 并联动顶部 `#kpi-kv-mem` 与 Tab 4 双曲线 |
| 热块 LRU 命中率 (`#inp-lru-hit`) | $h_{\mathrm{LRU}}$ | 全局 LRU 热缓存命中率 (`0% - 99.9%`; 关闭 SSD 卸载时自动置灰) | MFlashKV 论文稀疏工作集实测典型值 `93.8%` ($N \le 32,768$ 自动零未命中; 稠密扫描受物理上限 $\min(h_{\mathrm{LRU}}, Q_{\mathrm{hot}}/U)$ 封顶, 1M 上限 `3.125%`) |
| 2 层前瞻隐藏窗口 (`#inp-moe-win`) | $W_{\mathrm{MoE}}$ | 2 层 pre-MoE (`m=2`) 可用于掩盖异步索引与预取的窗口耗时 (us) | 默认校准 `812 us` (`m=1: 406`, `m=2: 812`, `m=3: 1624 us`) |
| 训练并行 / PD 与 Scale-Out RDMA 折叠组 (`#group-train-comm`) | `workload_mode`, `train_tp_size`, `train_cp_size`, `train_cp_scheme`, `train_usp_ulysses`, `train_sp_enabled`, `dp_attn_enabled`, `pd_disagg_enabled`, `scale_out_bw_gbs` | 9 项进阶通信配置: 工作负载模式 (`inference`/`training`/`both`), 训练 `TP (1..16)` 与 `CP (1..64)`, 训练 CP 协议 (`zigzag_ring`/`ring`/`ulysses`/`usp`/`sparse_dispatch`/`topk_union`), USP 域内切分 `CP_u`, Megatron SP 开关, 推理 `DP-Attention`, `PD 分离` C7 挂钩开关与手动 Scale-Out RDMA 单向带宽 (`0`=芯片默认) | 默认折叠并保持向后兼容; 开启 `pd_disagg_enabled` 或非推理训练并行时自动联动 Tab 5 3-Lens 工作台, Tab 3 桥接条与 C7 约束 |

#### 第 06 组: 目标硬件自定义覆盖 (`#custom-hw-panel`)

支持实时覆写任意芯片的 **VRAM 容量 (`GB`)**, **HBM/GDDR 带宽 (`GB/s`)**, **BF16 / FP8 / FP4 稠密峰值 (`TFLOPS`)**, **SMEM / SM (`KiB`)**, **RF / SM (`KiB`)**, **MMA $M$ 粒度 (`64/128`)**, **PCIe 有效单向带宽 (`GB/s`)**, **Scale-Up 双向带宽 (`#hw-nvlink`, `GB/s`)**, **Scale-Out RDMA 单向带宽 (`#hw-scaleout-gbs`, `GB/s`)**, **Scale-Up 域卡数 (`#hw-su-domain`, 如 `72`/`8`/`1`)**, **高速 Scale-Up 互联开关 (`#hw-has-nvlink`)**, **SFU 平衡阈值 BF16 / FP8 / FP4 (`#hw-sfu-bf16` / `#hw-sfu-fp8` / `#hw-sfu-fp4`, `FLOPs/exp`)** 及 **原生 FP8/FP4 Tensor Core 开关**. 修改任意字段立即以自定义副本重算全局图表, 硬件包络与多卡训推并行分析, 点击"恢复所选硬件默认规格"一键还原.

---

### 4.3 顶部 KPI 概览条与 6 大分析视图

顶部 `#kpi-strip` 实时呈现 6 项核心指标: **Fwd Decode AI vs Ridge**, **Fwd Prefill 理论加速**, **训练反向 Bwd & SMEM 状态**, **KV Cache 显存 & $B_{\max}$**, **SSD 4 KiB 读放大 RAF**, **七重硬件约束通过数 (`X / 7`, 点击直达 Tab 1 约束检视区 `#constraints-toolbar`)**. 下方 **6 个分析视图** 覆盖全栈协同维度:

1. **视图 1: 总览与七重约束体检 (`#tab-overview`)**:
   - **顶部综合诊断横幅 (`#overview-banner`)**: 自动汇总硬件象限, 主导前/反向瓶颈与低精度自动回退警告.
   - **硅片微架构能力条 (`#hw-capability-strip`)**: 6 枚遥测卡实时呈现当前硬件代际 (`arch_gen`), FlashAttention 推荐代际 (`FA2 / FA3 / FA4 / FA4+`), 片上 SMEM/LDS + TMEM + 2-CTA 池容量, SFU 吞吐与平衡维度 `(d_k+d_v)*`, 以及 Scale-Up 互联协议与延迟 (`scale_up_proto / scale_up_lat_us / pcie_lat_us`).
   - **宽版七重硬件约束展示区 (`#constraints-toolbar` + `#constraints-grid`)**:
     - 工具栏支持按状态 (`全部 / FAIL / WARN / PASS`) 实时过滤, `C1..C7` 状态着色快捷跳转 Pills, 以及 **三档视图密度切换 (`详细大卡 view-expanded` / `全宽深读 view-wide` / `紧凑总览 view-compact`)**.
     - 每张 `.constraint-card` 采用 **5 段宽敞信息架构**: 顶栏状态徽章与 `放大检视` 按钮, 无折行 2 列核心实测/上限指标卡 (`.constraint-metrics-2col`, C1 以生效上限 $\min(M_{\mathrm{budget}}, 0.85 V_{\mathrm{VRAM}})$ 驱动主仪表/利用率/余量与 `formula_live_latex`, 杜绝 FAIL 卡片出现正余量, 并分列预算与 `85%` 策略两条线) + **10px 校准裕量进度条** (`.constraint-gauge`, 在 `80%` 处标注 `100%` 物理墙刻度并显示方向标签 `越高越优` / `越低越安全`), 物理控制方程条 (`formula`), 硬件微架构根因 (`bottleneck_cause`) + `hw_context` 参数芯片, 以及可执行架构缓解建议 (`hw_mitigation`) + `ref_doc` 文档出处与上下文 Tab 跳转链接. C7 支持满行跨越 (`span-full`).
     - **约束放大检视模态框 (`#constraint-detail-modal`)**: 点击任意卡片"放大检视"或紧凑卡即可打开 `860px` 宽精读视窗 (C1 同步列出预算线与 `85%` 策略线双余量), 支持 `#btn-modal-prev` / `#btn-modal-next` 与键盘左右方向键在 `C1 <-> C7` 间步进, 并附带基于 `state.lastHwMatrix` 实时渲染的 **6 款代表性 GPU 横向对比微表** (点击任意 GPU 行即可切换当前硬件).
   - 底部并列展示 **片上 SMEM/RF 预算分解图 (`#chart-walls-smem`)** 与 **MMA Tile 零填充矩阵 + 4 KiB SSD 页对齐轨道图 (`#chart-tile-ssd`, 严格解耦 SSD 卸载开关与 C1 HBM 容量适配: 超限时红标 `HBM 超限 (需 CP 或 SSD 卸载)` / `SSD ON | HBM 超限`, 仅 C1 通过时绿标 `HBM 可全驻留`; 并行态下消费引擎统一活跃每卡 `active_pcie_step_mb_per_gpu` / `DMA` / `Fetch` 遥测并标注 `/卡`, 与侧边栏, KPI, Tab 4 与 C7 100% 同源)**.
2. **视图 2: Roofline 与硬件包络 (`#tab-roofline`)**:
   - 真对数坐标 (Log-Log) **多芯片 Roofline 图 (`#chart-roofline`)**, 同时叠加当前芯片前/反向包络曲线, 4-6 款参考芯片包络, SFU 软顶红线以及 `Fwd Decode Main`, `Fwd Decode Indexer`, `Fwd Prefill Main`, `Train Bwd` 四个实时工作点与悬浮详情.
   - **多硬件微架构包络边界前沿图 (`#envelope-frontier-card`, `#chart-hw-envelope`)**: 支持通过 `#envelope-mode-pills` 在三种物理包络视图间一键切换:
     - `dual` (**SFU + 片上存储双包络**): 横轴扫描维度和 $(d_k + d_v) \in [64, 1280]$ (当 2-CTA 上限 `> 1280` 如 Rubin `1,451` 时动态扩展至 `1536`), 同时绘制 SFU 可达 TFLOPS 前沿与 Bwd SMEM/TMEM 上限硬墙, 标注当前架构与典型架构地标 (含 `GQA`, `MLA-Tr`, `MSA2`, `Pow2`, `V4 CSA/HCA`, `MLA-Abs`).
     - `multi_gpu` (**多芯片包络前沿对比**): 横向叠加 `Vera Rubin / Rubin (FP4 2-CTA) / GB300 / B300 (FP8 & FP4) / GB200 / B200 / H800 / MI355X / 950DT / RTX PRO 6000` 的 SFU 与片上内存包络曲线.
     - `polytope_2d` (**2D `(d_k, d_v)` 可行多胞体**): 在 `(d_k, d_v)` 平面直接绘出 SFU 最小维度和半平面 + Bwd SMEM/RF/TMEM (含 1-CTA / 2-CTA 与 Shared-KV / Sep-KV) 线性约束围成的可行多边形区域, 直观揭示 Hopper/Blackwell FP8 Separate-KV **定理 2.1 空集** vs Shared-KV / Blackwell `2-CTA` 与 Rubin `328K SMEM` 破墙扩域解锁; 右侧 `(G, B, Tile)` 边界卡在 `TP*CP > 1` 时以**当前并行布局每卡容量上限与联合零停顿上限 (`b_max_usable_active` / `b_max_joint_zero_stall_active`)** 为主显示, 并显式单列 `单卡 1x1 基线`, 同时依据规范 `lookahead_state` 明确区分 **`预取 N/A (无后续层)`** (`L <= m`) 与 **`预取 N/A (同步)`** (`m = 0`).
   - **跨卡硬件包络边界对比表 (`#hw-envelope-table-card`, `#hw-envelope-table`)**: 默认展示 **8 款代表芯片** (`Vera Rubin / GB300 / B300 / GB200 / MI355X / H800 / Ascend 950DT / RTX PRO 6000`, 并始终包含当前选中硬件), 支持点击 `#btn-envelope-toggle-all` 展开全部 23 款芯片, 逐卡列示 `FA-gen`, `SRAM/TMEM/2-CTA`, `(d_k+d_v)*`, Bwd 最大维度和与 2D 可行域面积, 点击行即可切换当前目标硬件.
   - 完整前向物理指标拆解表 (`#fwd-metrics-table`), 逐行对照单步 Decode 与全序列 Prefill 的主干/索引器 FLOPs, 字节流量, 精确/渐近 AI, MMA/SFU 利用率与延迟 (在部分 `decode_stages` 拓扑下按活跃阶段动态统计并标注未执行阶段为 `未评估`).
3. **视图 3: 训练反向 Bwd 算子分析 (`#tab-backward`)**:
   - 6 张反向专属 KPI 卡 (`#bwd-kpi-row`): 反向 FLOPs 与 Bwd/Fwd 比, 活跃 Bwd AI 与胜出遍历模式, $G^*$ 与 $(G/B_k)^*$ 交叉裕量, Shared-KV 原子写节省与 Sink Block 0 削减倍率, $O_{\mathrm{buf}}$ 显存峰值, SMEM/RF 余量与 Fake Accumulator 判定 (附加 `FA-gen` / `TMEM` / `2-CTA` 动态容量提示).
   - **Fwd+Bwd 训练并行桥接条 (`#bwd-parallel-bridge`)**: 紧随 KPI 栏呈现当前活跃/参考训练并行配置 (`TP x CP`, 协议, 暴露通信占比, $R_{\mathrm{hide,bwd}}$, 缩放效率与域溢出状态), 点击 `data-jump-par-lens="training"` 一键直达 Tab 5 训练并行工作台.
   - 双联可视化 (`#chart-bwd-crossover`): 左图扫描 $G \in [4, 256]$ 呈现前/反向 Q-Outer vs KV-Outer 交叉点; 右图对比 Q-Outer, KV-Outer 与 Shared-KV vs Separate-KV 的 FP32 原子写与总 IO 分解.
   - Tile 与遍历模式矩阵表 (`#bwd-detail-table`): 同步对比 `(Br, Bc)` DB, `(64, 32)` DB/SB, `2-CTA` 联合池 (`Blackwell 456K/512K` / `Rubin 656K/576K`, 适用卡自动展示), Q-Outer vs KV-Outer, Shared-KV vs Sep-KV, Sparse KL 反向冗余与 VO-RoPE 数值误差.
4. **视图 4: 稀疏索引器与 4K-2M 扩展性 (`#tab-scaling`)**:
   - 对数上下文扫描图 (`#chart-scaling`), 沿 `4K -> 2M` (8 个校准节点) 追踪主干/索引器 Prefill FLOPs 占比, Decode 串行 vs 前瞻延迟及 KV / $O_{\mathrm{buf}}$ 显存演进; 当开启 `MFlashKV SSD 卸载` 时同步绘出 **逻辑总 KV (虚线) vs HBM 常驻 KV (实线) 双曲线与节省阴影带**, 当开启 `SWA` 时标注 **`N = W` 垂直虚线与 `SWA O(W)` 平台徽章**, 当 `TP*CP > 1` 时明确将扫描折线标注为 **`单卡 1x1 KV 基准`** 并叠加当前 `TPxCP` 活跃每卡 KV 菱形点与胶囊标注 (`当前 CP8 每卡 ... GiB`), 杜绝将未切分单卡数误读为每卡值.
   - 7 张微架构诊断卡片 (`#indexer-diagnostics`): 32-bit Packed TopK 分口径边界 (仅对活跃域生效, `indexer_enabled = false` 呈中性关闭态, Full-only 拓扑标注 `HSI Reindex: 不适用`), 索引器 FLOP 守恒与带宽占比 (按活跃 `decode_stages` 动态汇总并将未执行阶段标为 `未评估`), 四态前瞻隐藏裕量 (含 NVMe+DMA 延迟; `no_lookahead_layers` 呈信息态 `无后续前瞻层 (L<=m)` 绝不误报溢出; CSA2 完整栈下清晰分列串行全栈, 仅解码器与前瞻后增量+隐藏量), HSI 有界池与跨层复用, VO-RoPE vs 无旋转值误差对比, TP vs CP 分布式显存扩展性, 以及 **MFlashKV 显存驻留与 SSD 卸载拆解卡** (解耦卸载开关与 HBM 适配, 并行布局下同步展示统一每卡 PCIe/DMA/Fetch 与非均匀 TP 峰值 Rank 来源).
5. **视图 5: 并行与通信 3-Lens 工作台 (`#tab-parallel`)**:
   - **3-Lens 视角切换栏 (`#par-lens-bar`) 与 6 大通信墙汇总胶囊 (`#par-comm-wall-summary`)**: 支持在 **Lens 1 推理并行 (`inference`)**, **Lens 2 训练并行 (`training`)** 与 **Lens 3 PD 分离与 6 大通信约束墙 (`pd_comm`)** 间无缝切换, 并同步联动共享 `#chart-parallel-scaling` 图表模式与顶部 `6 大通信墙: X PASS / Y WARN / Z FAIL` + 活跃互联徽章 (`Scale-Up` / `Scale-Out RDMA` / `PCIe-Only`).
   - **Lens 1 — 推理并行 (`#par-lens-inference`)**: 包含同步控制条 (`#parallel-control-bar`: `TP/CP`, `Ring/Split-KV / MagiSparse / Ulysses / USP`, 互联模式, `#btn-dp-attn-toggle` 与 5 项快捷场景), 诊断横幅 (`#parallel-verdict-banner`, 含层表失败阻断, `存储 C7 FAIL` 警告与全不可行 `min_pure_cp_needed`), Scale-Up vs PCIe-Only 并排对照卡 (`#parallel-compare-grid`), 以及支持 `DP-Attention` 与唯一 `data-candidate-id` 对齐的可点击策略矩阵表 (`#parallel-strategy-table`).
   - **Lens 2 — 训练并行 (`#par-lens-training`)**: 提供 `#train-parallel-bar` (`TP 1..8`, `CP 1..64`, `ZigZag Ring / Ring / Ulysses / USP / MagiSparse / TopK-Union` 与 `#btn-train-sp-toggle`), 域溢出诊断横幅 (`#train-verdict-banner`), **三联互联对照卡 (`#train-fabric-grid`: Scale-Up 域内 / Scale-Out 跨机 RDMA / PCIe-Only)** 与可点击训练策略可行性矩阵 (`#train-strategy-table`, 覆盖 9 种策略的域内/跨机净加速, 通信占比, $R_{\mathrm{hide,fwd}} / R_{\mathrm{hide,bwd}}$ 与缩放效率).
   - **Lens 3 — PD 分离与 6 大通信约束墙 (`#par-lens-pd-comm`)**: 顶部 `#pd-disagg-panel` 呈现单请求全量 KV 迁移量, Scale-Up / Scale-Out RDMA (`400G/800G`) / PCIe 传输耗时, 逐层流水暴露 TTFT, **MFlashKV 尾块热启动 (`<= 512 MiB`)**, **MSA2 App. A Eq. 28 Prefix-Cache 读带宽定律 (`h=50%/80%/90%` 与 `h_max(RDMA)`)**, `DP-Attention / AFD EP16` 协同摘要与 `#btn-pd-disagg-toggle`; 下方 `#comm-constraints-grid` 完整展示 **6 张通信约束墙大卡 (`CC1..CC6`)**, 每张卡内置 KaTeX 离线渲染的符号方程与实时数值代入公式.
   - **共享 4-模式交互式 SVG 图表 (`#chart-parallel-scaling`, `#parallel-chart-mode`)**: 支持 `decode` (Decode 延迟与盈亏平衡), `prefill` (Prefill 掩盖与加速), `train_bwd` (训练 Fwd+Bwd 三层互联堆叠条与 `4K -> 2M` 净加速曲线) 与 `pd_disagg` (单请求 PD KV 跨互联对比条, 流水暴露胶囊与 `4K -> 2M` RDMA/SU/TTFT 占比缩放曲线) 四种视图.
6. **视图 6: 多卡硬件矩阵与 A/B 对比 (`#tab-matrix`)**:
   - **23 款 GPU/NPU 同构横向体检矩阵 (`#hw-matrix-table`)**: 在不修改任何模型参数下, 支持按象限 (`全部 / Flagship / Q1 / Q2 / Q3`) 筛选并一眼对比同一架构在 23 款芯片上的 `FA-gen / TMEM / 2-CTA / Scale-Up` 微标签 (`.hw-micro-tags`), 有效精度, **活跃布局 Decode AI / 瓶颈与 Decode 延迟 (`active_decode_lookahead_ms`, 并行态下附注 `单卡` 基线, 如 `MSA2 CP=8 @ H800`: `729.8 us` vs 单卡 `29.7 us`)**, 反向 SMEM 状态, 与 `pass_count/7` 严格同口径的**活跃 `TPxCP` 每卡 KV / $B_{\max}$** 与约束通过数; **点击任意硬件行可立即切换为当前目标卡**.
   - **方案 A vs 方案 B 并排对比 (`#ab-compare-container`)**: 冻结快照 A 后, 头部明示 `B / N_q / TP / CP`, 实时渲染**活跃 `TPxCP` 布局下 Decode 串行/前瞻延迟 (`29.7 us -> 729.8 us`) 与 Prefill 端到端耗时 (`51.54 s -> 6.44 s`)**, 整批与单请求 Prefill FLOPs, 综合/内层 Bwd AI 及活跃每卡 KV / $B_{\max}$ (并行态均附注 `单卡基线`) 的 `B/A` 倍率变化与红绿 Delta 标记.

---

## 5. 核心数学与硬件物理模型全解

本节概述 `js/engine.js` 采用的确定性解析物理模型与默认假设; 文中明确区分**论文实测基准 (Measured Paper Benchmarks)**, **第一性原理解析方程 (Analytical Physics Equations)** 与**工程情景假设 (Scenario / Policy Assumptions)**, 所有预测时延与吞吐均为给定假设下的条件解析估算.

### 5.1 前向 Fwd 模型 (Prefill & Decode)

#### (1) 精度字节与硬件自动回退

数据格式每元素存储字节数 $b(\mathrm{prec})$ 定义为:

$$b(\mathrm{FP32}) = 4.0\text{ B}, \quad b(\mathrm{BF16/FP16}) = 2.0\text{ B}, \quad b(\mathrm{FP8}) = 1.0\text{ B}, \quad b(\mathrm{FP4s}) = 0.5625\text{ B}, \quad b(\mathrm{MXFP4}) = 0.53125\text{ B}$$

其中 `FP4s` 对应每 16 通道 1 字节 `E4M3` 缩放 (`0.5 + 1/16`), `MXFP4` 对应每 32 通道 1 字节 `E8M0` 缩放 (`0.5 + 1/32`, `d=128` 精确 `68 B/entry`, 用于 `V4 CSA` 与 `CSA2` 索引器). 当目标芯片缺乏原生 FP4 或 FP8 Tensor Core 时, 引擎按 `FP4/MXFP4 -> FP8 -> BF16` 自动回退有效计算峰值 $P_{\mathrm{peak}}$ 与硬件平衡比 $R_{\mathrm{HW}}$; 若请求 `FP8` KV 缓存但芯片无原生 FP8 (如 Ascend 910B2 / A10), 有效解码 KV 读精度同步回退至 `BF16`, 而显式 `FP4s` / `MXFP4` 保留块量化带宽读并触发软件反量化提示 (`needs_sw_dequant_fp4`). 对存在混合精度物理附加字节的架构 (`DSA` `+80 B -> 656 B` 主 + `+4 B -> 132 B` 索引; `V4 CSA/HCA` `+72 B -> 584 B`), 引擎自动在物理记录层叠加 `kv_record_extra_bytes` / `idx_record_extra_bytes`.

#### (2) Decode 算力, 访存与渐近算术强度

设活跃参与注意力的历史 token 预算为 $T = \min(N, k B_k)$ (稠密时 $T = N$), 头共享比 $G = H_q / H_{kv}$, 共享 KV 单 token 存储维度 $d_{\mathrm{kv\_store}} = d_k$ (独立 KV 为 $d_k + d_v$). 单层单请求 $N_q$ 步解码的总 FLOPs 与 HBM 读写字节为:

$$\mathrm{FLOPs}_{\mathrm{dec}} = 2 H_q N_q T (d_k + d_v)$$

$$\mathrm{Bytes}_{\mathrm{dec}} = \frac{H_{kv} N_q T d_{\mathrm{kv\_store}} b_{kv}}{\rho_{\mathrm{reuse}}(N_q)} + H_q N_q d_k b_q + H_q N_q d_v b_o$$

其中 $\rho_{\mathrm{reuse}}(N_q)$ 为多 token 投机解码的跨查询 KV 块复用因子 (并对独立记录并集施加上限 $\le N$ 防止短序列溢出): 稠密注意力下 $\rho_{\mathrm{reuse}} = N_q$; 块稀疏注意力下按 MFlashKV 特定实测折叠率分段线性假设 ($N_q = 1 \to 1.0$, $N_q = 4 \to 2.20$ 插值, $N_q = 8 \to 3.38$). 精确算术强度为 $I_{\mathrm{dec}} = \mathrm{FLOPs}_{\mathrm{dec}} / \mathrm{Bytes}_{\mathrm{dec}}$. 仅当 $T \gg 1$ 忽略 $Q, O$ 固定读写时 (注意: 稀疏且 $T$ 固定时单纯增大 $N$ 并不会消除 $Q, O$ 项), 得到**独立 KV** 与 **Shared-KV** 的闭式渐近算术强度:

$$I_{\mathrm{dec},\infty}^{\mathrm{sep}} = \frac{2 G \cdot \rho_{\mathrm{reuse}}}{b_{kv}}, \qquad I_{\mathrm{dec},\infty}^{\mathrm{shared}} = \frac{2 G \cdot \rho_{\mathrm{reuse}}}{b_{kv}} \left(1 + \frac{d_v}{d_k}\right)$$

可见 Shared-KV 天然带来 $(1 + d_v / d_k)$ 倍几何杠杆 (例如 MSA2 $(256, 192)$ 获得 `1.75x`, FP8 下 $I_{\mathrm{dec},\infty} = 2 \times 128 \times 1.75 = \mathbf{448.0\text{ FLOPs/B}}$, 精确 AI `387.46 FLOPs/B`; `DeepSeek-V4.1-Flash` CSA2 $H_q=64, 512/512$, 按 40 层 `layer_topology` 加权精确 AI 为 `263.20 FLOPs/B`, 渐近 `455.11 FLOPs/B`). 对滑窗混合 SWA 与序列压缩 (`C_kv > 1` + `local_swa_window`) 架构, 引擎分别对 SWA 层与 Full 层或全局压缩条目 (`N / C_kv`) 与局部窗口单独核算再按层加权.

#### (3) 三重物理墙组合 Roofline (MMA Tile + HBM 带宽 + SFU `exp`)

芯片在对应精度下的 Roofline 算术强度拐点 (Ridge Point) 为:

$$I^* = \frac{P_{\mathrm{peak}} \times 10^3}{B_{\mathrm{mem}}}\quad (\text{FLOPs/B})$$

Tensor Core 矩阵分块逐 KV 组独立行填充率 $\eta_{\mathrm{MMA}}$ (单卡与并行 `1x1` 共用 `allocateHeadPlacement` + `computeRankMmaUtil`; 当 $H_{kv} \mid H_q$ 时退化为 $N_q G / (M_{\mathrm{MMA}}\lceil N_q G / M_{\mathrm{MMA}}\rceil)$, 并行多 rank 延迟取 $\max_r \max(\mathrm{comp}_r, \mathrm{bw}_r, \mathrm{sfu}_r)$, 如 `H20 H_q=3 H_kv=1 TP=2 -> 0.7935 us`) 与 SFU 指数单元压力比 $\rho_{\mathrm{SFU}}$ 分别为:

$$\eta_{\mathrm{MMA}} = \frac{\sum_{j=1}^{H_{kv}} N_q q_j}{\sum_{j=1}^{H_{kv}} M_{\mathrm{MMA}} \left\lceil \frac{N_q q_j}{M_{\mathrm{MMA}}} \right\rceil}, \qquad \rho_{\mathrm{SFU}} = \frac{2 H_q N_q T (d_k + d_v)}{H_q N_q T} = 2(d_k + d_v)$$

$$\eta_{\mathrm{SFU}}^{\max} = \min\left(1,\; \frac{2(d_k + d_v)}{R_{\mathrm{HW}}}\right)$$

由此得到三墙组合可达算力与单层解码主分支耗时下界:

$$P_{\mathrm{att}} = \min\left(\eta_{\mathrm{MMA}} P_{\mathrm{peak}},\; I_{\mathrm{dec}} \cdot \frac{B_{\mathrm{mem}}}{10^3},\; \eta_{\mathrm{SFU}}^{\max} P_{\mathrm{peak}}\right)$$

$$t_{\mathrm{main,layer}} = \max\left(\frac{B \cdot \mathrm{FLOPs}_{\mathrm{dec}}}{\eta_{\mathrm{MMA}} P_{\mathrm{peak}}},\; \frac{B \cdot \mathrm{Bytes}_{\mathrm{dec}}}{B_{\mathrm{mem}}},\; \frac{B \cdot \mathrm{FLOPs}_{\mathrm{dec}}}{\eta_{\mathrm{SFU}}^{\max} P_{\mathrm{peak}}}\right)$$

- 在 Ascend 950DT (`FP8 = 1,000 TF, M_MMA = 128`) 上, MSA v1 ($G=16$) 受制于 $\eta_{\mathrm{MMA}} = 16/128 = 12.5\%$ 仅可达 `125.0 TFLOPS`, 而 MSA2 ($G=128$) 达满血 `1,000.0 TFLOPS`, 模型主核理论吞吐比精确为 **`8.00x`** (若换算主核墙钟时间, 叠加 MSA2 `3.50x` 工作量密度后条件时间加速为 `8.00 / 3.50 = 2.29x`, 且不含索引器/通信/MoE).
- 在 B200 FP8 ($R_{\mathrm{HW}} = 1,024\text{ FLOPs/exp}$) 上, 传统 $(128, 128)$ 的 $\rho_{\mathrm{SFU}} = 512$ 被 SFU 锁死在 `50.0%` 算力天花板, 而 MSA2 $(256, 192)$ 的 $\rho_{\mathrm{SFU}} = 896$ 将天花板抬升至 **`87.5%`**, MLA 吸收态 $(576, 512)$ 达 `2,176` 彻底免疫 SFU 墙.

#### (4) Prefill 算力, 三墙 Roofline 时延与渐近天花板

引擎按**精确离散可见边数 $E$** (与训练反向共享同一可见边计算图, 含因果三角 $N(N+1)/2$, 居中对称滑窗, 强制当前块 Top-$k$ 与完整压缩组) 核算整批 ($B$) 及单请求工作量; 对具备 `layer_topology` 的分层架构 (如 CSA2 20E 编码器) 逐层组汇总. 忽略低阶边界项时的解析形式为:

$$\mathrm{FLOPs}_{\mathrm{pre}}^{\mathrm{dense}} = 2 B L H_q (d_k + d_v) E_{\mathrm{dense}}, \qquad \mathrm{FLOPs}_{\mathrm{pre}}^{\mathrm{main}} = 2 B L_{\mathrm{pre}} H_q (d_k + d_v) E_{\mathrm{main}}, \qquad \mathrm{FLOPs}_{\mathrm{pre}}^{\mathrm{idx}} = 2 B L_{\mathrm{idx,pre}} H_I d_I E_{\mathrm{idx}}$$

理论总加速比与当 $N \to \infty$ 时的渐近加速比上限分别为:

$$S_{\mathrm{pre}} = \frac{\mathrm{FLOPs}_{\mathrm{pre}}^{\mathrm{dense}}}{\mathrm{FLOPs}_{\mathrm{pre}}^{\mathrm{main}} + \mathrm{FLOPs}_{\mathrm{pre}}^{\mathrm{idx}}}, \qquad S_{\mathrm{pre},\infty} = \frac{L}{L_{\mathrm{idx,pre}}} \cdot \frac{C_{\mathrm{idx}} H_q (d_k + d_v)}{H_I d_I}$$

代入 MSA v1 ($C_{\mathrm{idx}}=1$) 得 $S_{\mathrm{pre},\infty} = \mathbf{32.0\times}$ (`1M` 下精确离散边实得 `28.55x`, 索引器占比 `89.20%`, `25.87 PF`); 代入 MSA2 ($C_{\mathrm{idx}}=4$) 得 $S_{\mathrm{pre},\infty} = \mathbf{112.0\times}$ (`1M` 下实得 `78.02x`, 索引器占比 `69.66%`, `54.95 PF`); 代入 CSA2 20E 编码器 (`3` 次 `C=2` 全扫描, `H_I=32`) 相对 40L 稠密基线实得 `344.23x` (`8.373 PF`, 索引器占比 `80.68%`, 渐近上限 `426.67x`; 关闭稀疏时非稀疏 `layer_topology` 仅对全局层 $\sum_{g \in \mathrm{pre},\,\mathrm{global}} L_g / C_{\mathrm{kv},g}$ 求和, 渐近上限为 `40/9 = 4.44x`). 时延同时输出**纯峰值算力下界** (`t_comp_lower_ms`) 与**逐层组可加三墙 Roofline 估算** (`t_total_eff_ms`, $\sum_g L_g \max(\mathrm{comp}_g, \mathrm{sfu}_g, \mathrm{bw}_g)$, 与并行 `1x1` 锁步一致, 例如 `swa_hybrid N=65536 sparse` 为 `794.736 ms` 且 `17L + 51L === 68L` 严格可加; 计入主干 HBM 带宽/SFU 截断, 仅对活跃稀疏全局层计费的 KV-Outer 两阶段 `O_buf` + LSE 写回/重读流量 -- 纯 SWA `L_full = 0` 为 `0` 且 `swa_enabled = true` 忽略 `ced_prefill_ratio` 保持 $L_{\mathrm{pre}} = L$, 压缩-K 场景按全部 $N$ 个 Query 精确计块配对如 `v4_csa N=16384 B_k=8 k=128` 为 `1,836,672` 对 / `483.35 GB/L` / `8,801.36 ms`, CSA2 局部 FP8+scale SWA `528 B` 按 $B_r=128$ 稠密滑窗分块摊销并导出未摊销对照 `t_main_bw_unamort_local_ms`, 稠密全局叠加独立 `local_swa_window > 0` 残差流, 非拓扑同质 Prefill 索引器按 `prefill_idx_role = 'full_scan_pool_build'` 全量建池, 空可见集如 `v4_hca N=64, local_swa_window=0` 安全归零并置 `empty_visible_set = true`, `speedup_vs_dense_flops = null`, 以及按 `indexer.role_prec` 独立解析的索引器峰值; 例如 H800 1M MSA2 纯算力下界 `27.77 s` vs 三墙 Roofline `51.54 s`, CSA2 1M 为 `4.231 s` vs **`8.276 s`**, MSA v1 为 `34.13 s` BF16 `O_buf`).

---

### 5.2 训练反向 Bwd 模型 (核心亮点)

#### (1) FlashAttention 反向精确算力与 `3.60x` vs `3.50x` 定量揭秘

标准 FlashAttention 反向传播在片上重算注意力权重矩阵 $\boldsymbol{P}$ ($Q K^\top$) 以避免 $O(N^2)$ 矩阵落盘, 单个 Query-Key 对共包含 **5 次核心 GEMM**: 重算 $\boldsymbol{S}=\boldsymbol{Q}\boldsymbol{K}^\top$ (`2 d_k`), $d\boldsymbol{P} = d\boldsymbol{O}\boldsymbol{V}^\top$ (`2 d_v`), $d\boldsymbol{V} = \boldsymbol{P}^\top d\boldsymbol{O}$ (`2 d_v`), $d\boldsymbol{Q} = d\boldsymbol{S}\boldsymbol{K}$ (`2 d_k`), $d\boldsymbol{K} = d\boldsymbol{S}^\top \boldsymbol{Q}$ (`2 d_k`). 合并得单 token 单层精确反向算力:

$$\mathrm{FLOPs}_{\mathrm{bwd}} = 2 H_q T_{\mathrm{bwd}} (3 d_k + 2 d_v), \qquad \frac{\mathrm{FLOPs}_{\mathrm{bwd}}}{\mathrm{FLOPs}_{\mathrm{fwd}}} = \frac{3 d_k + 2 d_v}{d_k + d_v}$$

(若关闭重算, 系数退化为 $2 d_k + 2 d_v$, 反向/前向比恒为 `2.0x`.)

**为何 MSA2 相对 MSA v1 的反向算力密度是 `3.60x` 而非前向的 `3.50x`?**
- **前向算力密度比**: MSA2 ($H_q=128, d_k=256, d_v=192$) 与 MSA v1 ($H_q=64, d_k=128, d_v=128$) 之比为:
  $$\frac{128 \times (256 + 192)}{64 \times (128 + 128)} = \frac{57,344}{16,384} = \mathbf{3.50\times}$$
- **反向算力密度比**: 由于 MSA2 为非对称维度 ($d_k > d_v$), 其重算 $QK^\top$ 的额外 $2 d_k$ 权重更高, 反向/前向比从对称维度的 `2.500x` (`640/256`) 抬升至 `2.5714x` (`1152/448`), 于是:
  $$\frac{\mathrm{FLOPs}_{\mathrm{bwd}}^{\mathrm{MSA2}}}{\mathrm{FLOPs}_{\mathrm{bwd}}^{\mathrm{MSAv1}}} = \frac{128 \times (3 \times 256 + 2 \times 192)}{64 \times (3 \times 128 + 2 \times 128)} = \frac{128 \times 1,152}{64 \times 640} = \frac{147,456}{40,960} = \mathbf{3.60\times}$$
  在 $T_{\mathrm{bwd}} = 2,048$ 下精确对应 `603.98 M` vs `167.77 M` FLOPs/tok/layer.

#### (2) 前向 $G^*$ 与反向无量纲临界点 $(G / B_k)^*$

- **前向 Q-Outer vs KV-Outer 临界头共享比 $G^*$ (解析启发参考 vs 实际字节择优)**: 对比单 Query 头的简式 Q-Outer HBM 字节 $b_1 d_k + b_1 d_v + d_{\mathrm{kv\_store}} b_1 T / G$ 与 KV-Outer HBM 字节 $k_{\mathrm{eff}}(b_1 d_k + 2 b_2 d_v) + b_1 d_v + d_{\mathrm{kv\_store}} b_1 / G$ ($b_1$ 为计算输入精度字节, $b_2$ 为 $O_{\mathrm{buf}}$ 累加精度字节), 令二者相等导出解析参考临界点 $G^*$:

$$G^* = \frac{d_{\mathrm{kv\_store}} b_1 (T - 1)}{k_{\mathrm{eff}}(b_1 d_k + 2 b_2 d_v) - b_1 d_k}$$

  在 MSA v1 ($T=2,048, k=16, d_k=d_v=128$, 独立 KV) 下: BF16 对应 $G^* = \mathbf{87.11}$, FP8 + BF16 `O_buf` 对应 $\mathbf{51.82}$, FP8 + FP32 `O_buf` 对应 $\mathbf{28.63}$. 由于完整两阶段 KV-Outer 还需计入部分输出与 LSE 写回/重读流量, `auto` 自动遍历在保留 `g_star_fwd` 解析参考的同时直接比较同模型下 Q-Outer 与 KV-Outer 的实际预测前向总字节 (如 `msa_v1, H_q=87, H_kv=1` 自动选出更快的 `Q-Outer`: `13,598.80 ms` vs `14,237.35 ms`; `MSA v1` 默认 $G=16$ 仍选 KV-Outer, `MSA2` $G=128$ 选 Q-Outer).

- **反向 Q-Outer vs KV-Outer 内层 HBM IO 与无量纲临界点 $(G / B_k)^*$**:
  - **稀疏模式 (`sparse_enabled = true`)** 下每个查询独立选块 ($q_{\mathrm{amort}} = 1, k_{\mathrm{amort}} = B_k$):
    - **Q-Outer 内层 IO**: 每次内循环读取 $K, V$ ($b_{\mathrm{bwd}}$) 并对全局 FP32 梯度执行 `atomicAdd` (`8 B = 4 B 读 + 4 B 写`):
      $$\mathrm{IO}_{\mathrm{Q,inner}} = H_{kv} T_{\mathrm{bwd}} d_{\mathrm{kv\_store}} (b_{\mathrm{bwd}} + 8)$$
    - **KV-Outer 内层 IO**: 外循环遍历块大小为 $B_k$ 的 KV 块, 内层按块摊薄读取 $Q, dO$ 并对全局 FP32 $dQ$ 执行 `atomicAdd` (`8 B`):
      $$\mathrm{IO}_{\mathrm{KV,inner}} = \frac{H_q T_{\mathrm{bwd}}}{B_k} \big((d_k + d_v) b_{\mathrm{bwd}} + 8 d_k\big)$$
  - **稠密模式 (`sparse_enabled = false`) 与异构混合层组分块摊销**: 稠密全注意力及 `swa_hybrid` / `layer_topology` / 残差 `local_swa_window` 中的稠密局部 SWA 层均独立采用 FlashAttention-2/3 片上分块摊薄 ($q_{\mathrm{amort}} = B_r$, $k_{\mathrm{amort}} = B_c$), 稀疏全局层独立采用 $q_{\mathrm{amort}} = 1$, 并按逐层组 Roofline 求和 $t_{\mathrm{bwd,main}} = \sum_g L_g \max(\mathrm{comp}_g, \mathrm{sfu}_g, \mathrm{bw}_g)$ (消除全局退化剥夺 SWA 层分块复用的假象: 如 `swa_hybrid N=65536 sparse Q-Outer` 为 `2.991 MiB/tok/L`, `4,588.0 ms` 且 `17L + 51L === 68L` 严格可加; 纯稠密 `MHA-64 = 64.0`, `GQA-8 = 511.7`, `MLA V3 = 66.6 FLOPs/B`).
  - 在标准 BF16 训练 ($b_{\mathrm{bwd}} = 2\text{ B}$) 下, 令 $\mathrm{IO}_{\mathrm{Q,inner}} = \mathrm{IO}_{\mathrm{KV,inner}}$, 导出决定稀疏反向遍历胜负的无量纲相变临界点:

$$\left(\frac{G}{B_k}\right)^*_{\mathrm{shared}} = \frac{5 d_k}{5 d_k + d_v}, \qquad \left(\frac{G}{B_k}\right)^*_{\mathrm{sep}} = \frac{5(d_k + d_v)}{5 d_k + d_v}$$

  代入 MSA2 维度 $(256, 192)$: Shared-KV 临界值为 **`0.8696`**, 独立 KV 临界值为 **`1.5217`**.
  - MSA v1 ($G/B_k = 16/128 = 0.125 \ll 1.667$) 只能选择 **KV-Outer** (按精确块配对数 $S = kN - B_k k(k-1)/2$ 核算得 `AI_inner = 103.36`, `IO = 1.5025 MiB/tok/L`, 远高于 Q-Outer `8.00`).
  - MSA2 ($G/B_k = 128/16 = \mathbf{8.0} \gg 0.8696$) 由 **Q-Outer** 压倒性胜出 (`AI_inner = 115.20` vs KV-Outer 仅 `12.48`, 总反向 IO 削减 **`8.93x`**, 仅 `5.15 MiB/tok/L`; 切换至 FP8 反向时引擎同步按实际 $b_{\mathrm{bwd}}$ 更新精确阈值).

#### (3) Shared-KV 片上合并削减 `42.86%` 全局 FP32 原子写

在 Q-Outer 反向中, 独立 KV 需向 $d\boldsymbol{K}$ 与 $d\boldsymbol{V}$ 两块独立缓冲分别发射 FP32 `atomicAdd`; 而 Shared-KV 因 $\boldsymbol{v}_j = \boldsymbol{c}_j^N$ 与 $\boldsymbol{k}_j$ 共享后 $d_v$ 维, 可在 SM 寄存器内先完成 $d\boldsymbol{k}_j^N + d\boldsymbol{v}_j$ 片上累加, 仅向单一共享梯度张量 $d\boldsymbol{C}$ 发射一次全局原子加, 原子写流量节省比例为:

$$\Delta_{\mathrm{atomic}} = \frac{d_v}{d_k + d_v} \times 100\%$$

对 MSA2 $(256, 192)$, 精确削减 $192 / 448 = \mathbf{42.86\%}$ (反向内层 AI 从独立 KV 消融的 `65.83` 跃升至 `115.20`). 叠加 4-FP32 向量化累加 (`Fake Accumulator`, 系数 `4x`), 对全序列最热的 Attention Sink 块 `Block 0` (FP32 体积仅 $16 \times 256 \times 4 = \mathbf{16\text{ KiB}}$ 稳居 L2), 理想标量原子指令发射次数削减 $(448/256) \times 4 = \mathbf{7.0\times}$ (注: 该倍率为 SM 侧理想标量原子指令数上界, 不等同于 HBM DRAM 突发事务或实测墙钟加速比).

#### (4) 中间部分输出缓冲 $O_{\mathrm{buf}}$ 显存墙

KV-Outer 前向遍历无法在单次遍历内归约完整 Softmax 分母, 必须分配中间部分输出缓冲:

$$M_{O_{\mathrm{buf}}} = k_{\mathrm{eff}} \cdot N_{\mathrm{eff}} \cdot H_q \cdot d_v \cdot b_2$$

- 未分块 ($N_{\mathrm{eff}} = N$) 下, MSA v1 在 1M 上下文需 `256 GiB` (BF16) / `512 GiB` (FP32), 彻底击穿单卡显存, 同时两阶段写回与重读流量直接计入 Prefill HBM 带宽时延 (`34.13 s` @ H800 BF16); 仅对活跃 `prefill_groups` 稀疏全局层计费与取峰值 (`partial_buf_active_gib` 驱动 C5, 并另列全栈参考 `partial_buf_full_stack_gib`, 如 `CSA2 KV-Outer` 活跃 `32.125 GiB` WARN vs 全栈 `64.25 GiB`; 纯 SWA `L_full = 0` 下活跃 `O_buf` 与部分输出流量均为 `0`), 且在压缩-K ($C_{\mathrm{kv}} > 1$) 下按全部 $N$ 个 Query 精确计块配对 (如 `v4_csa N=16384 B_k=8 k=128 KV-Outer` 为 `1,836,672` 对 / `483.35 GB/L` / `partial_buf = 257.0 GiB`, C5 `FAIL`);
- 引入外层查询分块 $N_c = 32,768$ 后压降至 `8.0 GiB`;
- Q-Outer 遍历 (MSA2) 直接在片上寄存器完成在线 Softmax 归约, $M_{O_{\mathrm{buf}}} = \mathbf{0\text{ GiB}}$ (当活跃前向为 Q-Outer 时, UI 与图表对 `o_buf_unchunked_gib` / `o_buf_chunked_gib` 显式标注 `[前向 KV-Outer 反事实]`).

#### (5) 片上双缓冲 SMEM / RF 占用与 `Fake Accumulator` 判定

设反向计算精度字节 $b = b_{\mathrm{bwd}}$, 缓冲倍率 $m_{\mathrm{buf}} = 2$ (双缓冲) 或 $1$ (单缓冲), $\boldsymbol{P}/d\boldsymbol{S}$ 复用系数 $c_p \in \{1\text{ (紧凑)}, 2\text{ (保守)}\}$, 寄存器暂存系数 $c_r \in \{2\text{ (紧凑)}, 4\text{ (保守)}\}$, 片上 SMEM, RF 及 Hopper TMA 归约缓冲占用分别为:

$$M_{\mathrm{SMEM}}^{\mathrm{bwd}} = \frac{B_r (d_k + d_v) b + m_{\mathrm{buf}} B_c d_{\mathrm{kv\_store}} b + c_p B_r B_c b}{1,024}\quad (\text{KiB})$$

$$M_{\mathrm{RF}}^{\mathrm{bwd}} = \frac{4 B_r d_k + 4 B_c d_{\mathrm{kv\_store}} + c_r B_r B_c}{1,024}\quad (\text{KiB}), \qquad M_{\mathrm{TMA}} = \frac{4 B_c d_{\mathrm{kv\_store}}}{1,024}\quad (\text{KiB})$$

- **溢出现象与余量判定**: 若紧凑 SMEM 或累加器存储超出芯片物理上限 (`328 KiB` Rubin / `228 KiB` Hopper-Blackwell / `100 KiB` 中低端卡, 累加器上限 $S_{\mathrm{acc}} = \max(\mathrm{RF}, \mathrm{TMEM})$ 为 `256 KiB` 或 Rubin `288 KiB` TMEM), 判定为 `SPILL`; 若保守值超限或余量 $M_{\mathrm{SMEM}}^{\mathrm{HW}} - M_{\mathrm{SMEM,cons}}^{\mathrm{bwd}} < 16\text{ KiB}$, 判定为 `WARN`; 否则 `PASS`. 对 `MLA V3` 活跃训练 SMEM 按实际非吸收训练维度 `(192, 128)` 核算 (`176 - 192 KiB`, `PASS`), 吸收态 `(576, 512)` 占用 (`432 - 448 KiB`, `SPILL`) 单独作为教学反事实 `smem_absorbed_counterfactual` 展示.
- **`Fake Accumulator` 触发判据**: 严格受硬件 TMA 能力门控 (`hw.has_tma === true`): 仅在具备 TMA 单元的硬件上片上不溢出 (`smem_status !== 'SPILL'`) 但保守剩余空间小于 TMA 归约缓冲需求 ($M_{\mathrm{SMEM}}^{\mathrm{HW}} - M_{\mathrm{SMEM,cons}}^{\mathrm{bwd}} < M_{\mathrm{TMA}}$) 时判定 `needs_fake_accumulator = true` (如 MSA2 `(256, 192) Shared-KV` 在 H800/B200 `(128, 64)` 双缓冲下占 **`192 - 208 KiB` SMEM / `224 KiB` RF**, 剩余 `20 KiB < 64 KiB` TMA 需求, 建议启用 4-FP32 Fake Accumulator 绕过 TMA 归约缓冲限制; 而在 `Ascend 950DT` 等 `has_tma = false` 芯片上无 TMA 归约开销, 不触发该警告). 在 `100 KiB` 低端卡上缩 Tile 至 `(64, 32)` 恰好占 **`92 KiB <= 100 KiB`**, 反观独立 KV (`240 / 116 KiB`) 与 `DSA V3.2` 稀疏吸收态 (`432 / 212 KiB`) 在 1-CTA 下均彻底溢出!

#### (6) 独立 Sparse KL 反向重算冗余与 VO-RoPE 条件误差放大模型

- **独立 Sparse KL 反向重算比例与非因果精确尾块边**: 当索引器以独立稀疏 KL 损失对齐主分支且需额外重算非局部稀疏支撑 $E_{\mathrm{KL}}$ 时, 因果与非因果均统一采用精确块边公式 (非因果含强制当前块且 $k < \lceil N/B_k \rceil$ 时总可见边为 $E_{\mathrm{main}} = q_{\mathrm{full}} B_k (k B_k) + r ((k-1)B_k + r)$, 其中 $q_{\mathrm{full}} = \lfloor N/B_k \rfloor, r = N \bmod B_k$, 驱动主 FLOPs, 保存态 $P$ 与 KL 统一核算, 如 `N=4096, B_k=192, k=1` 精确得 `778,240` 边 / `39.707 GiB` WARN, 扣除当前块后 $E_{\mathrm{KL}} = 0$ 严格归零), 相对主反向的算力比例为:
  $$\eta_{\mathrm{KL}} = \frac{d_k \cdot E_{\mathrm{KL}}}{\big((2 + r)\, d_k + 2 d_v\big) \cdot E_{\mathrm{main}}} \times 100\%, \qquad r = \mathbb{I}_{\mathrm{recompute\_p}}$$
  MSA2 下 `recompute_p = true` (`r = 1`) 精确为 **`22.13%`**, `recompute_p = false` (`r = 0`) 算力占比为 **`28.45%`**; 引擎按 KL 自身 $QK^\top$ 算力与 compute/SFU Roofline 独立核算 `t_bwd_kl_ms` (不受 `recompute_p = false` 保存态 $P$ 带宽停顿放大; 空可见集如 `v4_hca N=64, local_swa_window=0` 令 `t_bwd_main_ms = t_bwd_total_ms = 0` 并导出 `bwd_train.empty_visible_set = true`, 杜绝 `NaN`).
- **VO-RoPE 条件一阶离群通道误差放大模型**: 设单位舍入误差 $u_{\mathrm{BF16}} = 2^{-8}$, $u_{\mathrm{FP8}} = 2^{-4}$, 固定高斯标定常数 $\kappa = 1 / \sqrt{8 \ln 2} \approx 0.42466$, 离群通道幅值比 $\rho_{\mathrm{ch}}$. 在仅保留一阶量化误差且固定缩放因子的条件下, 无旋转值 (Rotary-Free) 与 VO-RoPE (全链路 / 融合版) 的条件相对误差模型为:

$$\varepsilon_{\mathrm{RF}} = \kappa u, \qquad \varepsilon_{\mathrm{VO\text{-}RoPE}}^{\mathrm{full}} = \kappa u \rho_{\mathrm{ch}}, \qquad \varepsilon_{\mathrm{VO\text{-}RoPE}}^{\mathrm{fused}} = \frac{\kappa u \rho_{\mathrm{ch}}}{\sqrt{2}}$$

  当 $\rho_{\mathrm{ch}} = 10^3$ 时, 该一阶模型给出无旋转值误差 `0.166%` (BF16) / `2.654%` (FP8), 而开启 VO-RoPE 放大至 `165.9%` (BF16) / `2,654%` (FP8) (实际量化网络精度还取决于分组缩放与旋转子空间设计); 引擎严格按 **`d_R > 0`** 门控 VO-RoPE 生效状态与 C5 告警 (当 $d_R = 0$ 时无旋转通道, 不触发 VO-RoPE 报错).

---

### 5.3 稀疏索引器, 存储层次与七重硬件满足度判据

#### (1) 稀疏索引器微架构模型

1. **4x 索引键压缩 FLOP 守恒律与独立 Key vs 共享前缀前提**: 有效索引键数 $N_{\mathrm{idx}} = \min(N, P_{\mathrm{HSI}})$ (仅用于 Reindex 层) 或 $N / C_{\mathrm{idx}}$ (全序列压缩扫描). 解码单层索引算力与访存为:
   $$\mathrm{FLOPs}_{\mathrm{idx,dec}} = 2 H_I N_q N_{\mathrm{idx}} d_I, \qquad \mathrm{Bytes}_{\mathrm{idx,dec}} = H_{Ik} N_{\mathrm{idx}} d_I b_{\mathrm{idx}} + 2 H_I N_q d_I + 2 N_q g_s \frac{N}{B_k} \mathbb{I}_{P_{\mathrm{HSI}}=0}$$
   当 MSA2 将 $H_I$ 从 `4` 扩至 `16` 并施加 $C_{\mathrm{idx}} = 4$ 压缩时, $H_I / C_{\mathrm{idx}} = 4$ 与 MSA v1 守恒 (MSA v1 按 $g_s = H_{kv} = 4$ 组独立写出 `64 KiB` 分数). 多请求批处理时, 引擎默认采用**独立 Key**口径 (每请求独立右操作数, MMA 行数 $N_q H_I$, H20 `B=8` 为 `470.67 us`), 同时另算**共享前缀 Key (Shared-K)** 理论下界 (`t_idx_layer_shared_k_ms`, 行数 $B N_q H_I$, H20 `B=8` `8 x 16 = 128` 填满 `M=128` 达 `64.39 us`, 综合吞吐 `7.31x`).
2. **`2^{16}` 32-bit 打包 TopK 活跃域分口径边界**: 引擎在 `indexer` 上明确分列三组位宽与达标状态: 深层 HSI 候选池 (`hsi_applicable` / `hsi_blocks_total` / `hsi_bits_needed` / `packed_32bit_hsi_ok`, 在无活跃 Reindex 层的 Full-only 拓扑下导出 `hsi_applicable = false`, `hsi_blocks_total = null`, `packed_32bit_hsi_ok = null` 且不阻断 C6, 如 Full-only 65,536 块 C6 `PASS`), 全量扫描 (`full_scan_blocks_total` / `full_scan_bits_needed` / `packed_32bit_full_ok`) 与全局 token 位置 (`pos_bits_needed` / `packed_32bit_pos_ok`), 综合 `packed_32bit_ok` 仅核验存在活跃调用的扫描域 (且 `indexer_enabled = false` 时停用 HSI 池截断与打包检查). 仅当启用 `packed_32bit_topk` 且所有活跃扫描范围块数 $\le 65,536 = 2^{16}$ 时允许单字 32-bit 打包 TopK: MSA2 ($B_k=16$) 在 `1M` 下恰好 `65,536` 通过 (`2M` 达 `131,072` 溢出); `DSA` (`1M` -> `1,048,576`, `20-bit`) 与 `V4 CSA` (`1M` -> `262,144`, `18-bit`) 需全宽 ID 或分段映射; CSA2 默认 1M 下 `packed_32bit_hsi_ok = true` (`2,048` 块, `11-bit`), `packed_32bit_full_ok = false` (`131,072` 块, `17-bit`), `pos_bits_needed = 20`, 故综合 `packed_32bit_ok = false` (开启 `packed_32bit_topk = true` 立即触发 C6 `FAIL`), 并对 CP TopK 归并载荷分别核算 Reindex (`4,096 B`) 与 Full-scan HSI (`16,384 B`).
3. **统一四态前瞻隐藏时间线与并行活跃联合上限**: 单卡 `t_lookahead_crit_ms` 与并行 `parActive.lookahead` 共用同一逐层时间线 (`TP=1, CP=1` 严格相等), 并统一导出规范四态枚举 `lookahead_state` (`'sync_disabled' | 'no_lookahead_layers' | 'hidden' | 'spill'`) 与 `lookahead_applicable = (m > 0 && L_look > 0)`: 仅在 `'spill'` 时触发 C6/C7 前瞻溢出警告; 当 $m \le 0$ (`sync_disabled`) 或 $L \le m$ (`no_lookahead_layers`, 如 `msa2 N=65536, L=1, m=2` 无后续层可预取) 时, 单卡与并行零停顿并发上限均返回 `null` 且不误报溢出. 多卡 (`TP*CP > 1`) 时 `indexer.lookahead_*`, C6, C7 与 `hw_envelope.operating_bounds` 统一读取活跃并行前瞻对象 (`lookahead_active`, `bounds_scope = 'parallel_active' | 'single_gpu'`), 求解活跃布局的 `b_max_usable_active` / `b_max_prefetch_zero_stall_active` / `b_max_joint_zero_stall_active` (例如 H800 `MSA2 CP=8` 在 `64K, m=1, W=85 us` 下活跃每卡容量/联合零停顿上限为 **`208 / 0`** vs 单卡 `*_single` 基线 `26 / 4`; `1M, m=2, W=100 us` 为 **`57 / 11`** vs 单卡 `7 / 2`, 288 点边界回代零偏差). 前 $m$ 层无前瞻来源 ($W_{\mathrm{LA}} = 0$), 后续层遵循校准情景假设 ($m=1 \to 0.5 W_{\mathrm{MoE}} = 406\text{ us}$, $m \ge 2 \to (m-1) W_{\mathrm{MoE}}$, 即 `m=2: 812 us`, `m=3: 1624 us`). 异构 `layer_topology` 按有序逐层事件 `layer_events` 严格模拟 (`CSA2 m=2, win=20 us` 关键路径 `18.38 us`, 峰值待掩盖 `34.72 us`).
4. **CSA2 `layer_topology` 空安全校验, 跨组源约束与子阶段稳定性**: 依据 DeepSeek-V4.1-Flash 官方配置 (`hidden_size = 5120`, `H_I = 32`), 40 层主干细分为 `L0-1` 仅局部 SWA, `L2-19` 编码器 (18 层 `C=2`, 3 份 KV 来源 `L2/8/14`, **3 次 Full 扫描 $N/2$** + 15 层 Reuse), `L20-39` 解码器 (20 层 `C=1`, 1 份 KV 来源 `L20`, **1 次 Full 扫描 $N$** + **4 次 HSI 16K Reindex** + 15 层 Reuse). `Engine.validateLayerTopology(cfg, rawTopo)` 空安全校验 `groups[i]` 对象合法性 (`TOPO_INVALID_GROUP`), `sum(layers) === L`, stage 存在性, `kv_sources` 支撑, 角色调用总数, 以及跨组 `kv_source_group` 前向顺序 (`sgIdx < i`, `TOPO_INVALID_KV_SOURCE_ORDER`) 与压缩率一致性 (`srcGrp.kv_compress === gr.kv_compress`, `TOPO_INCOMPATIBLE_KV_SOURCE_COMPRESS`); 一旦校验失败即置 `meta.config_valid = false`, `meta.diagnostic_preview_only = true`, 阻断 C1 通过与一切并行推荐 (仅作诊断预览), 并由 `#topology-override-notice` 在 URL/JSON 重载后持久展示错误字段路径. 合法子阶段评估 (如 `decode_stages: ['decoder']`, `is_partial_stage_eval = true`) 以稳定 `(group_idx, local_source_idx)` `source_key` 绑定物理源, 严格区分全模型持久容量与活跃阶段 PCIe/SSD 回捞 (`decode_stages=['decoder']` 下精确命中冷源 `L20`: `0.1475 MB`, `82.95 us`, `front_block = 0.1177 ms`, `crit_total = 0.11954 ms`), 并将未执行阶段显式标为 `未评估`. `Full` 与 `Reindex` 按 `indexer.role_prec.{full, reindex}` 独立解析硬件精度 (`idx_prec:'FP8'` 在 `hsi_pool = 16K/8K/0` 下 H800 Encoder Full 严守 `3,413.54 ms`, A100 Decoder Full 严守 `131.78 us` BF16 回退); 1M 全局持久存储 `890 B/tok` (`0.86914 GiB`) + 局部 SWA (`2.58 MiB`) = **`0.8717 GiB`**; 完整栈解码清晰分列 **串行 40L 完整主干 (`92.635 us`)**, **串行 20L 仅解码器 (`38.765 us`)** 与 **`lookahead=1` 前瞻后增量 (`3.653 us`, 已隐藏 `88.981 us`)**.

#### (2) 存储层次: 4 KiB SSD 读放大, MFlashKV 有序源守恒, 5 年 DWPD 与 TP vs CP

- **4 KiB NVMe SSD 读放大系数 (`RAF`)**: 对每个独立选块的 KV 组按单组物理记录字节 $b_{\mathrm{rec,grp}} = d_{\mathrm{kv\_store}} b_{kv} + \Delta b_{\mathrm{rec}}$ 计块大小 $S_{\mathrm{blk}} = B_k \cdot b_{\mathrm{rec,grp}}$, 页对齐 ($\delta = 0$) 时跨越页数 $n_{\mathrm{page}} = \lceil S_{\mathrm{blk}} / 4096 \rceil$:
  $$\mathrm{RAF} = \frac{4096 \cdot n_{\mathrm{page}}}{S_{\mathrm{blk}}}, \qquad \mathrm{Waste} = \left(1 - \frac{1}{\mathrm{RAF}}\right) \times 100\%$$
  零读放大条件为 $4096 \mid S_{\mathrm{blk}}$ 且页首对齐. MSA2 `16 x 256 B = 4,096 B` 达成 `RAF = 1.00x`; MLA `16 x 576 B = 9,216 B` 跨 3 页 (`1.333x`); `DSA` (`B_k=1, 656 B`) 页对齐为 `6.244x` (紧排随机偏移期望 RAF 为 **`7.220x`**); `V4 CSA` (`B_k=1, 584 B`) 为 `7.014x`; MSA2 Token 级 (`B_k=1, 256 B`) 达 `16.0x`.
- **MFlashKV HBM 驻留, 整数热池槽位, 统一 TPxCP 每卡 PCIe/DMA 与 5 年 TLC DWPD**: 对同质模型常驻前瞻层数 $L_{\mathrm{res}} = \min(L_{\mathrm{global\_kv}}, m_{\mathrm{LA}})$, 卸载层数 $L_{\mathrm{off}} = L_{\mathrm{global\_kv}} - L_{\mathrm{res}}$; 对显式 `layer_topology` (如 CSA2) 先按带稳定 `source_key` 与 `in_decode_stage` 的有序物理源清单 `memory_storage.kv_sources` (`L2/8/14/20` 依次 **`[144, 144, 144, 288] MiB`**, 总计 `720 MiB`) 逐源确定固定状态与冷热池 (持久容量汇总全部源, 活跃 PCIe/SSD 回捞与 `layer_events` 仅绑定 `in_decode_stage` 活跃源; 例如 `csa2, ssd_offload=true, lru_hit_rate=0`: `m=2` 固定前 2 个半长源 **`288 MiB`**, SSD 备份 **`432 MiB`**, 热池 **`13.5 MiB`**, 单请求 **`0.462967 GiB`**, `16 GiB` 下 `B_max = 34`; `m=4` 固定全部 **`720 MiB`**, SSD/热池/DWPD/NVMe 与 `pcie_step_mb_range` 均严格归 **`[0, 0]`**). 全部 `253/253` 预设满足 `sum(resident_breakdown_per_gpu_gib) === active_per_gpu_kv_gib` 严格守恒. 全局 LRU 热缓存槽位数按精确整数压缩槽位规则 $Q_{\mathrm{hot,slots}} \le N_{\mathrm{global,slots}}$ 核算并钳位 $M_{\mathrm{hot}} \le M_{\mathrm{SSD}}$ (杜绝 `N=1024, C=3` 非整除压缩下热池超越后备容量: `67.9855 GiB` PASS), 有效热命中率受工作集物理上限约束 $h_{\mathrm{eff}} = \min(h_{\mathrm{LRU}}, \min(1, Q_{\mathrm{hot}} / U_{\mathrm{work}}))$; 多卡 `TPxCP` 下每卡活跃 PCIe/DMA 字节严格按峰值本地 KV 头占比与 CP 切分比例 $\rho_{\mathrm{TP,peak}}^{\mathrm{main}} / \mathrm{CP}$ (逐 rank 在前瞻时间线内核算) 统一缩放并导出至 `EvalPoint.pcie_step_*_per_gpu` 与 `memory_storage.active_pcie_*` (例如 `msa_v1 TP=4 SSD`: 引擎, 侧边栏, KPI, Tab 4, `renderTileSsd` 与 C7 100% 统一为 **`20.45 MB/step/卡`**, **`DMA 10.49 us/L`**, **`Fetch 90.49 us/L`**, 待掩盖 `170.64 us <= 180 us` 隐藏, `b_max_joint_active = 1`):
  $$M_{\mathrm{HBM}}^{\mathrm{offload}} = L_{\mathrm{res}} N_{\mathrm{slots}} b_{\mathrm{main}} + L_{\mathrm{idx,store}} N_{\mathrm{idx,slots}} b_{\mathrm{idx}} + L_{\mathrm{off}} Q_{\mathrm{hot,slots}} b_{\mathrm{main}} + M_{\mathrm{SWA}}, \qquad M_{\mathrm{SSD}} = L_{\mathrm{off}} N_{\mathrm{slots}} b_{\mathrm{main}}$$
  $$t_{\mathrm{PCIe,gpu}} = \frac{B \cdot L_{\mathrm{off,act}} \cdot T_{\mathrm{pcie}} \cdot b_{\mathrm{rec}} \cdot \mathrm{RAF}_{\mathrm{eff}} \cdot (1 - h_{\mathrm{eff}}) \cdot (N_q / \rho_{\mathrm{reuse}}) \cdot (\rho_{\mathrm{TP,peak}}^{\mathrm{main}} / \mathrm{CP})}{B_{\mathrm{PCIe}}}, \qquad t_{\mathrm{fetch,layer}} = T_{\mathrm{NVMe\_lat}} + \frac{t_{\mathrm{PCIe,gpu}}}{L_{\mathrm{off,act}}}$$
  MSA2 默认启用 MFlashKV: 1M 上下文单卡 HBM 驻留仅 **`2.211 GiB`** (`0.500` L0-L1 + `1.195` 68L FP4s 索引 + `0.516` 66L LRU 热池, 逻辑总 KV `18.195 GiB`, SSD 后备副本 **`16.500 GiB`** 含 `0.516 GiB` 包含式热缓存, **纯冷数据 `15.984 GiB`**). `93.8%` 稀疏 LRU 命中下 PCIe Gen4 (`25 GB/s`, `100 us` NVMe) 整步传输 `2.15 MB / 0.086 ms`; 单卡全判据零停顿并发上限 `b_max_prefetch_zero_stall_single` 为 **H800 `78` (独立 K) / `115` (Shared-K), L40S `30`** (纯取数下界 `1,125 / 547`; 即使 0% PCIe 未命中仍求解纯索引零停顿上限如 `N=32K, win=10 us -> 36`, 并与受 `85%` 策略封顶的 `bs_max_usable` 取最小得 `b_max_joint_zero_stall`; `m=0` 或 `L <= m` 均返 `null`). 100K new tok/s 下 8x15.36TB TLC SSD 5 年写入耐久度为 **Host `0.594 DWPD`** / **Media (`WAF=1.5`) `0.891 DWPD < 1.0`**. 当关闭 `ssd_offload = false` 时, 实际 PCIe/NVMe 延迟与 SSD DWPD 严格归零, 同条件反事实字段 (`*_if_offloaded_*`) 与开启态严格一致 (`2.145 MB`, **`0.891 DWPD`**).
- **TP 逐 Rank 峰值显存守恒 vs CP 线性切分 (含峰值分片 SWA 窗口, 纯 CP 最小卡数与多跳光环)**:
  $$M_{\mathrm{peak}} = \max_{r \in [0,\mathrm{TP})} \left(M_{\mathrm{main},r} + M_{\mathrm{idx},r} + M_{\mathrm{hot},r} + M_{\mathrm{SWA},r}\right), \qquad R_{\mathrm{TP}}^{\mathrm{main}} = \frac{\sum_{r=0}^{\mathrm{TP}-1} j_r}{H_{kv}}, \qquad M_{\mathrm{CP,perGPU}} = \frac{M_{\mathrm{global}}}{\mathrm{CP}} + L_{\mathrm{SWA}} \min\!\left(\frac{N}{\mathrm{CP}},\, W\right) b_{\mathrm{rec}}$$
  引擎使用统一构造性头分配表 `allocateHeadPlacement(H_q, H_kv, tp)` 逐 rank 汇总 `main_r + idx_r + hot_r + swa_r` 并取真实最重卡 `peak_rank_idx = argmax_r(total_r)` 驱动 `kv_per_gpu_gib` 与 `resident_breakdown_per_gpu_gib` (同时导出 `per_rank_kv_gib[]` / `per_rank_kv_breakdown_gib[]`, 杜绝把不同 rank 的主 KV 峰值与索引 KV 峰值错位相加: 例如 `msa_v1 H_q=48, H_kv=3, H_I=1, N=1.5M, TP=4` 四卡依次为 `[46.125, 61.5, 61.5, 30.75] GiB`, 真实峰值 **`61.5 GiB` PASS / `B_max = 1`**, 集群 `199.875 GiB`, 而非错位叠加的 `76.875 GiB FAIL`). MQA ($H_{kv}=1$) 开启 `TP=8` 触发 **`+700%`** 集群逻辑 KV 冗余; `MSA v1 (H_I=4, H_Ik=1)` 在 `TP=8` 下 4 张活跃卡各持 `1` 索引 Q + `1` 索引 K, 4 张空闲卡持 `0`, 集群 KV 为 **`205.0 GiB / +122.22%`**; 非整除场景如 `swa_hybrid H_q=48, H_kv=3, TP4xCP2` 至少有 1 张卡需持 `j_max = 2` 个 KV 头 (`119.0 GiB/卡`, C1 `FAIL`). 开启 `CP=8` 时 MFlashKV 全局热池同步按 $1/\mathrm{CP}$ 线性切分, 单卡驻留压降至 **`0.2764 GiB`**. 纯/混合 SWA 层在 CP 下按峰值分片核定 $\min(N/\mathrm{CP}, W)$ (并用于 `solveMinCpForVram` 精确二分**纯 CP 最小卡数 `min_pure_cp_needed`**, 如 `swa_hybrid B=32` 需纯 CP `20` 卡; 混合 `TPxCP` 如 `TP2xCP9` 仅作跨维对比说明).

#### (3) 七重硬件约束 `PASS / WARN / FAIL` 判定阈值表

下表对应 `js/engine.js` 中的 `constraints_check` (`c1_vram` 至 `c7_storage_io`) 判定规则 (注: `85%` 显存线, `40%/100%` 带宽分档与 `60%/85%` SFU 分档均为工程策略阈值, 7/7 通过表示满足当前解析模型规则, 实际部署仍需实机基准核验):

| 编号与约束墙 | 监测指标 | `PASS` 判定条件 | `WARN` 判定条件 | `FAIL` 判定条件 |
| :--- | :--- | :--- | :--- | :--- |
| **C1: HBM / GDDR 容量墙** | 活跃布局单卡峰值 KV $M_{\mathrm{peak}}$ (`TP*CP > 1` 取最重 rank `peak_rank_idx` 与守恒拆解 `resident_breakdown_per_gpu_gib`) vs 生效上限 $L_{\mathrm{eff}} = \min(M_{\mathrm{budget}}, 0.85 V_{\mathrm{VRAM}})$ (`limit`, `util_pct`, `headroom_pct`, `margin_str`, `formula_live_latex` 全部由 $L_{\mathrm{eff}}$ 驱动, 杜绝 FAIL 出现正余量; 同步导出预算线与 `85%` 策略线双余量; 非法拓扑 `!meta.config_valid` 阻断 `PASS`) | 拓扑合法且 $M_{\mathrm{peak}} \le M_{\mathrm{budget}}$ 且 $\le 0.85\,V_{\mathrm{VRAM}}$ (注: `85%` 为留足权重/激活空间的工程策略线, 非物理 OOM 证明) | 拓扑合法且 $M_{\mathrm{budget}} < M_{\mathrm{peak}} \le 0.85\,V_{\mathrm{VRAM}}$ (余量严格为负) | $M_{\mathrm{peak}} > 0.85\,V_{\mathrm{VRAM}}$ (超单卡 85% 策略安全线, 368 点实测 `0` 正余量 FAIL) 或 `!meta.config_valid` (层表校验失败) |
| **C2: HBM 带宽墙 (Decode AI)** | 拐点比 $r_2 = I_{\mathrm{dec}} / I^*_{\mathrm{fwd}}$ | $r_2 \ge 1.00$ (跨过原始拐点; 注意 Top KPI 仍优先展示活跃瓶颈如 `SFU-Exp`) | $0.40 \le r_2 < 1.00$ | $r_2 < 0.40$ (深度 Memory-Bound) |
| **C3: MMA Tile 零填充墙** | 逐 KV 组独立行利用率 $\eta_{\mathrm{MMA}} = \sum_j N_q q_j / \sum_j M\lceil N_q q_j/M\rceil$ | $\eta_{\mathrm{MMA}} \ge 99.9\%$ (零填充条件为 $N_q$ 为各组 $\mathrm{lcm}_j(M/\gcd(M, q_j))$ 的整倍数) | $50.0\% \le \eta_{\mathrm{MMA}} < 99.9\%$ | $\eta_{\mathrm{MMA}} < 50.0\%$ |
| **C4: SFU (`exp`) 指数墙** | 多阶段联合上限 $\eta_{\mathrm{all}} = \min(\eta_{\mathrm{pre}}, \eta_{\mathrm{dec}}, \eta_{\mathrm{bwd}}[, \eta_{\mathrm{KL}}])$ (计入 KV-Outer Combine $e_{\mathrm{exp}}=1+1/B_k$ 与 Split-KV CP 额外 `exp2`, 同步对照同芯片全部原生精度 `BF16/FP8/FP4`, 索引器无 `exp` 反事实与真实 Roofline 瓶颈) | 全阶段 $\eta_{\mathrm{all}} \ge 85.0\%$ 且无 BF16 窄头低精度陷阱 (FP8 达标但 FP4 偏紧时在精度条与文案中明示预警) | $60.0\% \le \eta_{\mathrm{all}} < 85.0\%$ (如 MLA V3 非吸收 Prefill `62.5%`), 或锁定 BF16 规避同芯片原生 `FP8 (<85%) / FP4 (<60%)` SFU 墙 (如 MSA v1 / MHA-64 在 GB300/H800/B200/Rubin) | $\eta_{\mathrm{all}} < 60.0\%$ (如 GQA/SWA FP8 `50.0%`, MSA v1 切 FP8/FP4 或开启无 PV 的 KL 教师反向 `256/512=50.0%`) |
| **C5: 片上 SMEM/RF 与反向墙** | SMEM/RF 占用, 活跃 `prefill_groups` 全局 $O_{\mathrm{buf}}$ (`partial_buf_active_gib`), 单层最重层保存态 $P$ (`p_saved_layer_peak_gib`, 含非因果精确尾块边与稠密+残差局部 SWA 流; 模型总和 `p_saved_model_total_gib` 另列参考), 独立 Shared-KV 切片约束 $d_v \le d_k$ (`shared_kv_slice_ok`), VO-RoPE ($d_R > 0$), TMA 余量 (`hw.has_tma`) | `smem_status == PASS` 且 $O_{\mathrm{buf}} \le 4\text{ GiB}$ 且最重层 $M_{P,\mathrm{peak}} \le 0.5\,V_{\mathrm{VRAM}}$ 且 `shared_kv_slice_ok` 且无生效 VO-RoPE 风险且 (无 TMA 或余量充足/已开 Fake Acc) | `smem_status == WARN` (保守超限或余量 $<16\text{ KiB}$), 或 $4 < O_{\mathrm{buf}} \le 0.5\,V_{\mathrm{VRAM}}$, 或 BF16 开 VO-RoPE ($d_R > 0$), 或 `hw.has_tma` 下需 Fake Acc 未开启 | `smem_status == SPILL` (紧凑超限), 或 $O_{\mathrm{buf}} / M_{P,\mathrm{peak}} > 0.5\,V_{\mathrm{VRAM}}$, 或 Shared-KV 下 $d_v > d_k$ (**独立判 FAIL, 绝不被 VO-RoPE 分支遮蔽**), 或低精度 (`FP8/FP4`) 开 VO-RoPE ($d_R > 0$) |
| **C6: $O(N^2)$ 与索引器/TopK 墙** | 单请求 Prefill 算量 (`pflops_req_total`, 空可见集 `speedup_vs_dense_flops = null` 呈 `N/A`), 活跃域稀疏块数 (`hsi_applicable` 门控 Full-only 跳过 HSI; `indexer_enabled = false` 跳过池截断与打包), `topk_exceeds_hsi_pool`, Prefill 索引占比与四态前瞻 (`lookahead_state === 'spill'` 才告警, `no_lookahead_layers` 不误报) | **纯 SWA (`L_full=0`)** 恒 `PASS`; **混合 SWA** $N < 128\text{K}$ 且单请求 $< 100\text{ PF}$; **HCA (`C_kv>=16`)** 单请求 $< 20\text{ PF}$; 稠密 $N < 32\text{K}$; 稀疏活跃域 `packed_32bit_ok` 且未超 HSI 池且 Prefill 索引占比 $< 65\%$ 且 `lookahead_state !== 'spill'` | **混合 SWA** $N \ge 128\text{K}$ 且 $< 100\text{ PF}$; **HCA** $20 \le \mathrm{PF}_{\mathrm{req}} < 150$; 稠密 $32\text{K} \le N < 128\text{K}$; 稀疏 Prefill 索引占比 $\in [65\%, 85\%)$, 或 `topk_exceeds_hsi_pool`, 或 `lookahead_state === 'spill'` (含零取数纯索引超窗) | **混合 SWA** $\mathrm{PF}_{\mathrm{req}} \ge 100\text{ PF}$; **HCA** $\mathrm{PF}_{\mathrm{req}} \ge 150\text{ PF}$; 稠密 $N \ge 128\text{K}$; 稀疏任一活跃扫描域 `> 65,536` 块 (`packed_32bit_topk = true` 且 `indexer_enabled = true`) 或索引占比 $\ge 85\%$ |
| **C7: SSD 页对齐, PCIe 与 TP/CP 互联墙** | 仅在 `ssd_offload=true` 时核查 $\mathrm{RAF}$, 统一 TPxCP 每卡取数 $t_{\mathrm{fetch,gpu}}$ 与四态前瞻 (`lookahead_state === 'spill'` 才判暴露); 多卡并行 Ulysses ($\min_r q_r \ge \mathrm{CP}$) / PCIe 通信过载 (`comm_overload_phase`, `pcie_comm_overload_fail`) 与步级 $R_{\mathrm{hide,step}}$, 并向并行 `storage_c7_fail` / `deployment_pass` / `blocking_constraints` 同步传播 | 未开卸载 (零实际 PCIe) 或 (`RAF <= 1.01` 且 (**零取数例外**: $t_{\mathrm{fetch}} = 0$ 时纯索引超窗由 C6 单独告警, C7 不误报 I/O 超限; 存在实际取数时须满足 `lookahead_state !== 'spill'` 或 $t_{\mathrm{PCIe,gpu}} \le 0.2\text{ ms}$)), $\Delta_{\mathrm{TP}} = 0\%$, 多卡并行可掩盖且无通信过载 | 开启卸载且 $1.01 < \mathrm{RAF} \le 1.25$ (零 PCIe 未命中时 $\mathrm{RAF} > 1.01$ 亦提示冷读风险), 或存在实际取数且 `lookahead_state === 'spill'`, 或 $\Delta_{\mathrm{TP}} > 0\%$, 或多卡生效 Decode 加速 `< 1.0x` / Ring 步级 $R_{\mathrm{hide,step}} < 1.0$ | 开启卸载且有活跃 PCIe 读取时 $\mathrm{RAF} > 1.25$ (同时置 `storage_c7_fail = true`), 或 $t_{\mathrm{PCIe,gpu}} > 1.0\text{ ms}$ 未隐藏, 或无 Scale-Up 卡 $\Delta_{\mathrm{TP}} \ge 200\%$, 或 Ulysses 任一 rank 头数不足 ($\min_r q_r < \mathrm{CP}$), 或 PCIe-Only 多卡触发负加速/过载墙 (Decode `< 0.85x` 或 Decode/Prefill 任一阶段通信 `> 65%`, 精确标明触发阶段 `comm_overload_phase` 且与推荐裁决一致) |

> 除核心判定字段外, 每条 `constraints_check[0..6]` 对象均输出 11 项宽版展示与排版元数据: `kicker`, `direction` (`higher_better` / `lower_safer`), `util_pct`, `headroom_pct`, `formula` (原始 ASCII 控制方程), `formula_latex` (纯 TeX 符号方程), `formula_live_latex` (纯 TeX 实时数值代入方程), `bottleneck_cause`, `hw_context` (硬件参数标签数组), `hw_mitigation` (缓解动作清单) 与 `ref_doc` (理论来源章节), 直接驱动 Tab 1 宽版大卡与 `#constraint-detail-modal` 跨卡检视弹窗的 KaTeX/MathML 实时渲染.

---

### 5.4 多硬件物理包络边界与 FlashAttention 代际模型 (`result.hw_envelope`)

对标 `attn_bound.md` (Sec 1.2, 2.1-2.3, 4.1) 与 `flashattn.md` (Sec 4.4, 5.1-5.3), `Engine.computeHwEnvelope(cfg, hw)` 与 `Engine.sweepEnvelopeDim(cfg, hw)` 为任意 GPU/NPU 构建四重物理包络与可行域几何边界:

#### (1) SFU 指数单元平衡包络 $(d_k + d_v)^*$

由单元素算力/指数比 $\rho_{\mathrm{SFU}} = 2(d_k + d_v)$ 推导达到 `100%` Tensor Core 满载与 `85%` 工程门限所需的最小维度和:

$$(d_k + d_v)^*_{\mathrm{eff}} = \frac{R_{\mathrm{HW}}}{2}, \qquad (d_k + d_v)^*_{\mathrm{raw}} = \frac{P_{\mathrm{peak}}}{2 \cdot \mathrm{SFU}_{\mathrm{TExp/s}}}, \qquad (d_k + d_v)_{85\%} = 0.85 \cdot (d_k + d_v)^*_{\mathrm{eff}}$$

- **Hopper / B200 / GB200 / Rubin / 工作站 FP8** ($R_{\mathrm{HW}} = 1,024$): $(d_k + d_v)^* = \mathbf{512}$ (`85%` 门槛 `435.2`). 传统 `(128, 128)` 被锁死在 `50.0%` 峰值, MSA2 `(256, 192)` (`448`) 跨越 `85%` 门槛达 `87.5%`; **Vera Rubin NVL72 / Rubin HGX (`sm_107`, `17.1 / 16.5 TExp/s` FP32 EX2)** 虽将单卡 SFU 绝对吞吐提升 `3.1x`, 但伴随 `17.5 / 35 PF` 稠密算力飙升, FP8/FP4 仍受 `1,024 / 2,048` 平衡比约束 (`poly_exp2_applicable = true`, 另备 2x FP16 EX2 与第 3 代 TE).
- **Blackwell Ultra GB300 (`1400W`, `11.9 TExp/s`) / B300 (`10.7 TExp/s`) 与 AMD MI355X (`2x v_exp`)**: FP8 下 $(d_k + d_v)^*$ 骤降至 **`240` / `256`**, 彻底解放常规 `128+128` 维度; 但在 **NVFP4 (`15 PFLOPS`)** 下 GB300 $R_{\mathrm{HW}} = 1,440 \implies (d_k + d_v)^* = \mathbf{720}$ (MSA2 达 `62.22%`, 高于 HGX B300 的 `800 / 56.0%`), 重新倒逼高维潜向量或软件多项式 `exp2` 模拟.

#### (2) 片上存储金字塔 (SMEM / LDS / RF / TMEM / 2-CTA) 与最大可行维度

设反向计算精度字节 $b = b_{\mathrm{bwd}}$, 缓冲倍率 $m_{\mathrm{buf}} \in \{1, 2\}$, 单 SM 累加器上限 $S_{\mathrm{acc}} = \max(S_{\mathrm{RF}}, S_{\mathrm{TMEM}})$. 在 1-CTA 与 `2-CTA` (`cta_group::2`, Blackwell 联合池 `456 KiB SMEM + 512 KiB TMEM`, Rubin `sm_107` 扩容至 `656 KiB SMEM + 576 KiB TMEM`) 下, Separate-KV 与 Shared-KV 的反向片上线性上限分别为:

$$\text{Sep-KV: } d_k + d_v \le \frac{S_{\mathrm{SMEM}} - c_p b B_r B_c}{b(B_r + m_{\mathrm{buf}} B_c)}, \qquad \text{Shared-KV: } \left(1 + \frac{m_{\mathrm{buf}} B_c}{B_r}\right) d_k + d_v \le \frac{S_{\mathrm{SMEM}} - c_p b B_r B_c}{b B_r}, \qquad d_k \le \frac{S_{\mathrm{acc}} - 4 B_r B_c}{4(B_r + B_c)}$$

- **Blackwell `2-CTA` 解锁 MLA 吸收态与 Rubin `sm_107` 扩容破墙**: 在 GB200/B200/GB300/B300 上 1-CTA `(128, 64)` 仍溢出 `432 > 228 KiB`, 开启 FA4 `2-CTA` 跨 SM 池化后每 SM 仅占 **`216 KiB` SMEM / `232 KiB` TMEM**, 成功落入 `228K / 256K` 物理墙内 (`bwd_2cta_fits = true`); **Vera Rubin / Rubin (`sm_107`)** 将单 SM 扩容至 **`328 KiB` SMEM + `288 KiB` TMEM (`576` 列)**, `max(S_RF, S_TMEM) = 288 KiB` 令 MSA2 Separate-KV `(256, 192)` (`272 KiB` 累加器) 在 1-CTA 下直接 `PASS`, `2-CTA` 更支持高达 `656 KiB SMEM + 576 KiB TMEM` (`max 2d_k+d_v = 2,560`).
- **AMD CDNA3/CDNA4 与工作站低 SMEM 墙**: `MI300X` 仅 `64 KiB` LDS (配 `512 KiB` RF) 需严格缩 Tile; `MI355X` 扩容至 `160 KiB` LDS; `sm_89 / sm_120` 工作站与消费卡 (RTX PRO Blackwell / L40S / 5090 / 4090) 均锁死 `100 KiB` SMEM 且无 TMEM, 仅能通过 `(64, 32)` DB + Shared-KV 守住片上生存楔.

#### (3) 2D `(d_k, d_v)` 可行多胞体与定理 2.1 空集 (`polytope_2d`)

在 $[32, 768]^2$ 平面上, 引擎使用 Sutherland-Hodgman 半平面裁剪精确求解 SFU `85%` 下界 ($d_k + d_v \ge 0.85 R_{\mathrm{HW}} / 2$) 与反向 BF16 片上 SMEM/Acc 上界的交集多边形 (`vertices`, `area`, `dim: -1/0/1/2`, `is_empty`, 区分严格空集与零面积边界点/线段), 并在 SVG 中对原始线性坐标通过 `<clipPath>` 精确裁边 (零顶点截断扭曲):

- **Hopper H800 / Blackwell B200 & GB200 FP8 (`228K` SMEM, $R_{\mathrm{HW}} = 1,024$)**: Separate-KV 要求 $d_k + d_v \ge 435.2$ 且 $d_k + d_v \le 392$ (固定参考 tile `128x64` BF16 DB), 构成**定理 2.1 严格空集 (`area = 0`)**; 切换 **Shared-KV** 将上界法向量从 `(1, 1)` 旋转至 `(2, 1)` ($2 d_k + d_v \le 784, d_k \le 298.67, d_v \le d_k$), 劈出唯一**四边形**可行楔 (`4` 顶点 `(217.6,217.6), (298.67,136.53), (298.67,186.67), (261.33,261.33)`, **`area = 4,481`**; 叠加无旋转值约束 $d_v \le d_k - 64$ 面积为 **`2,024`**, MSA2 `(256, 192)` 正落楔内).
- **`100 KiB` 工作站/消费卡 FP8 `(64, 32)` DB**: Shared-KV 同样保留狭长生存楔 (**`area = 4,424`**).
- **Vera Rubin / Rubin (`sm_107`, `328K` SMEM + `288K` TMEM)**: 即使在 $R_{\mathrm{HW}}^{\mathrm{FP8}} = 1,024$ 下, 扩容 `328K` SMEM 将 Separate-KV 上限推至 `624`, **首次在单卡 1-CTA 打破定理 2.1 Sep-KV 空集** (`sep_1cta area = 34,998`, `shared_1cta = 15,310`, `2-CTA = 205,908`).
- **Blackwell Ultra GB300 / B300 与 Ascend 950DT**: GB300 与 B300 (`228K SMEM / 256K TMEM`, `r_hw_fp8 = 480`) 在 FP8 下 Separate-KV 1-CTA 均为 **`40,104`**, Shared-KV 1-CTA 均为 **`28,565`**, 2-CTA FP8 均为 **`175,665`**; 2-CTA NVFP4 分别为 **`105,489` (GB300, `r_hw_fp4=1440`)** 与 **`85,733` (B300, `r_hw_fp4=1600`)**; **Ascend 950DT** (`256K` SMEM + FP8 $R_{\mathrm{HW}}=512$) 即使 Separate-KV 亦为非空可行域.

#### (4) FlashAttention 代际 (`FA2 / FA3 / FA4 / FA4+`) 与 AB Swap 边界

`hw_envelope.fa_kernel` 自动解析各硬件微架构能力: MMA 指令 (`mma.sync` / `wgmma.mma_async` / `tcgen05.mma UMMA` / `tcgen05+ UMMA (sm_107)` / `MFMA` / `Cube M=128`), 异步搬运 (`cp.async` / `TMA Async` / `TMA + DSMEM 2-CTA` / `Direct Global->LDS` / `MTE2 Async`), 反向确定性代价 (`~40%`), 以及 **AB Swap (转置 MMA 换取 $N$-tile = `8 / 16` 填充率)** 的物理边界: AB Swap 仅在 `COMP`-bound 且 $\eta_{\mathrm{MMA}} < 99\%$ 时修复算力填充浪费, 对 HBM 带宽受限场景的算术强度增益恒为 **`0.0%`** (`ab_swap_ai_gain_pct = 0.0`).

---

### 5.5 推理并行 TP/CP 与 Scale-Up vs PCIe-Only 物理模型 (`result.inference_parallel` & `result.scale_up_compare`)

#### (1) Scale-Up vs PCIe-Only 有效带宽与集合通信延迟悬崖

设硬件标称 Scale-Up 双向带宽为 $B_{\mathrm{SU}}^{\mathrm{bidir}}$ (`nvlink_gbs`), PCIe 有效单向带宽为 $B_{\mathrm{PCIe}}$ (`pcie_gbs`), 并行度 $P > 1$:

- **高速 Scale-Up (NVLink / HCCS / Infinity Fabric)**:
  $$B_{\mathrm{eff}}^{\mathrm{SU}} = 0.85 \cdot \frac{B_{\mathrm{SU}}^{\mathrm{bidir}}}{2}, \qquad B_{\mathrm{A2A}}^{\mathrm{SU}} = 0.90 \cdot B_{\mathrm{eff}}^{\mathrm{SU}}, \qquad \alpha_{\mathrm{AR}}^{\mathrm{SU}}(P) = \alpha_{\mathrm{base}}(\alpha_{\mathrm{p2p}}) + \alpha_{\mathrm{step}} \lceil \log_2 P \rceil$$
  典型解析有效单向带宽 (接入各卡 `scale_up_lat_us` 与 `pcie_lat_us`, 系数 `0.85/0.90` 与延迟曲线为解析模型参数而非集群实测 NCCL 日志): `Vera Rubin / Rubin (NVLink 6) = 1,275.0 GB/s` (`P = 8` AllReduce `5.33 us`, P2P `1.5 us`), `GB300/B300/GB200/B200 (NVLink 5) = 765.0 GB/s`, `MI355X = 456.9 GB/s`, `H100/H200/H20 = 382.5 GB/s`, `H800/950DT = 170.0 GB/s`; `P = 8` AllReduce 延迟 `5.3 - 10.6 us`.
- **PCIe-Only (无 NVLink / 经 PCIe Switch 与 Root Complex / 跨 NUMA)**:
  $$B_{\mathrm{eff}}^{\mathrm{PCIe}}(P) = \eta_{\mathrm{PCIe}}(P) \cdot B_{\mathrm{PCIe}}, \qquad \eta_{\mathrm{PCIe}}(P) = \begin{cases} 0.72 & P=2 \\ 0.56 & P=4 \\ 0.42 & P=8 \end{cases}, \qquad B_{\mathrm{A2A}}^{\mathrm{PCIe}} = 0.75 \cdot B_{\mathrm{eff}}^{\mathrm{PCIe}}$$
  $$\alpha_{\mathrm{AR}}^{\mathrm{PCIe}}(P) = \alpha_{\mathrm{base}}^{\mathrm{PCIe}} + 12 \lceil \log_2 P \rceil + 15 \cdot \mathbb{I}_{P > 4}\; (\text{us})$$
  `P = 8` 有效单向带宽塌陷至 **`42.0 GB/s` (PCIe6) / `21.0 GB/s` (PCIe5) / `10.5 GB/s` (PCIe4)**, AllReduce 延迟飙升至 **`65 - 73 us`** -- 相对 Scale-Up 形成 **`8.1x - 30.4x` 带宽悬崖** 与 **`6.9x - 12.2x` 延迟悬崖**.

#### (2) TP vs CP 的 KV 显存, 行并行 `d_model` 归约与本地头共享比分化

- **张量并行 TP (构造性逐 rank 组分配与峰值守恒)**: 引擎以统一构造表 `allocateHeadPlacement(H_q, H_kv, tp)` (主干与索引器头统一调用) 构造每个 rank 的本地 Q/KV 组归属, 逐 rank 汇总 `main_r + idx_r + hot_r + swa_r` 取真实峰值 $M_{\mathrm{peak}} = \max_r \sum_j M_{j,r}$ (`per_rank_kv_gib[]`, `peak_rank_idx`) 与逐 rank 延迟 $\max_r \max(\mathrm{comp}_r, \mathrm{bw}_r, \mathrm{sfu}_r)$ (例如 `msa_v1 H_q=48, H_kv=3, H_I=1, N=1.5M, TP=4` 四卡依次为 `[46.125, 61.5, 61.5, 30.75]`, 真实峰值 **`61.5 GiB` PASS**; `swa_hybrid H_q=48, H_kv=3, TP4xCP2` 至少有 1 张卡装 `j_max=2` 个 KV 头, 峰值 **`119.0 GiB/卡` C1 FAIL**; `msa_v1 TP=8` 将 4 个索引 Q 头与 1 个索引 K 组放在 4 张活跃卡, 4 张空闲卡为 `0`, 集群 KV **`205.0 GiB / +122.22%`**). 当 $\mathrm{TP} > H_{kv}$ (如 MQA/MLA/MSA2/CSA2 的 $H_{kv} = 1$) 时触发双重瓶颈: (a) KV Cache 复制放大 (`TP=8` 达 **`+700%`** 集群冗余); (b) 本地头共享比 $G_{\mathrm{loc}} = q_{\max} / j_{\max}$ 坍缩 $\mathrm{TP}\times$, 导致 Decode AI 与 MMA 行填充率同步雪崩 (如 MSA2 `TP=8` 下 $G_{\mathrm{loc}}: 128 \to 16$, `M=128` 卡上 $\eta_{\mathrm{MMA}}$ 跌至 **`12.5%`**). 输出投影行并行 AllReduce 按模型隐藏宽度 `d_model` 计通信载荷 (`7,168 / 5,120 / 6,144 / 8,192`), 同时独立提示跨 TP 索引器头同步开销 (`tp_idx_sync_note`).
- **上下文并行 CP**: 序列线性切分 $T_{\mathrm{loc}} = T_{\mathrm{active}} / \mathrm{CP}$, 全局 KV 单卡精确压降至 $1/\mathrm{CP}$ (零复制冗余), 叠加滑窗峰值分片项 $+ L_{\mathrm{SWA}} \min(N/\mathrm{CP}, W) b_{\mathrm{rec}}$; 本地保持满血 $G_{\mathrm{loc}} = G$, 且集群 Decode 聚合有效 HBM 带宽线性放大至 $B_{\mathrm{HBM,agg}} = B_{\mathrm{mem}} \cdot \mathrm{CP} \cdot \min(\mathrm{TP}, H_{kv,\mathrm{dec}})$.

#### (3) Decode Split-KV 精确盈亏区间 $N_{\mathrm{breakeven}}$ 与非单调 SWA 多区间求解

Decode 阶段 CP 采用 Split-KV (分布式在线 Softmax LSE 合并), 跨卡需同步局部输出与 `FP32` LSE 对数和, 稀疏模型若启用独立索引器还需跨卡合并 Top-k 块号:

$$t_{\mathrm{comm,CP}}^{\mathrm{dec}} = \alpha_{\mathrm{AR}} + \frac{2\frac{\mathrm{CP}-1}{\mathrm{CP}} B N_q H_{q,\mathrm{loc}}(d_{v,\mathrm{eff}} b_{\mathrm{comm}} + 4)}{B_{\mathrm{eff}}} + w_{\mathrm{idx}} \left(\alpha_{\mathrm{TopK}} + \frac{2\frac{\mathrm{CP}-1}{\mathrm{CP}} B N_q g_s k_{\mathrm{merge}} \cdot b_{\mathrm{topk}}}{B_{\mathrm{eff}}}\right)$$

引擎与单点评估共享同一离散物理函数 (`evalDecodeTotalUsAtN`), 通过**结构分段拐点 (含 `packed_32bit_topk` 打包宽度跳变点 $(65536 B_k + 1)C$ 及其左右邻点) + 同余类精确过渡带求解 (`solveExactIntervals`: 对活跃压缩倍率最小公倍数周期 $M$, 每个同余类 $N = Mq + r$ 上 $\lfloor N/C \rfloor$ 严格线性无锯齿, 先用最乐观/最悲观同余类包络精确框定全部阶梯过渡带再逐整数或逐同余类二分合并)** 直接求解 `(tp, cp)` vs `(tp, 1)` 的精确盈亏区间 `n_breakeven_intervals` (全量 253 组 `CP=8` 实现 **`183/183`** 精确 `(n-1, n)` 整数括区; 锯齿过渡带如 `v4_hca CP=8, W=7936, C=6, B=64` 精确求解 6 段 `{34,800} U [34,806, 34,807] U [34,812, 34,814] U [34,818, 34,821] U [34,824, 34,828] U [34,830, ∞)`, 在 `[34,780, 34,870]` 91 点逐点核验 `0` 遗漏):
- **稠密 `MLA V3` (`B=1, CP=8`)**: H800 Scale-Up 精确门槛 **`68,347`** (`66.7K`), PCIe-Only 推高至 **`477,065`** (`466K`); B300 Scale-Up **`113,907`** vs PCIe-Only **`1,053,757`**.
- **稀疏 `DSA V3.2` / `MSA2` (`B=1, CP=8 @ H800`)**: `DSA V3.2` 为 **`487,382`**, `MSA2` 为 **`2,385,796`**; 在 `dsa_v32, B=9, CP=2, packed_32bit_topk=true` 下精确捕获打包宽度从 32-bit 跳变为 64-bit 造成的中间亏损空洞 `[65,537, 66,725]`, 输出精确双区间 **`[[64,317, 65,536], [66,726, ∞)]`** (逐点回代 `64,316..66,726` 全一致).
- **分层 `CSA2` (`layer_topology`, 32H 索引)**: 深层 4 个 HSI `16K` Reindex 层严格有界, **但 4 个 Full 扫描层 (`3` 编码器 $N/2$ + `1` 解码器 $N$) 仍随 $N$ 线性增长**, H800 精确门槛 **`6,596,238`** (L4 PCIe `7,538,790`); 当关闭 HSI (`hsi_pool = 0`) 时 `4` 个 Reindex 层也随 $N$ 线性扫描, 求解出严格与当前 $N$ 无关的精确门槛 **`2,544,411`**.
- **纯/混合滑窗 `SWA`**: 可切分收益随 $\min(N, W) - \min(N/\mathrm{CP}, W)$ 呈非单调变化: 纯 SWA (`W=4096, B=8, CP=8 @ H800`) 输出有限盈利区间 **`[2,643, 14,267]`**; 3:1 混合 SWA (`B=8`) 门槛 **`2,643`**; 95% 高比例混合 SWA (`B=8, CP=8 @ H800`) 精确检出双分离盈利区间 **`[[2,643, 19,815], [59,908, ∞)]`**.

#### (4) Prefill Ring / MagiSparse / Ulysses 多分支步级隐藏律与精确可行性过滤

- **Ring Attention (`ring_splitkv`) 与 MagiSparse (`magisparse`, 含独立残差 SWA 无压缩光环通信)**: 每轮传递 $1/\mathrm{CP}$ KV 分片并与当前块计算流水线重叠, 决定零暴露通信的是所有活跃分支 (SWA, Full, Indexer) 的最严**步级隐藏比** $R_{\mathrm{hide,step}} = \min_j (c_j / d_j) \ge 1$ (总比值 $R_{\mathrm{total}}$ 仅作次要参考); 对独立残差 `local_swa_window > 0` 与 `layer_topology` 组内 `local_swa`, 引擎同步计入跨卡无压缩局部光环通信 ($\mathrm{locHops} = \lceil \min(N - N/\mathrm{CP}, W_{\mathrm{loc}}-1) / (N/\mathrm{CP}) \rceil$ 重步与轻步分离计费, 如 `v4_hca N=1024, B=64, CP=8, force_off, W=1024` 经 7 跳产生 `1.705 ms >= 1.595 ms` 原始通信与 `1.215 ms` 暴露通信). **MagiSparse** 的 `-68.7%` 静态裁剪 ($f_{\mathrm{prune}} = 0.313$, 源自 MSA2 特定因果打包实验) 仅应用于因果稀疏主 KV (非因果与索引键维持未裁剪 `1.0`). 引擎共享离散评估器 (`evalPrefillRingAtN`) 以结构拐点 (含光环跳数拐点) + 同余类精确过渡带二分求解精确隐藏区间 `n_hide_intervals` (全量 253 组 `CP=8` 实现 **`246/246`** 精确 `(n-1, n)` 括区): H800 `CP=8` 下 **`MSA2 = 19,455`**, **`GQA-8 = 7,302`**, **`SWA Hybrid (W=512) = 8,707`**, **纯 SWA (`W=4096`) = `6,552`** (L40S `B=32` 检出非单调双区间 `[[28,257, 32,759], [36,969, ∞)]`); `MSA v1@H800 CP=8` 计入前向 KV-Outer `O_buf` HBM 流量后主分支 `n_hide_main` 为 `2,683` (Ring, `R_step = 2.60x`) / `1,878` (MagiSparse, `R_step = 8.29x`), 整体受索引分支约束均为 **`33,691`**.
- **DeepSpeed-Ulysses (`ulysses`)**: 依赖两轮阻塞式 All-to-All (`0%` 计算重叠, $R_{\mathrm{hide,step}} = 0$), 硬性要求所有 TP rank 最小本地查询头数满足 $\min_r q_r \ge \mathrm{CP}$ (`h_q_loc_min >= cp`, `ulysses_prefill_feasible`, 杜绝 `H_q=7, TP=2, CP=4` 出现 `q_min = 3 < 4` 导致空卡), 在 `CP > 1` 的 Decode 阶段始终回退 Split-KV (`ulysses_decode_fallback = true`). All-to-All 交换后每个 rank 按构造性头分配表 (`head_placement.ulysses_main / ulysses_idx`) 在全序列长度 $N$ 上处理本地 Q 头与对应 KV 组: 当 $\mathrm{CP} > H_{kv}$ (如 MQA/MLA/MSA2) 时不仅触发网络侧 $\mathrm{CP}\times$ KV All-to-All 膨胀, **交换后的本地核同样需要完整读取每 rank 复制的 KV 组** (不将复制 KV 除以 CP).
- **唯一 `candidate_id` 跨互联枚举, 非并行 C7 约束传播与非法拓扑阻断**: `buildParallelSuite` 枚举全部精确真因子对 `tp * cp === p_ref` 存入 `hybrid_candidates` (当 `p_ref` 为素数时省略混合行), 为每条混合候选赋予唯一 `id` / `candidate_id` (如 `hybrid_tp4_cp8`, 配合 `display_id` 与 `link_scope = 'both' | 'with_scale_up' | 'without_scale_up'`; 当 Scale-Up 与 PCIe-Only 获胜混合布局不同时自动在 `strategy_matrix` 追加对侧获胜行, 如 `Vera Rubin MHA-64 TP4xCP8` 精准区分 Scale-Up `TP2xCP16` 与 PCIe-Only `TP4xCP8`, 彻底消除跨互联 ID 碰撞). `recommended_strategy.{active, with_scale_up, without_scale_up}` 除与 C7 通信过载 (`comm_overload_phase` / `pcie_comm_overload_fail`) 严格同口径外, 还同步传播非并行存储 C7 FAIL (`storage_c7_fail`, `blocking_constraints[]`, `deployment_pass`, 如 `dsa_v32 CP=8 SSD` 降级 `'warn'` + `deployment_pass = false`), 且在非法拓扑 (`!meta.config_valid`) 下全面阻断推荐 (`feasible = false`, `id = null`). 当全部候选均失败时区分显存不足 (由峰值分片二分 `solveMinCpForVram` 给出精确**纯 CP 最小卡数** `min_cp_needed` / `min_pure_cp_needed`, 如 `MHA-64@H800` 需纯 CP `29` 卡, `SWA Hybrid B=32` 需纯 CP `20` 卡) 与策略/链路失败 (若存在仅显存可行但触发通信/策略失败的方案, 单列 `vram_feasible_fallback` 且标记 `policy_failed: true`, 绝不冒充 `feasible: true` 推荐).
- **解析模型对比情景 (`MSA2@H800, N=1M, P=8, d_model=7168`)**: `TP=8` (`B=1`) 引发 `+700%` KV 复制且 Decode 跌至 `0.47x`, 按拆分 Q/O 与复制 KV/Idx-K 真实带宽缩放得 Prefill 为 **`1.93x` (SU) / `0.51x` (PCIe)** (关闭索引器为 **`0.588x`**); `CP-Ring=8` 实现零冗余与 **`8.00x`** 理想线性 Prefill (步级 $R_{\mathrm{hide,step}} = 14.75$ SU / `1.83` PCIe, $N_{\mathrm{hide}} = 19,455$); `CP-Ulysses=8` 计入交换后本地复制 KV 与阻塞 All-to-All 后条件加速为 **`2.494x` (SU, 索引开)**, **`0.823x` (SU, 关闭索引)** 与 **`0.861x` (PCIe-Only, 索引开, 通信占 `73.0%`)**. 在高批 **`B=8, CP=8`** 下, 串行内核 Decode 加速为 **`2.36x`**, 但因前瞻窗口已掩盖索引器而 Split-KV LSE AllReduce 暴露于关键路径, 生效前瞻关键路径加速为 **`0.235x`** (叠加整步 MoE 窗口后仅约 `~1%` TPOT 影响; 策略评分与告警基于生效路径 `dec_effective_speedup` 与公开 `scoring_weights`). (注: 上述数字均为模型解析情景输出, 非集群实测日志.)

---

### 5.6 训练并行, PD 分离, Scale-Up 域 vs Scale-Out RDMA 与 6 大通信约束墙 (`CC1..CC6`)

#### (1) 三层互联拓扑: Scale-Up 域规模 (`scale_up_domain_size`) vs Scale-Out RDMA

全部 `24` 条 `HARDWARE_PRESETS` 均携带 4 项 Scale-Out / 域规模元数据 (`scale_up_domain_size`, `scale_out_gbs`, `scale_out_lat_us`, `scale_out_proto`):
- **Scale-Up 域规模**: 机柜级 `NVL72` (`vera_rubin_nvl72`, `gb300_nvl72`, `gb200_nvl72`) 为 **`72` 卡**, 节点级 SXM / OAM / HCCS 为 **`8` 卡**, 无高速互联 PCIe-Only 工作站/边缘卡为 **`1` 卡**.
- **Scale-Out RDMA 有效带宽**: 当并行规模 $P > D_{\mathrm{SU}}$ 时跨机溢出至 RDMA (`IB XDR/NDR 800G/400G` 或 `RoCEv2 800G/400G/200G/100G`), `resolveScaleOutProfile` 按有效效率系数 `0.80` 建模单向有效带宽 (`H800 IB NDR 400G`: `40.0 GB/s`; `GB300/B300 IB XDR 800G`: `80.0 GB/s`). 例如 `CP=64` 在 `gb300_nvl72` (`domain=72`) 上完全停留于高速 NVLink 5 域内 (`crosses_scale_up_domain = false`), 而在 `h800_sxm` (`domain=8`) 上触发跨机 RDMA 域溢出 (`crosses_scale_up_domain = true`).

#### (2) 训练并行 Fwd+Bwd 模型 (`result.training_parallel`)

引擎在 `TP+SP`, `Ring`, `ZigZag Ring`, `Ulysses`, `USP`, `MagiSparse 2/3-Stage` 与 `TopK-Union` 之间统一评估训练前+反向通信量, 掩盖比 ($R_{\mathrm{hide,fwd}}, R_{\mathrm{hide,bwd}}$), 缩放效率与单卡激活显存:
- **Megatron `TP+SP`**: 注意力子块前+反向 `AG + RS` 总量为 $V_{\mathrm{TP+SP}}^{\mathrm{attn,F+B}} = 4\frac{\mathrm{TP}-1}{\mathrm{TP}} B N_{\mathrm{loc}} d_{\mathrm{model}} b_c$ (`gqa_8 128K TP=8+SP`: `1.0x` KV 复制, `7,516.2 MB/L`).
- **`Ring` vs `ZigZag Ring` 与 `SWA` 光环**: `Ring` 因果训练因负载不均承受 `1.85x` 失衡; `ZigZag Ring` 通过对称块配对消除失衡 (`gqa_8 128K CP=8`: `1,409.3 MB/L`, $R_{\mathrm{hide,bwd}} > 10$; `swa_hybrid 128K CP=8`: 滑窗层受限于 `1` 跳光环, 总通信仅 `390.1 MB/L`); **`MLA V3` 潜空间 Ring** 仅传递 `576d` 潜向量 (`396.4 MB/L`), 较 Ulysses (`4,697.6 MB/L`, `kv_dup_ulysses=8x`) 省 **`11.85x`**.
- **`Ulysses` vs `USP (CP_u x CP_r)`**: `Ulysses` 在高头数 MHA (`mha_64 128K CP=8`, `dup=1x`, `1,879.0 MB/L`) 显著优于 ZigZag (`11,274.3 MB/L`), 但对 MQA/MLA/MSA2 触发 `CP` 倍 KV 复制反噬; 跨机 `mha_64 1M CP=64` 在 H800 上纯 Ring 撞上 RDMA 墙 ($R_{\mathrm{hide,fwd}} < 1$), 而 **USP `8u x 8r`** 以域内 Ulysses + 跨机 Ring 将 RDMA 流量压低 **`8x`** (`inter_ring_kv_scale = 0.125`), 净加速恢复至 **`> 60x` (`PASS`)**.
- **`MagiSparse 2/3-Stage` 与 `TopK-Union`**: `MSA2` 在 `128K CP=8` 下严格呈 `sparse_dispatch (57.1 MB) < ZigZag (182.4 MB) < Ulysses (3,527.3 MB)` (主 KV 与索引键同步因果剪枝 `f=0.313` + 跨分支重叠; 开启 `kl_bwd_enabled=true` 时同步激活 **KL 反向预取重叠** `kl_bwd_prefetch_overlap=true`). 跨机 `CP=64` 溢出至 H800 RDMA 时, 纯 ZigZag Ring 跌破掩盖线 ($R_{\mathrm{hide,bwd}} < 1$), 而 **MagiSparse 3-Stage 分层去重** (`2-Stage 0.228 / 3-Stage 峰值 0.147`) 将 $R_{\mathrm{hide,bwd}}$ 拉回 **`5.80x > 1`**. **`TopK-Union`** 内置 `< 100K` 饱和告警保护 (MSA2 Fig. 16: `64K` 下触发 `topk_union_saturated = true`, `f_eff = 0.96`; `512K+` 降至 `0.204`).

#### (3) 推理 `DP-Attention` 与 `PD Disaggregation` (`result.pd_disagg`)

- **`DP-Attention` + `AFD EP16`**: 当 `dp_attn_enabled = true` 时在 Tab 5 推理策略矩阵暴露 `dp_attn` 方案, 注意力侧跨卡 TP 通信归零 (`0 us`, `1.0x` KV, 满血 $G$ 与 MMA), MoE FFN 侧通过 EP / AFD INT8 Combine 掩盖.
- **PD 分离单请求 KV 迁移与 MFlashKV 尾块热启动 (`1M, H800 IB400G`)**:
  - 单请求全量跨机迁移量跨越 3 个数量级: `mha_64` **`1,920 GiB` (`FAIL`)** $\gg$ `gqa_8` **`136 GiB` (`WARN`)** $\gg$ `mla_v3` **`34.31 GiB` (`PASS`)** $>$ `msa2` **`18.20 GiB` (`PASS`)** $>$ `v4_csa` **`9.71 GiB`** $>$ `csa2` **`0.87 GiB`**.
  - 开启 MFlashKV SSD 卸载后, `MSA2` Prefill 无需迁移全量 `18.20 GiB`, 仅经 GPU RDMA 推送尾部 Top-k 并集热启动块 (`mflashkv_tail_warmup_mib <= 512 MiB`).
- **MSA2 App. A Eq. 28 Prefix-Cache 读带宽定律**:
  $$b_p = \frac{h}{1 - h}\, \mu_p\, s_{\mathrm{tok}} \le B_{\mathrm{io}}$$
  引擎输出 `h=50% / 80% / 90%` (`h90 > h80 > h50`) 读带宽需求及当前 RDMA 链路下的最大可行命中率 `h_max_rdma`. 默认 `pd_disagg_enabled = false` 保持原有 C7 完全不变; 开启后 (`pd_disagg_enabled = true`), `mha_64@1M` 将直接向 C7 上报 PD 迁移 `FAIL`.

#### (4) 6 大通信约束墙 (`result.comm_constraints`, Tab 5 Lens 3)

| 编号 (`id`) | 通信约束墙 | 核心判据与物理边界 |
| :--- | :--- | :--- |
| **CC1 (`cc1_tp_kv_dup`)** | TP KV 复制与 $G_{\mathrm{loc}}$ 塌缩墙 | $\mathrm{dup}_{\mathrm{KV}} = \mathrm{TP}\lceil H_{kv}/\mathrm{TP}\rceil / H_{kv}$ 与本地 MMA 行填充率 |
| **CC2 (`cc2_ulysses_heads`)** | Ulysses 头数下界与 KV 膨胀墙 | 约束 $\min_r q_r \ge \mathrm{CP}$ (含索引头 $H_I$) 及 MQA/MLA `CP` 倍 KV 复制 |
| **CC3 (`cc3_ring_overlap`)** | Ring / MagiSparse 通信掩盖墙 | 要求 Prefill/训练步级与反向掩盖比 $R_{\mathrm{hide}} \ge 1.0$ |
| **CC4 (`cc4_decode_latency`)** | Decode 小批延迟墙 ($\alpha$-bound) | 评估 Decode 单步集合通信占比与 PCIe-Only 延迟悬崖 |
| **CC5 (`cc5_scale_out_spill`)** | Scale-Up 域溢出至 Scale-Out RDMA 墙 | 核验 $P \le D_{\mathrm{SU}}$ (`72` NVL72 / `8` SXM / `1` PCIe) 与跨机 RDMA 衰减 |
| **CC6 (`cc6_pd_kv_transfer`)** | PD 分离 KV 迁移与 Prefix-Cache 带宽墙 | 核验单请求 RDMA 迁移/流水暴露 TTFT 与 Eq. 28 读带宽上限 $h_{\max,\mathrm{RDMA}}$ |

---

## 6. 内置 11 套架构预设与 23 款 GPU/NPU 校准基准表

### 6.1 内置 11 套注意力架构预设 (`ARCH_PRESETS`, H800 SXM / $B=1, N_q=1$ 校准, 按五族顺序排列)

| 预设 ID | 架构名称 (家族) | $(L, H_q, H_{kv}, G)$ | $(d_k, d_v)$ / Shared | 稀疏, 滑窗与索引配置 | 默认精度 (Fwd/KV/Bwd/Idx) | 1M KV (GiB) | Fwd Decode AI (精确 / 渐近) | 1M Prefill (PFLOPs) | Bwd SMEM `(128,64)` / `(64,32)` | SSD 4 KiB RAF |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `mha_64` | **MHA-64** (Dense) | `(60, 64, 64, 1)` | `(128, 128)` 独立 | 稠密 | `BF16/BF16/BF16/-` | `1,920.00` | `1.00 / 1.00` | `1,080.86` | `144-160 / 68 KiB` | `1.00x` |
| `gqa_8` | **GQA-8** (Dense) | `(68, 64, 8, 8)` | `(128, 128)` 独立 | 稠密 | `FP8/FP8/BF16/-` | `136.00` | `16.00 / 16.00` | `1,224.98` | `144-160 / 68 KiB` | `1.00x` |
| `swa_hybrid` | **SWA Hybrid** (SWA) | `(68, 64, 8, 8)` | `(128, 128)` 独立 | 3:1 (`51 SWA W=4K + 17 Full`, `W` 可调至 `8K`, 零索引) | `FP8/FP8/BF16/-` | `34.40` (`0.398` SWA; 纯 SWA `0.531`) | `16.00 / 16.00` | `313.41` (`3.91x`, cap `4x`; 纯 SWA `9.55`) | `144-160 / 68 KiB` | `1.00x` |
| `mla_v3` | **MLA V3** (Latent) | `(61, 128, 1, 128)` | 吸收 `(576, 512)` 共享; 训练 `(192, 128)` | 稠密 (支持切换吸收态) | `FP8/FP8/BF16/-` | `34.31` (理论 `576 B/L`; V3.2 `39.08`) | `483.39* / 483.56` | `2,747.20` | 训练非吸收 `176-192 / 84 KiB` (PASS); 吸收反事实 `432-448 / 212 KiB` (SPILL) | `1.333x` (奇素因子 9) |
| `dsa_v32` | **DSA V3.2** (Token-Sparse) | `(61, 128, 1, 128)` | 吸收 `(576, 512)` 共享 (`656 B + 132 B`) | `B_k=1, k=2048`, `H_I=64, C=1` ReLU 闪电索引 | `FP8/FP8/BF16/FP8` | `46.94` (`48,068 B/tok`) | `368.42 / 424.59` | `585.89` (`93.8%` 索引, cap `5x`) | `432-448 / 212 KiB` (SPILL, B300 2-CTA OK) | **`6.244x`** 对齐 (`7.220x` 随机偏移, `656 B`) |
| `msa_v1` | **MSA v1** (Block-Sparse) | `(41, 64, 4, 16)` | `(128, 128)` 独立 | `B_k=128, k=16`, `H_I=4, C=1` (109B 41L 基线; M3=60L) | `BF16/BF16/BF16/BF16` | `92.25` | `15.88 / 16.00` (`31.63` FP8) | `25.87` (`89.2%` 索引, cap `32x`) | `144-160 / 68 KiB` (KV-Outer `O_buf 256 GiB`) | `1.00x` (`64 KiB`/KV 组 BF16; FP8 `32 KiB`/组, 4 组独立合计 `256 KiB`) |
| `msa2` | **MSA2 M4** (Block-Sparse) | `(68, 128, 1, 128)` | `(256, 192)` 共享无旋转 | `B_k=16, k=128`, `H_I=16, C=4`, 2L 前瞻 + **MFlashKV 默认 ON** | `FP8/FP8/BF16/FP4s` | **`2.211` HBM** (逻辑 `18.20` / SSD 备份 `16.50`, 纯冷 `15.98`) | `387.46 / 448.00` | `54.95` (`69.7%` 索引, cap `112x`) | **`192-208 / 92 KiB`** (Q-Outer `O_buf 0 GiB`) | **`1.00x`** (`4,096 B`) |
| `v4_csa` | **V4 CSA** (V4 Compressed) | `(61, 128, 1, 128)` | `(512, 512)` 共享 + **VO-RoPE** (`584 B + 68 B`) | `C_kv=4`, `B_k=1, k=1024 + 128 SWA`, `H_I=64, C=4` | `FP8/FP8/BF16/MXFP4` | `9.714` (`163 B/tok/L`) | `347.36 / 448.88` | `156.64` (`87.7%` 索引, cap `64x`) | `400-416 / 196 KiB` (SPILL, VO-RoPE, 2-CTA OK) | `7.014x` (`584 B`) |
| `v4_hca` | **V4 HCA** (V4 Compressed) | `(61, 128, 1, 128)` | `(512, 512)` 共享 + **VO-RoPE** (`584 B`) | `C_kv=128` 稠密 + `128 SWA` (零索引器, 1M `T=8,320`) | `FP8/FP8/BF16/-` | **`0.276`** (`4.56 B/tok/L`, `B_max=57`) | `431.42 / 448.88` | `70.82` (`0%` 索引, `124.1x`, cap `128x`) | `400-416 / 196 KiB` (SPILL, VO-RoPE, 2-CTA OK) | 免卸载 (`0.00 MB`) |
| `csa2` | **CSA2 Flash** (V4.1-Flash) | `(40, 64, 1, 64)` (20E+20D, `d_model=5120`) | `(512, 512)` 共享 + **VO-RoPE** (`288 B + 68 B`) | `layer_topology`: `H_I=32`, 3 Enc Full + 1 Dec Full + 4 Reindex `16K` (`B_k=8, k=64 + 128 SWA`) | `FP8/FP4s/BF16/MXFP4` | **`0.872`** (`890 B/tok` 全局 + `2.58 MiB` SWA) | `263.20 / 455.11` (`MMA 50%`) | `8.37` (`80.7%` 索引, `344.2x`, cap `426.7x`) | `400-416 / 196 KiB` (Q-Outer `O_buf 0 GiB`, VO-RoPE) | 免卸载 (`0.00 MB`) |
| `custom` | **Custom** | `(64, 64, 8, 8)` | `(128, 128)` 独立 | `B_k=32, k=64`, `H_I=8, C=2`, 1L 前瞻 (`N=128K`) | `FP8/FP8/BF16/FP8` | `16.50` (`128K`) | `15.91 / 16.00` | `1.117` (`128K`, `50.4%` 索引) | `144-160 / 68 KiB` | `1.00x` |

> *注: (1) `mla_v3` 1M Decode AI 为 `483.39` (`128K`: `482.25`, `T=2048`: `412.02`). (2) **DeepSeek-V4 混合模型组合精确校验 (`update.md` Sec 7.4)**: `DeepSeek-V4-Pro` (`30 CSA + 31 HCA = 61L`) 1M 总 KV 精确为 `5,031.4375 B/tok` 全局 = **`4.918 GiB`** (`128K`: `0.618 GiB`); `DeepSeek-V4-Flash` (`21 CSA + 20 HCA + 2 SWA`) 全局为 `3,514.25 B/tok` = **`3.432 GiB`** (`3.435 GiB` 含 SWA). (3) 全部 11 套预设均包含完整 7 项 SWA/序列压缩/记录附加字节字段及 `cp_scheme: 'ring_splitkv'`, `scale_up_mode: 'auto'`.*

### 6.2 内置 23 款 GPU / NPU 与自定义硬件模板 (`HARDWARE_PRESETS`)

| 硬件 ID | 芯片型号 | 硬件象限 | VRAM (`GB`) | 带宽 (`GB/s`) | BF16 / FP8 / FP4 稠密峰值 (`TF`) | 拐点 $I^*$ (BF16 / FP8 / FP4) | SMEM / RF (`KiB`) | MMA $M$ | $R_{\mathrm{HW}}$ (BF16 / FP8 / FP4) | 互联与精度特性 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `vera_rubin_nvl72` | **NVIDIA Vera Rubin NVL72** | Flagship (次世代机柜旗舰) | `288` | `19,200` | `4000 / 17500 / 35000` | `208.3 / 911.5 / 1822.9` | `328 / 256` (+`288K` TMEM) | `128` | `256 / 1024 / 2048` | NVLink 6 `3000 GB/s` (NVL72), Vera C2C `1800 GB/s`, PCIe6 `100 GB/s`, `sm_107` / `FA4+` (`2-CTA 656K/576K`), `17.1 TExp/s` |
| `rubin_sxm` | **NVIDIA Rubin (HGX NVL8)** | Flagship (次世代节点旗舰) | `252` | `16,250` | `3850 / 16250 / 33750` | `236.9 / 1000.0 / 2076.9` | `328 / 256` (+`288K` TMEM) | `128` | `256 / 1024 / 2048` | NVLink 6 `3000 GB/s` (NVL8), PCIe6 `100 GB/s` (x86 主机无 C2C), 7/8 HBM4 堆叠, `sm_107` / `FA4+`, `16.5 TExp/s` |
| `gb300_nvl72` | **NVIDIA GB300 NVL72** | Flagship (液冷机柜旗舰) | `288` | `8,000` | `2500 / 5000 / 15000` | `312.5 / 625.0 / 1875.0` | `228 / 256` (+`256K` TMEM) | `128` | `240 / 480 / 1440` | NVLink 5 `1800 GB/s` (NVL72), Grace C2C `900 GB/s`, PCIe6 `100 GB/s`, 1400W `2x` SFU (`11.9 TExp/s`) |
| `b300_sxm` | **NVIDIA B300 SXM** | Flagship (新一代旗舰) | `288` | `8,000` | `2250 / 4500 / 15000` | `281.3 / 562.5 / 1875.0` | `228 / 256` (+`256K` TMEM) | `128` | `240 / 480 / 1600` | NVLink 5 `1800 GB/s`, PCIe6 `100 GB/s`, `2x` SFU (`10.7 TExp/s`), 256K TMEM |
| `gb200_nvl72` | **NVIDIA GB200 NVL72** | Flagship (液冷机柜旗舰) | `192` | `8,000` | `2500 / 5000 / 10000` | `312.5 / 625.0 / 1250.0` | `228 / 256` (+`256K` TMEM) | `128` | `512 / 1024 / 2048` | NVLink 5 `1800 GB/s` (NVL72), Grace C2C `900 GB/s`, PCIe5 `50 GB/s`, 1200W `1x` SFU (`5.5 TExp/s`) |
| `b200_sxm` | **NVIDIA B200 SXM** | Flagship (旗舰卡) | `192`* | `8,000` | `2250 / 4500 / 9000` | `281.3 / 562.5 / 1125.0` | `228 / 256` (+`256K` TMEM) | `128` | `512 / 1024 / 2048` | NVLink 5 `1800 GB/s`, PCIe5 `50 GB/s`, 原生 FP8/FP4 (DGX B200 可用 `180 GB`/卡) |
| `mi355x_oam` | **AMD Instinct MI355X** | Flagship (CDNA 4 旗舰) | `288` | `8,000` | `2517 / 5033 / 10066` | `314.6 / 629.1 / 1258.3` | `160 / 512` | `64` | `256 / 512 / 1024` | Infinity Fabric `1075 GB/s`, PCIe5 `50 GB/s`, `160K` LDS + `2x` SFU, MXFP4 |
| `h200_sxm` | **NVIDIA H200 SXM** | Flagship (HBM3e Hopper) | `141` | `4,800` | `989.5 / 1979 / -` | `206.1 / 412.3 / -` | `228 / 256` | `128` | `512 / 1024 / 2048` | NVLink `900 GB/s`, PCIe5 `50 GB/s`, `141G / 4.8 TB/s`, 无原生 FP4 |
| `mi300x_oam` | **AMD Instinct MI300X** | Flagship (CDNA 3 大显存) | `192` | `5,300` | `1307.4 / 2614.9 / -` | `246.7 / 493.4 / -` | `64 / 512` | `64` | `256 / 512 / 1024` | Infinity Fabric `896 GB/s`, PCIe5 `50 GB/s`, 仅 `64K` LDS 紧箍咒, 无 FP4 |
| `h800_sxm` | **NVIDIA H800 SXM** | Flagship (旗舰参考) | `80` | `3,350` | `989.5 / 1979 / -` | `295.4 / 590.7 / -` | `228 / 256` | `128` | `512 / 1024 / 2048` | NVLink `400 GB/s`, PCIe5 `50 GB/s`, 无原生 FP4 |
| `h100_sxm` | **NVIDIA H100 SXM** | Flagship (满血旗舰) | `80` | `3,350` | `989.5 / 1979 / -` | `295.4 / 590.7 / -` | `228 / 256` | `128` | `512 / 1024 / 2048` | NVLink `900 GB/s`, PCIe5 `50 GB/s`, 无原生 FP4 |
| `ascend_950dt` | **Ascend 950DT** | Flagship (推理旗舰) | `128` | `4,000` | `500 / 1000 / 2000` | `125.0 / 250.0 / 500.0` | `256 / 256` | `128` | `256 / 512 / 1024` | HCCS `400 GB/s`, PCIe5 `50 GB/s`, 原生 FP8/FP4 |
| `h20_sxm` | **NVIDIA H20 SXM** | **Q1 (高带宽极低算力)** | `96` | `4,000` | `148 / 296 / -` | `37.0 / 74.0 / -` | `228 / 256` | `128` | `256 / 512 / 1024` | NVLink `900 GB/s`, 极低拐点极易算力受限 |
| `rtx_pro_6000_bw` | **NVIDIA RTX PRO 6000 Blackwell** | **Q2 (96G 满血工作站)** | `96` | `1,792` | `503.8 / 1007.6 / 2015.2` | `281.1 / 562.3 / 1124.6` | `100 / 256` | `64` | `512 / 1024 / 2048` | 无 NVLink (PCIe5 `50 GB/s`), 96G GDDR7 ECC, 全速 FP32 累加, 无 TMEM |
| `rtx_pro_5000_bw` | **NVIDIA RTX PRO 5000 Blackwell (72GB)** | **Q2 (72G 工作站)** | `72` | `1,344` | `258 / 516 / 1032` | `192.0 / 383.9 / 767.9` | `100 / 256` | `64` | `512 / 1024 / 2048` | 无 NVLink (PCIe5 `50 GB/s`), 72G GDDR7 ECC (另有 48G 版), 原生 FP8/FP4 |
| `rtx_pro_4500_bw` | **NVIDIA RTX PRO 4500 Blackwell** | **Q2 (200W 中端工作站)** | `32` | `896` | `202.8 / 405.6 / 811.2` | `226.3 / 452.7 / 905.4` | `100 / 256` | `64` | `512 / 1024 / 2048` | 无 NVLink (PCIe5 `50 GB/s`), 32G GDDR7 ECC, 200W 低功耗 + 原生 FP8/FP4 |
| `l40s_pcie` | **NVIDIA L40S PCIe** | **Q2 (低带宽中高算力)** | `48` | `864` | `362.1 / 733 / -` | `419.1 / 848.4 / -` | `100 / 256` | `64` | `512 / 1024 / 2048` | 无 NVLink (PCIe4 `25 GB/s`), 低 SMEM, 极高拐点 |
| `rtx_5090` | **NVIDIA RTX 5090** | **Q2 (低显存 GDDR7)** | `32` | `1,792` | `209.5 / 419 / 838` | `116.9 / 233.8 / 467.6` | `100 / 256` | `64` | `256 / 512 / 1024` | 无 NVLink (PCIe5 `50 GB/s`), 原生 FP8/FP4, 低 SMEM |
| `rtx_4090` | **NVIDIA RTX 4090** | **Q2 (低显存消费卡)** | `24` | `1,008` | `165.2 / 660.6 / -` | `163.9 / 655.4 / -` | `100 / 256` | `64` | `256 / 1024 / 2048` | 无 NVLink (PCIe4 `25 GB/s`), 24 GB 显存 + 低 SMEM |
| `a100_sxm` | **NVIDIA A100 80GB SXM** | **Q3 (经典 Ampere 无 FP8)** | `80` | `2,039` | `312 / - / -` | `153.0 / - / -` | `164 / 256` | `64` | `256 / 256 / 256` | NVLink `600 GB/s`, PCIe4 `25 GB/s`, 无原生 FP8, 中间档 `164K` SMEM |
| `ascend_910b2` | **Ascend 910B2** | **Q3 (中低带宽无 FP8)** | `64` | `1,600` | `320 / - / -` | `200.0 / - / -` | `192 / 256` | `128` | `512 / 512 / 512` | HCCS `392 GB/s`, 无原生 FP8/FP4 (强制回退 BF16) |
| `a10_pcie` | **NVIDIA A10 PCIe** | **Q3 (双低无 FP8)** | `24` | `600` | `125 / - / -` | `208.3 / - / -` | `100 / 256` | `64` | `256 / 256 / 256` | 无 NVLink (PCIe4 `25 GB/s`), 无原生 FP8/TMA/PDL |
| `l4_pcie` | **NVIDIA L4 PCIe** | **Q3 (极端双低边缘卡)** | `24` | `300` | `121 / 242 / -` | `403.3 / 806.7 / -` | `100 / 256` | `64` | `512 / 1024 / 2048` | 无 NVLink (PCIe4 `25 GB/s`), `300 GB/s` 极端带宽墙 |
| `custom_hw` | **Custom Hardware** | Custom | `80` (可改) | `3,350` (可改) | 可自由覆写 | 实时计算 | 可自由覆写 | `64/128` | 可自由覆写 | 任意自定义下一代芯片假想规格 |

> *规格来源与微架构包络元数据说明 (`HARDWARE_PRESETS` 全部 24 条)*: 芯片显存, 带宽与稠密算力依据厂商公开数据手册与架构披露 (严格采用 **稠密 Dense TFLOPS**, 不含 2:4 结构化稀疏翻倍; *注: `b200_sxm` 列 `192 GB` 为单卡标称物理 HBM3e 规格, DGX B200 8 卡系统总物理规格 1,440 GB 对应单卡约 `180 GB` 可用口径; 运行时 `cudaMemGetInfo` 实际可分配 GiB 受固件/ECC/驱动预留影响, 应以实机查询为准). 每条硬件预设另附 **16 项微架构与互联元数据** (`arch_gen`, `fa_gen`, `tmem_kib`, `cta2_smem_kib`, `sfu_texps`, `sram_label`, `has_tma`, `has_2cta_mma`, `scale_up_proto`, `scale_up_lat_us`, `pcie_lat_us`, `envelope_note` + 新增 4 项 Scale-Out / 域字段: `scale_up_domain_size`, `scale_out_gbs`, `scale_out_lat_us`, `scale_out_proto`); 有效 SFU 平衡比 `R_HW`, 通信延迟系数与推荐 FA 代际为统一解析模型参数, 并非对全部 23 款芯片逐卡执行实机微基准校准.

---

## 7. 典型使用场景示例 (Worked Examples) 与二次开发指南

### 7.1 五个典型工程分析场景 (均为当前解析物理模型条件估算)

#### 场景 1: MSA v1 vs MSA2 全栈升级 A/B 对比 (Ascend 950DT, 1M 上下文)

1. 硬件选择 **Ascend 950DT**, 点击架构预设 **`MSA v1`**, 在第 02 组将前向与 KV 精度切至 `FP8`, 点击顶部 **"保存为基准 A/B 对比"**.
2. 点击架构预设 **`MSA2 M4`** (默认开启 MFlashKV SSD 卸载: `2.211 GiB` HBM 常驻 / `18.195 GiB` 逻辑 / `16.500 GiB` SSD 备份含热池 / `15.984 GiB` 纯冷), 切至 **Tab 6 (A/B 对比)** 与 **Tab 3 (训练反向)**:
   - **前向 Decode**: 精确 AI 由 `31.63` 跃升至 `387.46 FLOPs/B` (`12.25x`), 主核理论可达算力由 `125.0 TFLOPS` (受困 `12.5%` MMA 零填充) 满载至 `1,000.0 TFLOPS` (**`8.00x`**; 换算主核墙钟时间需除 `3.50x` 算量增幅得 `2.29x`, 不含索引器/通信/MoE).
   - **训练反向**: 遍历从 KV-Outer 翻转回 Q-Outer, $O_{\mathrm{buf}}$ 从 `256 GiB` 归零, Shared-KV 削减 `42.86%` FP32 原子写; 片上 SMEM `192-208 KiB` 稳居 `256 KiB` 墙内.
   - **体检评分**: MSA2 + MFlashKV 在 Ascend 950DT 上达成 **`6 PASS / 1 WARN / 0 FAIL`** (仅 C6 提示 Prefill 索引器算力占比 `69.7%` 处于 `[65%, 85%)` 警戒带, 与 Decode 零停顿独立判定; 且 Ascend 950DT 无硬件 TMA 单元, C5 不触发 TMA Fake Accumulator 警告).

#### 场景 2: 高带宽低算力卡 (NVIDIA H20) 上的 `BS = 1 -> BS = 8` 独立 Key vs 共享前缀对比

1. 硬件选择 **NVIDIA H20 SXM**, 加载 **`MSA2 M4`** (`N = 1M`), 查看 **Tab 2 (前向指标表)**:
   - `B = 1` 时单层总解码耗时 `58.83 us` (`0.79 us` 主干 + `58.04 us` 索引器, 索引器因 $1 \times 16 / 128 = 12.5\%$ 零填充撞上算力墙).
   - 将左侧第 02 组 **批大小 `B`** 拖动至 `8`:
     - **默认独立 Key 口径 (Independent-K)**: 8 条独立请求键矩阵各异, 无法共用单个 GEMM 右操作数, 单层线性增至 **`470.67 us`** (`6.35 us` 主干 + `464.32 us` 索引器, 相对吞吐 `1.00x`).
     - **共享前缀 Key 理论下界 (Shared-K)**: 若 8 条请求共享同一前缀 Key 使索引器行数 $8 \times 16 = 128$ 填满 `M = 128` Tile, 单层耗时降至 **`64.39 us`** (`6.35 us` 主干 + `58.04 us` 索引器), 综合解码吞吐达 **`7.31x`** (仅索引子项 `8.0x`; 同时注意 `B = 8` 常驻 HBM 达 **`17.69 GiB > 16 GiB`** 默认预算, 需调高预算或配合 CP 分片).
2. 作为对比, 保持 H20 并切至 **`MLA V3`**, 单层耗时高达 `986.7 us` (`61` 层单步 `60.19 ms`), 直观体现纯稠密高维吸收在低算力卡上的算力墙压力.

#### 场景 3: 24 GB 极端双低卡 (NVIDIA L4) 百万上下文选型与 `100 KiB` SMEM 诊断

1. 硬件选择 **NVIDIA L4 PCIe** (`24 GB / 300 GB/s / 100 KiB SMEM`), 依次点击 **`CSA2 Flash`** 与 **`MSA2 M4`**:
   - **`CSA2 Flash`**: 全模型 1M 仅 **`0.872 GiB`** (`890 B/tok` 全局 + `2.58 MiB` 局部 FP8 SWA), `16 GiB` 预算原生并发 **`18` 条**, 零 PCIe 卸载 (`0.00 ms`), 20E Prefill 算力下界 **`34.60 s`** / 三墙 Roofline **`72.01 s`** (局部 FP8+scale SWA 按 `528 B` 与 $B_r=128$ 摊销; 相比 MLA 算力下界 `3.15 h` / Roofline `9.94 h` 降百倍以上); 按 40L `layer_topology` (`32` 索引头, 3 Enc Full + 1 Dec Full + 4 Reindex), `B = 1` 完整主干单步 `0.652 ms` (仅解码器 20L `0.274 ms`; `B = 8` 完整主干 `5.22 ms`).
   - **`MSA2 M4`**: 切换到 **Tab 3**, 观察 `(128, 64)` 在 `100 KiB` L4 上报 `SPILL`, 而下方的 `(64, 32)` 双缓冲自动校核为 **`92.0 KiB <= 100 KiB` (OK)**; 若取消左侧第 01 组 `Shared-KV` 勾选, `(64, 32)` 立刻暴涨至 `116.0 KiB` 溢出, 直观验证 Shared-KV 对低端卡微调的关键价值.

#### 场景 4: 2M 上下文 32-bit TopK 边界与 PCIe Gen4 卸载诊断

1. 在 **`MSA2 M4`** 下将上下文快捷按钮切至 **`2M`**, 查看 **Tab 1 (约束 C6)** 与 **Tab 4 (索引诊断)**: 候选块总数达 `131,072 > 65,536 (2^{16})`, 实时触发 `17-bit` 32-bit 打包 TopK 溢出红警, 提示采用两级分段 TopK 或增大 $B_k$.
2. 将硬件切至 **NVIDIA L40S PCIe** (`PCIe Gen4 25 GB/s`), 上下文调回 `1M`, 在第 05 组开启 **SSD KV 卸载**: 对比 `LRU 命中率 = 0%` (`34.60 MB/step`, `1.384 ms`) 与 `93.8%` (`2.15 MB/step`, **`0.086 ms`**), 后者在低并发下可被 2 层前瞻窗口 (`812 us`) 掩盖; 含索引器耗时的全判据零停顿并发上限 `b_max_prefetch_zero_stall = 30` (纯取数 `547`, 受 16 GiB HBM 预算限制至 `B_max = 7`).

#### 场景 5: 多卡推理并行 TP/CP (Scale-Up vs PCIe-Only) 与 2D 可行多胞体分析

1. 硬件选择 **NVIDIA H800 SXM**, 加载 **`MSA2 M4`** (`N = 1M, B = 1, d_model = 7168`), 切至 **Tab 5 (`#tab-parallel`)**:
   - 对比 `TP=8` (`+700%` KV 逻辑复制冗余, 本地 $G_{\mathrm{loc}}$ 坍缩至 `16` 导致 MMA 跌至 `12.5%`, Decode 仅 `0.47x`, 拆分 Q/O 与复制 KV 带宽缩放下 Prefill **`1.93x`** Scale-Up / **`0.51x`** PCIe-Only, 关闭索引器 **`0.588x`**), `CP-Ulysses=8` (交换后本地复制 KV + 阻塞 All-to-All: SU **`2.494x`** / 关闭索引 **`0.823x`** / PCIe-Only **`0.861x`**, 通信占 `73.0%`) 与 `CP-Ring/SplitKV=8` (零 KV 复制, MFlashKV 单卡 HBM 驻留线性降至 `0.276 GiB` / 纯 HBM 基线 `2.27 GiB`, Prefill 理想线性 **`8.00x`**, 步级 $R_{\mathrm{hide,step}} = 14.75$ SU / `1.83` PCIe, 精确 $N_{\mathrm{hide}} = 19,455$; 高批 `B=8` 时串行 Decode `2.36x` vs 前瞻关键路径 `0.235x`).
   - 切换至 **NVIDIA RTX PRO 6000 Blackwell** (无 NVLink, PCIe5 `50 GB/s`), 观察 `#parallel-compare-grid` 左右两栏并排揭示 `8.1x - 30.4x` 带宽悬崖与 `6.9x - 12.2x` 延迟悬崖, 以及 `MLA V3` Split-KV 解码精确 `N_breakeven` 从 H800 Scale-Up `68,347` (`66.7K`) 被 PCIe-Only 推高至 `477,065` (`466K`; B300 `113,907 -> 1,053,757`); 切至 `MHA-64@H800` 验证全部 8 卡方案 OOM 时横幅显式标红 **`无可行方案 (全部超限)`** (并由 `solveMinCpForVram` 给出精确**纯 CP 最小卡数 `29` 卡**).
   - 在稀疏架构 **`MSA v1`** 上对比 `CP-Ring` (主分支 `R_step = 2.60x`, `n_hide_main = 2,683`) 与 **`CP-MagiSparse (-68.7%)`** 因果裁剪 (`R_step = 8.29x`, `n_hide_main = 1,878`; 整步均受未裁剪索引分支约束 `N_hide = 33,691`).
2. 切至 **Tab 2 (`#tab-roofline`)** 的 `#envelope-frontier-card`, 点击 **`2D 可行多胞体 (polytope_2d)`**: 直观对比 **H800 / GB200 FP8** Separate-KV 的定理 2.1 空集 (`area = 0`) vs Shared-KV 唯一**四边形**可行域 (`area = 4,481`, 无旋转值子域 `2,024`, 包含 MSA2 `(256, 192)`), 切换至 **GB300 / B300** 观察 `2-CTA (456K SMEM / 512K TMEM)` 将 FP8 多胞体扩至 **`175,665`** (NVFP4 分别为 **`105,489` / `85,733`**) 并解锁 `DSA V3.2 (576, 512)` / `V4 CSA (512, 512)` 与 `MLA` 吸收反事实, 再切至 **Vera Rubin NVL72** (`sm_107`, `328K SMEM + 288K TMEM`) 直观看到其在 `r_hw_fp8 = 1,024` 下首次打破 1-CTA Separate-KV 定理 2.1 空集 (`sep_1cta = 34,998`, `2-CTA = 205,908`).

---

### 7.2 二次开发扩展指南

#### 1. 添加新 GPU / NPU 芯片

打开 `js/presets.js`, 在 `HARDWARE_PRESETS` 数组 (位于 `custom_hw` 之前) 追加一个芯片对象即可, 下拉列表, 多卡 Roofline, 硬件包络前沿表, Tab 5 并行分析与 Tab 6 矩阵会自动识别:

```javascript
{
  id: 'next_gen_gpu',
  name: 'Next-Gen Accelerator SXM',
  short_name: 'NextGPU',
  quadrant: 'Flagship',
  quadrant_label: '旗舰卡 (高带宽高算力)',
  vram_gb: 288,
  bw_gbs: 12000,
  bf16_tflops: 3600.0,
  fp8_tflops: 7200.0,
  fp4_tflops: 14400.0,
  native_fp8: true,
  native_fp4: true,
  smem_kib: 256,
  rf_kib: 256,
  mma_m: 128,
  r_hw_bf16: 512,
  r_hw_fp8: 1024,
  r_hw_fp4: 2048,
  nvlink_gbs: 2400,
  pcie_gbs: 100,
  has_nvlink: true,
  interconnect: 'NVLink 2400 GB/s / PCIe6 100 GB/s',
  arch_gen: 'NextGen',
  fa_gen: 'FA4',
  tmem_kib: 256,
  cta2_smem_kib: 512,
  sfu_texps: 14.0,
  sram_label: '256K SMEM + 256K TMEM (2-CTA 512K)',
  has_tma: true,
  has_2cta_mma: true,
  scale_up_proto: 'NVLink 6',
  scale_up_lat_us: 1.5,
  scale_up_domain_size: 72,
  scale_out_gbs: 100,
  scale_out_lat_us: 3.5,
  scale_out_proto: 'IB XDR 800G',
  pcie_lat_us: 10.0,
  envelope_note: '下一代旗舰芯片包络边界模板',
  notes: '下一代假想芯片校准模板'
}
```

#### 2. 添加新注意力架构预设

在 `js/presets.js` 的 `ARCH_PRESETS` 数组中参照 `msa2` 或 `csa2` 新增条目 (`id`, `name`, `short_name`, `badge`, `description`, `config`, 含默认 `cp_scheme` 与 `scale_up_mode`), 顶部预设 Pills 栏将自动渲染新按钮并支持所有 6 个分析视图与 A/B 对比.

#### 3. 扩展自定义硬件约束或新分析维度

1. 在 `js/engine.js` 的 `computeAll()` 内扩展返回字段, 或向 `constraints` 数组新增标准结构对象 `{ id, index, name, short_name, kicker, direction, status, actual, limit, ratio, util_pct, headroom_pct, actual_str, limit_str, margin_str, formula, formula_latex, formula_live_latex, bottleneck_cause, hw_context, hw_mitigation, ref_doc, recommendation }`.
2. 若新增视图卡片或图表, 在 `js/charts.js` 追加渲染方法并在 `js/app.js` 的 `recalculate()` / `renderCharts()` 中绑定.
3. 在 `tests/verify_engine.js` 中为新芯片, 新预设或新约束补充 `assertClose` / `assert` 回归测试 (并在 `tests/verify_ui.js` 补充 UI/图表断言), 运行 `jsc` 或 `node` 确保全部 758 项引擎断言与 216 项真实表格/UI/SVG 套件零失败.
