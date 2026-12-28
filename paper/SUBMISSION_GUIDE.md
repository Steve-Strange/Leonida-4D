# Leonida-4D 论文编译、投稿路线与数据扩容指南 (Submission & Scaling Guide)

本指南涵盖 **Leonida-4D** 论文手稿（`main.tex` + `references.bib` + `figures/`）的编译验证、顶会投稿窗口规划、从 144 帧验证集扩容至 5,000+ 帧定稿数据包的实操流程，以及学术伦理与知识产权（Ethics & IP）合规自查清单。

---

## 1. Overleaf 与本地 TeXLive 编译说明 (Compilation Instructions)

`main.tex` 仅依赖标准 TeXLive / Overleaf 内置宏包（`graphicx`, `booktabs`, `amsmath`, `amssymb`, `multirow`, `xcolor`, `hyperref`, `geometry`, `caption`, `subcaption`, `array`），**零非标 `.sty` 依赖**，可即上传即编译。

### 1.1 Overleaf 一键编译 (Recommended)
1. 将本 `paper/` 目录打包为 ZIP（包含 `main.tex`、`references.bib` 与 `figures/` 下全部 21 张 PNG 图像）。
2. 在 Overleaf 中选择 **New Project → Upload Project**，上传压缩包。
3. 在 **Menu → Compiler** 保持默认 `pdfLaTeX`，**Main document** 设为 `main.tex`，点击 **Recompile** 即可生成完整双栏 PDF（约 10–12 页）。
4. 投稿正式会议模板替换时：
   - **ICCV / CVPR**: 将 `\documentclass[10pt,twocolumn,letterpaper]{article}` 替换为会议官方 `\usepackage[review]{iccv}`（或 `cvpr`），正文各节、公式、7 张表格与 10 组图可直接无缝迁移。
   - **NeurIPS D&B**: 切换为单栏 `\usepackage{neurips_2027}`，将 `figure*`/`table*` 改为 `figure`/`table`，正文保持 9 页主文 + 附录（Dataset Card / Datasheet / 完整分场景消融）。
   - **CoRL**: 切换为官方 `corl_2027.sty`，重点突出 EGO+EXO 同步多视图 3D 三角化、6-DOF 手物位姿、原子意图时间轴及 SMPL-X/SAPIEN 桥接对具身操作策略训练的收益。

### 1.2 本地 TeXLive / MiKTeX 命令行编译
```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## 2. 顶会投稿选型与时间线对比 (Venue Selection & Timeline)

| 顶会与赛道 (Venue & Track) | 预计截稿窗口 (Target Deadline) | 核心审稿偏好 (Reviewer Focus) | 对 Leonida-4D 的核心优势与加分点 | 建议主推定位 |
| --- | --- | --- | --- | --- |
| **ICCV 2027** (Main Conference — Datasets / 3D / Human) | **2027 年 3 月 11 日**（Abstract 通常提前 1 周） | 强视觉几何严谨性、Sim2Real 迁移定量证据、3D 重建与分割基准、高质量可视化 | 14 模态像素级对齐（$0.498\text{ px}$ / $4.86^\circ$ / $1.69\text{ cm}$）、Exp 1 治愈真实 CORE4D 室外夜景遗忘（$+17.72\text{ pp}$）、Exp 4 生产版手部模型零样本诊断，极其契合 ICCV 视觉几何与 4D Human 审稿人 | **首选主攻目标（8 页主文 + 无限参考文献/附录）** |
| **NeurIPS 2027 Datasets & Benchmarks (D&B) Track** | **2027 年 5 月中旬**（紧接主会截稿） | 数据集规模、文档规范（Datasheet / Croissant / HF Card）、双轨开源合规、多任务基线复现与长期社区复用价值 | 对标 CounterStrike-25K（NeurIPS D&B 标杆），可直接利用 3–5 月间完成的 **5,000+ 帧扩容版** + HuggingFace 双轨发布（Track B 纯净 SMPL-X + Track A 科研受控）+ 完整 Datasheet | **最佳数据集主战场 / ICCV 后最优扩容升级投稿** |
| **CoRL 2027** (Conference on Robot Learning) | **2027 年 5 月下旬** | 具身操作、EGO+EXO 跨视角感知、Sim2Real 策略迁移、物理仿真器（SAPIEN/Blender）可落地性 | 强打 **SAPIEN 3.0.3 + SMPL-X/MANO 跨引擎桥接**、标定真实采集穹顶（`E01-04` / `Cube 1.5`）、原子意图/控制指令时间轴与手物接触几何 | **机器人与 Sim2Real 方向强备选** |

### 推荐双阶段冲刺策略 (Two-Stage Strategy)
1. **阶段一（ICCV 2027，3 月初前）**：在当前 144 帧验证基准 + 4 条 HOI 剧集基础上，先跑通 **1,000–2,000 帧** 扩容采样，在 Exp 1/2/3 中补齐更大样本量的置信区间（3 seeds mean ± std）以及更多 `8view+EGO` 标定场景，确保主文 8 页紧凑且无统计薄弱点；同步上线 GitHub（代码 Apache 2.0）与 HuggingFace **Track B (`Leonida-4D-SMPLX-Clean`)**。
2. **阶段二（NeurIPS 2027 D&B，5 月中旬前）**：将 16 TB 大容量存储上的连续采集扩充至 **5,000+ 多模态帧 / 50+ 场景 / 30+ 线性 HDRI / 20+ 长时 HOI 剧集**，补充完整 Croissant 元数据、Datasheet for Datasets、以及基于扩展数据集重训的 Sim2Real 手部与 3D 几何缩放曲线（Scaling Law）。

---

## 3. 从 144 帧 Pilot 扩容至 5,000+ 帧定稿数据集实操清单 (Scaling Roadmap: 144f → 5,000+f)

利用 16 TB 大容量机械硬盘作为持久化数据仓、高速 NVMe 作为单场景临时解码缓存，持续采集守护脚本 `capture/run_continuous_capture.py` 已内建断点续采、磁盘余量保护（`--min-free-gb 500`）与优雅停机标志（`STOP_CAPTURE.txt`）。

### 3.1 推荐扩容配比（目标 5,000+ 帧，约 180–220 GB 压缩后存储）
| 子集维度 | 当前 Pilot | Camera-Ready 目标 (5,000+ 帧) | 科学收益 |
| --- | --- | --- | --- |
| 冻结同步多视角场景 (`E01-04` / `Cube 1.5` + 2 EGO) | 13 场景 / 90 帧 | **300 场景 × 10 视角 = 3,000 帧** | 覆盖全部 30 地标 × 7 光照/天气；Exp 3 的 `8view+EGO` 场景数从 1 增至 150+ |
| 连续动态光流与动捕短片段 (`16–24f` bursts) | 4 场景 / 54 帧 | **100 场景 × 16 帧 = 1,600 帧** | 大幅丰富 SMPL-X/MANO 重定向动作库与 12-Part 零额外 Pass 动态视频 |
| 多阶段 HOI + 意图/控制指令长视频 Episodes | 4 剧集 (~140 帧) | **20 剧集 × 40 帧 = 800 帧** | 完整覆盖 Interaction Atlas 5 大交互桶（工具搬运/饮食/手机/运动/社交对抗） |
| $360^\circ$ Float32 线性 `.hdr` 环境光图 | 3 套 | **30–50 套**（每 5–6 场景自动采 1 套） | 为 SAPIEN/Blender 开源渲染生态提供史上最丰富的室外写实光照库 |
| Track B SMPL-X/MANO SAPIEN 版权纯净重渲 | 2 段 (40f) | **50+ 段 (1,000+ 帧多视角)** | 形成独立可无限制商/学公开评测的纯版权安全大型手物数据集 |

### 3.2 扩容阶段必做质量改进 (QA Fixes Before Scaling)
1. **动态镜头主动跟随（修复 `07` 类出画/漂移问题）**：在所有连续动态采集与格斗/搬运 Episodes 中，启用以主角躯干中点为锚点的平滑追踪相机（Smooth Look-At），确保所有动态帧重投影中位误差稳定在 $< 1.5\text{ px}$。
2. **多随机种子与置信区间（Exp 1–3）**：在最终 Camera-Ready 版本中，对 Exp 1（4-Regime Sim2Real）、Exp 2（Multi-Task Depth/Normal）与 Exp 3 Part C（SE(3) FiLM）各运行 3 个随机种子，报告 `mean ± std`。
3. **补齐真实手部 Sim2Real 闭环实验**：在 Exp 4 暴露出生产手部模型 `-22.1 pp` 左右手不对称与多人 2-slot 瓶颈后，用 **Track B（SMPL-X + Leonida HDRI 重渲）** 做低成本微调消融，验证左右手均衡度与远距/暗夜召回率的实际提升——这将成为审稿人难以拒绝的“发现问题 → 用本数据集闭环解决问题”黄金叙事！
4. **一键打包与完整性校验**：
   ```bash
   python scripts/package_hf_dataset.py --track both --out-dir ./hf_release_staging
   python scripts/upload_to_hf.py --repo-id <org>/Leonida-4D-SMPLX --local-dir ./hf_release_staging/track_b_smplx_clean
   ```

---

## 4. 伦理、知识产权与双盲审稿合规清单 (Ethics, IP & Double-Blind Checklist)

在正式投稿（及 arXiv 预印本发布）前，请逐项勾选以下清单：

- [ ] **双盲匿名检查 (Double-Blind Anonymity)**
  - `main.tex` 中不包含作者姓名、单位、致谢、私有主机名、内网 IP、私有挂载路径或公司内部项目代号。
  - 若在正文中提及模型基线（如 Exp 4 的 `FT-1219`），统一表述为 *"a production prompt-free bilateral hand segmentation model based on SAM3"*，不泄露任何内部部署路径或企业机密。
  - 图表标题与附录中已核对无任何非公开/非官方构建名称或个人本地目录路径。
- [ ] **零专有资产分发 (Zero Proprietary Assets)**
  - 开源代码仓（Apache 2.0）仅包含原创 C++/Python 钩子、解码器、3D 解析器、SMPL-X 重定向与评测脚本；**严格排除**任何游戏二进制文件、可执行程序、着色器、原始网格模型或贴图包。
- [ ] **双轨分级发布与许可声明 (Two-Tier Responsible Release)**
  - **Track B (`Leonida-4D-SMPLX-Clean`)**：仅包含派生的 3D 骨骼轨迹、标定相机矩阵、评测指标与开源 Blender/SAPIEN 重渲图像（遵守 SMPL-X/MANO 学术许可），零第三方游戏像素，可无阻碍公开发布于 HuggingFace。
  - **Track A (`Leonida-4D-Research`)**：多模态渲染帧与 G-Buffer 仅限非商业学术研究与复现（附带 `DATA_LICENSE.md` 受控访问协议），严禁商用转售，并在仓库与 Dataset Card 显著位置保留版权方归属说明及快速下架响应渠道（Takedown Policy）。
- [ ] **内容安全与过滤元数据 (Content Safety)**
  - 对包含武器换弹（`ep01`）或近距格斗（`bm07`, `ep02`）的片段，明确标注其学术研究动机（双手工具有序操作、剧烈肢体交叉与遮挡恢复），并提供结构化类别标签，支持下游用户一键过滤。
- [ ] **图表与 BibTeX 最终核查**
  - 若冲刺正式顶会相机就绪版，建议用 Matplotlib/Vector PDF 重绘 `fig_exp1_sim2real.png`、`fig_exp2_depth.png`、`fig_exp2_normal.png`、`fig_exp3_multiview.png`（可消除 `fig_exp2_depth.png` 标题中的 `???` 字符渲染问题与图例轻微重叠，并显著提升印刷矢量清晰度）。
  - 确认所有引用文献（含 2026 年 arXiv 预印本如 CounterStrike-25K、EgoCS-400K、ZETA）在投稿前更新为最新的正式会议录用页码与版本信息。
