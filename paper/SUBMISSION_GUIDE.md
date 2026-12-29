# Leonida-4D 顶会论文编译、投稿路线与合规发布指南 (ICCV 2027 & NeurIPS 2027)

本指南涵盖 **Leonida-4D (v4.1)** 严格 8 页顶会双盲投稿主文（`iccv2027_main.tex` → `Leonida-4D_ICCV2027_8p.pdf`）、完整匿名补充材料（`iccv2027_supp.tex` → `Leonida-4D_ICCV2027_Supp.pdf`）、一键 Overleaf 精简投稿包（`Leonida-4D_ICCV2027_Overleaf_Upload.zip`），以及从 `19,768` 帧 v4.1 里程碑冲刺 **ICCV 2027** 与 **NeurIPS 2027 D&B** 的完整实操清单。

---

## 1. Overleaf 与本地 TeXLive 一键编译说明

`iccv2027_main.tex` 与 `iccv2027_supp.tex` 均采用标准 CVF/ICCV 双栏几何（`letterpaper`, `10pt` Times, `textwidth=6.875in`, `textheight=8.875in`, `columnsep=0.3125in`），**零非标 `.sty`/`.bst` 依赖**，上传 Overleaf 即可直接编译出印刷级 PDF。

### 1.1 Overleaf 一键上传编译（推荐）
1. 直接上传打包好的 **`Leonida-4D_ICCV2027_Overleaf_Upload.zip`**（仅包含 `iccv2027_main.tex`、`iccv2027_supp.tex`、`references.bib` 以及两份 `.tex` 实际引用的矢量 PDF / 高清 PNG 图表，体积精简且 100% 匿名无泄密）。
2. 在 Overleaf 选择 **New Project → Upload Project**，上传该 ZIP。
3. 在 **Menu → Compiler** 保持默认 `pdfLaTeX`：
   - 编译主文：将 **Main document** 设为 `iccv2027_main.tex` → 点击 **Recompile**（正文严格 **8 页**，参考文献从第 9 页起始）。
   - 编译补充材料：将 **Main document** 设为 `iccv2027_supp.tex` → 点击 **Recompile**（含完整 6 物体 216-rollout SAPIEN 表、440-rollout 反事实表、全量 3-seed Exp 1/2/3/5 表、Exp 4 详表、v4.1 Datasheet & Track B Parquet Schema）。
4. 待 CVF 官方发布 ICCV 2027 Author Kit 后，仅需按 `iccv2027_main.tex` 顶部注释将 `geometry`/`titlesec` 块替换为 1 行 `\usepackage[review]{iccv}` 并填入官方分配的 `Paper ID` 即可无缝提交。

### 1.2 本地 TeXLive / Linux 命令行编译
```bash
# 编译 8 页主文
pdflatex -interaction=nonstopmode iccv2027_main.tex
bibtex iccv2027_main
pdflatex -interaction=nonstopmode iccv2027_main.tex
pdflatex -interaction=nonstopmode iccv2027_main.tex

# 编译匿名补充材料
pdflatex -interaction=nonstopmode iccv2027_supp.tex
bibtex iccv2027_supp
pdflatex -interaction=nonstopmode iccv2027_supp.tex
pdflatex -interaction=nonstopmode iccv2027_supp.tex
```

---

## 2. v4.1 核心量化里程碑（已全面固化进主文与补充材料）

- **全量安全日常数据规模**：**`19,768` 安全日常帧 / `609` 序列 / `55` 套 Float32 $360^\circ$ 线性 HDRI**（覆盖全部 7 种光照天气；`19,693` 严格清单安全帧 / `19,485` QA 通过帧）。
- **v4.1 纯原生 4 阶段长程任务与 $360^\circ$ 抗穿墙探针**：
  - `v4lh` 4 阶段长程剧集：**`119 / 121` 通过 QA 门控（`98.35%`）**，`12,574` 总帧（`12,366` QA 通过帧），**`110 / 121`（`90.91%`）严格 `0.0%` 穿墙**，中位重投影误差 **`0.75 px`**，中位舞台净空 `1.70 m`，中位躯干间距 `1.34 m`。
  - 同步采集 **`120` 组 `v4mv`**（$2\times\text{EGO}+8\times\text{EXO}$ 10 相机穹顶，`1,200` 帧）与 **`120` 组 `v4mac`**（16 视角 `<0.28 mm/px` 双环微距扫描，`1,920` 帧）。
- **656 次真实 SAPIEN 3.0.3 PhysX 240Hz 物理抓取验证**：
  - **v4 三重应力稳定性审计（`216` 次仿真，6 个日常水密 CAD 物体）**：`Static-Pen FAIL`（`12.976 mm` 穿模 / `100.0%` 掉落 / `0.0%` 通过）→ **`Native+Stage-C PASS`**（**`0.000 mm` / `0.0000 cm³` 零穿模**、`4.88/5` 接触手指、`ε=0.0676`、掉落率 `12.5%`、通过率 **`87.5%`**、中位漂移 `9.29 mm`；4/6 物体全应力 `100%` 通过）。
  - **反事实 CAD 重力验证（`440` 次仿真，5 个水密 CAD 物体含 2 未见几何）**：掉落率直降 **`8.9×`**（`81.4% → 9.1%`，Thick Action-Cam 与未见 Soda Can 均 **`0.0%` 掉落**），1 秒中位质心漂移直降 **`494×`**（`2426.9 → 4.91 mm`）。
- **五大基准全量 3-Seed (`42 / 123 / 2027`) 统计严谨性**：
  - **Exp 1 (Sim2Real 人体分割)**：`mixed_20` 在真实 CORE4D 达 **`0.8671 ± 0.0014`**，同时治愈未见室外/夜景遗忘 **`+15.65 ± 0.41 pp`**（霓虹夜 **`+26.90 ± 1.12 pp`**）。
  - **Exp 2 (多任务深度+法线+掩码)**：量化 EGO 视场尺度漂移（中位缩放恢复 **`5.93 ± 0.18×`** / 多任务 `6.32 ± 0.40×`），过阴法线中位误差 `11.98° ± 0.64°`，跨场景 `bm08` 掩码协同增益 `+0.99 ± 0.70 pp`（vs D+N）/ `+3.27 ± 5.20 pp`（vs D-only）。
  - **Exp 3 (多视角 3D 几何与 SE(3) FiLM)**：1→8 视角三角化误差 **`67.77 → 6.47 mm`**（`8+EGO` 达 `100%` 覆盖与遮挡恢复）；SE(3) FiLM 将未见跨视角 3D 误差降低 **`-15.98 ± 7.36%`**（近基线 `<30°` 降低 **`-36.30 ± 7.73%`**）。
  - **Exp 4 (生产级 SAM3 手部模型零样本压力测试)**：特写 `0.8891` IoU 与 `0.0%`（`0/15`）无手误检，揭示 `-22.1 pp` 左右手不对称与多人 2-slot 崩塌。
  - **Exp 5 ($2\times2$ 因果接触消融)**：水密网格 × Stage-C 精确 SDF 呈现显著超加性协同（`+0.2208 ± 0.0298` AUPRC / `+0.3195 ± 0.0117` F1），未见物体×未见光照 3D AUPRC 提升 **`3.10×`**（`0.1657 ± 0.0105 → 0.5134 ± 0.0155`），指尖 MAE 降至 **`0.56 ± 0.01 mm`**（`12.8×`），穿模伪接触率从 `100.0% → 8.50 ± 0.52%`，反事实 CAD 多样性再贡献 **`+24.5%`** 相对增益。
- **Track B 零游戏像素公开 Parquet**：`17,230` 行（6 个标准化 PyArrow 配置 + `croissant.json` MLCroissant 1.0 + 11 个水密参数化 CAD `.obj` 网格 + 开源 SAPIEN Vulkan RT 渲染图与视频，安全审计 `0/300` 违规）。

---

## 3. 顶会投稿选型与时间线规划

| 顶会与赛道 (Venue & Track) | 关键截稿日期 (Target Deadline) | 核心审稿偏好 | Leonida-4D v4.1 核心杀手锏 | 推荐策略 |
| --- | --- | --- | --- | --- |
| **ICCV 2027** (Main Conference — 3D / Human / Datasets) | **2027 年 3 月 11 日**（Abstract 约提前 1 周） | 严苛 8 页正文、3-seed 统计严谨性、几何/物理闭环因果消融、矢量图表质量 | 完整 8 页主文 + 独立匿名补充材料；`19,768` 安全帧 + `656` 次真实 SAPIEN PhysX 240Hz 验证 + Exp 1/2/3/5 全量 3-seed `mean ± std` + $2\times2$ 超加性因果消融 | **首选主攻目标（即刻可投架构）** |
| **NeurIPS 2027 Datasets & Benchmarks (D&B) Track** | **2027 年 5 月中旬**（2027-05） | 大规模数据集生态、Gebru Datasheet、MLCroissant 1.0、Parquet 即拉即用、伦理与版权双轨合规 | 零游戏像素 **17,230 行 Track B Parquet** + `croissant.json` + 完整 v4.1 Datasheet + 严格 `safe_everyday_hoi` 政策 + 进一步扩展全量 19.7K 帧上的 Sim2Real 缩放曲线（Scaling Law） | **ICCV 后最优数据集主战场 / 扩容升级版** |
| **CoRL 2027** (Robot Learning) | **2027 年 5 月下旬** | 具身灵巧操作、物理仿真闭环验证、真机迁移潜力 | `656` 次 SAPIEN 3.0.3 PhysX 240Hz 三重应力抓取验证 + 反事实开放 CAD 替换 + Stage-C 精确 SDF 接触物理求解器 | **机器人方向高契合备选** |

---

## 4. 严格双盲审稿、内容安全与双轨版权合规清单

投稿前必须逐项确认并自动化核验：

- [x] **零泄密双盲匿名（Double-Blind Clean）**
  - `iccv2027_main.tex`、`iccv2027_supp.tex` 及所有编译 PDF 文本中 **0 次**出现作者姓名、所属高校/机构、GitHub/HF 账号或组织名、个人邮箱、内部主机名、私有内网 IP、非官方构建代号或内部模型编号。
  - 仿真环境统一表述为 *"a modern commercial ray-traced open-world engine (RAGE 9 / GTA VI)"*；Exp 4 基线统一表述为 *"a production prompt-free bilateral hand segmentation model based on SAM 3"*。
  - 所有嵌入图片均已核查无内部编号或个人路径横幅。
- [x] **严格 `safe_everyday_hoi`-Only 内容安全政策（零武器 / 零暴力）**
  - 全链路强制执行自动化内容安全过滤：所有涉及枪械、换弹、武器操作或近身格斗的模拟器片段均标记为 `restricted_combat_weapon`，**100% 剔除出所有训练切分、所有 SMPL-X/MANO 与 SAPIEN 物理重定向管线、全部公开 Parquet 数据表、代码 Demo 以及论文展示图**。
  - 公开释放与论文展示严格限定在纯日常人机交互（`safe_everyday_hoi`：智能手机操作、咖啡餐食、工具箱搬运、车间维修、保洁园艺、健身补水、日常多人社交与导航）。
- [x] **双轨知识产权与零专有资产合规（Dual-Track Responsible Release）**
  - **开源代码（Apache 2.0）**：仅分发原创 C++/Python 采集、3D 解析、Stage-C Exact-SDF 物理求解与基准评测代码，**零**游戏可执行文件、着色器、原始网格或贴图。
  - **Track B 公开数据轨（CC BY-NC 4.0，`17,230` 行 Parquet + MLCroissant 1.0）**：仅含派生 3D 骨架轨迹、标定相机矩阵、6-DoF 紧致 OBB、11 个自建参数化水密 CAD `.obj` 网格及开源 SAPIEN/Blender 渲染图与视频，**零游戏像素**，可直接公开托管于 HuggingFace。
  - **Track A 非商业学术轨**：原始多模态 G-buffer 仅限受控非商业学术复现，严禁商用训练或转售，保留版权方归属声明与快速下架响应通道（Takedown Policy）。
