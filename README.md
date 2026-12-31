# 耿同学学术诚信筛查工具包

[English version](README_EN.md)

本仓库是 [wooly99/geng-academic-fraud-detector](https://github.com/wooly99/geng-academic-fraud-detector) 的升级 fork。上游项目提供了以「耿同学六式」组织的 Agent Skill；本 fork 把它扩展为**可执行、可复核证据**的 Python 筛查工具包，并保留升级后的 Agent Skill。

灵感来源于「耿同学讲故事」。耿同学强调对照原图、核对数据和给出证据链。本工具继承这一方向，但所有自动输出都只是**筛查信号**，不是学术不端定论。

## 本 fork 升级了什么

- 从“只靠提示词阅读 PDF”升级为可运行脚本：图像取证、统计核对、文献元数据检查、统一 CLI。
- 图像模块可提取 PDF 内嵌图，拆分浅色/深色显微网格，检测旋转/翻转/裁剪及局部视野重叠，并给出面向连续色调图像的 ELA 与接缝信号。v1.1.0 增加同页重复提取去重、统计图分流，以及跨图 RootSIFT 描述子检索，以发现部分裁剪重叠。
- 统计模块实现 GRIM、GRIMMER、statcheck 风格 p 值重算、末位数字、相同 SD、列间恒定差值、源数据重复扫描、Table 1 人数/百分比核对和 p 值聚集检查。源数据扫描支持长度略有差异的序列对齐、小数部分模板化重复，以及按工作簿/工作表汇总的末位数字检查。稀疏 `.xlsx` 用流式 XML 读取；超过 2,000 行的长列改走 O(N) 分层筛查，并记入 `large_sheets_tiered_screened`。v1.2.0 增加均匀白噪声指纹 `synthetic_uniform_noise`（提示性线索）和 PRNG 种子反演 `prng_seed_match`（高严重程度数值复现）。v1.2.1 收紧自身 DOI 清理、`.xlsx` 数值解析，以及连续测量场景下的 GRIM / GRIMMER 适用条件。
- 图像复用对会额外输出对齐后的像素差分图。可选读取已解析的 MinerU 目录或本地 MinerU API；默认关闭，失败时回退到 PDF 解析。
- 文献模块查询 Crossref 与 PubMed，生成 PubPeer 检索链接，并在超时、离线、限流时优雅降级。
- 提供中英双语 README 与使用说明，以及 pytest 自动化测试。
- Skill 要求智能体运行脚本、目视复核对比图，并遵守“信号 ≠ 证明”的护栏。

## 检测维度（耿同学六式）

| 式 | 名称 | 本工具做什么 |
|----|------|----------------|
| 一 | 图片复用 | 感知哈希、SSIM、互相关、可选局部特征匹配（含翻转），输出并排对比图与对齐差分图 |
| 二 | 数据异常 | GRIM、GRIMMER、末位数字、相同 SD、列间关系、源数据重复/模板化小数、均匀白噪声指纹、PRNG 种子反演、Table 1 计数核对 |
| 三 | 图片拼接 | 连续色调图像的 ELA 异常评分、垂直/水平接缝与背景噪声不连续 |
| 四 | 统计异常 | 由 t / F / χ² / r 重算 p 值，检查决策性差异与 p 值聚集 |
| 五 | 产出与时间线 | PubMed 发表时间与作者近年文献量的粗粒度检查 |
| 六 | 引用与方法学 | DOI/PMID 解析、Crossref 撤稿/更正、参考文献 DOI、PubPeer 链接 |

## 安装

### Agent Skill

```bash
npx skills add https://github.com/erongcao/geng-academic-fraud-detector
```

### Python 工具包

需要 Python 3.10+。

```bash
git clone https://github.com/erongcao/geng-academic-fraud-detector.git
cd geng-academic-fraud-detector
python3 -m pip install -r requirements.txt
# 可选
python3 -m pip install -r requirements-optional.txt
python3 -m pip install -r requirements-dev.txt
```

核心依赖：`pymupdf`、`pypdf`、`Pillow`、`numpy`、`scipy`、`requests`、`openpyxl`。`opencv-python-headless` 为可选增强（见 `requirements-optional.txt` 或 `cv` extra），用于 SIFT/AKAZE/ORB 局部特征匹配；未安装时自动回退到哈希与 SSIM/NCC。MinerU 不是依赖，需用户自行安装。

## 快速开始

```bash
python3 scripts/analyze_paper.py paper.pdf --out-dir out/paper --skip-network
python3 scripts/analyze_paper.py paper.pdf --out-dir out/paper --skip-network --source-data source.xlsx
```

有网络时可去掉 `--skip-network`，以查询 Crossref、PubMed 和 PubPeer 页面可达性。

输出包括：

- `out/paper/report.json`
- `out/paper/report.md`
- `out/paper/images_module/` 提取图、对比图、对齐差分图、ELA 热图
- `out/paper/stats_module/stats_checker.json`
- `out/paper/lit_module/lit_checker.json`

更完整的命令与标记解释见：

- [docs/USAGE_ZH.md](docs/USAGE_ZH.md)
- [docs/USAGE_EN.md](docs/USAGE_EN.md)

## 模块用法

```bash
python3 scripts/image_forensics.py paper.pdf --out-dir out/images
python3 scripts/stats_checker.py --pdf paper.pdf --csv table.csv --out-dir out/stats
python3 scripts/lit_checker.py --doi 10.xxxx/xxxxx --out-dir out/lit
python3 scripts/analyze_paper.py paper.pdf --out-dir out/full --render-pages
```

## 输出格式

`report.json` 含 `screening_only: true`、六式维度映射、每条 finding 的位置/严重程度/证据/产物路径。严重程度表示**人工复核优先级**，不是不端等级。

`report.md` 按六式列出信号，并附人工复核清单与免责声明。

## 测试

```bash
python3 -m pytest
```

测试使用合成图像和合成 PDF，覆盖精确/旋转/翻转/裁剪复用、差分图、接缝与 ELA 信号、空白条带过滤、GRIM、GRIMMER、源数据重复、不等长恒定差值、模板化小数、源数据末位数字、大表分层筛查与索引比较、整数步长噪声过滤、人数/百分比核对、MinerU 目录读取与回退、p 值重算、列差、末位数字、文献解析与 mock API，以及 `--skip-network` 端到端冒烟。v1.0.1 还覆盖 DOI 粘连清理、参考文献页码误报过滤、连续临床指标的 GRIM 跳过、末位数字效应量阈值、统计列/自分割噪声过滤，以及 UMAP 图和多通道免疫荧光拆分过滤。v1.1.0 覆盖跨图部分裁剪 RootSIFT 检索、父子面板去重、Kaplan–Meier 排除、Table 1 裸整数分母与分期百分比排除、源数据自比较过滤、括号 DOI 清理和筛查等级校准。v1.2.0 覆盖均匀白噪声指纹、NumPy MT19937 / PCG64 与 Python `random` 的种子反演、空白行间隔下的多列连续抽取，以及正态/自相关序列的零误报。v1.2.1 覆盖出版商 DOI 后缀、粘连 `.The` / URL、`.xlsx` 命名空间与数值记号边界，以及连续百分比和实验测量均值的 GRIM / GRIMMER 跳过。

上游示例报告仍保留在 [test/example-report.md](test/example-report.md)，用于说明早期纯提示词 skill 的输出形态。该示例讨论的是一篇已公开撤稿论文；本 fork 的自动测试不依赖真实论文。

## 局限

- 自动比对可能把相似构图、合法重复对照或压缩伪影标为候选。
- GRIM / GRIMMER 假定整数尺度数据，并跳过连续百分比、物理单位和实验/形态计量均值。
- Carlisle 基线均衡检验未实现。
- MinerU 需用户自行安装并启动，默认关闭。
- 统计重算默认双侧检验，并依赖文本解析质量。
- 扫描件、低分辨率图和严重裁切会降低召回。
- 网络接口失败只记录警告，不构成论文问题。
- 本工具不能获取未公开的原始数据。

## 学术诚信声明

- 仅供学术讨论、教学和人工复核辅助。
- 筛查信号不是指控依据，更不是最终认定。
- 请勿根据单一信号公开指控研究者。
- 最终认定属于期刊、机构与正式调查程序。
- 使用者应尊重名誉权，并核对原始证据。

## 归因与许可

- 上游： [wooly99/geng-academic-fraud-detector](https://github.com/wooly99/geng-academic-fraud-detector)
- 精神来源：耿同学讲故事
- 本 fork： [erongcao/geng-academic-fraud-detector](https://github.com/erongcao/geng-academic-fraud-detector)
- License: [MIT](LICENSE)
