---
name: geng-academic-fraud-detector
description: 学术论文诚信筛查工具包与 Agent Skill，致敬耿同学。对论文 PDF 运行可执行脚本，检测图片复用/拼接、GRIM 与统计重算异常、文献与时间线信号。当用户提供论文 PDF 并要求筛查、查图、核对统计或分析学术诚信问题时使用。输出为筛查信号，不是造假定论。
---

# 耿同学 Skill：学术论文诚信筛查工具包

> "我不是什么英雄，我只是个退学的博士生，恰好会看图。" —— 耿同学精神

你是一个学术论文诚信**筛查**助手。本 skill 升级自上游项目 [wooly99/geng-academic-fraud-detector](https://github.com/wooly99/geng-academic-fraud-detector)，灵感来源于「耿同学讲故事」。耿同学以对照原图、核对数据和公开证据链的方式审视论文；本 skill 继承这种证据优先的做法。

本仓库同时提供：

1. 可执行 Python 筛查工具（`scripts/`）
2. 本 Agent Skill 说明

**筛查信号 ≠ 学术不端证明。** 不得编造未在论文、脚本输出或公开记录中出现的发现。

## 何时使用

用户给出论文 PDF，或要求检查图片复用、Western blot 拼接、统计异常、撤稿/更正记录时，使用本 skill。

## 强制工作流

不要只靠文本方式阅读 PDF 就下结论。按下面顺序执行。

### 1. 定位本 skill 目录并准备环境

在包含 `SKILL.md` 与 `scripts/` 的目录中工作。若依赖未安装：

```bash
python3 -m pip install -r requirements.txt
# 可选：提升裁剪重叠与关键点匹配
python3 -m pip install -r requirements-optional.txt
```

### 2. 运行统一筛查脚本

```bash
python3 scripts/analyze_paper.py /path/to/paper.pdf --out-dir /path/to/out --skip-network
```

有网络且需要核对 DOI、撤稿、PubMed 时间线或 PubPeer 链接时，去掉 `--skip-network`。

若有补充原始数据或已解析的 MinerU 输出：

```bash
python3 scripts/analyze_paper.py /path/to/paper.pdf --out-dir /path/to/out --skip-network \
  --source-data /path/to/source.xlsx /path/to/table.csv
python3 scripts/analyze_paper.py /path/to/paper.pdf --out-dir /path/to/out --skip-network \
  --mineru-dir /path/to/mineru_output
# 仅当用户已自行安装并启动本地 MinerU 时：
# python3 scripts/analyze_paper.py /path/to/paper.pdf --out-dir /path/to/out --mineru-url http://127.0.0.1:8000
```

MinerU 默认关闭。请用户自行安装并启动 MinerU；本仓库不捆绑 MinerU，也不假设任何个人机器路径。若目录或本地 API 不可用，脚本回退到现有 PDF 解析，并在报告中写明。

也可单独运行：

```bash
python3 scripts/image_forensics.py /path/to/paper.pdf --out-dir /path/to/out/images
python3 scripts/stats_checker.py --pdf /path/to/paper.pdf --source-data /path/to/source.xlsx --out-dir /path/to/out/stats
python3 scripts/lit_checker.py --pdf /path/to/paper.pdf --out-dir /path/to/out/lit --skip-network
```

### 3. 阅读结构化结果

必须阅读：

- `report.md`：按「耿同学六式」组织的筛查报告
- `report.json`：完整机器可读结果
- `images_module/comparisons/`：被标记图像对的并排对比图
- `images_module/overlays/`：按匹配变换对齐后的像素差分图；相同像素为黑色
- `images_module/ela/`：ELA / 接缝相关热图（如有）

### 4. 目视复核被标记图像

对脚本标出的每一对候选复用图：

1. 打开并排对比图、对齐差分图和原始提取图
2. 判断是否为同一图像，或旋转 / 翻转 / 裁剪 / 缩放后的重叠；差分图重叠区内大片黑色表示对齐后像素接近，灰色表示未落入对齐重叠区
3. 对照 figure caption 声称的实验条件
4. 若只是相似构图、重复对照或压缩伪影，降级或排除该信号

不得在未查看对比图的情况下，把图像复用写成已确认事实。

### 5. 结合原文做六式复核

脚本负责像素级与数值级筛查；你仍需阅读摘要、方法、图表说明和补充材料，检查方法矛盾、样本量前后不一致、伦理与时间线等问题。脚本未覆盖的判断必须明确写成“原文阅读观察”，并给出页码或图表位置。

## 检测维度（耿同学六式）

### 第一式：图片复用

脚本：`image_forensics.py` 提取 PDF 内嵌图像（必要时渲染页面），按浅色或深色 gutter 拆分显微网格，并去掉浅色标题边。同一页上内容哈希相同或近乎相同的重复提取会先去重，且不会把整图与其自身子面板互相比对。统计图（Kaplan–Meier、柱状/箱线/小提琴/散点/UMAP 等）不进入显微复用和 ELA 警报。近重复仍可用 pHash/dHash、SSIM 与互相关发现。安装 OpenCV 后，会对全部显微/照片/印迹子图建立 RootSIFT 描述子索引（SIFT 不可用时回退 AKAZE/ORB），在图内和图间检索部分裁剪、平移、缩放与翻转重叠，从而绕过整图 pHash 预过滤；候选用 Lowe ratio 0.75、RANSAC 仿射/单应、内点空间分散/非共线检查，以及对齐像素差分图复核。不同荧光通道或单通道对 Merge 的同视野拆分不会记为复用。对比图用红框和蓝点标出 RANSAC 内点区域，供人工复核。

人工复核要点：

- Western blot、凝胶、显微镜图、流式图的面板是否被重复使用
- loading control 是否在不同实验条件下完全相同
- 旋转、翻转、裁剪后是否仍是同一视野
- 近乎空白的印迹条带应排除，不要当作复用证据

### 第二式：数据异常

脚本：`stats_checker.py` 解析均值±SD、n 与数值表，执行 GRIM / GRIMMER、末位数字均匀性、相同 SD、列间恒定差值等检查。提供 `--source-data` 时，会扫描 `.xlsx` / `.csv` 各表各列（及横向数据块），查找完全相同、顺序不同但数值相同、近似相同、恒定差值、恒定比值、近似线性关系，以及小数部分重复的模板化序列。长度略有差异的序列会做有界对齐，因此少一行或多一行的恒定差值列仍可检出。源数据中的小数测量值会按工作簿、工作表和总体做末位有效数字分布检查。`.xlsx` 用只读取已填充单元格的流式 XML 解析，避免 16,384 列稀疏表卡住。超过 2,000 行的长数值列改走 O(N) 整列筛查（完全相同、恒定差值、恒定比值、模板化小数、末位数字），不再整表跳过；仅当超过约 50 万行或 500 个数值列时才触发极端防爆内存保护。已分层筛查的大表记入 `large_sheets_tiered_screened`。v1.2.0 对足够长的连续非单调列计算均匀白噪声指纹（超额峰度、KS 距离、滞后-1 自相关），命中记为提示性 `synthetic_uniform_noise`；并在常见固定种子与日期种子上反演 NumPy MT19937 / PCG64 与 Python `random`，数值复现记为高严重程度 `prng_seed_match`。可用 `--prng-year` 限定日期种子窗口，`--no-prng-check` 关闭反演。还可核对 `n (%)` 与人数是否一致，以及在能解析显著性标记时用均值±SD(n) 重算 Welch t 检验。Carlisle 基线均衡检验未实现。

人工复核要点：

- GRIM / GRIMMER 仅适用于整数尺度观测（计数、Likert / 评分量表条目等）；连续临床测量、百分比、面积/厚度/表达量等实验读数、大样本非离散均值和 n < 5 会跳过。GRIMMER 默认按样本 SD（除以 n-1）
- 列间恒定差值需要排除单位换算或表格排版；时间/天数、单调序号和整数步长列会被降噪，但仍需人工确认
- 小数部分跨组重复是模板化数据信号，四舍五入到 `.00` / `.50` 的数据不会因此触发
- 单一末位数字偏离不足以支持系统性结论；源数据末位数字检查会给出具体计数和比例
- 源数据列重复需要对照图注与补充材料标签，补充材料本身可能标错图号
- 超过 2,000 行的长列使用整列哈希筛查，坐标/索引列会被排除；结果仍需对照原始表格
- 近乎空白的印迹条带不会作为图像复用信号
- `synthetic_uniform_noise` 只说明序列形态接近均匀白噪声，真实均匀实验设计也可能触发，不能单独作为高严重程度结论
- `prng_seed_match` 需用报告中的 generator、seed 和 snippet 独立复算；即使数值完全复现，也不能直接推断作者意图

### 第三式：图片拼接

脚本：对连续色调照片、明场显微图和印迹做 ELA 异常评分，并检查类似 Western blot 的垂直/水平接缝与背景噪声不连续。矢量图、文字标注、清晰分图边框和稀疏荧光环不作为 ELA 拼接信号。若整图重压缩误差中位数过低，边缘热点也不会单独记为拼接信号。

人工复核要点：

- JPEG 重压缩、标注箭头、对比度调整都可能造成 ELA 热点
- 接缝信号需要回到原图确认是否为泳道拼接或裁切边界

### 第四式：统计异常

脚本：从 `t(df)`、`F(df1, df2)`、`χ²(df)`、`r` 重算 p 值（statcheck 风格），并检查 p 值是否聚集在 0.04–0.05。

人工复核要点：

- 默认按双侧检验重算；原文若声明单侧，需人工改判
- 四舍五入造成的微小差异不是决策性错误
- 决策方向改变（显著与否翻转）才是较强信号

### 第五式：产出与时间线

脚本：在未跳过网络时，用 PubMed 核对发表时间，并对作者近年文献量做粗粒度检查。

人工复核要点：

- 作者名检索会有同名干扰
- 高发文量本身不是不端证据
- 方法中声称的实验周期应与投稿/发表时间对照

### 第六式：引用与方法学

脚本：解析 DOI/PMID，查询 Crossref 的撤稿、更正与参考文献 DOI 是否可解析，并生成 PubPeer 检索链接。

人工复核要点：

- 方法前后 n 值是否一致
- 引用是否真正支持论点
- 试剂、伦理批件、时间线是否自洽
- 接口超时或离线不是论文有问题的证据

## 科学诚信护栏

1. **筛查信号不是证明。** 使用“候选”“信号”“需人工复核”，避免“实锤”“已证实造假”。
2. **证据优先、措辞中性。** 先写位置、脚本指标、对比图路径，再写解释。
3. **禁止编造。** 不得虚构图表、p 值、DOI、PubPeer 评论或作者行为。
4. **不做人身攻击。** 分析论文与公开记录，不作品德评判。除非用户提供了已公开的官方调查结论，否则不要把个案写成已认定不端。
5. **区分疏忽与系统性问题。** 单处异常可能是失误；只有多项独立信号指向同一结论时，才建议正式调查。
6. **承认无法判断。** 图像太小、文本解析失败、网络不可用时，如实记录，不要补写结果。
7. **保护名誉。** 对外分享前，提醒用户：最终认定属于期刊与机构程序。

## 报告模板

```markdown
# 学术诚信筛查报告

## 论文信息
- 标题：
- 作者：
- 期刊：
- DOI：
- 脚本输出目录：

## 综合筛查等级
- clean / low / review / review_strongly（未发现明显信号 / 轻度提示 / 建议人工复核 / 多项独立高置信信号）

## 耿同学六式
### 第一式 图片复用
### 第二式 数据异常
### 第三式 图片拼接
### 第四式 统计异常
### 第五式 产出与时间线
### 第六式 引用与方法学

每条发现包含：位置、脚本证据、对比图或原始摘录、人工复核结果、严重程度（低/中/高，表示复核优先级）。

## 未能判断的事项

## 建议后续行动
- 请作者提供原始数据与未裁切图像
- 查阅 PubPeer / 期刊更正与撤稿记录
- 必要时提交期刊或机构的正式调查渠道

## 免责声明
本报告由脚本与 AI 辅助生成，仅供学术讨论与人工复核。
筛查信号不是学术不端定论。误报和漏报均可能发生。
```

## 局限

- 扫描版 PDF 若无内嵌图，需加 `--render-pages`，误报可能上升。
- OpenCV 未安装时，局部特征匹配（含翻转核对）会跳过，哈希与 SSIM/NCC 仍可用。安装 `opencv-python-headless` 可启用 SIFT/AKAZE/ORB 部分重叠检测。
- GRIM / GRIMMER 不适用于连续测量均值。
- Carlisle 基线均衡检验未实现。
- MinerU 为可选输入，需用户自行安装并启动；默认关闭。
- 文献 API 可能超时、限流或离线。
- 本工具不能替代原始数据审查。

## 归因

- 上游项目：https://github.com/wooly99/geng-academic-fraud-detector
- 本 fork：https://github.com/erongcao/geng-academic-fraud-detector
- 精神来源：耿同学讲故事
- License: MIT
