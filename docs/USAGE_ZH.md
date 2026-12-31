# 使用说明（中文）

[English](USAGE_EN.md) · [README](../README.md)

## 统一命令

```bash
python3 scripts/analyze_paper.py PAPER.pdf --out-dir OUTDIR [--skip-network] [--render-pages] [--csv TABLE.csv] [--json DATA.json] [--source-data FILE ...] [--mineru-dir DIR] [--mineru-url URL] [--prng-year YEAR] [--no-prng-check]
```

| 参数 | 含义 |
|------|------|
| `PAPER.pdf` | 待筛查论文 |
| `--out-dir` | 报告与证据输出目录 |
| `--skip-network` | 跳过 Crossref / PubMed / PubPeer 网络请求 |
| `--render-pages` | 额外渲染整页，适合缺少内嵌图的扫描件 |
| `--csv` / `--json` | 补充数值表或结构化统计输入 |
| `--source-data` | 一个或多个补充 `.xlsx` / `.csv` 源数据文件 |
| `--mineru-dir` | 已解析的 MinerU 输出目录，读取 Markdown/HTML 表格和提取图 |
| `--mineru-url` | 可选的本地 MinerU HTTP API，例如 `http://127.0.0.1:8000`。默认关闭。需用户自行安装并启动 MinerU。未配置或不可达时回退到 PDF 解析。也可使用环境变量 `MINERU_API_URL`。 |
| `--prng-year` | 论文发表/投稿年份。日期种子覆盖 `[year-2, year+1]`；未提供时默认扫描 2022-01-01 至 2026-12-31。 |
| `--no-prng-check` | 关闭 PRNG 种子反演。默认开启快速筛查。 |

## 单模块命令

```bash
python3 scripts/image_forensics.py PAPER.pdf --out-dir OUTDIR [--render-pages] [--min-side 48]
python3 scripts/stats_checker.py --pdf PAPER.pdf [--text-file T.txt] [--csv T.csv] [--json T.json] [--source-data FILE ...] [--prng-year YEAR] [--no-prng-check] --out-dir OUTDIR
python3 scripts/lit_checker.py --pdf PAPER.pdf [--doi DOI] [--pmid PMID] [--authors "A, B"] [--skip-network] --out-dir OUTDIR
```

## 如何解读标记

所有 finding 都带有 `screening_flag: true`。它们表示“值得人工看一眼”，不是结论。

### 图像复用

- `exact_or_near_duplicate`：像素或哈希几乎一致。
- `transformed_reuse`：旋转或翻转后仍高度相似。
- `cropped_or_scaled_overlap`：互相关提示裁剪/缩放重叠。
- `local_feature_overlap`：局部关键点经 RANSAC 几何验证后，支持部分视野重叠。重叠视野会对齐后再比较相似度。对比图框出内点区域。v1.1.0 用全文 RootSIFT 索引检索这些配对，包括整图 pHash 会漏掉的跨图 20–50% 裁剪重叠。
- `flipped_partial_overlap`：同一局部特征检查在水平或垂直翻转后匹配。
- 同一页上同一图像的重复 PDF 提取会先合并；整图不会与其自身拆出的子面板互相比对。
- Kaplan–Meier 曲线及其他统计图不进入显微复用和 ELA 警报。
- 不同荧光通道下的同一结构不会记为复用。
- 同一视野的多通道免疫荧光拆分（如仅 DAPI 对 Merge、仅红对仅绿）视为预期通道图，不记为未披露复用。
- 浅色背景的 UMAP / t-SNE / 散点 / 柱状 / 小提琴等统计图不进入显微复用和 ELA 拼接警报。
- 近乎空白、对比度极低或几乎均匀白/灰背景的印迹条带不会进入复用比较。
- 请打开 `comparisons/` 并排图和 `overlays/` 对齐差分图。对齐重叠区内相同像素为黑色，重叠区外为灰色。红框与蓝点标出匹配内点区域。
- 仅当同一图中一块面板明显更小、且对齐差分几乎全黑时，才下调为可能的合法放大插图。

### 图像拼接

- ELA 分数升高：连续色调照片、明场显微图或印迹的局部压缩历史可能不一致。
- 垂直接缝 / 水平接缝：背景均值或噪声在某列/行突然变化。
- 图表、文字标注、分图边框和稀疏荧光视野不会作为 ELA 拼接信号。
- 若整图重压缩误差中位数过低，普通组织边缘造成的比值升高也不会单独记为拼接信号。
- 箭头、裁切边、对比度调整仍可能造成假阳性。

### 统计与数据

- `grim_inconsistency`：在整数尺度假设下，报告均值与 n 不相容。连续临床单位、百分比、面积/厚度/强度/表达量等物理或生物学测量、大样本非离散均值，以及样本量小于 5 的情形会跳过。Likert、评分量表和整数计数均值仍会检查。
- `grimmer_inconsistency`：在整数尺度与样本 SD 假设下，报告均值和 SD 与 n 不相容。同样适用整数尺度与样本量护栏。
- `p_value_mismatch`：由报告的 t/F/χ²/r 重算的 p 值与原文不符，或显著性决策翻转。
- `welch_marker_mismatch`：由均值±SD(n) 重算的 Welch p 值与附近显著性标记不符。
- `identical_sequence` / `reordered_identical_sequence` / `near_identical_sequence`：源数据或表格序列重复，包括数值相同但顺序不同；长度相差不超过约 15%（至少 3）时会做前缀/后缀/滑动对齐。
- `constant_difference` / `constant_ratio` / `linear_relationship`：两列呈恒定差值、恒定比值或近似直线 `y ≈ a*x + b`。真实测量值的小数偏移（如 `+0.3`、`-0.15`）会排在前面；时间/天数、单调序号和整数步长列会被过滤。
- `templated_decimal_sequence`：不同组整数部分不同，但小数部分序列高度重复。`.00` / `.50` 这类四舍五入数据不会触发。
- `sd_fixed_percent_of_mean`：报告 SD 接近均值的固定百分比。
- `percent_count_mismatch` / `subgroup_count_mismatch`：Table 1 风格的 `n (%)` 与人数不符，或亚组人数之和不等于报告总 n。检查前会去掉参考文献、书目和致谢；`93–110 (2020)` 这类页码+年份不会当作 `n (%)`。Table 1 中的裸整数总数（如 `86`、`Total 86`、`Cases (86)`）可作为分母。`T3 (42.55%)`、`Stage II (30.1%)` 这类分期表述不会当作 `n (%)`。
- 综合筛查等级为 `clean`、`low`、`review`、`review_strongly`。轻度末位数字偏斜等提示性信号本身不会把论文升为 `review_strongly`。
- `trailing_digit_anomaly`：末位数字明显偏离均匀分布。`--source-data` 会把 `.xlsx` / `.csv` 中的小数测量值纳入该检查，并给出各数字计数与比例。触发需同时满足统计显著和实际集中度阈值，大规模且接近均匀的 scRNA-seq 表不会因 11–13% 的首位数字份额被标记。
- `near_identical_sequence` 会忽略统计输出列（`p_val`、`padj`、`pct.1`、`pct.2`、`logfc` 等）和 marker gene 汇总列之间的良性近似匹配。
- 超过 2,000 行的长数值列不再整表跳过，而是做 O(N) 整列筛查：完全相同、恒定差值、恒定比值、模板化小数和末位数字。已筛查的大表写入 `large_sheets_tiered_screened`。仅当超过约 50 万行或 500 个数值列时才跳过，并写入 `skipped_large_sheets`。
- `synthetic_uniform_noise`：连续源数据列呈现均匀白噪声形态（超额峰度接近 `-1.2`、相对 Uniform(min, max) 的 KS 距离较小、滞后-1 自相关很弱）。这是低/中优先级复核线索。真实均匀实验设计也可能触发，因此它本身不会把论文升为 `review_strongly`。
- `prng_seed_match`：发表数值在线性缩放后可由指定发生器与种子复现（`numpy_mt19937`、`numpy_pcg64` 或 `python_random`）。结果给出 generator、seed、匹配数/总数、推断区间和可复现片段。会一并检查空白行间隔，以及同一连续随机流后续列。该信号为高严重程度，并将筛查等级升为 `review_strongly`。
- `identical_sds`：大量 SD 完全相同。
- `p_value_clustering`：较多 p 值落在 0.04–0.05。
- 如有 Markdown / HTML 表格，会一并解析。
- Carlisle 基线均衡检验未实现。

### 文献

- `retraction_notice` / `correction_notice`：Crossref 更新记录。
- `unresolved_reference_doi`：抽查的参考文献 DOI 未能解析。
- `publication_timeline` / `author_publication_volume`：粗粒度时间线或发文量信号。
- 超时、离线、HTTP 429 只会出现在 `warnings` 中。
- PDF 文本把文章 DOI 粘到后文（如 `10.1038/s41467-024-53104-9.Correspondence`、`10.1172/JCI204312.The`）时，会先清理再查询 Crossref / PubMed。
- MDPI `/s1`、AME `/rc`、eLife `.3.sa0` 等出版商附加后缀会还原为文章 DOI；粘连的 `https://` / `www.` 也会去掉。
- 不成对的末尾 `)`、`]`、`.`、`,` 会被去掉；Elsevier DOI 内部成对括号（如 `10.1016/S0140-6736(20)30183-5`）会保留。

## 建议复核顺序

1. 看 `report.md` 的六式摘要。
2. 打开全部图像对比图。
3. 核对 GRIM 与 p 值重算是否符合原文四舍五入和单/双侧设定。
4. 如启用网络，打开 PubPeer / Crossref 链接人工阅读。
5. 把无法判断的项目明确写成无法判断。
