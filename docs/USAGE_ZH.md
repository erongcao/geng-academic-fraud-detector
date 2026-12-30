# 使用说明（中文）

[English](USAGE_EN.md) · [README](../README.md)

## 统一命令

```bash
python3 scripts/analyze_paper.py PAPER.pdf --out-dir OUTDIR [--skip-network] [--render-pages] [--csv TABLE.csv] [--json DATA.json]
```

| 参数 | 含义 |
|------|------|
| `PAPER.pdf` | 待筛查论文 |
| `--out-dir` | 报告与证据输出目录 |
| `--skip-network` | 跳过 Crossref / PubMed / PubPeer 网络请求 |
| `--render-pages` | 额外渲染整页，适合缺少内嵌图的扫描件 |
| `--csv` / `--json` | 补充数值表或结构化统计输入 |

## 单模块命令

```bash
python3 scripts/image_forensics.py PAPER.pdf --out-dir OUTDIR [--render-pages] [--min-side 48]
python3 scripts/stats_checker.py --pdf PAPER.pdf [--text-file T.txt] [--csv T.csv] [--json T.json] --out-dir OUTDIR
python3 scripts/lit_checker.py --pdf PAPER.pdf [--doi DOI] [--pmid PMID] [--authors "A, B"] [--skip-network] --out-dir OUTDIR
```

## 如何解读标记

所有 finding 都带有 `screening_flag: true`。它们表示“值得人工看一眼”，不是结论。

### 图像复用

- `exact_or_near_duplicate`：像素或哈希几乎一致。
- `transformed_reuse`：旋转或翻转后仍高度相似。
- `cropped_or_scaled_overlap`：互相关提示裁剪/缩放重叠。
- `local_feature_overlap`：局部关键点经 RANSAC 几何验证后，支持部分视野重叠。重叠视野会对齐后再比较相似度。对比图框出内点区域。
- `flipped_partial_overlap`：同一局部特征检查在水平或垂直翻转后匹配。
- 不同荧光通道下的同一结构不会记为复用。
- 请打开 `comparisons/` 并排图，确认不是相似构图或合法共用对照。红框与蓝点标出匹配内点区域。

### 图像拼接

- ELA 分数升高：连续色调照片、明场显微图或印迹的局部压缩历史可能不一致。
- 垂直接缝 / 水平接缝：背景均值或噪声在某列/行突然变化。
- 图表、文字标注、分图边框和稀疏荧光视野不会作为 ELA 拼接信号。
- 若整图重压缩误差中位数过低，普通组织边缘造成的比值升高也不会单独记为拼接信号。
- 箭头、裁切边、对比度调整仍可能造成假阳性。

### 统计与数据

- `grim_inconsistency`：在整数尺度假设下，报告均值与 n 不相容。
- `p_value_mismatch`：由报告的 t/F/χ²/r 重算的 p 值与原文不符，或显著性决策翻转。
- `constant_difference`：两列差值几乎恒定。
- `trailing_digit_anomaly`：末位数字明显偏离均匀分布。
- `identical_sds`：大量 SD 完全相同。
- `p_value_clustering`：较多 p 值落在 0.04–0.05。

### 文献

- `retraction_notice` / `correction_notice`：Crossref 更新记录。
- `unresolved_reference_doi`：抽查的参考文献 DOI 未能解析。
- `publication_timeline` / `author_publication_volume`：粗粒度时间线或发文量信号。
- 超时、离线、HTTP 429 只会出现在 `warnings` 中。

## 建议复核顺序

1. 看 `report.md` 的六式摘要。
2. 打开全部图像对比图。
3. 核对 GRIM 与 p 值重算是否符合原文四舍五入和单/双侧设定。
4. 如启用网络，打开 PubPeer / Crossref 链接人工阅读。
5. 把无法判断的项目明确写成无法判断。
