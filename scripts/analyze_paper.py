#!/usr/bin/env python3
"""Unified CLI: run image, statistical, and literature screening on a paper PDF."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import DISCLAIMER, DISCLAIMER_ZH, TOOL_NAME, TOOL_VERSION, ensure_dir, utc_now_iso, write_json
from image_forensics import analyze_pdf as analyze_images
from lit_checker import analyze_literature, extract_pdf_text, parse_identifiers
from mineru_ingest import resolve_mineru_inputs
from stats_checker import analyze_inputs as analyze_stats

DIMENSIONS = {
    1: {"zh": "第一式：图片复用", "en": "Dimension 1: Image reuse"},
    2: {"zh": "第二式：数据异常", "en": "Dimension 2: Data anomalies"},
    3: {"zh": "第三式：图片拼接", "en": "Dimension 3: Image splicing"},
    4: {"zh": "第四式：统计异常", "en": "Dimension 4: Statistical anomalies"},
    5: {"zh": "第五式：产出与时间线", "en": "Dimension 5: Publication pattern / timeline"},
    6: {"zh": "第六式：引用与方法学", "en": "Dimension 6: Citations and methods"},
}


HIGH_CONFIDENCE_TYPES = {
    "retraction_notice",
    "grim_inconsistency",
    "grimmer_inconsistency",
    "templated_decimal_sequence",
    "constant_difference",
    "identical_sequence",
    "image_reuse",
    "prng_seed_match",
}
INFORMATIONAL_TYPES = {
    "publication_timeline",
    "author_publication_volume",
    "unresolved_reference_doi",
    "correction_notice",
    "p_value_clustering",
    "identical_sds",
    "sd_fixed_percent_of_mean",
    "welch_marker_mismatch",
    "percent_count_mismatch",
    "subgroup_count_mismatch",
    "image_splicing",
    "trailing_digit_anomaly",
    "synthetic_uniform_noise",
}


def _finding_is_high_confidence(item: dict[str, Any]) -> bool:
    if item.get("severity") != "high":
        return False
    finding_type = str(item.get("type") or "")
    if finding_type == "retraction_notice":
        return True
    if finding_type == "image_reuse":
        evidence = item.get("evidence") or {}
        if evidence.get("possible_zoomed_inset"):
            return False
        return True
    if finding_type in HIGH_CONFIDENCE_TYPES:
        return True
    if finding_type == "trailing_digit_anomaly":
        evidence = item.get("evidence") or {}
        return float(evidence.get("digit5_share") or 0) >= 0.22 or float(evidence.get("top_share") or 0) >= 0.22
    return False


def screening_level(findings: list[dict[str, Any]]) -> dict[str, str]:
    high_conf = [item for item in findings if _finding_is_high_confidence(item)]
    retraction = any(item.get("type") == "retraction_notice" for item in findings)
    cross_figure_reuse = [
        item
        for item in findings
        if item.get("type") == "image_reuse"
        and item.get("severity") in {"high", "medium"}
        and (item.get("evidence") or {}).get("page_a") != (item.get("evidence") or {}).get("page_b")
        and not (item.get("evidence") or {}).get("possible_zoomed_inset")
    ]
    strong_data = [
        item
        for item in high_conf
        if item.get("type")
        in {
            "templated_decimal_sequence",
            "constant_difference",
            "identical_sequence",
            "grim_inconsistency",
            "grimmer_inconsistency",
            "trailing_digit_anomaly",
            "prng_seed_match",
        }
    ]
    prng_proof = any(item.get("type") == "prng_seed_match" for item in high_conf)
    review_candidates = [
        item
        for item in findings
        if item.get("severity") in {"high", "medium"}
        and item.get("type") not in INFORMATIONAL_TYPES
        and not (item.get("evidence") or {}).get("possible_zoomed_inset")
    ]
    if retraction or prng_proof or len(high_conf) >= 2 or (cross_figure_reuse and strong_data):
        return {
            "code": "review_strongly",
            "zh": "多项独立筛查信号，建议正式人工复核",
            "en": "Multiple independent screening signals; formal human review recommended",
        }
    if high_conf or cross_figure_reuse or review_candidates:
        return {
            "code": "review",
            "zh": "存在需要人工复核的筛查信号",
            "en": "Screening signals present; human review recommended",
        }
    if findings:
        return {
            "code": "low",
            "zh": "仅见轻度或提示性信号，可能为技术噪声或无心之失",
            "en": "Only mild or informational signals; may be technical noise or honest error",
        }
    return {
        "code": "clean",
        "zh": "本次自动筛查未触发明显信号",
        "en": "No prominent signals in this automated screening pass",
    }


def render_markdown(report: dict[str, Any]) -> str:
    paper = report.get("paper") or {}
    level = report.get("screening_level") or {}
    lines = [
        "# 学术诚信筛查报告 / Academic integrity screening report",
        "",
        f"- 工具 / Tool: `{TOOL_NAME}` {TOOL_VERSION}",
        f"- 生成时间 / Generated: {report.get('generated_at')}",
        f"- 输入 / Input: `{paper.get('path')}`",
        f"- DOI: {', '.join(paper.get('dois') or []) or '未解析 / not parsed'}",
        f"- 网络检查 / Network: {'skipped' if report.get('skip_network') else 'enabled'}",
        "",
        f"## 综合筛查等级 / Screening level: {level.get('zh')} / {level.get('en')}",
        "",
        "> 本报告只列出计算筛查信号，供人工核对原文、原始数据与图像。筛查信号 ≠ 学术不端定论。",
        "> This report lists computational screening flags for human review. Flags are not proof of misconduct.",
        "",
        "## 耿同学六式对照 / Six-dimension map",
        "",
    ]
    findings = report.get("findings") or []
    by_dim: dict[int, list[dict[str, Any]]] = {i: [] for i in range(1, 7)}
    for item in findings:
        dim = int(item.get("dimension") or 0)
        if dim in by_dim:
            by_dim[dim].append(item)

    for dim, labels in DIMENSIONS.items():
        items = by_dim[dim]
        status = "触发信号 / flags" if items else "未见自动信号 / no automated flags"
        lines.append(f"### {labels['zh']} / {labels['en']}")
        lines.append(f"- 状态 / Status: {status}")
        lines.append(f"- 条目数 / Count: {len(items)}")
        for item in items:
            lines.append(f"- **{item.get('id')}** [{item.get('severity')}] {item.get('summary')}")
            if item.get("location"):
                lines.append(f"  - 位置 / Location: {item['location']}")
            for artifact in item.get("artifacts") or []:
                lines.append(f"  - 证据文件 / Artifact: `{artifact}`")
        lines.append("")

    lines.extend(
        [
            "## 模块摘要 / Module summaries",
            "",
            f"- 图像 / Images: {json.dumps((report.get('modules') or {}).get('image_forensics', {}).get('metrics', {}), ensure_ascii=False)}",
            f"- 统计 / Stats: {json.dumps((report.get('modules') or {}).get('stats_checker', {}).get('metrics', {}), ensure_ascii=False)}",
            f"- 文献 / Literature: {json.dumps((report.get('modules') or {}).get('lit_checker', {}).get('metrics', {}), ensure_ascii=False)}",
            "",
            "## 人工复核清单 / Human review checklist",
            "",
            "- [ ] 打开 `comparisons/` 中的并排图和 `overlays/` 中的对齐差分图，目视确认是否为同一图像或其变换",
            "- [ ] 核对被标记的均值、n、t/F/χ² 与原文上下文，排除排版或四舍五入造成的差异",
            "- [ ] 将 ELA / 接缝热图与原始 figure 对照，排除压缩伪影",
            "- [ ] 打开 PubPeer / Crossref / PubMed 链接，核对撤稿或更正记录",
            "- [ ] 若出现 `prng_seed_match`，用报告中的 generator / seed / snippet 独立复算源数据列",
            "- [ ] 区分诚实错误、图片复用与系统性异常；不要仅凭单一信号下结论",
            "",
            "## 局限 / Limitations",
            "",
            "- 自动图像比对可能把相似实验构图、重复对照或压缩伪影标为候选。",
            "- GRIM / GRIMMER 假定底层观测为整数尺度；连续测量均值不适用。",
            "- Carlisle 基线均衡检验未实现，避免给出不可靠的自动结论。",
            "- MinerU 为可选输入；未配置或不可达时回退到现有 PDF 解析。",
            "- 统计重算默认双侧检验，且依赖文本解析是否完整。",
            "- `synthetic_uniform_noise` 只是均匀白噪声形态的复核线索；`prng_seed_match` 才是指定发生器与种子的数值复现。",
            "- 文献接口可能超时、限流或离线；失败不等于论文有问题。",
            "",
            "## 免责声明 / Disclaimer",
            "",
            DISCLAIMER_ZH,
            "",
            DISCLAIMER,
            "",
        ]
    )
    warnings = report.get("warnings") or []
    if warnings:
        lines.append("## 运行警告 / Runtime warnings")
        lines.append("")
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.append("")
    return "\n".join(lines)


def analyze_paper(
    pdf_path: str | Path,
    out_dir: str | Path,
    *,
    skip_network: bool = False,
    render_pages: bool = False,
    csv_path: str | Path | None = None,
    json_path: str | Path | None = None,
    source_data: list[str | Path] | None = None,
    mineru_dir: str | Path | None = None,
    mineru_url: str | None = None,
    prng_check: bool = True,
    prng_year: int | None = None,
) -> dict[str, Any]:
    pdf_path = Path(pdf_path)
    out_dir = ensure_dir(out_dir)
    warnings: list[str] = []

    mineru = resolve_mineru_inputs(
        pdf_path=pdf_path,
        mineru_dir=mineru_dir,
        mineru_url=mineru_url,
        work_dir=out_dir / "mineru_module",
    )
    if mineru.get("warning"):
        warnings.append(str(mineru["warning"]))
    text = mineru.get("text") or extract_pdf_text(pdf_path)
    image_paths = mineru.get("images") if mineru.get("ok") else None
    image_result = analyze_images(
        pdf_path,
        out_dir / "images_module",
        render_pages=render_pages,
        image_paths=image_paths,
    )
    stats_result = analyze_stats(
        text=text,
        csv_path=csv_path,
        json_path=json_path,
        source_data=source_data,
        out_dir=out_dir / "stats_module",
        prng_check=prng_check,
        prng_year=prng_year,
    )
    lit_result = analyze_literature(text=text, skip_network=skip_network, out_dir=out_dir / "lit_module")

    findings = []
    findings.extend(image_result.get("findings") or [])
    findings.extend(stats_result.get("findings") or [])
    findings.extend(lit_result.get("findings") or [])
    warnings.extend(image_result.get("warnings") or [])
    warnings.extend(stats_result.get("warnings") or [])
    warnings.extend(lit_result.get("warnings") or [])

    identifiers = (lit_result.get("identifiers") or {})
    parsed_ids = parse_identifiers(text)
    dois = list(identifiers.get("dois") or parsed_ids.get("dois") or [])
    # Prefer a DOI that matches the PDF filename stem when the article DOI is present.
    stem = pdf_path.stem.lower().replace("_", "-")
    filename_hits = [doi for doi in dois if doi.lower().replace("/", "-") in stem or stem in doi.lower().replace("/", "-")]
    if filename_hits:
        dois = filename_hits + [doi for doi in dois if doi not in filename_hits]
    report = {
        "tool": TOOL_NAME,
        "version": TOOL_VERSION,
        "generated_at": utc_now_iso(),
        "screening_only": True,
        "disclaimer": DISCLAIMER,
        "disclaimer_zh": DISCLAIMER_ZH,
        "skip_network": skip_network,
        "mineru": {
            "mode": mineru.get("mode"),
            "ok": bool(mineru.get("ok")),
            "warning": mineru.get("warning"),
        },
        "paper": {
            "path": str(pdf_path),
            "dois": dois,
            "pmids": identifiers.get("pmids") or parsed_ids.get("pmids") or [],
            "title_guess": identifiers.get("title") or parsed_ids.get("title_guess"),
        },
        "screening_level": screening_level(findings),
        "findings": findings,
        "warnings": warnings,
        "modules": {
            "image_forensics": image_result,
            "stats_checker": stats_result,
            "lit_checker": lit_result,
        },
        "dimensions": {
            str(dim): {
                **labels,
                "findings": [f["id"] for f in findings if f.get("dimension") == dim],
            }
            for dim, labels in DIMENSIONS.items()
        },
    }
    write_json(out_dir / "report.json", report)
    (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full academic-integrity screening pipeline on a PDF.")
    parser.add_argument("pdf", help="Path to the paper PDF")
    parser.add_argument("--out-dir", required=True, help="Output directory for reports and evidence artifacts")
    parser.add_argument("--skip-network", action="store_true", help="Skip Crossref/PubMed/PubPeer network checks")
    parser.add_argument("--render-pages", action="store_true", help="Also render PDF pages for image screening")
    parser.add_argument("--csv", help="Optional CSV table for statistical checks")
    parser.add_argument("--json", help="Optional JSON payload for statistical checks")
    parser.add_argument("--source-data", nargs="+", help="Optional supplementary .xlsx/.csv source-data files")
    parser.add_argument("--mineru-dir", help="Optional already-parsed MinerU output directory")
    parser.add_argument("--mineru-url", help="Optional local MinerU HTTP API base URL; default off")
    parser.add_argument(
        "--prng-check",
        dest="prng_check",
        action="store_true",
        default=True,
        help="Scan source-data columns for PRNG seed inversion (default: on)",
    )
    parser.add_argument("--no-prng-check", dest="prng_check", action="store_false", help="Disable PRNG seed inversion")
    parser.add_argument("--prng-year", type=int, help="Paper year used to bound YYYYMMDD seed search")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = analyze_paper(
        args.pdf,
        args.out_dir,
        skip_network=args.skip_network,
        render_pages=args.render_pages,
        csv_path=args.csv,
        json_path=args.json,
        source_data=args.source_data,
        mineru_dir=args.mineru_dir,
        mineru_url=args.mineru_url,
        prng_check=args.prng_check,
        prng_year=args.prng_year,
    )
    print(f"Wrote {Path(args.out_dir) / 'report.json'}")
    print(f"Wrote {Path(args.out_dir) / 'report.md'}")
    print(f"Findings: {len(report['findings'])}")
    print(report["screening_level"]["en"])
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
