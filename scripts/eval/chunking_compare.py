"""对比 general 与 code 分块在真实源码上的切分质量。

评估三个指标：
- 块粒度：chunk 数量、平均与最大 token，看是否符合检索预算。
- 逻辑单元完整率：以 def/class 为单位，函数体是否仍与其声明落在同一块。
  按行归一化后做连续子序列匹配，对两种策略用同一把尺子，避免把缩进差异
  误判成截断。
- 可入库性：每块能否通过 SourceSpanLocator 定位回解析原文。丢来源的块在
  真实入库链路会直接失败，因此这一列必须为 0。

用法：
    python -X utf8 scripts/eval/chunking_compare.py --limit 60 --budget 512
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from yuxi.modules.knowledge.chunking.ragflow_like import nlp
from yuxi.modules.knowledge.chunking.ragflow_like.parsers import code as code_parser
from yuxi.modules.knowledge.chunking.ragflow_like.parsers import (
    general as general_parser,
)
from yuxi.modules.knowledge.chunking.source_spans import SourceSpanLocator

# 逻辑单元起点：顶层或类内的 def/class 声明。
_UNIT_START = re.compile(r"^[ \t]*(?:async\s+def|def|class)\s+\w")


def _normalize(lines) -> list[str]:
    """去掉缩进与空行，只保留可比较的正文序列。"""
    return [line.strip() for line in lines if line.strip()]


def _split_units(source: str) -> list[list[str]]:
    """按 def/class 声明切分逻辑单元，返回归一化后的行序列。"""
    units: list[list[str]] = []
    current: list[str] = []

    for line in source.splitlines():
        if _UNIT_START.match(line) and current:
            units.append(current)
            current = [line]
            continue
        current.append(line)
    if current:
        units.append(current)

    normalized = [_normalize(unit) for unit in units]
    return [unit for unit in normalized if unit]


def _contains(chunk_lines: list[str], unit: list[str]) -> bool:
    """判断单元是否作为连续子序列出现在同一块内。"""
    size = len(unit)
    if size == 0 or size > len(chunk_lines):
        return False
    return any(
        chunk_lines[start : start + size] == unit
        for start in range(len(chunk_lines) - size + 1)
    )


def _count_intact_units(chunks: list[str], units: list[list[str]]) -> tuple[int, int]:
    """返回完整保留在同一块内的逻辑单元数与总单元数。"""
    chunk_lines = [_normalize(chunk.splitlines()) for chunk in chunks]
    intact = sum(
        1 for unit in units if any(_contains(lines, unit) for lines in chunk_lines)
    )
    return intact, len(units)


def _count_unlocatable_chunks(chunks: list[str], source: str) -> int:
    """统计无法定位回原文的块数量；这类块在真实入库链路会直接失败。"""
    locator = SourceSpanLocator(source)
    failures = 0
    for chunk in chunks:
        try:
            locator.locate(chunk)
        except ValueError:
            failures += 1
    return failures


def main() -> None:
    """读取语料、跑两种策略并打印对比表。"""
    parser = argparse.ArgumentParser(description="对比 general 与 code 分块质量")
    parser.add_argument(
        "--corpus", default="backend/yuxi/modules", help="语料目录（相对仓库根）"
    )
    parser.add_argument("--limit", type=int, default=60, help="参与评估的文件数上限")
    parser.add_argument("--budget", type=int, default=512, help="chunk_token_num 预算")
    parser.add_argument(
        "--min-lines", type=int, default=40, help="低于该行数的文件跳过"
    )
    args = parser.parse_args()

    corpus_root = REPO_ROOT / args.corpus
    files = [
        path
        for path in sorted(corpus_root.rglob("*.py"))
        if len(path.read_text(encoding="utf-8").splitlines()) >= args.min_lines
    ][: args.limit]
    if not files:
        raise SystemExit(f"未在 {corpus_root} 找到符合条件的源码文件")

    sources = [path.read_text(encoding="utf-8") for path in files]
    total_lines = sum(len(source.splitlines()) for source in sources)
    units = [unit for source in sources for unit in _split_units(source)]

    print(
        f"语料：{len(files)} 个 Python 文件，{total_lines} 行，{len(units)} 个 def/class 逻辑单元"
    )
    print(f"预算：chunk_token_num={args.budget}")
    print()

    strategies = {
        "general": general_parser.chunk_markdown,
        "code": code_parser.chunk_markdown,
    }
    header = (
        f"{'策略':<10}{'块数':>8}{'平均token':>12}{'最大token':>12}"
        f"{'完整单元':>10}{'完整率':>10}{'不可定位':>10}"
    )
    print(header)
    print("-" * len(header.encode("gbk", errors="replace")))

    for name, chunker in strategies.items():
        # 逐文件评估：跨文件混算会让相邻文件的相似行序列互相误配。
        all_chunks: list[str] = []
        intact = 0
        unit_count = 0
        unlocatable = 0
        for source in sources:
            file_chunks = chunker(source, {"chunk_token_num": args.budget})
            file_intact, file_units = _count_intact_units(
                file_chunks, _split_units(source)
            )
            all_chunks.extend(file_chunks)
            intact += file_intact
            unit_count += file_units
            unlocatable += _count_unlocatable_chunks(file_chunks, source)

        tokens = [nlp.count_tokens(chunk) for chunk in all_chunks] or [0]
        print(
            f"{name:<10}{len(all_chunks):>8}{sum(tokens) / len(tokens):>12.1f}"
            f"{max(tokens):>12}{intact:>10}{intact / unit_count if unit_count else 1.0:>9.1%}"
            f"{unlocatable:>10}"
        )


if __name__ == "__main__":
    main()
