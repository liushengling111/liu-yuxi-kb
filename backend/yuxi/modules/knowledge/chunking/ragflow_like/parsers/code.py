"""代码分块：按标题、代码围栏与声明边界切段，再按 token 预算合并。

与通用分块的区别在于切分点：通用策略按行切段，容易把函数、类或 SQL 语句
从中间截断；本策略只在 Markdown 标题、函数/类/接口等声明行处切段，代码块
内部的普通语句只并入当前段，因此合并后的块保持声明完整。
"""

from __future__ import annotations

import re
from typing import Any

from yuxi.modules.knowledge.chunking.ragflow_like import nlp
from yuxi.modules.knowledge.chunking.ragflow_like.parsers.general import GENERAL_HARD_LIMIT_RATIO, unescape_delimiter
from yuxi.modules.knowledge.chunking.source_spans import SourceText, join_source_text

# 围栏与装饰器属于下一个声明的组成部分，触发边界时随声明留在同一段。
_FENCE_PATTERN = re.compile(r"^\s*(?:```|~~~)")
_HEADING_PATTERN = re.compile(r"^#{1,6}\s+\S")
# 段内只有围栏、装饰器或空行时，声明边界不切分，避免出现只有前导标记的碎片块。
_PRELUDE_PATTERN = re.compile(r"^\s*(?:```|~~~|@|$)")

# 声明行是块边界；普通语句（if/for/return/赋值）不在其列，避免切在逻辑中间。
_DECLARATION_PATTERN = re.compile(
    r"^[ \t]{0,8}(?:"
    r"@[A-Za-z_]\w*|"
    r"(?:async\s+)?def\s|class\s|"
    r"function\b|func\s|fn\s|impl\b|struct\b|enum\b|interface\b|trait\b|namespace\b|module\b|"
    r"export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|interface|type)\b|"
    r"(?:public|private|protected|internal)\s+[^=;{]*(?:\(|:)|"
    r"CREATE\s+(?:TABLE|INDEX|VIEW|PROCEDURE|FUNCTION)\b|"
    r"SELECT\s"
    r")"
)


def chunk_markdown(markdown_content: str, parser_config: dict[str, Any] | None = None) -> list[str]:
    """代码分块主入口：声明边界切段、预算内合并，最后做超长保护。"""
    parser_config = parser_config or {}

    delimiter = unescape_delimiter(str(parser_config.get("delimiter", "\n") or "\n"))
    chunk_token_num = int(parser_config.get("chunk_token_num", 512) or 512)
    overlapped_percent = int(parser_config.get("overlapped_percent", 0) or 0)

    sections = _iter_sections(markdown_content, delimiter)
    if _is_custom_delimiter(delimiter):
        # 显式分隔符的语义是命中即切分，不再按预算合并相邻段。
        return _ensure_chunk_token_limit(sections, chunk_token_num)

    chunks = nlp.naive_merge(
        sections,
        chunk_token_num=chunk_token_num,
        # 透传 delimiter：反引号声明的自定义分隔符由 nlp 展开，普通值仍是连接符。
        delimiter=delimiter,
        overlapped_percent=overlapped_percent,
    )
    return _ensure_chunk_token_limit(chunks, chunk_token_num)


def _is_custom_delimiter(delimiter: str) -> bool:
    """判断配置是否为需要参与切分的自定义分隔符；反引号声明留给 nlp 处理。"""
    return bool(delimiter) and delimiter not in {"\n", "\r\n"} and "`" not in delimiter


def _iter_sections(markdown_content: str, delimiter: str) -> list[str]:
    """按配置分隔符或代码结构切段；显式分隔符优先于结构识别。"""
    text = markdown_content if isinstance(markdown_content, SourceText) else SourceText(markdown_content or "")

    if _is_custom_delimiter(delimiter):
        return [part.strip() for part in text.split(delimiter) if part.strip()]

    sections: list[str] = []
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        """把当前段落的非空内容提交为一段，保留字符来源。"""
        if not buffer:
            return
        block = join_source_text(buffer, "\n").strip("\n")
        buffer.clear()
        if block.strip():
            sections.append(block)

    for line in text.splitlines():
        if _FENCE_PATTERN.match(line):
            if in_fence:
                in_fence = False
            else:
                # 开围栏先结束上一段，避免围栏粘在正文块尾、代码块缺开标记。
                flush()
                in_fence = True
            buffer.append(line)
            continue

        # 围栏内的 # 是注释或字符串，不做标题识别。
        starts_block = (not in_fence and _HEADING_PATTERN.match(line)) or _DECLARATION_PATTERN.match(line)
        if starts_block and not _is_prelude(buffer):
            flush()
        buffer.append(line)

    flush()
    return sections


def _is_prelude(buffer: list[str]) -> bool:
    """判断当前段是否只有围栏、装饰器与空行，这类前导应留给随后的声明。"""
    return all(_PRELUDE_PATTERN.match(line) for line in buffer)


def _ensure_chunk_token_limit(chunks: list[str], chunk_token_num: int) -> list[str]:
    """超长块先在行边界分组，单行仍超限时才按 token 硬切。

    与通用分块一致地容忍到 hard_limit：略超目标的整块保留声明完整，优先于
    严格压到 token 预算。
    """
    max_tokens = int(chunk_token_num or 0)
    if max_tokens <= 0:
        return [c.strip() for c in chunks if c and c.strip()]

    hard_limit = max(max_tokens, int(max_tokens * GENERAL_HARD_LIMIT_RATIO))
    protected: list[str] = []
    for chunk in chunks:
        cleaned = (chunk or "").strip()
        if not cleaned:
            continue
        if nlp.count_tokens(cleaned) <= hard_limit:
            protected.append(cleaned)
            continue

        for piece in _split_by_lines(cleaned, max_tokens):
            if nlp.count_tokens(piece) <= max_tokens:
                protected.append(piece)
                continue
            protected.extend(nlp.hard_split_by_token_limit(piece, max_tokens, hard_limit_token_num=hard_limit))
    return protected


def _split_by_lines(text: str, max_tokens: int) -> list[str]:
    """按行贪心分组，尽量让每段不超过 token 预算且不切在行中间。

    拼接必须经 ``join_source_text``：普通 ``str.join`` 会丢掉 ``SourceText`` 的
    位置映射，导致入库时无法把块定位回解析原文。
    """
    pieces: list[str] = []
    buffer: list[str] = []
    tokens = 0

    for line in text.splitlines():
        line_tokens = nlp.count_tokens(line)
        if buffer and tokens + line_tokens > max_tokens:
            pieces.append(join_source_text(buffer, "\n").strip("\n"))
            buffer, tokens = [], 0
        buffer.append(line)
        tokens += line_tokens

    if buffer:
        pieces.append(join_source_text(buffer, "\n").strip("\n"))
    return [piece for piece in pieces if piece]
