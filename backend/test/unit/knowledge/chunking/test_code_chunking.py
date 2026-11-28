"""代码分块预设（code）的行为测试。"""

from __future__ import annotations

import pytest
from yuxi.modules.knowledge.chunking.dispatcher import chunk_markdown
from yuxi.modules.knowledge.chunking.presets import CHUNK_PRESETS, map_to_internal_parser_id, normalize_chunk_preset_id
from yuxi.modules.knowledge.chunking.ragflow_like import nlp
from yuxi.modules.knowledge.chunking.ragflow_like.parsers import code as code_parser
from yuxi.modules.knowledge.chunking.ragflow_like.parsers import general as general_parser

pytestmark = [pytest.mark.unit]

_FUNCTION_BODY = "\n".join(f"    value_{index} = compute_value({index})" for index in range(40))

# 每个函数约 124 token：预算 120 时必然触发两个块，用于验证声明与函数体同块。
SOURCE = f"""# 工具函数

```python
def alpha():
{_FUNCTION_BODY}
    return alpha_result


def beta():
{_FUNCTION_BODY}
    return beta_result
```
"""

_OVERSIZED_BODY = "\n".join(f"    step_{index} = compute_value({index})" for index in range(400))


def _truncated_bodies(chunks: list[str]) -> int:
    """统计含 return 语句却缺少函数声明的块数量。"""
    return sum(1 for text in chunks if "return " in text and "def " not in text)


def test_code_preset_is_registered() -> None:
    """预设注册后，选择器与分派器都能识别 code。"""
    assert "code" in CHUNK_PRESETS
    assert normalize_chunk_preset_id("code") == "code"
    assert map_to_internal_parser_id("code") == "code"


def test_code_preset_keeps_declaration_with_body() -> None:
    """代码分块把函数体留在声明所在块内，通用分块会切在函数中间。"""
    budget = 120

    code_chunks = code_parser.chunk_markdown(SOURCE, {"chunk_token_num": budget})
    general_chunks = general_parser.chunk_markdown(SOURCE, {"chunk_token_num": budget})

    assert len(code_chunks) > 1
    assert _truncated_bodies(code_chunks) == 0
    # 恢复目标缺陷：按行切分必然产生没有声明的函数体块。
    assert _truncated_bodies(general_chunks) > 0


def test_code_preset_respects_token_hard_limit() -> None:
    """超长输入仍受 1.5 倍硬上限保护，不会产出无界块。"""
    budget = 120

    chunks = code_parser.chunk_markdown(SOURCE, {"chunk_token_num": budget})

    assert all(nlp.count_tokens(text) <= budget * 1.5 for text in chunks)


def test_oversized_function_keeps_source_spans() -> None:
    """超过硬上限的函数走行分组切分，每块仍必须保留可定位的原文范围。"""
    source = f"```python\ndef huge():\n{_OVERSIZED_BODY}\n```"

    records = chunk_markdown(
        source,
        "file",
        "huge.py",
        {"chunk_preset_id": "code", "chunk_parser_config": {"chunk_token_num": 128}},
    )

    assert len(records) > 1
    assert all(record["start_line"] is not None and record["end_line"] is not None for record in records)


def test_single_overlong_line_keeps_source_spans() -> None:
    """单行超过硬上限时按 token 硬切，同样不能丢来源位置。"""
    long_line = "    total = " + " + ".join(f"value_{index}" for index in range(400))
    source = f"```python\ndef huge():\n{long_line}\n```"

    records = chunk_markdown(
        source,
        "file",
        "line.py",
        {"chunk_preset_id": "code", "chunk_parser_config": {"chunk_token_num": 64}},
    )

    assert len(records) > 1
    assert all(record["start_line"] is not None for record in records)


def test_custom_delimiter_takes_precedence_over_structure() -> None:
    """显式配置的分隔符优先于代码结构识别。"""
    source = "def alpha():\n    return 1\n###\ndef beta():\n    return 2"

    chunks = code_parser.chunk_markdown(source, {"chunk_token_num": 512, "delimiter": "###"})

    assert chunks == ["def alpha():\n    return 1", "def beta():\n    return 2"]


def test_backtick_delimiter_is_expanded_by_merge() -> None:
    """反引号声明的分隔符由 nlp 展开，不能被结构识别静默忽略。"""
    source = "def alpha():\n    return 1\n---\ndef beta():\n    return 2"

    chunks = code_parser.chunk_markdown(source, {"chunk_token_num": 512, "delimiter": "`---`"})

    assert [chunk.strip() for chunk in chunks] == ["def alpha():\n    return 1", "def beta():\n    return 2"]


def test_fence_after_prose_starts_its_own_section() -> None:
    """围栏前的正文不能把开围栏粘在末尾，代码块必须自带开标记。"""
    prose = "\n".join(f"prose line {index} with several words" for index in range(30))
    source = f"{prose}\n\n```python\ndef foo():\n    return 1\n```"

    chunks = code_parser.chunk_markdown(source, {"chunk_token_num": 40})

    # 目标缺陷：围栏并入正文块尾时，会出现只有开标记、没有代码的块。
    assert all("def " in chunk for chunk in chunks if "```python" in chunk)
    fenced = [chunk for chunk in chunks if "def foo" in chunk]
    assert fenced and fenced[0].lstrip().startswith("```python")


def test_decorator_stays_with_following_declaration() -> None:
    """装饰器与其函数声明同块，不单独产出只有修饰符的碎片。"""
    source = "```python\n@app.route('/health')\ndef health():\n    return {'ok': True}\n```"

    chunks = code_parser.chunk_markdown(source, {"chunk_token_num": 512})

    assert len(chunks) == 1
    assert chunks[0].startswith("```python")
    assert "@app.route" in chunks[0]
    assert "def health" in chunks[0]


def test_dispatcher_builds_persistable_records() -> None:
    """经分派入口产出可持久化 Chunk，每条都能定位回原文。"""
    records = chunk_markdown(SOURCE, "file", "sample.md", {"chunk_preset_id": "code"})

    assert records
    assert records[0]["chunk_id"] == "file_chunk_0"
    assert all(record["start_line"] is not None and record["end_line"] is not None for record in records)


def test_empty_and_crlf_input() -> None:
    """空输入返回空结果，CRLF 源码仍能定位来源。"""
    assert code_parser.chunk_markdown("", {"chunk_token_num": 128}) == []

    records = chunk_markdown(
        "```python\r\ndef alpha():\r\n    return 1\r\n```",
        "file",
        "a.py",
        {"chunk_preset_id": "code"},
    )

    assert records
    assert all(record["start_line"] is not None for record in records)
