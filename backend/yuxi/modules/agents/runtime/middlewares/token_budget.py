"""Yuxi Agent 的 Run 级 Token 预算熔断中间件。

读取 ``TokenUsageMiddleware`` 写入 state 的 Run 累计用量，在模型调用前判断是否
达到配置预算。命中时以明确的失败原因终止当前 Run：合成的 AIMessage 无法与
Model lifecycle 审计对账，会在终态提交处抛出内部错误并掩盖真实原因，因此这里
不伪造模型输出，而是抛出带原因的业务异常，由执行层写入用户可见的失败终态。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger(__name__)


class RunTokenBudgetExceeded(RuntimeError):
    """单次运行 Token 预算耗尽；异常消息即用户可见的中断原因。"""


class TokenBudgetMiddleware(AgentMiddleware):
    """按 Run 累计用量熔断，只在模型调用边界判断，不切断进行中的工具批次。"""

    async def abefore_model(self, state, runtime):
        """预算用尽时终止当前 Run，原因随失败终态交给用户。"""
        budget = _run_token_budget(runtime)
        if budget <= 0:
            return None

        consumed, estimated = _run_consumed_tokens(state)
        if consumed < budget:
            return None

        logger.warning(
            "Run %s 触发 Token 预算熔断：consumed=%s budget=%s estimated=%s",
            getattr(getattr(runtime, "context", None), "run_id", None),
            consumed,
            budget,
            estimated,
        )
        raise RunTokenBudgetExceeded(_exhausted_reason(consumed, budget, estimated))


def _run_token_budget(runtime: Any) -> int:
    """读取当前 Agent 的单次运行预算；非正数或非法值表示不限制。"""
    return _as_int(getattr(getattr(runtime, "context", None), "run_token_budget", 0))


def _run_consumed_tokens(state: Any) -> tuple[int, bool]:
    """读取 Run 级累计用量，返回 (用量, 是否估算)。

    聚合未标记 ``complete`` 时说明有模型调用未回报可信 usage（不可信 provider 或
    调用缺失用量，见 providers.builtin），此时观测层不会累加 token；退化为在已知
    累计与上下文规模之间取较大值，避免预算静默失效或低估。
    """
    usage = state.get("token_usage") if isinstance(state, Mapping) else None
    if not isinstance(usage, Mapping):
        return 0, False

    run_usage = usage.get("run")
    run_usage = run_usage if isinstance(run_usage, Mapping) else {}
    total = run_usage.get("total")
    total = total if isinstance(total, Mapping) else {}

    consumed = _as_int(total.get("total_tokens"))
    if run_usage.get("complete") is True:
        return consumed, False
    return max(consumed, _as_int(usage.get("state_messages_tokens"))), True


def _as_int(value: Any) -> int:
    """把数值归一为非负 int：接受整数值字符串与浮点，其余按 0 处理。"""
    if isinstance(value, bool):
        return 0
    if isinstance(value, str):
        text = value.strip()
        value = int(text) if text.lstrip("+-").isdigit() else 0
    if isinstance(value, float):
        value = int(value)
    if not isinstance(value, int):
        return 0
    return max(value, 0)


def _exhausted_reason(consumed: int, budget: int, estimated: bool) -> str:
    """构造用户可见的中断原因，区分精确累计与估算口径。"""
    metric = "上下文规模估算" if estimated else "累计消耗"
    return (
        f"本次运行{metric}已达 {consumed} tokens，达到单次运行预算 {budget} tokens，执行已停止。"
        "如需继续，请缩小任务范围，或在智能体配置中调整「单次运行 Token 预算」后重新发起。"
    )
