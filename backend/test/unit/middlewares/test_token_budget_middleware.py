"""Token 预算熔断中间件单元测试。"""

from types import SimpleNamespace

import pytest
from yuxi.modules.agents.runtime.middlewares.token_budget import RunTokenBudgetExceeded, TokenBudgetMiddleware

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _runtime(budget) -> SimpleNamespace:
    """构造只带预算配置的最小运行时上下文。"""
    return SimpleNamespace(context=SimpleNamespace(run_token_budget=budget))


def _state(total_tokens: int) -> dict:
    """构造 TokenUsageMiddleware 写入的完整 Run 级用量快照。"""
    return {"token_usage": {"run": {"complete": True, "total": {"total_tokens": total_tokens}}}}


async def test_below_budget_continues() -> None:
    """预算之内不干预模型调用。"""
    assert await TokenBudgetMiddleware().abefore_model(_state(99), _runtime(100)) is None


async def test_reaching_budget_fails_run_with_reason() -> None:
    """用量达到预算即终止，原因里带消耗与预算，供失败终态展示。"""
    with pytest.raises(RunTokenBudgetExceeded) as excinfo:
        await TokenBudgetMiddleware().abefore_model(_state(100), _runtime(100))

    message = str(excinfo.value)
    assert "100 tokens" in message
    assert "累计消耗" in message


async def test_zero_budget_disables_limit() -> None:
    """0 表示不限制，已消耗很大也不能中断。"""
    assert await TokenBudgetMiddleware().abefore_model(_state(10**9), _runtime(0)) is None


async def test_invalid_budget_does_not_interrupt() -> None:
    """非数值或负数配置不能把运行误判为超预算。"""
    assert await TokenBudgetMiddleware().abefore_model(_state(10**6), _runtime(None)) is None
    assert await TokenBudgetMiddleware().abefore_model(_state(10**6), _runtime(-1)) is None
    assert await TokenBudgetMiddleware().abefore_model(_state(10**6), _runtime("abc")) is None


async def test_numeric_string_budget_is_accepted() -> None:
    """配置链路把数字写成字符串时不能静默关掉 guard。"""
    with pytest.raises(RunTokenBudgetExceeded):
        await TokenBudgetMiddleware().abefore_model(_state(1000), _runtime("1000"))


async def test_float_budget_is_truncated_not_ignored() -> None:
    """整值浮点与带小数预算都要生效，配置类型差异不能让 guard 失效。"""
    with pytest.raises(RunTokenBudgetExceeded):
        await TokenBudgetMiddleware().abefore_model(_state(1000), _runtime(1000.0))
    with pytest.raises(RunTokenBudgetExceeded):
        await TokenBudgetMiddleware().abefore_model(_state(1000), _runtime(1000.5))


async def test_missing_usage_snapshot_continues() -> None:
    """首次进入模型调用时尚无用量快照，按 0 处理。"""
    assert await TokenBudgetMiddleware().abefore_model({}, _runtime(100)) is None


async def test_thread_usage_does_not_trigger_run_budget() -> None:
    """只读到 Thread 级累计时不能中断当前 Run，预算只约束本次运行。"""
    state = {"token_usage": {"thread": {"total": {"total_tokens": 10**6}}}}

    assert await TokenBudgetMiddleware().abefore_model(state, _runtime(100)) is None


async def test_untrusted_provider_falls_back_to_context_estimate() -> None:
    """用量不可信的 provider 不写累计，此时退化为上下文规模估算而不是静默失效。"""
    state = {
        "token_usage": {
            "run": {"usage_unavailable_call_count": 2, "total": {"total_tokens": 0}},
            "state_messages_tokens": 5000,
        }
    }

    with pytest.raises(RunTokenBudgetExceeded) as excinfo:
        await TokenBudgetMiddleware().abefore_model(state, _runtime(4096))

    assert "估算" in str(excinfo.value)


async def test_incomplete_usage_without_untrusted_provider_also_estimates() -> None:
    """可信 provider 漏报 usage 时聚合同样不完整，不能当作消耗 0 继续放行。"""
    state = {
        "token_usage": {
            "run": {
                "complete": False,
                "model_call_count": 5,
                "usage_reported_call_count": 0,
                "total": {"total_tokens": 0},
            },
            "state_messages_tokens": 5000,
        }
    }

    with pytest.raises(RunTokenBudgetExceeded):
        await TokenBudgetMiddleware().abefore_model(state, _runtime(4096))


async def test_complete_usage_ignores_context_estimate() -> None:
    """用量完整时以精确累计为准，上下文估算不能反过来制造误判。"""
    state = {
        "token_usage": {
            "run": {"complete": True, "total": {"total_tokens": 10}},
            "state_messages_tokens": 10**6,
        }
    }

    assert await TokenBudgetMiddleware().abefore_model(state, _runtime(4096)) is None


async def test_untrusted_provider_estimate_below_budget_continues() -> None:
    """估算值未超预算时正常放行，退化为估算不等于必然中断。"""
    state = {
        "token_usage": {
            "run": {"usage_unavailable_call_count": 2, "total": {"total_tokens": 0}},
            "state_messages_tokens": 1000,
        }
    }

    assert await TokenBudgetMiddleware().abefore_model(state, _runtime(4096)) is None
