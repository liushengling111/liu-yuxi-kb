# 单次运行 Token 预算熔断与代码分块预设

状态：implemented
类型：feature
Owner：backend/yuxi/modules/agents/runtime/middlewares/token_budget.py

## 问题

长任务在工具循环中持续追加模型调用，`TokenUsageMiddleware` 只观测用量、不阻止消耗；
`max_execution_steps` 限制的是执行步数，无法表达成本上限，单步长上下文仍然会推高费用。

知识库侧的分块预设只有通用、QA、书籍、法规、语义与严格分隔六种。源码类文档走通用
策略时按行切分，会把函数体与其声明拆到不同块，检索命中片段缺少函数签名。

## 决策

两项能力各自在自己的 Owner 内闭合，不共享状态。本记录的 Owner 是预算熔断；代码分块
的当前行为由 `backend/yuxi/modules/knowledge/chunking/ragflow_like/parsers/code.py` 拥有，
预设注册与分派归 `chunking/presets.py`、`chunking/dispatcher.py`。

- **预算熔断**：`BaseContext.run_token_budget`（默认 0，不限制）声明单次运行预算，
  随 `MANIFEST_LIMIT_FIELDS` 进入运行清单。`TokenBudgetMiddleware` 在 `before_model`
  读取 Run 级累计用量，达到预算时抛出 `RunTokenBudgetExceeded`，由执行层的既有失败
  路径写入 `error_message` 与 `failed` 终态。不合成 AIMessage：终态输出必须与 Model
  lifecycle 审计对账，伪造的模型输出会让 Run 以内部错误失败并掩盖真实原因。
- **代码分块**：`CHUNK_PRESETS` 新增 `code`。`parsers/code.py` 在 Markdown 标题与
  函数/类/SQL 声明行处切段，围栏与装饰器随其后的声明留在同一段，超长块先在行边界
  分组、仍超限才按 token 硬切。显式 `delimiter` 优先于结构识别；反引号声明的自定义
  分隔符由 `nlp` 展开。

### 实现方案

API 与 worker 启动装配不变：新中间件由 `chatbot/graph.py` 的 `_build_middlewares`
在 `TokenUsageMiddleware` 之后追加，配置项随 `BaseContext` 的 dataclass 字段自动进入
智能体配置界面。分块侧只在 `chunking/dispatcher.py` 增加一个分派分支，前端通过既有
`/api/knowledge/chunk-presets` 自动获得新选项，无需改动前后端选项来源。

预算读取口径：优先用 Run 级 `total.total_tokens`；当该 Run 的聚合并未标记
`complete`（即有模型调用没有回报可信 usage，例如 `providers.builtin` 的不可信
provider，或可信 provider 漏报）时，观测层不会累加 token，此时取「已知累计」与
`state_messages_tokens` 上下文估算的较大值，并在中断原因中标注「估算」，避免预算
在默认部署的 SiliconFlow 下静默失效或低估。降级事实写入 WARNING 日志
（`consumed` / `budget` / `estimated`），配置项描述也说明该口径与账单不等价。

## 替代方案

- 用 `max_execution_steps` 近似成本上限：步数与 token 消耗非线性，且拦不住单步超长上下文。
- 在中间件里合成 AIMessage 并 `jump_to: end`：无法通过 `checkpoint_messages` 的终态
  对账（要求末条 AIMessage 关联本次 Run 的 Model lifecycle），Run 会以内部错误失败。
- 在 provider 适配层拦截：绕过「Run 是执行归属」的既有模型，也拿不到 Turn 上下文。
- 代码分块复用 `general` 加自定义分隔符：只能按固定符号切，无法识别声明边界。

## 后果

- 默认 `run_token_budget=0`，现有 Agent 行为不变，显式配置后才生效；`budget=0` 时
  中间件在 `before_model` 直接返回，不改写任何状态。
- 预算耗尽按失败终态结算，会触发失败路径的待消费队列暂停；用户需按提示调整预算或
  缩小范围后重新发起。
- 不可信用量 provider 下预算的度量口径是上下文规模而非累计账单，两者不等价：这类
  部署下预算更接近「上下文规模上限」，不是「累计花费上限」，管理员需按此理解配置值。
- `code` 预设只做声明行识别，不含语言级 AST 解析；无围栏源码中顶格 `#` 按 Markdown
  标题处理。
- 略超预算的整块保留到 1.5 倍硬上限，与 `general` 的容忍度一致；单行超限仍按 token 硬切。

## 验证

- `backend/test/unit/middlewares/test_token_budget_middleware.py`：预算内继续、达到即抛出
  带原因的业务异常、0/负数/非数值不限制、整值/小数/整数字符串预算都生效、快照缺失
  不中断、Thread 累计不触发 Run 预算、聚合不完整（不可信 provider 与可信 provider 漏报）
  退化为估算、聚合完整时不使用上下文估算。
- `backend/test/unit/knowledge/chunking/test_code_chunking.py`：预设注册与分派、声明与函数体
  同块（以 `general` 产出截断块为负向对照）、1.5 倍硬上限、超大函数与单行超长仍保留
  可定位来源、自定义与反引号分隔符、装饰器与声明同块、正文后的围栏自带开标记、
  空输入与 CRLF。
- `python scripts/ci/verify_engineering_contracts.py` 通过。
- `python -X utf8 scripts/eval/chunking_compare.py --limit 60 --budget 512`：60 个 Python 文件、
  13478 行、721 个 def/class 逻辑单元上，`general` 完整率 86.7%、`code` 98.8%，
  两组「不可定位」块均为 0。
- 同脚本 `--budget` 取 256 / 512 / 1024 时，`code` 相对 `general` 的完整率分别领先
  22.0 / 12.1 / 4.6 个百分点（72.0→94.0、86.7→98.8、95.1→99.7）。
- 未验证：真实 LangGraph 图中的终态结算与前端展示、docker 内 `pytest test/unit`、
  真实 Milvus 入库链路。上述范围需要容器环境，未在本机执行。
