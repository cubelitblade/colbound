# 贡献指南

本指南适用于向本项目提交代码和文档的所有贡献者（包括人类开发者和自动化 Agent）。

## 编码

### 代码质量

项目使用 Ruff 进行代码格式化与 Lint 检查，规则配置见 `ruff.toml`.
Lint 启用预览模式，并通过 `explicit-preview-rules` 按完整规则编号选择预览规则；格式化使用稳定模式。
预览模式也可能改变已有 Lint 规则的行为，升级 Ruff 时需审阅诊断变化。
每次提交前请运行完整检查：

```sh
uv run ruff format --check
uv run ruff check
```

诊断指出的问题应优先从代码层面修复。若确实需要保留特定写法，可在最小必要范围内使用抑制，并说明原因：

```python
# ruff: ignore[规则编号]  # 原因
```

注释放在独立的上一行时，覆盖下一条逻辑行，包括多行语句或函数签名；放在行末时，仅覆盖当前物理行。
抑制多行 docstring 的诊断时，应将注释放在结束三引号所在行的末尾。

请勿通过修改 `ruff.toml` 中的规则配置来规避诊断。

TOML 文件使用 Tombi 格式化，格式配置见 `tombi.toml`。提交前请执行：

```sh
uv run tombi format --check
```

可运行 `uv run tombi format` 应用格式化。

Markdown 文件使用 rumdl 检查，规则配置见 `.rumdl.toml`。提交前请执行：

```sh
uv run rumdl check .
```

### 静态类型检查

项目使用 ty 进行静态类型检查，检查范围与额外严格规则见 `ty.toml`。提交前需执行全量检查：

```sh
uv run ty check
```

Error 与 Warning 级别的诊断均会使检查失败，应优先通过完善类型注解或调整逻辑解决。

ty 尚未提供与 Pyright strict 完全等价的检查，不能保证所有推断为 `Unknown` 的局部变量都会产生诊断。
遇到第三方类型无法解析时，应先检查工具版本与 Python 环境，并核实依赖提供的类型信息。

对于难以从项目内部解决的告警（例如第三方依赖缺少类型存根），可在对应位置添加说明性抑制。

```python
# ty: ignore[规则名称]  # 原因
```

同样，请勿通过修改 `ty.toml` 中的规则配置来规避诊断。

### 其他编码规范

除工具检查外，编写代码时还需遵守以下约定：

- 对作为服务部署的应用，按适用性遵循 12-Factor 原则；
- 生成安全相关的随机数时，使用密码学安全的随机数生成器；
- 禁止在代码中硬编码密钥、凭据等敏感信息；
- 调用外部程序前，验证来自外部的输入参数；
- 审慎使用 `Any`、`cast()` 等类型转换机制，不将其作为绕过类型检查的手段；
- 暴露给 Agent 调用的函数与工具须附带清晰的 docstring，说明用途、参数、返回值及使用限制；
- Docstring 遵循 Google Style.

已有 docstring 还需通过 `DOC102`、`DOC201`、`DOC202`、`DOC402`、`DOC403`、`DOC501` 检查，
确保参数、返回值、生成器产出和显式抛出的异常与说明一致。当前配置不统一要求所有函数都编写 docstring。
`DOC502` 未启用，以允许说明由被调用函数传播出的异常。

## 软件测试

提交前请运行完整测试套件：

```sh
uv run pytest
```

### 测试编写原则

测试应围绕可观察的外部行为展开，避免过度耦合的内部实现细节。

选择依赖实现时，建议按照以下优先级取舍：

1. 真实实现；
2. 具备实际行为的轻量替代实现（fake）；
3. 模拟对象（mock）.

能够使用真实实现或 fake 完成验证时，避免使用 mock，尤其不要 mock 内部细节或不受项目控制的第三方类型；
仅在真实实现与 fake 难以覆盖，或需要模拟特定异常场景时使用 mock.

修复缺陷时，应当补充对应的回归测试，确保修复前失败、修复后通过。

测试应保持独立与可复现，不依赖执行顺序或本机环境中的隐式状态。遇到失败应排查根因，不通过盲目重试、放宽断言或跳过测试的方式掩盖问题。

不应仅对稳定的外部库的行为进行无意义的测试。

对于具有明确不变量或组合空间较大的逻辑，使用 Hypothesis 编写属性测试。

测试过程中不得访问未经授权的生产环境、生产数据或外部服务。

### 代码覆盖率

可使用 `pytest-cov` 查看覆盖率情况：

```sh
uv run pytest --cov
```

覆盖率用于辅助评估测试充分性，而非唯一目标。一般而言，75% 至 90% 可作为健康参考区间；
若覆盖率低于 60% 或出现明显下滑，应检视未覆盖代码是否存在关键测试遗漏。

测试应优先覆盖核心业务逻辑、边界条件、异常处理与安全相关路径。
不应为拉高覆盖率编写低质量测试，不应通过不当 mock 或排除代码人为提高覆盖率。

CI 会将覆盖率报告显示在 GitHub Actions 运行页面的摘要（Summary）中，测试日志中仍保留覆盖率明细。
不设置统一的强制阈值。

## 版本控制

### 提交规范

每次提交应聚焦于单一、完整的逻辑变更，保证意图清晰、便于审查与回溯。

无关改动应拆分为独立提交；同一逻辑变更涉及的实现、测试与文档调整应一并提交。
每次提交都应保证可构建、可运行，并通过质量检查，避免因拆分提交引入中间损坏状态。

提交信息采用 Coventional Commits 规范：

- 使用 feat、fix、docs、refactor、test、chore、ci 作为提交类型；
- 使用祈使句描述变更；
- 按需填写 scope；
- 当变更动机不直观时，在正文中说明原因；
- 存在关联工单时，在 Footer 中注明。

### 合并请求

合并前可按提交规范整理开发分支历史；未经作者同意，不应改写他人的提交历史。

执行强制推送时使用 `--force-with-lease`，建议配合 `--force-if-includes` 以降低覆盖远端更新的风险。

## 安全

### 漏洞报告

安全漏洞的披露与报告方式请查阅[安全策略](SECURITY.md).

### 依赖安全

依赖发生变更后，应执行依赖安全审计：

```sh
uv audit --locked
```

发现已知漏洞时，优先升级或替换依赖；
对于暂无可用修复的漏洞，可经风险评估后在 `pyproject.toml` 的 `tool.uv.audit.ignore-until-fixed` 中配置临时豁免。

GitHub Actions 工作流见 [CI 配置](.github/workflows/ci.yaml)，在 `push` 与 `pull_request` 事件触发时执行依赖安全审计。

### 许可证合规

项目通过 `license-audit` 检查许可证合规性。依赖变更后，同步环境并执行检查：

```sh
uv sync --locked
uv run license-audit check
```

当前配置默认仅允许宽松许可证。

若依赖许可证未能识别或识别有误，可在 `pyproject.toml` 的 `tool.license-audit.overrides` 中配置覆盖；
对于经评估允许使用的 Copyleft 依赖，可在 `pyproject.toml` 的 `tool.license-audit.ignored-packages` 中列出并说明原因。

## 参考资料

以下资料供进一步查阅，不作为额外强制规范。

- [The Twelve-Factor App](https://12factor.net)
- [Google Testing Blog - Don't Overuse Mocks](https://testing.googleblog.com/2013/05/testing-on-toilet-dont-overuse-mocks.html)
- [Google Testing Blog - Don't Mock Types You Don't Own](https://testing.googleblog.com/2020/07/testing-on-toilet-dont-mock-types-you.html)
- [Google Testing Blog - Increase Test Fidelity By Avoiding Mocks](https://testing.googleblog.com/2024/02/increase-test-fidelity-by-avoiding-mocks.html)
- [Google Testing Blog - Code Coverage Best Practices](https://testing.googleblog.com/2020/08/code-coverage-best-practices.html)
- [Linux Kernel - Submitting patches: Seperate your changes](https://docs.kernel.org/next/process/submitting-patches.html#separate-your-changes)
- [Google Engineering Practices - Small CLs](https://google.github.io/eng-practices/review/developer/small-cls.html)
