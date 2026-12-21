# Contributing to Colbound

These guidelines apply to everyone who contributes code or documentation, including automated agents.

## Coding guidelines

### Formatting and linting

Colbound uses Ruff for Python formatting and linting. See `ruff.toml` for the configuration.
The linter runs in preview mode, with `explicit-preview-rules` enabled to select preview rules by their full codes.
The formatter runs in stable mode. Preview mode can also change how existing lint rules behave,
so review any changes in diagnostics when upgrading Ruff.

Run both checks on the entire project before each commit.

```sh
uv run ruff format --check
uv run ruff check
```

Fix the code whenever possible. If you need to keep a specific construct, limit the suppression to the
narrowest possible scope and explain why.

```python
# ruff: ignore[RULE_CODE]  # Reason
```

A standalone comment applies to the next logical line, which can span a multiline statement or function signature.
An end-of-line comment applies only to that physical line. To suppress a diagnostic for a multiline docstring,
place the comment after the closing triple quotes on the same line.

Do not change the rules in `ruff.toml` to bypass diagnostics.

Tombi formats TOML files according to `tombi.toml`. Check the formatting before committing.

```sh
uv run tombi format --check
```

Run `uv run tombi format` to apply formatting changes.

Use rumdl to check Markdown files. See `.rumdl.toml` for the rules. Run this check before committing.

```sh
uv run rumdl check .
```

### Static type checking

Colbound uses ty for static type checking. See `ty.toml` for the files it checks and the additional strict rules.
Run the full check before committing.

```sh
uv run ty check
```

Both errors and warnings cause the check to fail. Try to resolve them by improving type annotations or
adjusting the logic.

The checks in ty differ from those in Pyright's strict mode. Some local variables whose inferred type is
`Unknown` may go unreported. If ty cannot resolve a third-party type, first check the tool versions,
the Python environment, and the type information the dependency provides.

If a warning is difficult to resolve within the project, such as when a dependency lacks type stubs,
suppress it at the affected line and explain why.

```python
# ty: ignore[rule-name]  # Reason
```

Do not change the rules in `ty.toml` to bypass diagnostics.

### Additional conventions

- For applications deployed as services, follow the Twelve-Factor App principles where applicable.
- Use a cryptographically secure random number generator for security-sensitive operations.
- Never hardcode secrets, credentials, or other sensitive information.
- Validate externally supplied arguments before invoking another program.
- Use `Any`, `cast()`, and similar typing constructs with care. Never use them to bypass type checks.
- Document every function and tool available to agents with a clear docstring that explains its purpose,
  parameters, return values, and limitations.
- Follow the Google Python Style Guide for docstrings.

Existing docstrings must pass `DOC102`, `DOC201`, `DOC202`, `DOC402`, `DOC403`, and `DOC501`.
Keep descriptions of parameters, return values, yielded values, and explicitly raised exceptions in sync
with the implementation. The current configuration does not require every function to have a docstring.
`DOC502` is disabled so you can document exceptions that propagate from other functions.

## Testing

Run the full test suite before committing.

```sh
uv run pytest
```

### Writing tests

Test observable behavior. Avoid coupling tests to implementation details.

When a test needs a dependency, use the first viable option below.

1. The real implementation.
2. A lightweight, functional substitute (a fake).
3. A mock.

Use a mock only when a real implementation or a fake makes the case difficult to cover, or when you need to
simulate a specific failure. In particular, avoid mocking internal details or third-party types that the project
does not control.

When fixing a bug, add a regression test that fails before the fix and passes afterward.

Keep tests independent and reproducible. Avoid relying on execution order or implicit state on the local machine.
Investigate the cause of failures. Do not mask them by retrying blindly, weakening assertions, or skipping tests.

Avoid tests that merely confirm the established behavior of an external library.

Use Hypothesis for property-based tests when the logic has clear invariants or many combinations of inputs.

Do not access production environments, production data, or external services during tests without authorization.

### Code coverage

You can measure coverage with `pytest-cov`.

```sh
uv run pytest --cov
```

Coverage is one way to assess test quality. A range of 75% to 90% is generally healthy.
If coverage falls below 60% or drops significantly, review the uncovered code for gaps in critical tests.

Prioritize core logic, edge cases, error handling, and security-sensitive paths.
Do not inflate coverage with low-quality tests, inappropriate mocks, or code exclusions.

CI displays a coverage report in the GitHub Actions run summary and includes the details in the test logs.
The project does not enforce a single coverage threshold.

## Version control

### Commits

Keep each commit focused on one complete logical change so reviewers can understand its purpose
and trace it later.

Separate unrelated changes into different commits. Include the implementation, tests, and documentation for
a single change in the same commit. The project must build, run, and pass quality checks at every commit.

Follow Conventional Commits when writing commit messages.

- Use `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, or `ci` as the commit type.
- Write the description in the imperative mood.
- Include a scope when useful.
- Explain the motivation in the body if it is not obvious.
- Reference any related issue in the footer.

### Changelog and version updates

Write [changelog](CHANGELOG.md) entries in American English using the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

Document notable changes under `Unreleased` in the commit that introduces them. Explain how each change affects
users and include migration instructions for breaking changes. Skip internal refactoring that leaves
user-visible behavior unchanged.

Group related entries under `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, or `Security`.
Omit empty categories. Keep `Unreleased` at the top without a date, followed by versions in reverse chronological order.

Use a separate `chore: bump version to <version>` commit for each milestone or release.

1. Update the project version in `pyproject.toml` and `uv.lock`.
2. Move the entries from `Unreleased` into a new section immediately below it. Leave the `Unreleased` heading
   in place for the next changes.
3. Format the heading as `## <version> - YYYY-MM-DD`. For `.dev` versions, use the date the team completed and
   verified the milestone. When reconstructing past milestones, use the original development records to determine
   that date. For public releases, use the release date.

Use plain version headings until stable Git tags are available. Then link each version to the comparison
with the preceding tag and `Unreleased` to the changes since the latest tag.

### Pull requests

You may organize the history of a development branch before merging it. Follow the commit guidelines above.
Get the author's consent before rewriting someone else's commits.

When force-pushing, use `--force-with-lease`. Consider adding `--force-if-includes` to reduce the risk
of overwriting remote changes.

## Security

### Reporting vulnerabilities

Follow the [security policy](SECURITY.md) for reporting and disclosing vulnerabilities.

### Dependency security

Audit dependencies after changing them.

```sh
uv audit --locked
```

When you find a known vulnerability, first try upgrading or replacing the affected dependency.
If no fix is available, you may grant a temporary exception after assessing the risk.
Record the exception under `tool.uv.audit.ignore-until-fixed` in `pyproject.toml`.

The [GitHub Actions workflow](.github/workflows/ci.yaml) audits dependencies on `push` and `pull_request` events.

### License compliance

Colbound uses `license-audit` to check license compliance. After changing dependencies, sync the environment
and run the check.

```sh
uv sync --locked
uv run license-audit check
```

The default policy allows only permissive licenses.

If the tool cannot identify a dependency's license or identifies it incorrectly, specify the correct license under
`tool.license-audit.overrides` in `pyproject.toml`. For copyleft dependencies approved after review, list each
one under `tool.license-audit.ignored-packages` in the same file and explain the exception.

## Further reading

These resources are optional and impose no additional requirements.

- [The Twelve-Factor App](https://12factor.net)
- [Google Testing Blog - Don't Overuse Mocks](https://testing.googleblog.com/2013/05/testing-on-toilet-dont-overuse-mocks.html)
- [Google Testing Blog - Don't Mock Types You Don't Own](https://testing.googleblog.com/2020/07/testing-on-toilet-dont-mock-types-you.html)
- [Google Testing Blog - Increase Test Fidelity By Avoiding Mocks](https://testing.googleblog.com/2024/02/increase-test-fidelity-by-avoiding-mocks.html)
- [Google Testing Blog - Code Coverage Best Practices](https://testing.googleblog.com/2020/08/code-coverage-best-practices.html)
- [Linux Kernel - Separate your changes](https://docs.kernel.org/next/process/submitting-patches.html#separate-your-changes)
- [Google Engineering Practices - Small CLs](https://google.github.io/eng-practices/review/developer/small-cls.html)
