# 安全策略

## 漏洞报告

发现项目存在或疑似存在安全漏洞时，请使用 GitHub 的私密漏洞报告功能（Private vulnerability reporting）。
进入仓库的 **Security → Advisories** 页面，选择 **Report a vulnerability** 提交报告。

请在报告中说明受影响版本、复现步骤和潜在影响，并移除访问凭据与私密数据。
请勿通过公开 Issue、Pull Request 或评论提交未披露的漏洞细节；披露范围与时间应与维护者协调。

Agent 未经用户明确授权，不得自行提交漏洞报告，或向外部服务传输非公开代码、私密数据及访问凭据等敏感信息。

## 维护者配置

GitHub 的私密漏洞报告功能适用于公开仓库。将项目迁移至 GitHub 或使用本模板创建公开仓库时，
维护者应启用 **Private vulnerability reporting**，并确认 **Report a vulnerability** 入口可用。
具体步骤见 [GitHub 配置说明](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/configure-vulnerability-reporting/configure-for-a-repository)。
