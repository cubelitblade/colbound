# Guide for coding agents

All automated agents working on this project must follow this guide.

## Working on the project

- Follow the [contributing guidelines](CONTRIBUTING.md) and the [security policy](SECURITY.md).
- Limit changes to the task at hand. Avoid unrelated refactoring, overengineering, and unnecessary dependencies.
- Respect existing design decisions and coding conventions. Leave unrelated changes intact.
- Start with the project's code, configuration, and documentation. Consult external sources as needed.
  You do not need to follow every reference.

## Actions that require authorization

Obtain explicit authorization from the user before taking any of the following actions.

- Change project quality standards, security audit policies, or license compliance policies, or add exceptions to them.
- Perform an operation that could cause data loss or have irreversible effects.
- Create commits, push changes, rewrite remote commit history, or merge pull requests.
- Send nonpublic code, private data, credentials, or other sensitive information to external services.

## Verification and reporting

Run the checks and tests appropriate for the changes. Follow the pre-commit requirements in the
[contributing guidelines](CONTRIBUTING.md).

Never fabricate results. Report failed checks, checks you did not run, and known risks.
If the environment, permissions, or other constraints prevent verification, explain what you could not verify and why.
