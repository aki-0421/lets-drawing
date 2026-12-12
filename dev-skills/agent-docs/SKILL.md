---
name: agent-docs
description: Use the repository-bundled agent-docs CLI when reading, writing, updating, auditing, or planning AI-agent-oriented repository documentation, especially managed Markdown.
metadata:
  internal: true
---

# agent-docs

Use this skill when working on repository documentation that is meant for AI agents, especially managed Markdown documents with `agent-docs` front matter.

Trigger broadly for tasks that involve:

- Reading or discovering agent-facing docs.
- Writing or updating instructions, specs, plans, README guidance, or managed Markdown.
- Auditing documentation coverage, freshness, size, or metadata.
- Planning documentation changes that should remain easy for agents to find and read.

## CLI entrypoint

Run every `agent-docs` operation through the repository script from the repository root:

```bash
AGENT_DOCS="$PWD/dev-skills/agent-docs/scripts/agent-docs"
"$AGENT_DOCS" help
```

Use this `AGENT_DOCS` value for every command below.

Rely on the CLI for repository-specific guidance instead of duplicating reference material in this skill:

```bash
"$AGENT_DOCS" help workflow
"$AGENT_DOCS" help frontmatter
"$AGENT_DOCS" help diagnostics
"$AGENT_DOCS" help config
"$AGENT_DOCS" help skills
```

## Workflow

1. Run `"$AGENT_DOCS" list [directory]` to find managed documents.
2. Run `"$AGENT_DOCS" read <file>` to inspect document metadata before reading the full body.
3. Run `"$AGENT_DOCS" read <file> --body` only when the metadata shows the document is relevant.
4. When editing or creating managed Markdown, keep leading YAML front matter valid for the CLI. Required fields are `title` as a non-empty string, `description` as a non-empty string, `updated` as a `YYYY-MM-DD` date, and `read_when` as a non-empty YAML string array. Update these fields when the body changes their meaning, and preserve unknown fields unless the user explicitly asks to edit them.
5. Run `"$AGENT_DOCS" lint` before finishing documentation changes. If it reports size warnings, split the affected document into a hierarchy within the same document unit and update its references.

Use `--no-user-config` in CI and other deterministic automation unless user-level configuration is explicitly intended. Keep normal command output as Markdown so other agents can consume it directly.

Before editing managed Markdown, check `"$AGENT_DOCS" help frontmatter`. When lint output reports issues, check `"$AGENT_DOCS" help diagnostics`. For command order and discovery behavior, check `"$AGENT_DOCS" help workflow`.
