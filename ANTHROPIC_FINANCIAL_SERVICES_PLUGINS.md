# Anthropic Financial Services Plugins for Codex

This workspace now contains a local Codex-compatible wrapper around the upstream Anthropic repository:

- Upstream source: `vendor/financial-services-plugins`
- Local marketplace: `.agents/plugins/marketplace.json`
- Local plugin wrappers: `plugins/*`

Included plugins:

- `financial-analysis`
- `investment-banking`
- `equity-research`
- `private-equity`
- `wealth-management`
- `lseg`
- `sp-global`
- `claude-in-office`

Notes:

- These plugins were originally built for Claude Cowork / Claude Code.
- The Codex install here is a compatibility wrapper. It reuses the upstream `skills/`, `commands/`, and `.mcp.json` files through symlinks.
- Upstream `hooks/` were not ported because Codex uses a different plugin layout.
- Most MCP connectors require separate vendor subscriptions, credentials, or OAuth.
- Start with `financial-analysis` first. The other finance workflows assume that core analysis context and connectors are available.
- If Codex does not pick up the local marketplace immediately, restart the desktop app and reopen this workspace.
