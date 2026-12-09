#!/bin/zsh
set -euo pipefail

runtime_root=/Users/xiaoye/.codex/.tmp/plugins
runtime_plugins="$runtime_root/plugins"
runtime_marketplace="$runtime_root/.agents/plugins/marketplace.json"
vendor_root=/Users/xiaoye/.codex/vendor_imports/financial-services-plugins
src_root=/Users/xiaoye/Projects/investing/plugins
extras_marketplace=/Users/xiaoye/Projects/investing/.agents/plugins/marketplace.json

mkdir -p "$runtime_plugins" "$runtime_root/.agents/plugins"

for plugin in \
  financial-analysis \
  investment-banking \
  equity-research \
  private-equity \
  wealth-management \
  lseg \
  sp-global \
  claude-in-office
do
  mkdir -p "$runtime_plugins/$plugin/.codex-plugin"
  cp "$src_root/$plugin/.codex-plugin/plugin.json" \
    "$runtime_plugins/$plugin/.codex-plugin/plugin.json"
done

ln -sfn "$vendor_root/financial-analysis/skills" "$runtime_plugins/financial-analysis/skills"
ln -sfn "$vendor_root/financial-analysis/commands" "$runtime_plugins/financial-analysis/commands"
ln -sfn "$vendor_root/financial-analysis/.mcp.json" "$runtime_plugins/financial-analysis/.mcp.json"

ln -sfn "$vendor_root/investment-banking/skills" "$runtime_plugins/investment-banking/skills"
ln -sfn "$vendor_root/investment-banking/commands" "$runtime_plugins/investment-banking/commands"
ln -sfn "$vendor_root/investment-banking/.mcp.json" "$runtime_plugins/investment-banking/.mcp.json"

ln -sfn "$vendor_root/equity-research/skills" "$runtime_plugins/equity-research/skills"
ln -sfn "$vendor_root/equity-research/commands" "$runtime_plugins/equity-research/commands"

ln -sfn "$vendor_root/private-equity/skills" "$runtime_plugins/private-equity/skills"
ln -sfn "$vendor_root/private-equity/commands" "$runtime_plugins/private-equity/commands"
ln -sfn "$vendor_root/private-equity/.mcp.json" "$runtime_plugins/private-equity/.mcp.json"

ln -sfn "$vendor_root/wealth-management/skills" "$runtime_plugins/wealth-management/skills"
ln -sfn "$vendor_root/wealth-management/commands" "$runtime_plugins/wealth-management/commands"

ln -sfn "$vendor_root/partner-built/lseg/skills" "$runtime_plugins/lseg/skills"
ln -sfn "$vendor_root/partner-built/lseg/commands" "$runtime_plugins/lseg/commands"
ln -sfn "$vendor_root/partner-built/lseg/.mcp.json" "$runtime_plugins/lseg/.mcp.json"

ln -sfn "$vendor_root/partner-built/spglobal/skills" "$runtime_plugins/sp-global/skills"
ln -sfn "$vendor_root/partner-built/spglobal/.mcp.json" "$runtime_plugins/sp-global/.mcp.json"

ln -sfn "$vendor_root/claude-in-office/commands" "$runtime_plugins/claude-in-office/commands"

jq --slurpfile extras "$extras_marketplace" \
  '.plugins += $extras[0].plugins | .plugins |= unique_by(.name)' \
  "$runtime_marketplace" > /tmp/codex-runtime-marketplace.json

cp /tmp/codex-runtime-marketplace.json "$runtime_marketplace"
