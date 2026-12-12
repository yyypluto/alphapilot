# 项目执行规则（investing）

- **项目边界**：本目录仅处理个人量化与投资研究。先读 `TRACKS.md` 确定子线；严禁写入公司 IP、内网域名、公司项目代号或明文密钥。
- **日常默认引擎**：在 Paseo 中直接用 Codex 或 Qoder CLI CN 完成脚本、回测与排查，不主动打扰原生 Antigravity App。
- **AGY 防封号红线**：严禁调用 `agy` CLI、`acp-server` 或启用 `~/.paseo/config.json` 中的 `antigravity` provider（保持 `enabled: false`）。
- **AGY 应急单次代发（仅限明确授权的兜底场景）**：
  1. 仅当原生 Antigravity 远程断联、且用户明确要求给正在运行中的 AGY 对话补发确认或指令时启用。
  2. 仅允许通过本机 Electron CDP WebSocket 向原生 Antigravity 窗口执行**单次人工触发的 DOM 文本注入**（清空输入框后一次性写入并发送）。
  3. 严禁做成高频轮询、自动续发或无人值守循环；发送前先核对目标对话与消息内容，严禁调用 `agy` CLI / `acp-server`。
