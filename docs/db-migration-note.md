# 数据库迁移说明

## 数据库文件现状

| 文件 | 状态 | 说明 |
|------|------|------|
| `data/portfolio.db` | ⚠️ 遗留（可删除） | 旧版 portfolio_manager 使用的 SQLite 数据库 |
| `data/portfolio_ledger.db` | ✅ 当前使用 | portfolio_ledger 模块使用的主数据库 |

## 清理步骤

如需清理旧数据库（请先确认 portfolio.db 中无重要数据）：

```bash
# 备份（可选）
cp data/portfolio.db data/portfolio.db.bak

# 删除旧数据库
rm data/portfolio.db
```

## 相关代码

- 旧数据库由 `portfolio_manager.py` 和 `db_manager.py` 使用
- 新数据库由 `portfolio_ledger/store.py` 管理，通过 `LedgerStore` 类访问
