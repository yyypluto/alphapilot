# 资产定价论文：红利 / 期限结构 / 流动性 / 因子

与 `research/dividend_lowvol_*.py` 中红利低波策略研究相关的参考文献。

| # | 论文 | 期刊 | 本地文件 | 版本 |
|---|------|------|----------|------|
| 1 | Campbell & Shiller, *The Dividend-Price Ratio and Expectations of Future Dividends and Discount Factors* | RFS 1(3), 1988, 195–228 | `1988_Campbell_Shiller_Dividend-Price_Ratio_RFS.pdf` | NBER WP 2100（工作论文版） |
| 2 | Gormsen, *Time Variation of the Equity Term Structure* | JF 76(4), 2021, 1959–1999 | 未下载（Wiley 需订阅） | [Wiley](https://onlinelibrary.wiley.com/doi/10.1111/jofi.13020) / [SSRN 2989695](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2989695) |
| 3 | Greenwood & Vayanos, *Bond Supply and Excess Bond Returns* | RFS 27(3), 2014, 663–713 | `2014_Greenwood_Vayanos_Bond_Supply_Excess_Bond_Returns_RFS.pdf` | HBS 发布版 |
| 4 | Coval & Stafford, *Asset Fire Sales (and Purchases) in Equity Markets* | JFE 86(2), 2007, 479–512 | `2007_Coval_Stafford_Asset_Fire_Sales_JFE.pdf` | HBS 版 |
| 5 | Brunnermeier & Pedersen, *Market Liquidity and Funding Liquidity* | RFS 22(6), 2009, 2201–2238 | `2009_Brunnermeier_Pedersen_Market_Funding_Liquidity_RFS.pdf` | 2005年8月工作稿（非发表版） |
| 6 | Daniel & Moskowitz, *Momentum Crashes* | JFE 122(2), 2016, 221–247 | `2016_Daniel_Moskowitz_Momentum_Crashes_JFE.pdf` | 2015年6月终稿（接近发表版） |
| 7 | Liu, Stambaugh & Yuan, *Size and Value in China* | JFE 134(1), 2019, 48–69 | `2019_Liu_Stambaugh_Yuan_Size_and_Value_in_China_JFE.pdf` | Rodney White Center 发表版 |

## 要点与和红利策略的关系

**1. Campbell & Shiller (1988)：股息率分解**
对数线性化现值关系：log(D/P) ≈ 未来预期收益率的折现和 − 未来股息增长率的折现和。股息率高，要么是预期收益高，要么是预期股息增长低。这是用股息率择时、以及判断“高股息是否是价值陷阱”的理论基础。

**2. Gormsen (2021)：股权期限结构的时变性**
用股息期货（dividend strips）估计不同期限现金流的预期收益。好时期期限结构向下倾斜（短期股息风险溢价更高），坏时期向上倾斜。红利资产是“短久期”权益，它的超额收益随周期变化。

**3. Greenwood & Vayanos (2014)：债券供给与期限溢价**
按期限加权的国债供给（相对 GDP）能预测长期债券超额收益，用 preferred-habitat 套利者模型解释。和红利股的关系在于利率与期限溢价的变化，会影响“类债券”高股息股票的估值。

**4. Coval & Stafford (2007)：资金流驱动的抛售**
共同基金大额赎回导致被迫卖出，造成价格偏离和随后的反转；大额申购则对应被迫买入。可用于理解红利 ETF/基金申赎带来的短期价格压力。

**5. Brunnermeier & Pedersen (2009)：市场流动性与融资流动性**
保证金约束让融资流动性和市场流动性互相强化，形成流动性螺旋。这解释了危机时期流动性枯竭和资产同涨同跌，是红利低波组合尾部风险的背景。

**6. Daniel & Moskowitz (2016)：动量崩溃**
市场大跌之后、波动率高时，一旦市场反弹，动量策略会大幅回撤（输家组合像看涨期权）。文中给出按预测均值和方差调整权重的动态动量策略。如果红利策略叠加了动量或均线（例如 MA250）过滤，这篇和择时信号的失效风险直接相关。

**7. Liu, Stambaugh & Yuan (2019)：中国的规模与价值**
A 股最小的 30% 市值股票含有“壳价值”，应当剔除。价值因子用 E/P 表现最好，由此构建 CH-3 模型（市场、规模、价值）。做 A 股红利因子回测时，可以用 CH-3 作基准做因子归因。
