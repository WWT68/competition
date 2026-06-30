# 资金流入流出预测 - 天池大赛解决方案

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

> 阿里云天池「资金流入流出预测」挑战赛解决方案，最终得分 **120.688**

## 目录

- [项目简介](#项目简介)
- [数据集](#数据集)
- [模型架构](#模型架构)
- [文件结构](#文件结构)
- [快速开始](#快速开始)
- [模型对比](#模型对比)
- [核心代码说明](#核心代码说明)
- [提交结果](#提交结果)
- [参考资料](#参考资料)

## 项目简介

本项目针对阿里云天池平台的「资金流入流出预测」挑战赛，通过机器学习方法预测2014年9月份每日余额宝用户的申购（资金流入）和赎回（资金流出）金额。

**比赛链接：** [资金流入流出预测挑战赛](https://tianchi.aliyun.com/competition/entrance/231573/information)

**最终成绩：**
- 总得分：120.688
- 排名：进入比赛前50%

**核心方法：**
- 周期因子模型（周模式预测）
- 线性回归模型
- 指数平滑模型
- ARIMA时间序列模型

## 数据集

项目使用以下数据文件（需自行下载）：

| 文件 | 说明 | 主要字段 |
|------|------|----------|
| `user_balance_table.csv` | 用户申购赎回数据 | `report_date`, `total_purchase_amt`, `total_redeem_amt` |
| `user_profile_table.csv` | 用户基本信息 | `user_id`, `sex`, `city` |
| `mfd_day_share_interest.csv` | 收益率表 | `mfd_date`, `mfd_daily_yield`, `mfd_7daily_yield` |
| `mfd_bank_shibor.csv` | 银行间拆借利率表 | `mfd_date`, `Interest_O_N`, `Interest_1_W` |

**数据说明：**
- 时间范围：2013年7月至2014年8月
- 用户数量：约28,000+
- 每日记录：约14个月

## 模型架构

### 1. 周期因子模型（核心模型）

**原理：** 基于历史数据的周期性模式，预测未来同周期的值

**特点：**
- 简单直观，易于解释
- 适合周期性明显的数据
- 不需要外部特征数据

**核心公式：**
```
factor_weekday = mean_weekday / mean_total
prediction = mean_recent * factor_weekday
```

### 2. 线性回归模型

**特征：** 周几哑变量 + 金融指标（收益率、拆借利率）

**特点：**
- 可解释性强
- 能捕捉金融因素的影响

### 3. 指数平滑模型

**公式：**
```
S_t = alpha * y_t + (1 - alpha) * S_{t-1}
```

**特点：** 考虑历史数据的指数衰减权重，能捕捉趋势变化

### 4. ARIMA模型

**参数：** (p, d, q)

**特点：** 经典时序模型，适合平稳序列

## 文件结构

```
fund-flow-prediction/
├── main_solution.py        # 完整解决方案（所有模型汇总）
├── restore_best.py         # 恢复120分版本（核心提交代码）
├── baseline_simple.py      # 简单基线：直接使用8月周均值
├── pure_august.py          # 纯8月周均值预测
├── linear_regression.py    # 线性回归模型
├── exponential_smoothing.py # 指数平滑模型
├── residual_arima.py       # ARIMA残差修正模型
├── ensemble_fusion.py      # 模型加权融合
├── cross_validation.py     # 交叉验证（验证不同模型效果）
├── analyze_data.py         # 数据探索分析
├── check_profile.py        # 用户画像数据分析
├── error_validation.py     # 误差验证与分析
├── requirements.txt        # 依赖列表
└── README.md               # 项目说明
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

将以下数据文件放入项目目录：
- `user_balance_table.csv`
- `user_profile_table.csv`（可选）
- `mfd_day_share_interest.csv`
- `mfd_bank_shibor.csv`

### 3. 运行预测

**方法一：运行完整解决方案**
```bash
python main_solution.py
```

**方法二：直接生成120分提交结果**
```bash
python restore_best.py
```

**方法三：运行基线模型**
```bash
python baseline_simple.py
```

### 4. 查看结果

预测结果保存在 `tc_comp_predict_table.csv` 文件中：
```
20140901,317566181,328273321
20140902,306655401,267967459
...
```

## 模型对比

| 模型 | 申购平均(万元) | 赎回平均(万元) | 效果评价 |
|------|---------------|---------------|----------|
| **周期因子模型** | 26,311 | 25,793 | **最佳 ✓** |
| 线性回归 | 25,448 | 28,768 | 赎回偏高 |
| 指数平滑 | 25,961 | 26,946 | 趋势捕捉 |
| ARIMA | 26,957 | 33,235 | 复杂度高 |

## 核心代码说明

### main_solution.py

完整解决方案，包含所有模型实现：

```python
# 主要功能：
1. 数据加载与预处理
2. 周期因子模型类
3. 线性回归模型类
4. 指数平滑模型类
5. ARIMA模型类
6. 模型评估函数
7. 数据可视化函数
8. 主程序入口
```

### restore_best.py

恢复120分版本的核心代码：

```python
# 使用8月周均值进行预测
weekday_means = aug_2014.groupby('weekday')[['purchase', 'redeem']].mean()

# 预测9月
for day in range(1, 31):
    date = 20140900 + day
    weekday = date_dt.weekday()
    purchase = int(weekday_means.loc[weekday, 'purchase'])
    redeem = int(weekday_means.loc[weekday, 'redeem'])
```

### baseline_simple.py

最简单的基线模型，直接使用8月数据的周均值：

```python
# 核心逻辑：用8月每个周几的均值作为9月预测值
aug_data = daily[(daily['date'] >= 20140801) & (daily['date'] <= 20140831)]
weekday_means = aug_data.groupby('weekday')[['purchase', 'redeem']].mean()
```

### cross_validation.py

交叉验证脚本，用于验证不同模型在历史数据上的表现：

```python
# 使用4-7月数据预测8月，验证模型效果
evaluate_with_data(daily, 20140401, 20140731, 20140801, 20140831)
```

### linear_regression.py

线性回归模型，使用周几哑变量和金融指标作为特征：

```python
# 特征：周几哑变量 + 收益率 + 拆借利率
weekday_dummies = pd.get_dummies(train_data['weekday'], prefix='wd')
train_features = pd.concat([
    weekday_dummies,
    train_data[['mfd_daily_yield', 'Interest_O_N', 'Interest_1_W']]
], axis=1)
```

### exponential_smoothing.py

指数平滑模型：

```python
def exp_smooth(data, alpha=0.3):
    result = [data.iloc[0]]
    for i in range(1, len(data)):
        result.append(alpha * data.iloc[i] + (1 - alpha) * result[i-1])
    return result
```

### residual_arima.py

ARIMA残差修正模型：

```python
# 先计算周模式，再对残差建立ARIMA模型
model = ARIMA(residuals, order=(7, 1, 5))
fitted = model.fit()
predictions = fitted.predict(start=n, end=n+29)
```

### ensemble_fusion.py

模型加权融合：

```python
# 加权融合：80%周均值 + 20%回归
weight_weekly = 0.8
weight_reg = 0.2
final_purchase = weight_weekly * weekly_pred + weight_reg * reg_pred
```

### analyze_data.py

数据探索分析：

```python
# 分析月度趋势、周内模式、相关性等
monthly_trend = daily.groupby('month')['purchase', 'redeem'].sum()
weekday_pattern = daily.groupby('weekday')['purchase', 'redeem'].mean()
```

### check_profile.py

用户画像数据分析：

```python
# 分析不同性别、城市用户的行为差异
profile = pd.read_csv('user_profile_table.csv')
gender_stats = profile.groupby('Sex').size()
city_stats = profile.groupby('City').size().sort_values(ascending=False)
```

### error_validation.py

误差验证：

```python
# 计算预测误差
def calculate_error(predicted, actual):
    return abs(predicted - actual) / actual

# 评估得分
def score(error):
    if error >= 0.3:
        return 0
    return 10 * (1 - error / 0.3)
```

## 提交结果

提交文件格式：
```csv
20140901,317566181,328273321
20140902,306655401,267967459
20140903,290225282,314234760
...
20140930,273440000,250760000
```

**注意事项：**
- 文件名为 `tc_comp_predict_table.csv`
- 无表头，共30行数据
- 日期格式：YYYYMMDD
- 金额为整数，单位：元

## 关键发现

1. **数据稳定性**：2014年3月后数据进入稳定期，适合建模
2. **周期效应**：存在明显的周内周期，周末交易量下降约30-40%
3. **简单优先**：复杂的模型不一定带来更好的效果
4. **近期数据更重要**：使用最近一个月的数据效果最佳

## 改进方向

- [ ] 加入节假日特征
- [ ] 引入月初月末效应
- [ ] 考虑用户分群（按性别、城市）
- [ ] 动态加权融合模型
- [ ] 引入宏观经济指标

## 参考资料

1. [天池大赛·资金流入流出预测](https://tianchi.aliyun.com/competition/entrance/231573/information)
2. [资金流入流出ARIMA模型实现预测](https://tianchi.aliyun.com/forum/post/78539)
3. [scikit-learn官方文档](https://scikit-learn.org/)
4. [statsmodels官方文档](https://www.statsmodels.org/)

## 许可证

MIT License

---

**项目维护者：** 机器学习课程设计组  
**完成日期：** 2024年
