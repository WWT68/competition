import pandas as pd
import numpy as np

print("=== 分析历史数据 ===")

# 分块读取并聚合数据
chunks = []
for chunk in pd.read_csv('user_balance_table.csv', chunksize=100000):
    chunks.append(chunk[['report_date', 'total_purchase_amt', 'total_redeem_amt']])

all_data = pd.concat(chunks)
daily_data = all_data.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
daily_data.columns = ['date', 'purchase', 'redeem']
daily_data['date'] = pd.to_datetime(daily_data['date'], format='%Y%m%d')

print(f"\n数据范围: {daily_data['date'].min()} 至 {daily_data['date'].max()}")
print(f"总天数: {len(daily_data)}")

# 分析最近一个月的数据
recent = daily_data[daily_data['date'] >= '2014-08-01']
print(f"\n2014年8月数据统计:")
print(f"  申购 - 最小值: {recent['purchase'].min():,.0f}")
print(f"  申购 - 最大值: {recent['purchase'].max():,.0f}")
print(f"  申购 - 平均值: {recent['purchase'].mean():,.0f}")
print(f"  赎回 - 最小值: {recent['redeem'].min():,.0f}")
print(f"  赎回 - 最大值: {recent['redeem'].max():,.0f}")
print(f"  赎回 - 平均值: {recent['redeem'].mean():,.0f}")

# 分析周模式
recent['weekday'] = recent['date'].dt.weekday
weekday_stats = recent.groupby('weekday')[['purchase', 'redeem']].mean()
print(f"\n周模式统计:")
print(weekday_stats)

# 分析2013年9月数据
sept_2013 = daily_data[(daily_data['date'] >= '2013-09-01') & (daily_data['date'] <= '2013-09-30')]
print(f"\n2013年9月数据统计:")
print(f"  申购 - 平均值: {sept_2013['purchase'].mean():,.0f}")
print(f"  赎回 - 平均值: {sept_2013['redeem'].mean():,.0f}")

# 趋势分析
aug_2014 = daily_data[(daily_data['date'] >= '2014-08-01') & (daily_data['date'] <= '2014-08-31')]
aug_2013 = daily_data[(daily_data['date'] >= '2013-08-01') & (daily_data['date'] <= '2013-08-31')]

print(f"\n同比增长分析:")
print(f"  申购: 2014年8月平均 {aug_2014['purchase'].mean():,.0f} vs 2013年8月平均 {aug_2013['purchase'].mean():,.0f}")
print(f"  增长率: {(aug_2014['purchase'].mean() / aug_2013['purchase'].mean() - 1) * 100:.1f}%")
print(f"  赎回: 2014年8月平均 {aug_2014['redeem'].mean():,.0f} vs 2013年8月平均 {aug_2013['redeem'].mean():,.0f}")
print(f"  增长率: {(aug_2014['redeem'].mean() / aug_2013['redeem'].mean() - 1) * 100:.1f}%")

# 检查当前预测
print(f"\n当前预测文件分析:")
pred = pd.read_csv('tc_comp_predict_table.csv', header=None)
pred.columns = ['date', 'purchase', 'redeem']
print(f"  申购 - 平均值: {pred['purchase'].mean():,.0f}")
print(f"  赎回 - 平均值: {pred['redeem'].mean():,.0f}")

# 对比
print(f"\n预测 vs 2014年8月:")
print(f"  申购: 预测 {pred['purchase'].mean():,.0f} vs 8月实际 {aug_2014['purchase'].mean():,.0f}")
print(f"  比例: {pred['purchase'].mean() / aug_2014['purchase'].mean():.2f}")
print(f"  赎回: 预测 {pred['redeem'].mean():,.0f} vs 8月实际 {aug_2014['redeem'].mean():,.0f}")
print(f"  比例: {pred['redeem'].mean() / aug_2014['redeem'].mean():.2f}")