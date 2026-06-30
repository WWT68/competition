import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

print("=== 线性回归预测 ===")

# 读取数据
df = pd.read_csv('user_balance_table.csv', usecols=['report_date', 'total_purchase_amt', 'total_redeem_amt'])
daily = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
daily.columns = ['date', 'purchase', 'redeem']
daily['date_dt'] = pd.to_datetime(daily['date'], format='%Y%m%d')

# 读取收益率数据
yield_df = pd.read_csv('mfd_day_share_interest.csv')
yield_df['date_dt'] = pd.to_datetime(yield_df['mfd_date'], format='%Y%m%d')
yield_df = yield_df[['date_dt', 'mfd_daily_yield']]

# 读取拆借利率数据
shibor_df = pd.read_csv('mfd_bank_shibor.csv')
shibor_df['date_dt'] = pd.to_datetime(shibor_df['mfd_date'], format='%Y%m%d')
shibor_df = shibor_df[['date_dt', 'Interest_O_N', 'Interest_1_W']]

# 合并数据
daily = daily.merge(yield_df, on='date_dt', how='left')
daily = daily.merge(shibor_df, on='date_dt', how='left')

# 填充缺失值（用均值）
daily['mfd_daily_yield'] = daily['mfd_daily_yield'].fillna(daily['mfd_daily_yield'].mean())
daily['Interest_O_N'] = daily['Interest_O_N'].fillna(daily['Interest_O_N'].mean())
daily['Interest_1_W'] = daily['Interest_1_W'].fillna(daily['Interest_1_W'].mean())

# 使用4月-8月数据训练
train_data = daily[(daily['date'] >= 20140401) & (daily['date'] <= 20140831)].copy()
train_data['weekday'] = train_data['date_dt'].dt.weekday

# 8月数据用于验证
aug_2014 = daily[(daily['date'] >= 20140801) & (daily['date'] <= 20140831)].copy()

# 创建特征：周几哑变量 + 收益率 + 拆借利率
weekday_dummies = pd.get_dummies(train_data['weekday'], prefix='wd')
train_features = pd.concat([weekday_dummies, train_data[['mfd_daily_yield', 'Interest_O_N', 'Interest_1_W']]], axis=1)

# 训练线性回归模型
print("训练线性回归模型...")
purchase_model = LinearRegression()
purchase_model.fit(train_features, train_data['purchase'])

redeem_model = LinearRegression()
redeem_model.fit(train_features, train_data['redeem'])

# 打印系数分析
print("\n申购模型系数:")
coef_df = pd.DataFrame({'特征': train_features.columns, '系数': purchase_model.coef_})
print(coef_df.round(2))

print("\n赎回模型系数:")
coef_df = pd.DataFrame({'特征': train_features.columns, '系数': redeem_model.coef_})
print(coef_df.round(2))

# 预测9月
print("\n预测9月...")

sept_dates = []
for day in range(1, 31):
    date = 20140900 + day
    date_dt = pd.to_datetime(str(date), format='%Y%m%d')
    sept_dates.append({'date': date, 'date_dt': date_dt, 'weekday': date_dt.weekday()})

sept_df = pd.DataFrame(sept_dates)

weekday_dummies_sept = pd.get_dummies(sept_df['weekday'], prefix='wd')

aug_yield_mean = aug_2014['mfd_daily_yield'].mean()
aug_shibor_on_mean = aug_2014['Interest_O_N'].mean()
aug_shibor_1w_mean = aug_2014['Interest_1_W'].mean()

sept_df['mfd_daily_yield'] = aug_yield_mean
sept_df['Interest_O_N'] = aug_shibor_on_mean
sept_df['Interest_1_W'] = aug_shibor_1w_mean

sept_features = pd.concat([weekday_dummies_sept, sept_df[['mfd_daily_yield', 'Interest_O_N', 'Interest_1_W']]], axis=1)

sept_features = sept_features[train_features.columns]

sept_df['purchase'] = purchase_model.predict(sept_features).astype(int)
sept_df['redeem'] = redeem_model.predict(sept_features).astype(int)

sept_df['purchase'] = sept_df['purchase'].clip(lower=0)
sept_df['redeem'] = sept_df['redeem'].clip(lower=0)

print(f"\n预测统计:")
print(f"  申购平均: {sept_df['purchase'].mean():,.0f}")
print(f"  赎回平均: {sept_df['redeem'].mean():,.0f}")
print(f"  对比8月申购: {sept_df['purchase'].mean() / aug_2014['purchase'].mean():.2f}x")
print(f"  对比8月赎回: {sept_df['redeem'].mean() / aug_2014['redeem'].mean():.2f}x")

# 保存预测
with open('tc_comp_predict_table.csv', 'w', encoding='utf-8', newline='') as f:
    for _, row in sept_df.iterrows():
        f.write(f"{row['date']},{row['purchase']},{row['redeem']}\n")

print("\n线性回归预测已保存")