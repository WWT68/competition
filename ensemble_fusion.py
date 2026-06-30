import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

print("=== 加权融合预测 ===")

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

# 填充缺失值
daily['mfd_daily_yield'] = daily['mfd_daily_yield'].fillna(daily['mfd_daily_yield'].mean())
daily['Interest_O_N'] = daily['Interest_O_N'].fillna(daily['Interest_O_N'].mean())
daily['Interest_1_W'] = daily['Interest_1_W'].fillna(daily['Interest_1_W'].mean())

# 8月数据
aug_2014 = daily[(daily['date'] >= 20140801) & (daily['date'] <= 20140831)].copy()
aug_2014['weekday'] = aug_2014['date_dt'].dt.weekday

# 方法1：8月周均值（得分120.688）
weekday_means = aug_2014.groupby('weekday')[['purchase', 'redeem']].mean()

# 方法2：线性回归预测
train_data = daily[(daily['date'] >= 20140401) & (daily['date'] <= 20140831)].copy()
train_data['weekday'] = train_data['date_dt'].dt.weekday

weekday_dummies = pd.get_dummies(train_data['weekday'], prefix='wd')
train_features = pd.concat([weekday_dummies, train_data[['mfd_daily_yield', 'Interest_O_N', 'Interest_1_W']]], axis=1)

purchase_model = LinearRegression()
purchase_model.fit(train_features, train_data['purchase'])

redeem_model = LinearRegression()
redeem_model.fit(train_features, train_data['redeem'])

# 预测9月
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

sept_df['purchase_reg'] = purchase_model.predict(sept_features)
sept_df['redeem_reg'] = redeem_model.predict(sept_features)

# 加权融合：80%周均值 + 20%回归
weight_weekly = 0.8
weight_reg = 0.2

sept_df['purchase'] = 0
sept_df['redeem'] = 0

for idx, row in sept_df.iterrows():
    weekday = row['weekday']
    weekly_purchase = weekday_means.loc[weekday, 'purchase']
    weekly_redeem = weekday_means.loc[weekday, 'redeem']
    
    fused_purchase = int(weekly_purchase * weight_weekly + row['purchase_reg'] * weight_reg)
    fused_redeem = int(weekly_redeem * weight_weekly + row['redeem_reg'] * weight_reg)
    
    sept_df.loc[idx, 'purchase'] = fused_purchase
    sept_df.loc[idx, 'redeem'] = fused_redeem

print(f"融合权重: 周均值{weight_weekly*100:.0f}% + 回归{weight_reg*100:.0f}%")

print(f"\n预测统计:")
print(f"  申购平均: {sept_df['purchase'].mean():,.0f}")
print(f"  赎回平均: {sept_df['redeem'].mean():,.0f}")
print(f"  对比8月申购: {sept_df['purchase'].mean() / aug_2014['purchase'].mean():.2f}x")
print(f"  对比8月赎回: {sept_df['redeem'].mean() / aug_2014['redeem'].mean():.2f}x")

# 保存预测
with open('tc_comp_predict_table.csv', 'w', encoding='utf-8', newline='') as f:
    for _, row in sept_df.iterrows():
        f.write(f"{row['date']},{row['purchase']},{row['redeem']}\n")

print("\n加权融合预测已保存")