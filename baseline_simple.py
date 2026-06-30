import pandas as pd
import numpy as np

print("=== 回归基础预测 ===")

# 读取数据
df = pd.read_csv('user_balance_table.csv', usecols=['report_date', 'total_purchase_amt', 'total_redeem_amt'])
daily = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
daily.columns = ['date', 'purchase', 'redeem']
daily['date_dt'] = pd.to_datetime(daily['date'], format='%Y%m%d')

# 2014年8月数据
aug_2014 = daily[(daily['date'] >= 20140801) & (daily['date'] <= 20140831)].copy()
aug_2014['weekday'] = aug_2014['date_dt'].dt.weekday

# 计算每个周几的均值（最简单直接的方法）
weekday_means = aug_2014.groupby('weekday')[['purchase', 'redeem']].mean()
print("8月周几均值:")
print(weekday_means.apply(lambda x: round(x / 10000, 0)).astype(int))

# 预测9月 - 直接使用周几均值，不做任何额外调整
predictions = []
for day in range(1, 31):
    date = 20140900 + day
    date_dt = pd.to_datetime(str(date), format='%Y%m%d')
    weekday = date_dt.weekday()
    
    purchase = int(weekday_means.loc[weekday, 'purchase'])
    redeem = int(weekday_means.loc[weekday, 'redeem'])
    
    predictions.append({
        'date': date,
        'purchase': purchase,
        'redeem': redeem
    })

pred_df = pd.DataFrame(predictions)

print(f"\n预测统计:")
print(f"  申购平均: {pred_df['purchase'].mean():,.0f}")
print(f"  赎回平均: {pred_df['redeem'].mean():,.0f}")
print(f"  对比8月申购: {pred_df['purchase'].mean() / aug_2014['purchase'].mean():.2f}x")
print(f"  对比8月赎回: {pred_df['redeem'].mean() / aug_2014['redeem'].mean():.2f}x")

# 生成提交文件
with open('tc_comp_predict_table.csv', 'w', encoding='utf-8', newline='') as f:
    for _, row in pred_df.iterrows():
        f.write(f"{row['date']},{row['purchase']},{row['redeem']}\n")

print("\n基础预测已生成")
print("\n预测详情:")
print(pred_df.to_string(index=False))