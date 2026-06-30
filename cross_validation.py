import pandas as pd
import numpy as np

print("=== 交叉验证测试 ===")

# 读取数据
df = pd.read_csv('user_balance_table.csv', usecols=['report_date', 'total_purchase_amt', 'total_redeem_amt'])
daily = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
daily.columns = ['date', 'purchase', 'redeem']
daily['date_dt'] = pd.to_datetime(daily['date'], format='%Y%m%d')
daily['weekday'] = daily['date_dt'].dt.weekday

# 使用4-7月作为训练数据，预测8月
train_data = daily[(daily['date'] >= 20140401) & (daily['date'] <= 20140731)].copy()
test_data = daily[(daily['date'] >= 20140801) & (daily['date'] <= 20140831)].copy()

# 方法1：训练期周均值
train_weekday_means = train_data.groupby('weekday')[['purchase', 'redeem']].mean()

# 方法2：7月周均值（最近一个月）
jul_data = daily[(daily['date'] >= 20140701) & (daily['date'] <= 20140731)].copy()
jul_weekday_means = jul_data.groupby('weekday')[['purchase', 'redeem']].mean()

# 方法3：6-7月周均值（最近两个月）
jun_jul_data = daily[(daily['date'] >= 20140601) & (daily['date'] <= 20140731)].copy()
jun_jul_weekday_means = jun_jul_data.groupby('weekday')[['purchase', 'redeem']].mean()

# 方法4：8月实际（用于对比）

print("测试结果（预测8月，对比实际值）:")

# 方法1：训练期周均值
pred1 = []
for _, row in test_data.iterrows():
    wd = row['weekday']
    pred1.append({
        'date': row['date'],
        'purchase_pred': train_weekday_means.loc[wd, 'purchase'],
        'redeem_pred': train_weekday_means.loc[wd, 'redeem'],
        'purchase_true': row['purchase'],
        'redeem_true': row['redeem']
    })
pred1_df = pd.DataFrame(pred1)
pred1_df['purchase_error'] = abs(pred1_df['purchase_pred'] - pred1_df['purchase_true']) / pred1_df['purchase_true']
pred1_df['redeem_error'] = abs(pred1_df['redeem_pred'] - pred1_df['redeem_true']) / pred1_df['redeem_true']

# 方法2：7月周均值
pred2 = []
for _, row in test_data.iterrows():
    wd = row['weekday']
    pred2.append({
        'date': row['date'],
        'purchase_pred': jul_weekday_means.loc[wd, 'purchase'],
        'redeem_pred': jul_weekday_means.loc[wd, 'redeem'],
        'purchase_true': row['purchase'],
        'redeem_true': row['redeem']
    })
pred2_df = pd.DataFrame(pred2)
pred2_df['purchase_error'] = abs(pred2_df['purchase_pred'] - pred2_df['purchase_true']) / pred2_df['purchase_true']
pred2_df['redeem_error'] = abs(pred2_df['redeem_pred'] - pred2_df['redeem_true']) / pred2_df['redeem_true']

# 方法3：6-7月周均值
pred3 = []
for _, row in test_data.iterrows():
    wd = row['weekday']
    pred3.append({
        'date': row['date'],
        'purchase_pred': jun_jul_weekday_means.loc[wd, 'purchase'],
        'redeem_pred': jun_jul_weekday_means.loc[wd, 'redeem'],
        'purchase_true': row['purchase'],
        'redeem_true': row['redeem']
    })
pred3_df = pd.DataFrame(pred3)
pred3_df['purchase_error'] = abs(pred3_df['purchase_pred'] - pred3_df['purchase_true']) / pred3_df['purchase_true']
pred3_df['redeem_error'] = abs(pred3_df['redeem_pred'] - pred3_df['redeem_true']) / pred3_df['redeem_true']

# 计算得分
def score(error):
    if error >= 0.3: return 0
    return 10 * (1 - error / 0.3)

print(f"\n方法1（4-7月周均值）:")
print(f"  申购平均误差: {pred1_df['purchase_error'].mean()*100:.2f}%")
print(f"  赎回平均误差: {pred1_df['redeem_error'].mean()*100:.2f}%")
print(f"  申购得分: {pred1_df['purchase_error'].apply(score).mean():.2f}")
print(f"  赎回得分: {pred1_df['redeem_error'].apply(score).mean():.2f}")
print(f"  总分: {pred1_df['purchase_error'].apply(score).mean()*0.45 + pred1_df['redeem_error'].apply(score).mean()*0.55:.2f}")

print(f"\n方法2（7月周均值）:")
print(f"  申购平均误差: {pred2_df['purchase_error'].mean()*100:.2f}%")
print(f"  赎回平均误差: {pred2_df['redeem_error'].mean()*100:.2f}%")
print(f"  申购得分: {pred2_df['purchase_error'].apply(score).mean():.2f}")
print(f"  赎回得分: {pred2_df['redeem_error'].apply(score).mean():.2f}")
print(f"  总分: {pred2_df['purchase_error'].apply(score).mean()*0.45 + pred2_df['redeem_error'].apply(score).mean()*0.55:.2f}")

print(f"\n方法3（6-7月周均值）:")
print(f"  申购平均误差: {pred3_df['purchase_error'].mean()*100:.2f}%")
print(f"  赎回平均误差: {pred3_df['redeem_error'].mean()*100:.2f}%")
print(f"  申购得分: {pred3_df['purchase_error'].apply(score).mean():.2f}")
print(f"  赎回得分: {pred3_df['redeem_error'].apply(score).mean():.2f}")
print(f"  总分: {pred3_df['purchase_error'].apply(score).mean()*0.45 + pred3_df['redeem_error'].apply(score).mean()*0.55:.2f}")

# 根据交叉验证结果选择最佳方法
print("\n根据交叉验证结果选择最佳方法...")