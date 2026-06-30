import pandas as pd
import numpy as np

print("=== 指数平滑预测 ===")

# 读取数据
df = pd.read_csv('user_balance_table.csv', usecols=['report_date', 'total_purchase_amt', 'total_redeem_amt'])
daily = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
daily.columns = ['date', 'purchase', 'redeem']
daily['date_dt'] = pd.to_datetime(daily['date'], format='%Y%m%d')

# 使用7-8月数据
recent_data = daily[(daily['date'] >= 20140701) & (daily['date'] <= 20140831)].copy()
recent_data['weekday'] = recent_data['date_dt'].dt.weekday
recent_data = recent_data.sort_values('date_dt')

# 8月数据
aug_2014 = daily[(daily['date'] >= 20140801) & (daily['date'] <= 20140831)].copy()

# 指数平滑函数
def exp_smooth(data, alpha=0.3):
    result = [data.iloc[0]]
    for i in range(1, len(data)):
        result.append(alpha * data.iloc[i] + (1 - alpha) * result[i-1])
    return result

# 按周几分组进行指数平滑
weekday_smooth = {}
for wd in range(7):
    same_wd = recent_data[recent_data['weekday'] == wd]
    if len(same_wd) > 0:
        purchase_smooth = exp_smooth(same_wd['purchase'], alpha=0.4)
        redeem_smooth = exp_smooth(same_wd['redeem'], alpha=0.4)
        weekday_smooth[wd] = {
            'purchase': int(purchase_smooth[-1]),
            'redeem': int(redeem_smooth[-1])
        }

print("指数平滑后周几预测值:")
for wd in range(7):
    print(f"  周{wd}: 申购={weekday_smooth[wd]['purchase']:,}, 赎回={weekday_smooth[wd]['redeem']:,}")

# 预测9月
predictions = []
for day in range(1, 31):
    date = 20140900 + day
    date_dt = pd.to_datetime(str(date), format='%Y%m%d')
    weekday = date_dt.weekday()
    
    purchase = weekday_smooth[weekday]['purchase']
    redeem = weekday_smooth[weekday]['redeem']
    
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

# 保存预测
with open('tc_comp_predict_table.csv', 'w', encoding='utf-8', newline='') as f:
    for _, row in pred_df.iterrows():
        f.write(f"{row['date']},{row['purchase']},{row['redeem']}\n")

print("\n指数平滑预测已保存")