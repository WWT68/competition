import pandas as pd
import numpy as np

print("=== 误差验证分析 ===")

# 读取数据
df = pd.read_csv('user_balance_table.csv', usecols=['report_date', 'total_purchase_amt', 'total_redeem_amt'])
daily = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
daily.columns = ['date', 'purchase', 'redeem']

# 转换为日期格式
daily['date'] = pd.to_datetime(daily['date'], format='%Y%m%d')

print("\n1. 数据概览")
print("数据时间范围:", daily['date'].min().strftime('%Y-%m-%d'), "至", daily['date'].max().strftime('%Y-%m-%d'))
print("总天数:", len(daily))

# 2. 滑动窗口验证（用前7天预测第8天）
print("\n2. 滑动窗口验证 (前7天预测第8天)")
purchase_errors = []
redeem_errors = []

for i in range(7, len(daily)):
    # 前7天数据
    window = daily.iloc[i-7:i]
    # 预测第8天（使用7天平均值）
    pred_purchase = window['purchase'].mean()
    pred_redeem = window['redeem'].mean()
    # 实际值
    actual_purchase = daily.iloc[i]['purchase']
    actual_redeem = daily.iloc[i]['redeem']
    
    # 计算相对误差
    if actual_purchase > 0:
        purchase_errors.append(abs(pred_purchase - actual_purchase) / actual_purchase)
    if actual_redeem > 0:
        redeem_errors.append(abs(pred_redeem - actual_redeem) / actual_redeem)

print("   申购预测误差统计:")
print("   平均误差:", round(np.mean(purchase_errors) * 100, 2), "%")
print("   中位数误差:", round(np.median(purchase_errors) * 100, 2), "%")
print("   最大误差:", round(max(purchase_errors) * 100, 2), "%")
print("   最小误差:", round(min(purchase_errors) * 100, 2), "%")
print("\n   赎回预测误差统计:")
print("   平均误差:", round(np.mean(redeem_errors) * 100, 2), "%")
print("   中位数误差:", round(np.median(redeem_errors) * 100, 2), "%")
print("   最大误差:", round(max(redeem_errors) * 100, 2), "%")
print("   最小误差:", round(min(redeem_errors) * 100, 2), "%")

# 3. 周模式分析
print("\n3. 周模式分析")
daily['weekday'] = daily['date'].dt.weekday  # 0=周一, 6=周日
weekday_stats = daily.groupby('weekday')[['purchase', 'redeem']].mean()
print("   周几模式 (周一=0, 周日=6):")
print(weekday_stats.apply(lambda x: round(x / 10000, 0)).astype(int))

# 4. 2014年7-8月验证
print("\n4. 2014年7-8月交叉验证")
july_2014 = daily[(daily['date'] >= '2014-07-01') & (daily['date'] <= '2014-07-31')]
aug_2014 = daily[(daily['date'] >= '2014-08-01') & (daily['date'] <= '2014-08-31')]

july_weekday = july_2014.groupby('weekday')[['purchase', 'redeem']].mean()
aug_weekday = aug_2014.groupby('weekday')[['purchase', 'redeem']].mean()

print("   使用7月周模式预测8月:")
combined = pd.DataFrame({
    '7月申购平均': july_weekday['purchase'].apply(lambda x: round(x / 10000, 0)).astype(int),
    '8月申购实际': aug_weekday['purchase'].apply(lambda x: round(x / 10000, 0)).astype(int),
    '申购误差%': round(abs(july_weekday['purchase'] - aug_weekday['purchase']) / aug_weekday['purchase'] * 100, 1),
    '7月赎回平均': july_weekday['redeem'].apply(lambda x: round(x / 10000, 0)).astype(int),
    '8月赎回实际': aug_weekday['redeem'].apply(lambda x: round(x / 10000, 0)).astype(int),
    '赎回误差%': round(abs(july_weekday['redeem'] - aug_weekday['redeem']) / aug_weekday['redeem'] * 100, 1)
})
print(combined)
print("\n   平均误差:")
print("   申购周模式预测误差:", round(combined['申购误差%'].mean(), 2), "%")
print("   赎回周模式预测误差:", round(combined['赎回误差%'].mean(), 2), "%")

# 5. 当前预测分析
print("\n5. 当前预测分析")
pred = pd.read_csv('tc_comp_predict_table.csv', header=None)
pred.columns = ['date', 'purchase', 'redeem']
pred['date'] = pd.to_datetime(pred['date'], format='%Y%m%d')
pred['weekday'] = pred['date'].dt.weekday

# 对比8月周模式
pred_weekday = pred.groupby('weekday')[['purchase', 'redeem']].mean()
print("   8月实际周模式 vs 9月预测周模式:")
comparison = pd.DataFrame({
    '8月申购': aug_weekday['purchase'].apply(lambda x: round(x / 10000, 0)).astype(int),
    '9月预测申购': pred_weekday['purchase'].apply(lambda x: round(x / 10000, 0)).astype(int),
    '申购比率': round(pred_weekday['purchase'] / aug_weekday['purchase'], 2),
    '8月赎回': aug_weekday['redeem'].apply(lambda x: round(x / 10000, 0)).astype(int),
    '9月预测赎回': pred_weekday['redeem'].apply(lambda x: round(x / 10000, 0)).astype(int),
    '赎回比率': round(pred_weekday['redeem'] / aug_weekday['redeem'], 2)
})
print(comparison)

# 6. 同比分析
print("\n6. 同比分析 (2013年9月 vs 2014年8月)")
sept_2013 = daily[(daily['date'] >= '2013-09-01') & (daily['date'] <= '2013-09-30')]
print("   2013年9月申购平均:", format(int(sept_2013['purchase'].mean()), ','))
print("   2014年8月申购平均:", format(int(aug_2014['purchase'].mean()), ','))
print("   同比增长率:", round(aug_2014['purchase'].mean() / sept_2013['purchase'].mean() * 100 - 100, 1), "%")

print("\n=== 验证完成 ===")