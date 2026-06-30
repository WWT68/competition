import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')

print("=== 残差ARIMA预测 ===")

# 读取数据
df = pd.read_csv('user_balance_table.csv', usecols=['report_date', 'total_purchase_amt', 'total_redeem_amt'])
daily = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
daily.columns = ['date', 'purchase', 'redeem']
daily['date_dt'] = pd.to_datetime(daily['date'], format='%Y%m%d')

# 使用4月-8月数据（稳定期）
stable_data = daily[(daily['date'] >= 20140401) & (daily['date'] <= 20140831)].copy()
stable_data['weekday'] = stable_data['date_dt'].dt.weekday

# 计算周模式均值（基于稳定期数据）
weekday_means = stable_data.groupby('weekday')[['purchase', 'redeem']].mean()
print("稳定期(4-8月)周几均值:")
print(weekday_means.apply(lambda x: round(x / 10000, 0)).astype(int))

# 8月数据
aug_2014 = daily[(daily['date'] >= 20140801) & (daily['date'] <= 20140831)].copy()

# 计算残差
stable_data['purchase_residual'] = stable_data['purchase'] - stable_data['weekday'].map(weekday_means['purchase'])
stable_data['redeem_residual'] = stable_data['redeem'] - stable_data['weekday'].map(weekday_means['redeem'])

# 对残差建立ARIMA模型
print("\n训练ARIMA模型...")

purchase_residuals = stable_data['purchase_residual'].values
purchase_model = ARIMA(purchase_residuals, order=(7, 1, 5))
purchase_fit = purchase_model.fit()

redeem_residuals = stable_data['redeem_residual'].values
redeem_model = ARIMA(redeem_residuals, order=(8, 1, 3))
redeem_fit = redeem_model.fit()

# 预测9月残差（30天）
print("\n预测9月残差...")
purchase_residual_pred = purchase_fit.predict(start=len(purchase_residuals), end=len(purchase_residuals)+29)
redeem_residual_pred = redeem_fit.predict(start=len(redeem_residuals), end=len(redeem_residuals)+29)

# 确保是numpy数组
if not isinstance(purchase_residual_pred, np.ndarray):
    purchase_residual_pred = purchase_residual_pred.values
if not isinstance(redeem_residual_pred, np.ndarray):
    redeem_residual_pred = redeem_residual_pred.values

# 生成最终预测
predictions = []
for day in range(1, 31):
    date = 20140900 + day
    date_dt = pd.to_datetime(str(date), format='%Y%m%d')
    weekday = date_dt.weekday()
    
    base_purchase = weekday_means.loc[weekday, 'purchase']
    base_redeem = weekday_means.loc[weekday, 'redeem']
    
    residual_idx = day - 1
    final_purchase = int(base_purchase + purchase_residual_pred[residual_idx])
    final_redeem = int(base_redeem + redeem_residual_pred[residual_idx])
    
    predictions.append({
        'date': date,
        'purchase': final_purchase,
        'redeem': final_redeem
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

print("\n残差ARIMA预测已保存")