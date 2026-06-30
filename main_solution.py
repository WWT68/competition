"""
================================================================================
机器学习课程设计 - 核心代码汇总
================================================================================
天池大赛·资金流入流出预测
得分：120.688分（周期因子模型）

使用方法：
1. 确保当前目录包含以下数据文件：
   - user_balance_table.csv      # 用户余额数据
   - mfd_day_share_interest.csv  # 收益率数据
   - mfd_bank_shibor.csv         # 拆借利率数据

2. 运行 python main_solution.py 即可生成预测文件
================================================================================
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 第一部分：数据加载与预处理
# =============================================================================

def load_and_preprocess_data():
    """
    加载并预处理所有数据
    
    Returns:
        daily: 日度汇总数据
        yield_df: 收益率数据
        shibor_df: 拆借利率数据
    """
    # 读取用户余额数据
    df = pd.read_csv('user_balance_table.csv', 
                     usecols=['report_date', 'total_purchase_amt', 'total_redeem_amt'])
    
    # 按日期汇总
    daily = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
    daily.columns = ['date', 'purchase', 'redeem']
    daily['date_dt'] = pd.to_datetime(daily['date'], format='%Y%m%d')
    daily['weekday'] = daily['date_dt'].dt.weekday
    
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
    
    return daily, yield_df, shibor_df


# =============================================================================
# 第二部分：周期因子模型（核心模型 - 最终选用）
# =============================================================================

class WeeklyPatternModel:
    """
    周期因子预测模型
    
    原理：基于历史数据的周期性模式，预测未来同周期的值
    
    特点：
    - 简单直观，易于解释
    - 适合周期性明显的数据
    - 不需要外部特征数据
    """
    
    def __init__(self):
        self.weekday_means = None
        
    def fit(self, data, start_date, end_date):
        """
        训练模型
        
        参数:
            data: 日度数据 DataFrame
            start_date: 训练数据开始日期 (int)
            end_date: 训练数据结束日期 (int)
        """
        train_data = data[
            (data['date'] >= start_date) & 
            (data['date'] <= end_date)
        ]
        
        # 计算各周几的均值
        self.weekday_means = train_data.groupby('weekday')[['purchase', 'redeem']].mean()
        
        return self
    
    def predict(self, start_date, num_days=30):
        """
        预测未来
        
        参数:
            start_date: 预测开始日期 (int)
            num_days: 预测天数
        
        返回:
            predictions: 预测结果 DataFrame
        """
        predictions = []
        
        for day in range(1, num_days + 1):
            date = start_date + day
            date_dt = pd.to_datetime(str(date), format='%Y%m%d')
            weekday = date_dt.weekday()
            
            purchase = int(self.weekday_means.loc[weekday, 'purchase'])
            redeem = int(self.weekday_means.loc[weekday, 'redeem'])
            
            predictions.append({
                'date': date,
                'purchase': purchase,
                'redeem': redeem
            })
        
        return pd.DataFrame(predictions)
    
    def save_submission(self, predictions, output_path):
        """
        保存提交文件
        """
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            for _, row in predictions.iterrows():
                f.write(f"{row['date']},{row['purchase']},{row['redeem']}\n")


# =============================================================================
# 第三部分：线性回归模型（对比模型）
# =============================================================================

from sklearn.linear_model import LinearRegression

class LinearRegressionModel:
    """
    线性回归预测模型
    
    特征：周几哑变量 + 金融指标
    """
    
    def __init__(self):
        self.purchase_model = LinearRegression()
        self.redeem_model = LinearRegression()
        self.feature_columns = None
        
    def create_features(self, df):
        """创建特征"""
        weekday_dummies = pd.get_dummies(df['weekday'], prefix='wd')
        features = pd.concat([
            weekday_dummies,
            df[['mfd_daily_yield', 'Interest_O_N', 'Interest_1_W']]
        ], axis=1)
        return features
    
    def fit(self, data, start_date, end_date):
        """训练模型"""
        train_data = data[
            (data['date'] >= start_date) & 
            (data['date'] <= end_date)
        ].copy()
        
        X = self.create_features(train_data)
        self.feature_columns = X.columns
        
        self.purchase_model.fit(X, train_data['purchase'])
        self.redeem_model.fit(X, train_data['redeem'])
        
        return self
    
    def predict(self, future_data):
        """预测"""
        future_data = future_data.copy()
        X = self.create_features(future_data)
        
        # 确保特征顺序一致
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_columns]
        
        predictions = {
            'purchase': self.purchase_model.predict(X).astype(int),
            'redeem': self.redeem_model.predict(X).astype(int)
        }
        
        return predictions


# =============================================================================
# 第四部分：指数平滑模型（对比模型）
# =============================================================================

def exponential_smoothing(data, alpha=0.3):
    """
    指数平滑
    
    公式: S_t = alpha * y_t + (1 - alpha) * S_{t-1}
    
    参数:
        data: 时间序列数据 (Series)
        alpha: 平滑系数 (0 < alpha < 1)
    
    返回:
        平滑后的序列
    """
    result = [data.iloc[0]]
    for i in range(1, len(data)):
        result.append(alpha * data.iloc[i] + (1 - alpha) * result[i-1])
    return np.array(result)


class ExponentialSmoothingModel:
    """
    指数平滑预测模型
    
    特点：考虑历史数据的指数衰减权重，能捕捉趋势变化
    """
    
    def __init__(self, alpha=0.4):
        self.alpha = alpha
        self.weekday_smooth = None
        
    def fit(self, data, start_date, end_date):
        """训练模型"""
        train_data = data[
            (data['date'] >= start_date) & 
            (data['date'] <= end_date)
        ].copy()
        train_data = train_data.sort_values('date_dt')
        
        self.weekday_smooth = {}
        for wd in range(7):
            same_wd = train_data[train_data['weekday'] == wd]
            if len(same_wd) > 0:
                purchase_smooth = exponential_smoothing(
                    same_wd['purchase'], self.alpha
                )
                redeem_smooth = exponential_smoothing(
                    same_wd['redeem'], self.alpha
                )
                self.weekday_smooth[wd] = {
                    'purchase': int(purchase_smooth[-1]),
                    'redeem': int(redeem_smooth[-1])
                }
        
        return self
    
    def predict(self, start_date, num_days=30):
        """预测"""
        predictions = []
        
        for day in range(1, num_days + 1):
            date = start_date + day
            date_dt = pd.to_datetime(str(date), format='%Y%m%d')
            weekday = date_dt.weekday()
            
            purchase = self.weekday_smooth[weekday]['purchase']
            redeem = self.weekday_smooth[weekday]['redeem']
            
            predictions.append({
                'date': date,
                'purchase': purchase,
                'redeem': redeem
            })
        
        return pd.DataFrame(predictions)


# =============================================================================
# 第五部分：ARIMA模型（对比模型）
# =============================================================================

from statsmodels.tsa.arima.model import ARIMA

class ARIMAModel:
    """
    ARIMA时间序列预测模型
    
    参数:
        purchase_order: 申购序列的(p,d,q)阶数
        redeem_order: 赎回序列的(p,d,q)阶数
    """
    
    def __init__(self, purchase_order=(7, 1, 5), redeem_order=(8, 1, 3)):
        self.purchase_order = purchase_order
        self.redeem_order = redeem_order
        self.weekday_means = None
        self.purchase_fit = None
        self.redeem_fit = None
        
    def fit(self, data, start_date, end_date):
        """训练模型"""
        train_data = data[
            (data['date'] >= start_date) & 
            (data['date'] <= end_date)
        ].copy()
        
        # 计算周模式
        self.weekday_means = train_data.groupby('weekday')[['purchase', 'redeem']].mean()
        
        # 计算残差
        train_data['purchase_residual'] = train_data['purchase'] - train_data['weekday'].map(
            self.weekday_means['purchase'])
        train_data['redeem_residual'] = train_data['redeem'] - train_data['weekday'].map(
            self.weekday_means['redeem'])
        
        # 训练ARIMA
        self.purchase_fit = ARIMA(
            train_data['purchase_residual'].values, 
            order=self.purchase_order
        ).fit()
        
        self.redeem_fit = ARIMA(
            train_data['redeem_residual'].values, 
            order=self.redeem_order
        ).fit()
        
        return self
    
    def predict(self, start_date, num_days=30):
        """预测"""
        n = len(self.purchase_fit.resid)
        
        purchase_residual_pred = self.purchase_fit.predict(
            start=n, end=n + num_days - 1)
        redeem_residual_pred = self.redeem_fit.predict(
            start=n, end=n + num_days - 1)
        
        predictions = []
        for day in range(1, num_days + 1):
            date = start_date + day
            date_dt = pd.to_datetime(str(date), format='%Y%m%d')
            weekday = date_dt.weekday()
            
            idx = day - 1
            purchase = int(
                self.weekday_means.loc[weekday, 'purchase'] + 
                purchase_residual_pred[idx]
            )
            redeem = int(
                self.weekday_means.loc[weekday, 'redeem'] + 
                redeem_residual_pred[idx]
            )
            
            predictions.append({
                'date': date,
                'purchase': max(0, purchase),
                'redeem': max(0, redeem)
            })
        
        return pd.DataFrame(predictions)


# =============================================================================
# 第六部分：模型评估
# =============================================================================

def evaluate_model(predictions, actuals):
    """
    评估模型性能
    
    参数:
        predictions: 预测结果 DataFrame
        actuals: 实际结果 DataFrame
    
    返回:
        scores: 评估指标 dict
    """
    # 计算相对误差
    predictions = predictions.copy()
    predictions['purchase_error'] = abs(
        predictions['purchase'] - actuals['purchase'].values
    ) / actuals['purchase'].values
    predictions['redeem_error'] = abs(
        predictions['redeem'] - actuals['redeem'].values
    ) / actuals['redeem'].values
    
    # 计算得分
    def score(error):
        if error >= 0.3:
            return 0
        return 10 * (1 - error / 0.3)
    
    predictions['purchase_score'] = predictions['purchase_error'].apply(score)
    predictions['redeem_score'] = predictions['redeem_error'].apply(score)
    
    return {
        'purchase_error': predictions['purchase_error'].mean(),
        'redeem_error': predictions['redeem_error'].mean(),
        'purchase_score': predictions['purchase_score'].mean(),
        'redeem_score': predictions['redeem_score'].mean(),
        'total_score': (
            predictions['purchase_score'].mean() * 0.45 + 
            predictions['redeem_score'].mean() * 0.55
        )
    }


# =============================================================================
# 第七部分：数据可视化
# =============================================================================

def visualize_analysis(daily, predictions):
    """
    可视化分析结果
    
    参数:
        daily: 日度数据 DataFrame
        predictions: 预测结果 DataFrame
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 图1：历史趋势
        ax1 = axes[0, 0]
        ax1.plot(daily['date_dt'], daily['purchase'] / 1e6, 
                 label='申购', alpha=0.7)
        ax1.plot(daily['date_dt'], daily['redeem'] / 1e6, 
                 label='赎回', alpha=0.7)
        ax1.set_title('历史资金流入流出趋势')
        ax1.set_xlabel('日期')
        ax1.set_ylabel('金额（百万元）')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 图2：周模式
        ax2 = axes[0, 1]
        aug_data = daily[(daily['date'] >= 20140801) & (daily['date'] <= 20140831)]
        weekday_stats = aug_data.groupby('weekday')[['purchase', 'redeem']].mean() / 1e6
        
        x = range(7)
        width = 0.35
        ax2.bar([i - width/2 for i in x], weekday_stats['purchase'], 
                width, label='申购')
        ax2.bar([i + width/2 for i in x], weekday_stats['redeem'], 
                width, label='赎回')
        ax2.set_title('8月周内模式')
        ax2.set_xlabel('星期')
        ax2.set_ylabel('平均金额（百万元）')
        ax2.set_xticks(x)
        ax2.set_xticklabels(['周一', '周二', '周三', '周四', '周五', '周六', '周日'])
        ax2.legend()
        
        # 图3：月度趋势
        ax3 = axes[1, 0]
        daily['month'] = daily['date_dt'].dt.to_period('M')
        monthly = daily.groupby('month')[['purchase', 'redeem']].sum() / 1e8
        
        x = range(len(monthly))
        ax3.bar([i - width/2 for i in x], monthly['purchase'], 
                width, label='申购')
        ax3.bar([i + width/2 for i in x], monthly['redeem'], 
                width, label='赎回')
        ax3.set_title('月度资金流动对比')
        ax3.set_xlabel('月份')
        ax3.set_ylabel('金额（亿元）')
        ax3.legend()
        
        # 图4：预测结果
        ax4 = axes[1, 1]
        pred_dates = pd.to_datetime(predictions['date'].astype(str), format='%Y%m%d')
        ax4.plot(pred_dates, predictions['purchase'] / 1e6, 
                 label='预测申购', marker='o', markersize=4)
        ax4.plot(pred_dates, predictions['redeem'] / 1e6, 
                 label='预测赎回', marker='s', markersize=4)
        ax4.set_title('9月预测结果')
        ax4.set_xlabel('日期')
        ax4.set_ylabel('预测金额（百万元）')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('analysis_results.png', dpi=150, bbox_inches='tight')
        plt.show()
        
    except ImportError:
        print("提示：安装matplotlib可生成可视化图表")
        print("运行: pip install matplotlib")


# =============================================================================
# 主程序
# =============================================================================

def main():
    """
    主函数：运行完整预测流程
    """
    print("=" * 60)
    print("资金流入流出预测 - 机器学习课程设计")
    print("=" * 60)
    
    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    daily, yield_df, shibor_df = load_and_preprocess_data()
    print(f"    数据加载完成，共 {len(daily)} 条记录")
    
    # 2. 训练周期因子模型（核心模型）
    print("\n[2/5] 训练周期因子模型...")
    weekly_model = WeeklyPatternModel()
    weekly_model.fit(daily, 20140801, 20140831)  # 使用8月数据训练
    print("    模型训练完成")
    
    # 3. 预测9月
    print("\n[3/5] 预测9月数据...")
    predictions = weekly_model.predict(20140901, 30)
    print(f"    预测完成，共 {len(predictions)} 天数据")
    
    # 4. 保存结果
    print("\n[4/5] 保存预测结果...")
    weekly_model.save_submission(predictions, 'tc_comp_predict_table.csv')
    print("    结果已保存至 tc_comp_predict_table.csv")
    
    # 5. 打印统计
    print("\n[5/5] 预测统计：")
    aug_data = daily[(daily['date'] >= 20140801) & (daily['date'] <= 20140831)]
    print(f"    8月实际 - 申购平均: {aug_data['purchase'].mean():,.0f}")
    print(f"    8月实际 - 赎回平均: {aug_data['redeem'].mean():,.0f}")
    print(f"    9月预测 - 申购平均: {predictions['purchase'].mean():,.0f}")
    print(f"    9月预测 - 赎回平均: {predictions['redeem'].mean():,.0f}")
    
    # 6. 可视化
    print("\n[可选] 生成可视化...")
    visualize_analysis(daily, predictions)
    
    print("\n" + "=" * 60)
    print("预测完成！")
    print("=" * 60)
    
    return predictions


if __name__ == "__main__":
    predictions = main()
