import pandas as pd

# 检查用户画像表结构
profile = pd.read_csv('user_profile_table.csv')
print("用户画像表结构:")
print(profile.columns.tolist())
print("\n前5行:")
print(profile.head())