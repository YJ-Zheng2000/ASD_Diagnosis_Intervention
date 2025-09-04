import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scienceplots

file_path = 'data_csv.csv'  # 替换为你的文件路径
df = pd.read_csv(file_path)

df = df.drop(columns=["CASE_NO_PATIENT'S"])

target = df['ASD_traits'].replace({'Yes': 1, 'No': 0})

categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
numerical_columns = df.select_dtypes(exclude=['object']).columns.tolist()

categorical_columns.remove('ASD_traits')

df[numerical_columns] = df[numerical_columns].fillna(df[numerical_columns].mean())
df[numerical_columns] = (df[numerical_columns] - df[numerical_columns].mean()) / df[numerical_columns].std()

df[categorical_columns] = df[categorical_columns].fillna(df[categorical_columns].mode().iloc[0])
df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)

X = df.drop(columns=['ASD_traits'])

plt.style.use(['science', 'ieee'])

plt.figure(figsize=(12, 8))

for column in X.columns:
    sns.kdeplot(X[column])

plt.legend(['Different Feature'], loc='upper right')
plt.title("Standardized Feature Distributions", fontsize=16)
plt.xlabel("Value")
plt.ylabel("Density")

plt.savefig(r'C:\Users\19828\Desktop\Frontiers_LaTeX_Templates\standardized_feature_distributions.jpg', dpi=500, bbox_inches='tight')
plt.show()
