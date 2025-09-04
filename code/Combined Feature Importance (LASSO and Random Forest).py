import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'LASSO_Coefficient': lasso_coef,
    'RandomForest_Importance': feature_importances
})

importance_df['LASSO_Selected'] = importance_df['LASSO_Coefficient'].apply(lambda x: x != 0)
importance_df['RF_Selected'] = importance_df['RandomForest_Importance'].rank(ascending=False) <= 15

importance_df['Combined_Importance'] = (importance_df['LASSO_Coefficient'].abs() + importance_df['RandomForest_Importance']) / 2
combined_importance_df = importance_df.sort_values(by='Combined_Importance', ascending=False).head(15)

plt.figure(figsize=(12, 8))
colors = []
for _, row in combined_importance_df.iterrows():
    if row['LASSO_Selected'] and row['RF_Selected']:
        colors.append('purple')
    elif row['LASSO_Selected']:
        colors.append('red')
    elif row['RF_Selected']:
        colors.append('blue')

sns.barplot(y=combined_importance_df['Feature'], x=combined_importance_df['Combined_Importance'], palette=colors, edgecolor="black")
plt.title("Combined Feature Importance (LASSO and Random Forest)", fontsize=16, weight='bold')
plt.xlabel("Combined Importance Score", fontsize=14)
plt.ylabel("Feature Name", fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

handles = [
    plt.Line2D([0], [0], color='red', lw=4, label='LASSO Selected'),
    plt.Line2D([0], [0], color='blue', lw=4, label='Random Forest Selected'),
    plt.Line2D([0], [0], color='purple', lw=4, label='Both Selected')
]
plt.legend(handles=handles, loc='lower right', fontsize=12)

plt.tight_layout()
plt.savefig(r'C:\Users\19828\Desktop\Frontiers_LaTeX_Templates\combined_importance.jpg', dpi=500, bbox_inches='tight')
plt.show()
