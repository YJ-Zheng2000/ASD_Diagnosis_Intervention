import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import scienceplots
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import chi2

file_path = 'data_csv.csv'
df = pd.read_csv(file_path)

target = df['ASD_traits'].replace({'Yes': 1, 'No': 0})

categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
numerical_columns = df.select_dtypes(exclude=['object']).columns.tolist()

categorical_columns.remove('ASD_traits')

numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_columns),
        ('cat', categorical_transformer, categorical_columns)
    ])

preprocessed_data = preprocessor.fit_transform(df.drop(columns=['ASD_traits']))

onehot_columns = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_columns)

final_columns = numerical_columns + list(onehot_columns)

preprocessed_df = pd.DataFrame(preprocessed_data, columns=final_columns)

preprocessed_df['ASD_traits'] = target.values

categorical_features = [col for col in preprocessed_df.columns if col in onehot_columns]
X_categorical = preprocessed_df[categorical_features]

chi2_scores, p_values = chi2(X_categorical, target)

chi2_threshold = 0.05
chi2_selected = [X_categorical.columns[i] for i in range(len(chi2_scores)) if p_values[i] < chi2_threshold]

print("Chi-square test results (selected features):")
for i, col in enumerate(X_categorical.columns):
    print(f"{col}: chi2_score={chi2_scores[i]:.4f}, p_value={p_values[i]:.4f}")

plt.style.use(['science', 'ieee'])
plt.figure(figsize=(10, 8))

ax = sns.scatterplot(
    y=X_categorical.columns,
    x=chi2_scores,
    hue=chi2_scores,
    palette="coolwarm",
    size=chi2_scores,
    sizes=(100, 500),
    edgecolor="black",
    legend=False,
    alpha=0.7
)

norm = plt.Normalize(chi2_scores.min(), chi2_scores.max())
sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax)
cbar.set_label('Chi-square Score', fontsize=14)

plt.grid(False)

ax.set_title('Chi-square Test Scores for Categorical Features', fontsize=16, weight='bold')
ax.set_xlabel('Chi-square Score', fontsize=14)
ax.set_ylabel('Features', fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()

plt.savefig(r'C:\Users\19828\Desktop\Frontiers_LaTeX_Templates\4.jpg', dpi=500, bbox_inches='tight')

plt.show()
