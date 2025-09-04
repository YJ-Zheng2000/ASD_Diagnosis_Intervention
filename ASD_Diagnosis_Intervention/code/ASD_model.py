import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import chi2
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from hyperopt import Trials, STATUS_OK, tpe, hp, fmin
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

def preprocess_data(file_path):
    df = pd.read_csv(file_path)
    numerical_columns = ['Social_Responsiveness_Scale', 'Age_Years', 'Qchat_10_Score', 'Childhood Autism Rating Scale']
    categorical_columns = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'A9', 'A10_Autism_Spectrum_Quotient',
                           'Speech Delay/Language Disorder', 'Learning disorder', 'Genetic_Disorders', 'Depression',
                           'Global developmental delay/intellectual disability', 'Social/Behavioural Issues',
                           'Anxiety_disorder', 'Sex', 'Ethnicity', 'Jaundice', 'Family_mem_with_ASD',
                           'Who_completed_the_test']

    target = df['ASD_traits'].replace({'Yes': 1, 'No': 0})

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

    return preprocessed_df, final_columns

def filter_categorical_features(df, final_columns, target):
    X_categorical = df.select_dtypes(include=['uint8', 'float64'])
    X_categorical[X_categorical < 0] = 0
    chi2_scores, p_values = chi2(X_categorical, target)
    chi2_threshold = 0.05
    chi2_selected = [X_categorical.columns[i] for i in range(len(chi2_scores)) if p_values[i] < chi2_threshold]

    return chi2_selected

def feature_selection(X, y):
    lasso = LassoCV(cv=5, random_state=42).fit(X, y)
    lasso_coef = lasso.coef_

    rf = RandomForestClassifier(random_state=42)
    rf.fit(X, y)
    rf_importances = rf.feature_importances_

    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'LASSO_Coefficient': lasso_coef,
        'RandomForest_Importance': rf_importances
    })

    important_features = importance_df[
        (importance_df['LASSO_Coefficient'].abs() > 0.2) | (importance_df['RandomForest_Importance'] > 0.02)
    ]

    return important_features['Feature'].tolist()

def create_model(params, input_shape):
    model = Sequential()
    model.add(Dense(int(params['units1']), input_shape=input_shape, activation='relu', kernel_regularizer=l2(params['l2_lambda'])))
    model.add(Dropout(params['dropout_rate']))
    model.add(Dense(int(params['units2']), activation='relu', kernel_regularizer=l2(params['l2_lambda'])))
    model.add(Dropout(params['dropout_rate']))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=Adam(learning_rate=params['learning_rate']),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def objective(params, X_train, y_train, X_val, y_val):
    model = create_model(params, input_shape=(X_train.shape[1],))
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=50, batch_size=int(params['batch_size']),
                        verbose=0, callbacks=[early_stopping])

    val_acc = np.max(history.history['val_accuracy'])
    return {'loss': -val_acc, 'status': STATUS_OK}

param_space = {
    'learning_rate': hp.loguniform('learning_rate', np.log(1e-4), np.log(1e-3)),
    'dropout_rate': hp.uniform('dropout_rate', 0.45, 0.55),
    'l2_lambda': hp.loguniform('l2_lambda', np.log(2e-2), np.log(1e-1)),
    'units1': hp.quniform('units1', 128, 160, 16),
    'units2': hp.quniform('units2', 96, 128, 16),
    'batch_size': hp.quniform('batch_size', 64, 256, 64)
}

def main():
    file_path = 'data_csv.csv'
    preprocessed_df, final_columns = preprocess_data(file_path)
    X = preprocessed_df.drop(columns=['ASD_traits'])
    y = preprocessed_df['ASD_traits']

    selected_columns = filter_categorical_features(preprocessed_df, final_columns, y)
    X_selected = X[selected_columns]

    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

    important_features = feature_selection(X_train, y_train)
    X_train_selected = X_train[important_features]
    X_val_selected = X_val[important_features]
    X_test_selected = X_test[important_features]

    trials = Trials()
    best_params = fmin(fn=lambda params: objective(params, X_train_selected, y_train, X_val_selected, y_val),
                       space=param_space, algo=tpe.suggest, max_evals=50, trials=trials)

    best_model = create_model(best_params, input_shape=(X_train_selected.shape[1],))
    best_model.fit(X_train_selected, y_train, validation_data=(X_val_selected, y_val), epochs=100, batch_size=int(best_params['batch_size']), verbose=0)

    y_pred_proba = best_model.predict(X_test_selected)
    y_pred = (y_pred_proba > 0.5).astype("int32")

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    conf_matrix = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print("Confusion Matrix:")
    print(conf_matrix)

if __name__ == "__main__":
    main()
