import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import train_test_split


def assign_split(df, target='churn', test_size=0.15, seed=42):
    """
    Assigns each row to 'train' or 'test' via a single stratified split, done once on the raw
    data before any imputation or feature-selection is fit. Every downstream step (missing-value
    imputation, feature engineering/selection, modeling) must fit statistics only on the 'train'
    rows and just apply them to 'test' rows — otherwise information about the held-out test set
    leaks into the features the model is trained on.

    Returns a pd.Series of 'train'/'test' labels aligned to df.index.
    """
    train_idx, test_idx = train_test_split(
        df.index, test_size=test_size, stratify=df[target], random_state=seed
    )
    split = pd.Series('train', index=df.index, name='split')
    split.loc[test_idx] = 'test'
    return split


def analyze_data(dataframe, cat_th=10, car_th=20):
    """
    It gives the names of categorical, numerical and categorical but cardinal variables in the data set. It also performs incomplete data analysis.
    Parameters
    ------
        dataframe: dataframe
            The dataframe from which variable names are to be retrieved
        cat_th: int, optional
            Class threshold value for numeric but categorical variables
        car_th: int, optional
            Class threshold for categorical but cardinal variables

    Returns
    ------
        cat_cols: list
            Categorical variable list
        cat_cols: list
            Numerik değişken listesi
        cat_but_car: list
            Categorical view cardinal variable list
    """
    cat_cols = [col for col in dataframe.columns if dataframe[col].dtype == "O"]
    num_cols = [col for col in dataframe.columns if dataframe[col].dtype != "O"]

    num_but_cat = [col for col in num_cols if dataframe[col].nunique() < cat_th]
    cat_but_car = [col for col in cat_cols if dataframe[col].nunique() > car_th]

    cat_cols = [col for col in cat_cols if col not in cat_but_car]
    num_cols = [col for col in num_cols if col not in num_but_cat]

    cat_cols = cat_cols + num_but_cat
    
    print(f"Number of Observations: {dataframe.shape[0]}")
    print(f"Number of Variables: {dataframe.shape[1]}")
    print(f'Cat cols: {len(cat_cols)}, Num cols: {len(num_cols)}, Cat but car cols: {len(cat_but_car)}')

    return cat_cols, num_cols, cat_but_car

def knn_imputation(df, categorical_columns=None, numerical_columns=None, k=5,
                    fit_mask=None, exclude_columns=None):
    """
    Fills missing data using K-Nearest Neighbors (KNN) imputation.
    For categorical columns, KNN Classifier is used. For numerical columns, KNN Regressor is used.

    Parameters:
    df (pd.DataFrame): Input dataframe with missing values.
    categorical_columns (list): List of categorical column names to impute. Default is None.
    numerical_columns (list): List of numerical column names to impute. Default is None.
    k (int): Number of neighbors to consider for KNN. Default is 5.
    fit_mask (pd.Series[bool] | None): Rows allowed to be used to FIT the KNN model (the train
        split — see assign_split). Missing values are still filled for every row, but the KNN
        model that predicts them only ever learns from fit_mask rows. If None, all rows are
        eligible, which silently leaks test-set information into the imputed values — always
        pass the train mask here for anything other than a smoke test.
    exclude_columns (list | None): Columns to drop from the KNN feature set even though they're
        present in df. Always include the target column (e.g. "churn") here — otherwise the
        label itself leaks into the imputed feature values.

    Returns:
    pd.DataFrame: Dataframe with missing values filled.
    """
    df_filled = df.copy()
    categorical_columns = categorical_columns or []
    numerical_columns = numerical_columns or []
    exclude_columns = set(exclude_columns or [])
    fit_mask = pd.Series(True, index=df_filled.index) if fit_mask is None else pd.Series(fit_mask, index=df_filled.index)

    def get_preprocessor(X):
        numerical_features = X.select_dtypes(include=['int64', 'float64']).columns
        categorical_features = X.select_dtypes(include=['object', 'category']).columns

        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ])

        return ColumnTransformer(transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    potential_cat_cols = df_filled.select_dtypes(include=['object', 'bool', 'category']).columns
    for c in potential_cat_cols:
        # NaN/Null değerleri koruyarak sadece dolu olan yerleri stringe çevirir
        df_filled[c] = df_filled[c].astype(str).mask(df_filled[c].isnull())


    for col in categorical_columns:
        if df_filled[col].isnull().sum() == 0:
            continue
        train_data = df_filled[df_filled[col].notnull() & fit_mask]
        test_data = df_filled[df_filled[col].isnull()]
        if test_data.empty or train_data.empty:
            continue

        features = df_filled.columns.drop([col, *exclude_columns], errors='ignore')
        X_train = train_data[features]
        y_train = train_data[col].astype(str)
        X_test = test_data[features]

        preprocessor = get_preprocessor(X_train)
        knn_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', KNeighborsClassifier(n_neighbors=k))
        ])
        knn_pipeline.fit(X_train, y_train)
        df_filled.loc[df_filled[col].isnull(), col] = knn_pipeline.predict(X_test)

    for col in numerical_columns:
        if df_filled[col].isnull().sum() == 0:
            continue
        train_data = df_filled[df_filled[col].notnull() & fit_mask]
        test_data = df_filled[df_filled[col].isnull()]
        if test_data.empty or train_data.empty:
            continue

        features = df_filled.columns.drop([col, *exclude_columns], errors='ignore')
        X_train = train_data[features]
        y_train = train_data[col]
        X_test = test_data[features]

        preprocessor = get_preprocessor(X_train)
        knn_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', KNeighborsRegressor(n_neighbors=k))
        ])
        knn_pipeline.fit(X_train, y_train)
        df_filled.loc[df_filled[col].isnull(), col] = knn_pipeline.predict(X_test)

    return df_filled

def visual_miss(df):
    plt.figure(figsize=(18, 6))
    sns.set_style('whitegrid')

    ax = sns.heatmap(
        df.isna().T,
        cmap='YlOrRd',
        cbar_kws={'label': 'Missing Values'},
        xticklabels=False
    )

    plt.title('Missing Values in Dataset', fontsize=16, pad=20)
    plt.ylabel('Features', fontsize=12)  
    plt.xlabel('Observations', fontsize=12) 

    plt.tight_layout()

    plt.show()