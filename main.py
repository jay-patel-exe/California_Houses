import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

housing = pd.read_csv("Housing_Data.csv")
# print(housing)

housing["income_category"] = pd.cut(
    housing["median_income"],
    bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf],
    labels=[1, 2, 3, 4, 5],
)
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_idx, test_idx in split.split(housing, housing["income_category"]):
    strat_train_set = housing.loc[train_idx].drop("income_category", axis=1)
    strat_test_set = housing.loc[test_idx].drop("income_category", axis=1)

housing = strat_train_set.copy()

housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

print(housing)

num_atts = housing.drop("ocean_proximity",axis=1).columns.tolist()
cat_atts = ["ocean_proximity"]

num_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler())
])

cat_pipeline = Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num",num_pipeline,num_atts),
    ("cat",cat_pipeline,cat_atts)
])

housing_prepared =full_pipeline.fit_transform(housing)
# print(housing_prepared)

lin_reg = LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
lin_rmse = root_mean_squared_error(housing_labels,lin_preds)
lin_rmses = -cross_val_score(lin_reg,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(lin_rmses)

tree_reg = DecisionTreeRegressor(random_state=42)
tree_reg.fit(housing_prepared,housing_labels)
tree_preds = tree_reg.predict(housing_prepared)
tree_rmse = root_mean_squared_error(housing_labels,lin_preds)
tree_rmses = -cross_val_score(tree_reg,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(tree_rmses)

forest_reg = RandomForestRegressor(random_state=42)
forest_reg.fit(housing_prepared,housing_labels)
forest_preds = forest_reg.predict(housing_prepared)
forest_rmse = root_mean_squared_error(housing_labels,lin_preds)
forest_rmses = -cross_val_score(forest_reg,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(forest_rmses)

