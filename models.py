"""models.py - predicting the price per m² (Jarek, parts F and G).

Target: price_m2 = total_cost / m2, in PLN per m².
The question is what moves the price of one square metre.
A model of the whole bill answers "bigger flats cost more", because it has to.

We do not feed the model rent, czynsz, utilities or total_cost.
Those columns are the bill, or they add up to it.

The widget still answers in monthly PLN:
expected rent = predicted price per m² × the visitor's m².
MAE is kept in both units: PLN per m², and PLN on that monthly bill.

Three models share one train/test split (test_size=0.2, random_state=42):
- baseline: DummyRegressor, always predicts the training average price per m²
- linear: LinearRegression, district and building type as 0/1 columns
- forest: a small random forest, the second model

app.py and keras_part.ipynb should both call fit_models(load_data()),
so the network is scored on the same hidden offers as these models.
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


TARGET = "price_m2"
TEST_SIZE = 0.2          # one fifth of the offers stays hidden until we measure the error
RANDOM_STATE = 42        # same split every run, including in keras_part.ipynb

# building_age instead of building_year: "16 years old" reads the same as "built in 2010"
NUMERIC = ["m2", "rooms", "floor", "building_age"]
# already 0/1 after load_data()
FLAGS = ["balcony", "parking", "elevator", "metro"]


def feature_columns(data):
    """Names of the columns the models actually see, in a fixed order.

    pd.get_dummies turns district and building_type into 0/1 columns.
    The first name in alphabetical order is left out on purpose.
    If every category had its own column, the 0/1 columns would add up to 1
    and copy the intercept, so the coefficients would not be unique.
    Every district coefficient is "compared with that left-out district".
    """
    districts = sorted(data["district"].unique())
    types = sorted(data["building_type"].unique())
    district_cols = [f"district_{name}" for name in districts[1:]]
    type_cols = [f"building_type_{name}" for name in types[1:]]
    columns = NUMERIC + FLAGS + district_cols + type_cols
    return columns, districts[0], types[0]


def feature_table(data, columns):
    """One row of numbers per offer. A missing 0/1 column is filled with 0.

    A single prediction only mentions one district, so get_dummies does not
    create the other district columns. reindex puts the row back on `columns`,
    the same columns the model was trained on.
    """
    numbers = data[NUMERIC + FLAGS].reset_index(drop=True)
    dummies = pd.get_dummies(
        data[["district", "building_type"]], dtype=int
    ).reset_index(drop=True)
    table = pd.concat([numbers, dummies], axis=1)
    return table.reindex(columns=columns, fill_value=0)


def fit_models(data, drop_outliers=False):
    """Fit the baseline, the linear regression and the forest.

    Returns one bundle. The test MAE, the widget and the Keras notebook
    all read from this bundle, so they cannot drift apart.

    drop_outliers stays False: a luxury flat is still a real offer.
    Pass True only to check how much those few flats move the error.
    """
    data = data.reset_index(drop=True)
    if drop_outliers:
        data = data[data["outlier"] == 0].reset_index(drop=True)

    columns, reference_district, reference_type = feature_columns(data)
    indices = np.arange(len(data))
    # stratify: every district appears in the hidden set, not only by luck
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data["district"],
    )

    X_train = feature_table(data.iloc[train_idx], columns)
    X_test = feature_table(data.iloc[test_idx], columns)
    y_train = data[TARGET].iloc[train_idx].to_numpy()
    y_test = data[TARGET].iloc[test_idx].to_numpy()

    models = {
        "baseline": DummyRegressor(strategy="mean"),
        "linear": LinearRegression(),
        # unlimited trees would memorise ~200 training offers
        "forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
        ),
    }
    for model in models.values():
        model.fit(X_train, y_train)

    train_mae = {name: _mae(model, X_train, y_train) for name, model in models.items()}
    test_mae = {name: _mae(model, X_test, y_test) for name, model in models.items()}
    # same predictions, turned back into a monthly bill: price per m² × m²
    train_mae_month = {name: _monthly_mae(model, X_train, y_train) for name, model in models.items()}
    test_mae_month = {name: _monthly_mae(model, X_test, y_test) for name, model in models.items()}
    # the baseline is the bar to beat, not a candidate for "best model"
    best_name = min(("linear", "forest"), key=test_mae.get)

    train = data.iloc[train_idx]
    # the visitor only picks a district and a size; the rest is a typical training offer
    typical = {
        "rooms": int(train["rooms"].median()),
        "floor": int(train["floor"].median()),
        "building_age": int(round(train["building_age"].median())),
        "balcony": int(train["balcony"].mode().iloc[0]),
        "parking": int(train["parking"].mode().iloc[0]),
        "elevator": int(train["elevator"].mode().iloc[0]),
        "metro": int(train["metro"].mode().iloc[0]),
        "building_type": train["building_type"].mode().iloc[0],
    }

    return {
        "models": models,
        "columns": columns,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_idx": np.asarray(train_idx),
        "test_idx": np.asarray(test_idx),
        "train_mae": train_mae,
        "test_mae": test_mae,
        "train_mae_month": train_mae_month,
        "test_mae_month": test_mae_month,
        "best_name": best_name,
        # the district widget uses the linear model: its coefficient is exactly
        # the PLN per m² added by switching district, with size held fixed
        "widget_model": "linear",
        "reference_district": reference_district,
        "reference_type": reference_type,
        "typical": typical,
        "districts": sorted(data["district"].unique()),
    }


def _mae(model, X, y):
    """Mean absolute error, in PLN per m². Lower is closer to the real price."""
    return float(mean_absolute_error(y, model.predict(X)))


def _monthly_mae(model, X, y):
    """Error of the monthly bill, in PLN: (predicted price per m² × m²) against the real bill."""
    predicted_bill = model.predict(X) * X["m2"].to_numpy()
    real_bill = y * X["m2"].to_numpy()
    return float(mean_absolute_error(real_bill, predicted_bill))


def score_table(bundle):
    """MAE per m², and the same predictions scored as a monthly bill.

    Test MAE is the one we trust: those offers were not used for fitting.
    If train MAE is much smaller than test MAE, the model memorised the sample.
    The monthly column is MAE in PLN: how many złoty the expected rent misses by.
    """
    rows = []
    for name in ("baseline", "linear", "forest"):
        rows.append({
            "model": name,
            "train_mae_per_m2": round(bundle["train_mae"][name], 1),
            "test_mae_per_m2": round(bundle["test_mae"][name], 1),
            "test_mae_month_pln": round(bundle["test_mae_month"][name]),
        })
    return pd.DataFrame(rows)


def linear_coefficients(bundle):
    """PLN per m² added by each column when the other columns stay fixed.

    A district row means "this much more per m² than the reference district".
    The m2 row means "how the price of one m² changes when the flat grows by 1 m²".
    One extra m² and a whole district are different kinds of change,
    so the biggest coefficient is not automatically the most important feature.
    building_type_szeregowiec is a single offer, so that one coefficient is not a pattern.
    """
    model = bundle["models"]["linear"]
    table = pd.DataFrame({
        "feature": bundle["columns"],
        "coef_pln_per_m2": np.round(model.coef_, 1),
    })
    table["abs_coef"] = table["coef_pln_per_m2"].abs()
    table = table.sort_values("abs_coef", ascending=False).drop(columns="abs_coef")
    intercept = pd.DataFrame([{
        "feature": "intercept",
        "coef_pln_per_m2": round(float(model.intercept_), 1),
    }])
    return pd.concat([intercept, table], ignore_index=True)


def feature_impact(bundle):
    """Share of the forest's price per m² that comes from each feature.

    The separate 0/1 district columns are one feature, so their shares are added.
    The same for building type. The shares add up to 1.
    Read this next to linear_coefficients: the shares say which feature the forest uses,
    the coefficients say how many PLN per m² the line adds.
    """
    importance = pd.Series(
        bundle["models"]["forest"].feature_importances_,
        index=bundle["columns"],
    )
    rows = [(name, importance[name]) for name in NUMERIC + FLAGS]
    rows.append((
        "district",
        importance[[c for c in importance.index if c.startswith("district_")]].sum(),
    ))
    rows.append((
        "building_type",
        importance[[c for c in importance.index if c.startswith("building_type_")]].sum(),
    ))
    table = pd.DataFrame(rows, columns=["feature", "importance"])
    table["importance"] = table["importance"].round(3)
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def _one_row(bundle, district, m2):
    """The feature row for a typical flat of this size in this district."""
    typical = bundle["typical"]
    row = {
        "m2": m2,
        "rooms": typical["rooms"],
        "floor": typical["floor"],
        "building_age": typical["building_age"],
        "balcony": typical["balcony"],
        "parking": typical["parking"],
        "elevator": typical["elevator"],
        "metro": typical["metro"],
        "district": district,
        "building_type": typical["building_type"],
    }
    return feature_table(pd.DataFrame([row]), bundle["columns"])


def predict_price_m2(bundle, district, m2, model_name=None):
    """Expected PLN per m² for this district and size.

    Rooms, floor, age, metro and the extras stay at the typical training offer,
    so changing the district widget changes only the district.
    Defaults to the linear model (bundle["widget_model"]): switching district
    adds that district's coefficient, in PLN per m².
    """
    if district not in bundle["districts"]:
        raise ValueError(f"Unknown district: {district}")
    name = model_name or bundle["widget_model"]
    predicted = bundle["models"][name].predict(_one_row(bundle, district, m2))
    return float(predicted[0])


def predict_cost(bundle, district, m2, model_name=None):
    """Expected monthly rent in PLN: predicted price per m² times the visitor's m²."""
    return predict_price_m2(bundle, district, m2, model_name=model_name) * m2


def most_m2_for_budget(bundle, budget=3500, model_name=None):
    """Largest flat, in m², that each district still predicts inside the budget.

    Sizes run from 15 m² to 140 m² in steps of 0.5.
    The first row is where the same money buys the most space.
    An empty m² means even a 15 m² flat is predicted above the budget.
    """
    name = model_name or bundle["widget_model"]
    rows = []
    for district in bundle["districts"]:
        best_m2 = None
        best_cost = None
        for m2 in np.arange(15, 140.5, 0.5):
            cost = predict_cost(bundle, district, float(m2), model_name=name)
            if cost <= budget:
                best_m2 = float(m2)
                best_cost = cost
        rows.append({
            "district": district,
            "m2": None if best_m2 is None else round(best_m2, 1),
            "predicted_cost_pln": None if best_cost is None else round(best_cost),
        })
    table = pd.DataFrame(rows)
    return table.sort_values("m2", ascending=False, na_position="last").reset_index(drop=True)
