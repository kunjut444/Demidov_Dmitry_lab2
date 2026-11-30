"""Трансформеры и сборка Pipeline"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from modules.data import ID_COL, TARGET

AREA_UNIT_ERROR_THRESHOLD = 300  # реальных квартир площадью > 300 м² в данных нет
CEILING_CM_THRESHOLD = 10        # потолок 10 м и выше

# колонки, которые по результатам аудита не несут информации о цене
NOISE_COLS = ["description_length", "owner_rating", "response_time_hours"]
SERVICE_COLS = [ID_COL, "publication_date"]

HOUSE_TYPE_MAP = {"панел": "панельный", "кирпич": "кирпичный", "монолит": "монолитный",
                  "блоч": "блочный", "дерев": "деревянный"}
RENOVATION_ORDER = {"без ремонта": 0, "косметический": 1, "евроремонт": 2, "дизайнерский": 3}
FURNITURE_ORDER = {"нет": 0, "частично": 1, "полностью": 2}
YES_NO = {"Да": 1, "Нет": 0}

CATEGORICAL_COLS = ["district", "house_type", "renovation", "furniture", "parking"]
ORDINAL_COLS = ["renovation_ord", "furniture_ord"]
BINARY_COLS = ["elevator", "appliances", "pets_allowed", "is_agency", "is_studio",
               "is_first_floor", "is_last_floor"]
NUMERIC_COLS = ["year_built", "floors_total", "floor", "floor_ratio", "rooms_num", "log_area",
                "living_area", "kitchen_area", "ceiling_height", "balcony", "area_per_room",
                "living_share", "kitchen_share", "log_metro", "log_center"]
RATIO_COLS = ["area_per_room", "living_share", "kitchen_share"]
INTERACTION_PREFIX = "reno_x_"   # префикс колонок «ремонт × район»


def normalize_house_type(value):
    """Привести 24 написания типа дома к 5 канонических классам"""
    if pd.isna(value):
        return np.nan
    v = str(value).strip().lower()
    for prefix, canon in HOUSE_TYPE_MAP.items():
        if v.startswith(prefix):
            return canon
    return v


class RentCleaner(TransformerMixin, BaseEstimator):
    """Исправление дефектов выгрузки, найденных при аудите. Статистик по данным не учит."""

    def __init__(self, drop_noise=True):
        self.drop_noise = drop_noise

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = pd.DataFrame(X).copy()
        X = X.drop(columns=[TARGET], errors="ignore")
        X = X.drop(columns=[c for c in SERVICE_COLS if c in X.columns])
        if self.drop_noise:
            X = X.drop(columns=[c for c in NOISE_COLS if c in X.columns])

        # 24 написания типа дома - 5 классов, пустой район - NaN
        X["house_type"] = X["house_type"].map(normalize_house_type)
        X["district"] = X["district"].astype("object").str.strip().replace("", np.nan)

        # площадь, умноженная на 10 и потолки в сантиметрах
        wrong_area = X["total_area"] > AREA_UNIT_ERROR_THRESHOLD
        X.loc[wrong_area, "total_area"] = X.loc[wrong_area, "total_area"] / 10
        in_cm = X["ceiling_height"] > CEILING_CM_THRESHOLD
        X.loc[in_cm, "ceiling_height"] = X.loc[in_cm, "ceiling_height"] / 100

        # невозможные значения
        X.loc[X["kitchen_area"] == 0, "kitchen_area"] = np.nan          # 0 м² кухни у не-студий
        X.loc[X["living_area"] > X["total_area"], "living_area"] = np.nan  # жилая больше общей
        X.loc[X["floor"] > X["floors_total"], "floor"] = np.nan          # этаж выше последнего
        return X

    def get_feature_names_out(self, input_features=None):
        """Имена колонок на выходе: входные без служебных, целевой и (по флагу) шумовых."""
        check_is_fitted(self)
        names = input_features if input_features is not None else self.feature_names_in_
        drop = {TARGET, *SERVICE_COLS} | (set(NOISE_COLS) if self.drop_noise else set())
        return np.asarray([c for c in names if c not in drop], dtype=object)


class RentFeatureGenerator(TransformerMixin, BaseEstimator):
    """
    Принимает очищенную таблицу RentCleaner и возвращает таблицу с ровно теми колонками,
    которые нужны ColumnTransformer: NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS.
    """

    def __init__(self, add_ratios=True):
        self.add_ratios = add_ratios

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.noise_cols_ = [c for c in NOISE_COLS if c in X.columns]   # есть, только если их не удалили
        return self

    def _output_columns(self):
        return NUMERIC_COLS + ORDINAL_COLS + BINARY_COLS + CATEGORICAL_COLS + list(self.noise_cols_)

    def transform(self, X):
        check_is_fitted(self)
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)

        for col in CATEGORICAL_COLS:
            out[col] = X[col].astype("object")

        for col in ["elevator", "appliances", "pets_allowed"]:
            out[col] = X[col].map(YES_NO).astype(float)
        out["is_agency"] = (X["seller_type"] == "агентство").astype(float)
        out["renovation_ord"] = X["renovation"].map(RENOVATION_ORDER).astype(float)
        out["furniture_ord"] = X["furniture"].map(FURNITURE_ORDER).astype(float)
        for col in self.noise_cols_:
            out[col] = X[col]

        rooms = X["rooms"].astype(str)
        out["is_studio"] = (rooms == "студия").astype(float)
        out["rooms_num"] = pd.to_numeric(rooms.str.extract(r"(\d+)")[0], errors="coerce").fillna(0.0)

        out["year_built"] = X["year_built"]
        out["floors_total"] = X["floors_total"]
        out["floor"] = X["floor"]
        out["floor_ratio"] = X["floor"] / X["floors_total"]
        out["is_first_floor"] = (X["floor"] == 1).astype(float)
        out["is_last_floor"] = (X["floor"] == X["floors_total"]).astype(float)

        out["log_area"] = np.log(X["total_area"])
        out["living_area"] = X["living_area"]
        out["kitchen_area"] = X["kitchen_area"]
        out["ceiling_height"] = X["ceiling_height"]
        out["balcony"] = X["balcony"]
        out["log_metro"] = np.log1p(X["metro_distance_m"])
        out["log_center"] = np.log1p(X["distance_to_center_km"])

        if self.add_ratios:
            out["area_per_room"] = X["total_area"] / out["rooms_num"].clip(lower=1)
            out["living_share"] = X["living_area"] / X["total_area"]
            out["kitchen_share"] = X["kitchen_area"] / X["total_area"]
        else:
            out["area_per_room"] = np.nan
            out["living_share"] = np.nan
            out["kitchen_share"] = np.nan
        return out[self._output_columns()]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return np.asarray(self._output_columns(), dtype=object)


class RenovationByDistrict(TransformerMixin, BaseEstimator):
    """Взаимодействие «ремонт × район»: для каждого района колонка reno_x_<район> = renovation_ord,
    если квартира в этом районе, иначе 0.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.districts_ = sorted(X["district"].dropna().unique())
        self.fill_ = float(X["renovation_ord"].median())
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = pd.DataFrame(X).copy()
        reno = X["renovation_ord"].fillna(self.fill_)
        for d in self.districts_:
            X[f"{INTERACTION_PREFIX}{d}"] = (X["district"] == d).astype(float) * reno
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return np.asarray(list(self.feature_names_in_) + [f"{INTERACTION_PREFIX}{d}" for d in self.districts_],
                          dtype=object)


def make_column_transformer(scale=True, use_ratios=False, ordinal_mode="onehot",
                            use_noise=False, use_interactions=False):
    """ColumnTransformer: числовые - медиана + индикаторы пропусков + стандартизация
    категориальные - 'пропуск' как отдельная категория + one-hot
    """
    numeric_cols = [c for c in NUMERIC_COLS if use_ratios or c not in RATIO_COLS]
    cat_cols = list(CATEGORICAL_COLS)
    if ordinal_mode == "ordinal":
        numeric_cols += ORDINAL_COLS
        cat_cols = [c for c in cat_cols if c not in ("renovation", "furniture")]
    if use_noise:
        numeric_cols += NOISE_COLS

    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(steps)

    binary_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="пропуск")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = [("num", numeric_pipe, numeric_cols),
                    ("bin", binary_pipe, BINARY_COLS),
                    ("cat", categorical_pipe, cat_cols)]
    if use_interactions:
        inter_pipe = Pipeline([("scaler", StandardScaler())]) if scale else "passthrough"
        transformers.append(("inter", inter_pipe, make_column_selector(pattern=f"^{INTERACTION_PREFIX}")))
    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=True)


def make_preprocessor(use_noise=False, use_ratios=False, scale=True,
                      ordinal_mode="onehot", use_interactions=False):
    """Полный препроцессор: сырой DataFrame - числовая матрица признаков (DataFrame).

    Шаги: RentCleaner - RentFeatureGenerator - [RenovationByDistrict] - ColumnTransformer.
    """
    steps = [
        ("cleaner", RentCleaner(drop_noise=not use_noise)),
        ("features", RentFeatureGenerator(add_ratios=use_ratios)),
    ]
    if use_interactions:
        steps.append(("interactions", RenovationByDistrict()))
    steps.append(("prep", make_column_transformer(
        scale=scale, use_ratios=use_ratios, ordinal_mode=ordinal_mode,
        use_noise=use_noise, use_interactions=use_interactions)))
    return Pipeline(steps).set_output(transform="pandas")


def make_log_model(estimator, **preprocessor_kwargs):
    """Сырой DataFrame -> прогноз аренды в рублях.

    Предобработка + модель обучаются на ln(цены) TransformedTargetRegressor возвращает exp(прогноз).
    Весь объект сохраняется одним joblib-файлом и принимает сырую таблицу.
    """
    from sklearn.compose import TransformedTargetRegressor
    pipe = Pipeline([("pre", make_preprocessor(**preprocessor_kwargs)), ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)
