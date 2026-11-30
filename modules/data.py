from pathlib import Path

import pandas as pd

TARGET = "rent_rub"
ID_COL = "listing_id"

CSV_KWARGS = {"sep": "\t", "encoding": "utf-8-sig"}


def read_raw(path):
    """чтение сырого файла"""
    return pd.read_csv(path, **CSV_KWARGS)


def read_raw_text(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, **CSV_KWARGS)


def write_raw_text(df, path):
    """Запись в том же формате, в котором прочитан сырой файл"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, **CSV_KWARGS)


def drop_duplicates_and_empty_target(df_text):
    """Удаляет точные дубли и строки с пустой целевой переменной
    Возвращает очищенную таблицу и словарь со счётчиками для журнала
    """
    n0 = len(df_text)
    no_dups = df_text.drop_duplicates()
    n_dups = n0 - len(no_dups)
    with_target = no_dups[no_dups[TARGET].str.strip() != ""]
    n_empty = len(no_dups) - len(with_target)
    stats = {"rows_raw": n0, "duplicates_removed": n_dups, "empty_target_removed": n_empty,
             "rows_left": len(with_target)}
    return with_target, stats
