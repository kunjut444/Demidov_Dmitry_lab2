import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from modules.data import TARGET, read_raw, read_raw_text, write_raw_text
from modules.metrics import regression_report


def parse_args():
    p = argparse.ArgumentParser(description="Прогноз rent_rub для тестовой выборки.")
    p.add_argument("--test_path", required=True, help="путь к тестовому CSV в формате rent_v07.csv")
    p.add_argument("--model_path", default=str(ROOT / "models" / "best_model.joblib"), help="файл модели (joblib)")
    p.add_argument("--output_path", default=None,
                   help="куда сохранить результат; по умолчанию — рядом с тестом: <имя>_predicts.csv")
    return p.parse_args()


def main():
    args = parse_args()
    test_path, model_path = Path(args.test_path), Path(args.model_path)
    for path, what in [(test_path, "тестовый файл"), (model_path, "файл модели")]:
        if not path.exists():
            sys.exit(f"Ошибка: {what} не найден: {path}")

    model = joblib.load(model_path)
    typed = read_raw(test_path)
    text = read_raw_text(test_path)
    predictions = model.predict(typed.drop(columns=[TARGET], errors="ignore"))
    if not np.isfinite(predictions).all():
        sys.exit("Ошибка: модель вернула нечисловые прогнозы")

    text["predict"] = [f"{v:.2f}" for v in predictions]
    out_path = Path(args.output_path) if args.output_path else test_path.with_name(f"{test_path.stem}_predicts.csv")
    write_raw_text(text, out_path)
    print(f"Строк в тесте: {len(typed)} | прогнозы сохранены: {out_path}")

    if TARGET in typed.columns and typed[TARGET].notna().any():
        mask = typed[TARGET].notna().to_numpy()
        if not mask.all():
            print(f"Внимание: {int((~mask).sum())} строк без {TARGET} исключены из метрик")
        metrics = regression_report(typed.loc[mask, TARGET], predictions[mask])
        print("Метрики на тесте:")
        print(f"  R²   = {metrics['R2']:.4f}")
        print(f"  MAE  = {metrics['MAE']:,.0f} ₽".replace(",", " "))
        print(f"  RMSE = {metrics['RMSE']:,.0f} ₽".replace(",", " "))
        print(f"  MAPE = {metrics['MAPE_%']:.2f} %")
    else:
        print(f"В файле нет колонки {TARGET} — метрики не считаются.")


if __name__ == "__main__":
    main()
