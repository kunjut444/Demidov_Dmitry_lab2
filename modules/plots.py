import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from modules import style as st


def setup_style():
    st.apply_default_style()


def _fmt(x):
    return f"{x:,.0f}".replace(",", " ")


def plot_missing(df, title="Доля пропусков по колонкам, %"):
    """Столбчатая диаграмма доли пропусков"""
    share = (df.isna().mean() * 100).sort_values()
    share = share[share > 0]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(share) + 1.3))
    ax.barh(share.index, share.values, color=st.BLUE)
    for i, v in enumerate(share.values):
        ax.text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set(title=title, xlabel="%")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    plt.show()


def plot_target_overview(y, target_name="Аренда, ₽/мес"):
    """Цель: гистограмма, гистограмма логарифма и Q–Q график логарифма"""
    y = np.asarray(y, float)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].hist(y, bins=60, color=st.BLUE, edgecolor=st.WHITE)
    axes[0].axvline(np.median(y), color=st.GREEN_DARK, lw=2, label=f"медиана {_fmt(np.median(y))}")
    axes[0].axvline(y.mean(), color=st.ERROR_RED, lw=2, ls="--", label=f"среднее {_fmt(y.mean())}")
    axes[0].set(title="Распределение аренды", xlabel=target_name, ylabel="Число объявлений")
    axes[0].legend()
    axes[1].hist(np.log(y), bins=60, color=st.GREEN, edgecolor=st.WHITE)
    axes[1].set(title="Логарифм аренды", xlabel="ln(₽/мес)", ylabel="Число объявлений")
    (osm, osr), (slope, intercept, _) = stats.probplot(np.log(y), dist="norm")
    axes[2].scatter(osm, osr, s=8, alpha=0.5, color=st.BLUE)
    axes[2].plot(osm, slope * osm + intercept, color=st.GREEN_DARK, lw=2)
    axes[2].set(title="Q–Q логарифм аренды", xlabel="Теоретические квантили N(0,1)",
                ylabel="Выборочные квантили")
    fig.tight_layout()
    plt.show()


def plot_box_by(df, value_col, by_cols, ncols=3, ylabel=None, title=None, hline=None, order_by_median=True):
    """Сетка ящиков с усами"""
    nrows = int(np.ceil(len(by_cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.3 * ncols, 3.9 * nrows), squeeze=False)
    for ax, col in zip(axes.ravel(), by_cols):
        sub = df[[col, value_col]].copy()
        sub[col] = sub[col].astype("object").where(sub[col].notna(), "пропуск")
        groups = list(sub[col].unique())
        if order_by_median:
            groups = list(sub.groupby(col)[value_col].median().sort_values().index)
        else:
            groups = sorted(groups, key=str)
        data = [sub.loc[sub[col] == g, value_col].to_numpy() for g in groups]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops={"color": st.BLACK},
                        flierprops={"markersize": 2, "markerfacecolor": st.GRAY, "alpha": 0.5})
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(st.category_color(i))
            patch.set_alpha(0.75)
        labels = [str(g) for g in groups]
        rotate = len(groups) > 3 and max(len(lb) for lb in labels) > 4
        ax.set_xticks(range(1, len(groups) + 1), labels, rotation=35 if rotate else 0,
                      ha="right" if rotate else "center", fontsize=8 if rotate else 10)
        ax.set_title(col)
        ax.set_ylabel(ylabel or value_col)
        if hline is not None:
            ax.axhline(hline, color=st.GREEN_DARK, lw=1)
    for ax in axes.ravel()[len(by_cols):]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    plt.show()


def plot_scatter_target(df, cols, target, ncols=3, log_y=True, title=None):
    """Рассеяние признаков против цели"""
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.3 * ncols, 3.8 * nrows), squeeze=False)
    for ax, col in zip(axes.ravel(), cols):
        ax.scatter(df[col], df[target], s=6, alpha=0.25, color=st.GREEN)
        ax.set(title=col, ylabel=target)
        if log_y:
            ax.set_yscale("log")
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    plt.show()


def plot_corr_heatmap(corr, title="Корреляции"):
    """Тепловая карта корреляций"""
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.5 * n + 3, 0.5 * n + 2))
    im = ax.imshow(corr.values, cmap=st.DIVERGING_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(n), corr.index, fontsize=8)
    if n <= 18:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    plt.show()


def plot_cv_comparison(results, label_col, mean_col, std_col=None, xlabel="MAE, ₽",
                       title="Сравнение на кросс-валидации", lower_is_better=True):
    """Горизонтальные столбцы с разбросом по фолдам, лучший вариант - зелёный."""
    res = results.sort_values(mean_col, ascending=lower_is_better).reset_index(drop=True)
    best = res[mean_col].idxmin() if lower_is_better else res[mean_col].idxmax()
    colors = [st.GREEN if i == best else st.BLUE for i in res.index]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(res) + 1.5))
    ax.barh(res[label_col], res[mean_col], color=colors,
            xerr=res[std_col] if std_col else None, ecolor=st.GRAY, capsize=3)
    pad = res[std_col].fillna(0) if std_col else pd.Series(0.0, index=res.index)
    for i, (v, e) in enumerate(zip(res[mean_col], pad)):
        ax.text(v + e + 0.01 * res[mean_col].max(), i, _fmt(v), va="center", fontsize=9)
    ax.set_xlim(0, (res[mean_col] + pad).max() * 1.12)
    ax.invert_yaxis()
    ax.set(xlabel=xlabel, title=title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    plt.show()


def plot_pred_vs_true(y_true, y_pred, title="Прогноз против факта", unit="₽"):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    fig, ax = plt.subplots(figsize=(6.2, 6))
    ax.scatter(y_true, y_pred, s=8, alpha=0.35, color=st.BLUE, label="объявления")
    ax.plot([lo, hi], [lo, hi], color=st.GREEN_DARK, lw=2, label="идеальный прогноз")
    ax.set(xlabel=f"Факт, {unit}", ylabel=f"Прогноз, {unit}", title=title)
    ax.legend()
    fig.tight_layout()
    plt.show()


def plot_residual_diagnostics(y_true, y_pred, unit="₽"):
    """гистограмма, Q–Q, остатки против прогноза"""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    resid = y_true - y_pred
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    axes[0].hist(resid, bins=60, color=st.BLUE, edgecolor=st.WHITE)
    axes[0].axvline(0, color=st.GREEN_DARK, lw=2)
    axes[0].axvline(resid.mean(), color=st.ERROR_RED, lw=1.5, ls="--",
                    label=f"среднее = {_fmt(resid.mean())}")
    axes[0].set(title="Распределение остатков", xlabel=f"Факт − прогноз, {unit}", ylabel="Число объявлений")
    axes[0].legend()
    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    axes[1].scatter(osm, osr, s=8, alpha=0.5, color=st.BLUE)
    axes[1].plot(osm, slope * osm + intercept, color=st.GREEN_DARK, lw=2)
    axes[1].set(title="Q–Q график остатков", xlabel="Теоретические квантили N(0,1)", ylabel=f"Остатки, {unit}")
    axes[2].scatter(y_pred, resid, s=8, alpha=0.3, color=st.BLUE)
    axes[2].axhline(0, color=st.GREEN_DARK, lw=2)
    axes[2].set(title="Остатки против прогноза", xlabel=f"Прогноз, {unit}", ylabel=f"Остатки, {unit}")
    fig.tight_layout()
    plt.show()


def plot_log_residual_diagnostics(y_true, y_pred):
    """То же в логарифмической шкале: остатки ln(факт) − ln(прогноз) — относительные ошибки."""
    r = np.log(np.asarray(y_true, float)) - np.log(np.asarray(y_pred, float))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    axes[0].hist(r, bins=60, color=st.GREEN, edgecolor=st.WHITE)
    axes[0].axvline(0, color=st.GREEN_DARK, lw=2)
    axes[0].set(title=f"ln-остатки (σ = {r.std():.3f})", xlabel="ln(факт) − ln(прогноз)", ylabel="Число объявлений")
    (osm, osr), (slope, intercept, _) = stats.probplot(r, dist="norm")
    axes[1].scatter(osm, osr, s=8, alpha=0.5, color=st.GREEN)
    axes[1].plot(osm, slope * osm + intercept, color=st.GREEN_DARK, lw=2)
    axes[1].set(title="Q–Q график ln-остатков", xlabel="Теоретические квантили N(0,1)", ylabel="Остатки")
    axes[2].scatter(np.log(np.asarray(y_pred, float)), r, s=8, alpha=0.3, color=st.GREEN)
    axes[2].axhline(0, color=st.GREEN_DARK, lw=2)
    axes[2].set(title="ln-остатки против ln(прогноза)", xlabel="ln(прогноз)", ylabel="Остатки")
    fig.tight_layout()
    plt.show()


def plot_residuals_by_group(frame, resid_col, by_cols, ylabel="Остаток, ₽", title=None):
    """Ящики остатков по категориям"""
    plot_box_by(frame, resid_col, by_cols, ncols=min(3, len(by_cols)), ylabel=ylabel,
                title=title, hline=0, order_by_median=False)


def plot_feature_importance(importances, top=15, title="Важность признаков", xlabel="Важность", xerr=None):
    """Горизонтальные столбцы важностей"""
    imp = pd.Series(importances).sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.38 * len(imp) + 1.2))
    err = None if xerr is None else pd.Series(xerr).reindex(imp.index).to_numpy()
    ax.barh(imp.index, imp.values, color=st.GREEN, xerr=err, ecolor=st.GRAY)
    ax.set(title=title, xlabel=xlabel)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    plt.show()


def plot_explained_variance(ratio, title="PCA: доля объяснённой дисперсии"):
    """Осыпь и накопленная доля дисперсии"""
    ratio = np.asarray(ratio, float)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(range(1, len(ratio) + 1), ratio, color=st.BLUE, label="доля компоненты")
    ax.plot(range(1, len(ratio) + 1), np.cumsum(ratio), color=st.GREEN_DARK, marker="o", label="накопленная")
    ax.axhline(0.9, color=st.GRAY, ls="--", lw=1)
    ax.set(title=title, xlabel="Номер компоненты", ylabel="Доля дисперсии")
    ax.legend()
    fig.tight_layout()
    plt.show()


def plot_residual_heatmap(frame, value_col, row_col="district", col_col="renovation", col_order=None,
                          row_order=None, min_n=10, vmax=0.3, title=None):
    """Тепловая карта среднего остатка по ячейкам «строка × столбец» (ячейки с n < min_n скрыты).

    Расходящаяся палитра с центром в нуле: ноль — нет систематической ошибки.
    """
    sub = frame.dropna(subset=[row_col, col_col])
    if col_order is not None:
        sub = sub[sub[col_col].isin(col_order)]
    pv = sub.pivot_table(index=row_col, columns=col_col, values=value_col, aggfunc="mean")
    cnt = sub.pivot_table(index=row_col, columns=col_col, values=value_col, aggfunc="size")
    if col_order is not None:
        pv, cnt = pv[col_order], cnt[col_order]
    pv = pv.where(cnt >= min_n)
    if row_order is not None:
        pv = pv.loc[[r for r in row_order if r in pv.index]]
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(pv) + 2))
    im = ax.imshow(pv.values, cmap=st.DIVERGING_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(pv.shape[1]), pv.columns)
    ax.set_yticks(range(pv.shape[0]), pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="средний ln(факт) − ln(прогноз)")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    plt.show()
