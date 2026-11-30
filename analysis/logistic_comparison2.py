"""
logistic_comparison.py
-----------------------
辞書版 vs Claude評価版（0〜1）のロジスティック回帰分析
追加機能:
  - 閾値 0.3/0.4/0.5/0.6/0.7 での精度比較
  - 最適閾値の自動検出（違法F1最大化）
  - 使用する軸の選択（USE_AXES で指定）

入力ファイル:
  analysis_features.csv
  analysis_features_claude_float.csv

出力:
  outputs/logistic_comparison_report.png
  outputs/logistic_comparison_result.csv
  outputs/threshold_comparison.csv
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    classification_report, f1_score, accuracy_score,
    precision_score, recall_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# =====================
# 設定
# =====================
DICT_CSV   = "analysis_features.csv"
CLAUDE_CSV = "analysis_features_claude_float.csv"
LABEL_COL  = "判定"
OUTPUT_DIR = str(Path(__file__).parent / "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 使用する軸を選択（Trueにした軸だけ使用）---
USE_AXES = {
    "agg_脅迫・暴力":           True,
    "agg_人格攻撃・侮辱":        True,
    "agg_犯罪者認定":            True,
    "agg_虚偽情報流布":          True,
    "agg_晒し・プライバシー侵害": True,
    "agg_性的暴力・性的侮辱":     True,
}

# 比較する閾値
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]

# =====================
# 使用軸の取得
# =====================
def get_active_cols():
    return [col for col, use in USE_AXES.items() if use]

# =====================
# 分析関数
# =====================
def run_logistic(X: pd.DataFrame, y: pd.Series, label: str):
    """5-fold CVでロジスティック回帰を実行し確率を返す"""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.fillna(0))

    clf = LogisticRegression(
        max_iter=1000, C=1.0,
        class_weight="balanced",
        random_state=42
    )

    n_splits = min(5, int(y.value_counts().min()))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # 予測確率（違法の確率）
    y_prob = cross_val_predict(clf, X_scaled, y, cv=cv, method="predict_proba")[:, 1]

    # 閾値0.5での基本評価
    y_pred = (y_prob >= 0.5).astype(int)

    print(f"\n{'='*55}")
    print(f"【{label}】5-fold CV（閾値=0.5）")
    print(f"{'='*55}")
    print(classification_report(y, y_pred, target_names=["合法", "違法"]))

    # 係数取得（全データ学習）
    clf.fit(X_scaled, y)
    coef = pd.Series(clf.coef_[0], index=X.columns).sort_values(ascending=False)

    return y_prob, coef

def threshold_analysis(y: pd.Series, y_prob: np.ndarray, label: str) -> pd.DataFrame:
    """複数閾値での精度比較と最適閾値の検出"""
    rows = []
    for th in THRESHOLDS:
        y_pred = (y_prob >= th).astype(int)
        rows.append({
            "閾値": th,
            "合法Precision": precision_score(y, y_pred, pos_label=0, zero_division=0),
            "合法Recall":    recall_score(y, y_pred, pos_label=0, zero_division=0),
            "合法F1":        f1_score(y, y_pred, pos_label=0, zero_division=0),
            "違法Precision": precision_score(y, y_pred, pos_label=1, zero_division=0),
            "違法Recall":    recall_score(y, y_pred, pos_label=1, zero_division=0),
            "違法F1":        f1_score(y, y_pred, pos_label=1, zero_division=0),
            "Accuracy":      accuracy_score(y, y_pred),
        })
    df = pd.DataFrame(rows)

    # 最適閾値（違法F1最大）
    best_idx = df["違法F1"].idxmax()
    best_th  = df.loc[best_idx, "閾値"]

    print(f"\n{'='*55}")
    print(f"【{label}】閾値別精度比較")
    print(f"{'='*55}")
    print(df.round(3).to_string(index=False))
    print(f"\n▶ 最適閾値（違法F1最大）: {best_th}")

    return df, best_th

def get_category_importance(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    clf = LogisticRegression(max_iter=1000, C=1.0,
                              class_weight="balanced", random_state=42)
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for col in X.columns:
        X_s = X[[col]].fillna(0).values
        pred = cross_val_predict(clf, X_s, y, cv=cv)
        rows.append({
            "軸": col.replace("agg_", ""),
            "違法F1": f1_score(y, pred, pos_label=1, zero_division=0),
            "合法F1": f1_score(y, pred, pos_label=0, zero_division=0),
        })
    return pd.DataFrame(rows).sort_values("違法F1", ascending=False).reset_index(drop=True)

# =====================
# グラフ出力
# =====================
def plot_results(y, prob_dict, prob_claude,
                 th_dict, th_claude,
                 best_dict, best_claude,
                 imp_dict, imp_claude,
                 coef_dict, coef_claude):

    fig = plt.figure(figsize=(18, 22))
    fig.patch.set_facecolor("#0f0f1a")

    title_style = dict(color="#e8e0ff", fontsize=12, fontweight="bold", pad=10)
    label_style = dict(color="#b0a8cc", fontsize=10)
    tick_style  = dict(colors="#8880aa", labelsize=9)

    def style_ax(ax, title):
        ax.set_facecolor("#1a1a2e")
        ax.set_title(title, **title_style)
        ax.tick_params(axis="x", **tick_style)
        ax.tick_params(axis="y", **tick_style)
        for spine in ax.spines.values():
            spine.set_edgecolor("#3a3a5c")

    # 1. 閾値別 違法F1 比較
    ax1 = fig.add_subplot(4, 2, 1)
    ax1.plot(th_dict["閾値"], th_dict["違法F1"],
             marker="o", color="#4a9eff", linewidth=2, label="辞書版")
    ax1.plot(th_claude["閾値"], th_claude["違法F1"],
             marker="s", color="#a78bfa", linewidth=2, label="Claude版")
    ax1.axvline(best_dict,   color="#4a9eff", linestyle="--", alpha=0.6,
                label=f"辞書最適={best_dict}")
    ax1.axvline(best_claude, color="#a78bfa", linestyle="--", alpha=0.6,
                label=f"Claude最適={best_claude}")
    ax1.set_xticks(THRESHOLDS)
    ax1.set_ylim(0, 1.0)
    ax1.legend(facecolor="#1a1a2e", labelcolor="#e8e0ff", fontsize=8)
    style_ax(ax1, "閾値別 違法F1スコア")
    ax1.set_xlabel("閾値", **label_style)
    ax1.set_ylabel("違法F1", **label_style)

    # 2. 閾値別 Accuracy 比較
    ax2 = fig.add_subplot(4, 2, 2)
    ax2.plot(th_dict["閾値"], th_dict["Accuracy"],
             marker="o", color="#4a9eff", linewidth=2, label="辞書版")
    ax2.plot(th_claude["閾値"], th_claude["Accuracy"],
             marker="s", color="#a78bfa", linewidth=2, label="Claude版")
    ax2.set_xticks(THRESHOLDS)
    ax2.set_ylim(0, 1.0)
    ax2.legend(facecolor="#1a1a2e", labelcolor="#e8e0ff", fontsize=8)
    style_ax(ax2, "閾値別 Accuracy")
    ax2.set_xlabel("閾値", **label_style)
    ax2.set_ylabel("Accuracy", **label_style)

    # 3. 閾値別 合法F1 比較
    ax3 = fig.add_subplot(4, 2, 3)
    ax3.plot(th_dict["閾値"], th_dict["合法F1"],
             marker="o", color="#4a9eff", linewidth=2, label="辞書版")
    ax3.plot(th_claude["閾値"], th_claude["合法F1"],
             marker="s", color="#a78bfa", linewidth=2, label="Claude版")
    ax3.set_xticks(THRESHOLDS)
    ax3.set_ylim(0, 1.0)
    ax3.legend(facecolor="#1a1a2e", labelcolor="#e8e0ff", fontsize=8)
    style_ax(ax3, "閾値別 合法F1スコア")
    ax3.set_xlabel("閾値", **label_style)
    ax3.set_ylabel("合法F1", **label_style)

    # 4. 閾値別 違法Recall（見逃し率）
    ax4 = fig.add_subplot(4, 2, 4)
    ax4.plot(th_dict["閾値"], th_dict["違法Recall"],
             marker="o", color="#4a9eff", linewidth=2, label="辞書版")
    ax4.plot(th_claude["閾値"], th_claude["違法Recall"],
             marker="s", color="#a78bfa", linewidth=2, label="Claude版")
    ax4.set_xticks(THRESHOLDS)
    ax4.set_ylim(0, 1.0)
    ax4.legend(facecolor="#1a1a2e", labelcolor="#e8e0ff", fontsize=8)
    style_ax(ax4, "閾値別 違法Recall（見逃しのなさ）")
    ax4.set_xlabel("閾値", **label_style)
    ax4.set_ylabel("違法Recall", **label_style)

    # 5. 混同行列（Claude版・最適閾値）
    ax5 = fig.add_subplot(4, 2, 5)
    pred_best = (prob_claude >= best_claude).astype(int)
    cm = confusion_matrix(y, pred_best)
    ConfusionMatrixDisplay(cm, display_labels=["合法", "違法"]).plot(
        ax=ax5, colorbar=False, cmap="Purples")
    style_ax(ax5, f"混同行列（Claude版・最適閾値={best_claude}）")
    ax5.set_xlabel("予測ラベル", **label_style)
    ax5.set_ylabel("正解ラベル", **label_style)

    # 6. 混同行列（辞書版・最適閾値）
    ax6 = fig.add_subplot(4, 2, 6)
    pred_best_d = (prob_dict >= best_dict).astype(int)
    cm2 = confusion_matrix(y, pred_best_d)
    ConfusionMatrixDisplay(cm2, display_labels=["合法", "違法"]).plot(
        ax=ax6, colorbar=False, cmap="Blues")
    style_ax(ax6, f"混同行列（辞書版・最適閾値={best_dict}）")
    ax6.set_xlabel("予測ラベル", **label_style)
    ax6.set_ylabel("正解ラベル", **label_style)

    # 7. 軸別重要度（辞書版 vs Claude版）
    ax7 = fig.add_subplot(4, 2, 7)
    cats  = imp_dict["軸"].tolist()
    x     = np.arange(len(cats))
    w     = 0.35
    ax7.barh(x - w/2, imp_dict["違法F1"].values,   w,
             label="辞書版", color="#4a9eff", alpha=0.85)
    ax7.barh(x + w/2, imp_claude["違法F1"].values, w,
             label="Claude版", color="#a78bfa", alpha=0.85)
    ax7.set_yticks(x)
    ax7.set_yticklabels(cats, color="#b0a8cc", fontsize=9)
    ax7.set_xlim(0, 1.0)
    ax7.legend(facecolor="#1a1a2e", labelcolor="#e8e0ff", fontsize=9)
    style_ax(ax7, "軸別 違法判定への寄与（単独使用時）")
    ax7.set_xlabel("違法F1", **label_style)

    # 8. 軸の係数（Claude版）
    ax8 = fig.add_subplot(4, 2, 8)
    cols  = coef_claude.index.str.replace("agg_", "")
    vals  = coef_claude.values
    clrs  = ["#a78bfa" if v > 0 else "#ff6b6b" for v in vals]
    ax8.barh(cols[::-1], vals[::-1], color=clrs[::-1], alpha=0.85)
    ax8.axvline(0, color="#555", linewidth=0.8)
    style_ax(ax8, "軸の係数（Claude版・全データ学習）")
    ax8.set_xlabel("係数（正=違法寄り、負=合法寄り）", **label_style)

    plt.suptitle("ロジスティック回帰分析：辞書版 vs Claude評価版",
                 fontsize=15, fontweight="bold", color="#e8e0ff", y=1.01)
    plt.tight_layout(pad=2.5)
    path = f"{OUTPUT_DIR}/logistic_comparison_report.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\nグラフを保存: {path}")

# =====================
# メイン
# =====================
def main():
    # 使用軸の確認
    active_cols = get_active_cols()
    print(f"使用する軸（{len(active_cols)}軸）: {[c.replace('agg_','') for c in active_cols]}")

    # --- データ読み込み ---
    df_dict   = pd.read_csv(DICT_CSV,   encoding="utf-8-sig")
    df_claude = pd.read_csv(CLAUDE_CSV, encoding="utf-8-sig")
    print(f"\n辞書版:   {df_dict.shape}")
    print(f"Claude版: {df_claude.shape}")

    # 辞書版の旧軸名をリネーム（必要な場合）
    RENAME_MAP = {
        "agg_人格攻撃":  "agg_人格攻撃・侮辱",
        "agg_犯罪告発":  "agg_犯罪者認定",
        "agg_差別・侮蔑": "agg_虚偽情報流布",
        "agg_誹謗中傷":  "agg_晒し・プライバシー侵害",
        "agg_性的暴力":  "agg_性的暴力・性的侮辱",
    }
    df_dict = df_dict.rename(columns=RENAME_MAP)

    y = (df_dict[LABEL_COL] == "違法").astype(int)
    print(f"\n違法: {y.sum()}件  合法: {(y==0).sum()}件")

    X_dict   = df_dict[active_cols]
    X_claude = df_claude[active_cols]

    # --- ロジスティック回帰 ---
    prob_dict,   coef_dict   = run_logistic(X_dict,   y, "辞書版")
    prob_claude, coef_claude = run_logistic(X_claude, y, "Claude版（0〜1）")

    # --- 閾値分析 ---
    th_dict,   best_dict   = threshold_analysis(y, prob_dict,   "辞書版")
    th_claude, best_claude = threshold_analysis(y, prob_claude, "Claude版（0〜1）")

    # --- カテゴリ重要度 ---
    print(f"\n{'='*55}")
    print("【軸別 違法判定への寄与】")
    print(f"{'='*55}")
    imp_dict   = get_category_importance(X_dict,   y)
    imp_claude = get_category_importance(X_claude, y)
    print("\n辞書版:")
    print(imp_dict.round(3).to_string(index=False))
    print("\nClaude版:")
    print(imp_claude.round(3).to_string(index=False))

    # --- グラフ ---
    plot_results(y, prob_dict, prob_claude,
                 th_dict, th_claude,
                 best_dict, best_claude,
                 imp_dict, imp_claude,
                 coef_dict, coef_claude)

    # --- 閾値比較CSV ---
    th_dict["モデル"]   = "辞書版"
    th_claude["モデル"] = "Claude版"
    th_all = pd.concat([th_dict, th_claude], ignore_index=True)
    th_path = f"{OUTPUT_DIR}/threshold_comparison.csv"
    th_all.to_csv(th_path, index=False, encoding="utf-8-sig")
    print(f"閾値比較CSVを保存: {th_path}")

    # --- 予測結果CSV（最適閾値）---
    result_df = df_dict[[LABEL_COL, "テキスト"]].copy()
    result_df["正解"]               = y.map({1:"違法", 0:"合法"})
    result_df["辞書版_予測"]        = pd.Series((prob_dict   >= best_dict).astype(int)).map({1:"違法", 0:"合法"}).values
    result_df["辞書版_違法確率"]    = prob_dict.round(3)
    result_df["Claude版_予測"]      = pd.Series((prob_claude >= best_claude).astype(int)).map({1:"違法", 0:"合法"}).values
    result_df["Claude版_違法確率"]  = prob_claude.round(3)
    result_df["辞書版_正誤"]        = (result_df["正解"]==result_df["辞書版_予測"])\
                                       .map({True:"○", False:"×"})
    result_df["Claude版_正誤"]      = (result_df["正解"]==result_df["Claude版_予測"])\
                                       .map({True:"○", False:"×"})
    res_path = f"{OUTPUT_DIR}/logistic_comparison_result.csv"
    result_df.to_csv(res_path, index=False, encoding="utf-8-sig")
    print(f"予測結果CSVを保存: {res_path}")

    print(f"\n最適閾値まとめ")
    print(f"  辞書版:   {best_dict}（この閾値以上で違法判定）")
    print(f"  Claude版: {best_claude}（この閾値以上で違法判定）")

if __name__ == "__main__":
    main()