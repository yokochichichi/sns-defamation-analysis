"""
logistic_interpretation.py
--------------------------
ロジスティック回帰の「解釈」用スクリプト
  1. 回帰係数・オッズ比・p値・95%信頼区間（statsmodels）
  2. 多重共線性の確認（VIF・軸間相関）
  3. PFI（Permutation Feature Importance）: テストfoldで算出
辞書版とClaude版の両方を同じ手順で出力する

入力: analysis_features.csv / analysis_features_claude_float.csv
出力: outputs/coef_*.csv, outputs/pfi_*.csv, outputs/axis_correlation_*.csv,
      outputs/interpretation_report.png
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib
import statsmodels.api as sm
from pathlib import Path
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")

DICT_CSV   = "analysis_features.csv"
CLAUDE_CSV = "analysis_features_claude_float.csv"
LABEL_COL  = "判定"
OUTPUT_DIR = str(Path(__file__).parent / "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 使用する軸を選択（Falseにした軸は分析から除外）---
USE_AXES = {
    "agg_脅迫・暴力":           True,
    "agg_人格攻撃・侮辱":        True,
    "agg_犯罪者認定":            True,
    "agg_虚偽情報流布":          True,
    "agg_晒し・プライバシー侵害": True,
    "agg_性的暴力・性的侮辱":     True,
}
SCORE_COLS = [c for c, on in USE_AXES.items() if on]
if len(SCORE_COLS) == 0:
    raise SystemExit("USE_AXES がすべてFalseです。1軸以上をTrueにしてください。")

# --- Balanced Accuracy低下（PFI）で使う判定閾値（係数・AUCには影響しない）---
THRESHOLD = 0.3
RENAME_MAP = {
    "agg_人格攻撃": "agg_人格攻撃・侮辱", "agg_犯罪告発": "agg_犯罪者認定",
    "agg_差別・侮蔑": "agg_虚偽情報流布", "agg_誹謗中傷": "agg_晒し・プライバシー侵害",
    "agg_性的暴力": "agg_性的暴力・性的侮辱",
}
N_REPEATS = 30   # PFIのシャッフル回数
SEED = 42

def short(c): return c.replace("agg_", "")

def coef_table(X, y):
    """標準化したXでロジスティック回帰（statsmodels、重みなし）。係数は1SD増加あたり"""
    Xs = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
    Xc = sm.add_constant(Xs)
    res = sm.Logit(y.values, Xc).fit(disp=0, maxiter=200)
    ci = res.conf_int()
    out = pd.DataFrame({
        "軸": [short(c) for c in X.columns],
        "係数(β)": res.params[1:].values,
        "標準誤差": res.bse[1:].values,
        "オッズ比": np.exp(res.params[1:].values),
        "OR_95%CI下限": np.exp(ci.iloc[1:, 0].values),
        "OR_95%CI上限": np.exp(ci.iloc[1:, 1].values),
        "p値": res.pvalues[1:].values,
    })
    vif = [variance_inflation_factor(Xc.values, i + 1) for i in range(X.shape[1])]
    out["VIF"] = vif
    out["有意(p<0.05)"] = np.where(out["p値"] < 0.05, "*", "")
    print(f"  疑似R²(McFadden)={res.prsquared:.3f}  対数尤度={res.llf:.1f}  LLR p値={res.llr_pvalue:.2g}")
    return out.sort_values("係数(β)", ascending=False).reset_index(drop=True)

def bal_acc_at_threshold(est, X, y):
    """THRESHOLD以上を違法と判定したときのBalanced Accuracy"""
    p = est.predict_proba(X)[:, 1]
    return balanced_accuracy_score(y, (p >= THRESHOLD).astype(int))

def pfi_table(X, y):
    """5-fold CV。各foldで学習→テストfoldでPFI。foldごとの値を平均"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for tr, te in cv.split(X, y):
        sc = StandardScaler().fit(X.iloc[tr])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
        clf.fit(sc.transform(X.iloc[tr]), y.iloc[tr])
        r = permutation_importance(
            clf, sc.transform(X.iloc[te]), y.iloc[te],
            scoring={"roc_auc": "roc_auc", "balanced_accuracy": bal_acc_at_threshold},
            n_repeats=N_REPEATS, random_state=SEED)
        rows.append(pd.DataFrame({
            "AUC低下": r["roc_auc"].importances_mean,
            "BalAcc低下": r["balanced_accuracy"].importances_mean}, index=X.columns))
    m = sum(rows) / len(rows)
    sd = pd.concat([r["AUC低下"] for r in rows], axis=1).std(axis=1)
    m["AUC低下_foldSD"] = sd
    m.insert(0, "軸", [short(c) for c in m.index])
    return m.sort_values("AUC低下", ascending=False).reset_index(drop=True)

def analyze(name, X, y):
    print(f"\n{'='*60}\n【{name}】回帰係数（標準化・1SD増加あたり）\n{'='*60}")
    ct = coef_table(X, y)
    print(ct.round(3).to_string(index=False))
    print(f"\n【{name}】PFI（テストfold平均・値が大きいほどその軸に依存）")
    pt = pfi_table(X, y)
    print(pt.round(4).to_string(index=False))
    corr = X.corr().round(2); corr.index = corr.columns = [short(c) for c in corr.columns]
    print(f"\n【{name}】軸間の相関（|r|が高いと係数が不安定）")
    print(corr.to_string())
    ct.to_csv(f"{OUTPUT_DIR}/coef_{name}.csv", index=False, encoding="utf-8-sig")
    pt.to_csv(f"{OUTPUT_DIR}/pfi_{name}.csv", index=False, encoding="utf-8-sig")
    corr.to_csv(f"{OUTPUT_DIR}/axis_correlation_{name}.csv", encoding="utf-8-sig")
    return ct, pt

def plot(res):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for j, (name, (ct, pt)) in enumerate(res.items()):
        ax = axes[0, j]
        d = ct.sort_values("係数(β)")
        lo = np.log(d["OR_95%CI下限"]); hi = np.log(d["OR_95%CI上限"])
        err = [d["係数(β)"] - lo, hi - d["係数(β)"]]
        cols = ["#8b5cf6" if p < 0.05 else "#b4b2a9" for p in d["p値"]]
        ax.barh(d["軸"], d["係数(β)"], xerr=err, color=cols, alpha=0.9, capsize=3)
        ax.axvline(0, color="#555", lw=0.8)
        ax.set_title(f"{name}：回帰係数（紫=p<0.05, 棒=95%CI）")
        ax.set_xlabel("β（標準化・正=違法寄り）")
        ax = axes[1, j]
        d = pt.sort_values("AUC低下")
        ax.barh(d["軸"], d["AUC低下"], xerr=d["AUC低下_foldSD"], color="#378add", alpha=0.85, capsize=3)
        ax.axvline(0, color="#555", lw=0.8)
        ax.set_title(f"{name}：PFI（シャッフル時のAUC低下）")
        ax.set_xlabel("AUCの低下量（棒=fold間SD）")
    plt.tight_layout()
    p = f"{OUTPUT_DIR}/interpretation_report.png"
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"\nグラフを保存: {p}")

def main():
    d = pd.read_csv(DICT_CSV, encoding="utf-8-sig").rename(columns=RENAME_MAP)
    c = pd.read_csv(CLAUDE_CSV, encoding="utf-8-sig")
    y = (d[LABEL_COL] == "違法").astype(int)
    print(f"使用する軸（{len(SCORE_COLS)}軸）: {[short(c) for c in SCORE_COLS]}  / BalAcc閾値={THRESHOLD}")
    print(f"違法 {y.sum()}件 / 合法 {(y==0).sum()}件（多数派ベースライン正解率 {y.mean():.3f}）")
    res = {"辞書版": analyze("辞書版", d[SCORE_COLS].fillna(0), y),
           "Claude版": analyze("Claude版", c[SCORE_COLS].fillna(0), y)}
    plot(res)

if __name__ == "__main__":
    main()