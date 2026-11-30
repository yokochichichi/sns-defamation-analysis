"""
analysis_pipeline.py
論文・レポート向け分析パイプライン
  1. テキスト特徴量エンジニアリング
  2. 違法/合法 分類器（TF-IDF + ロジスティック回帰）
  3. 攻撃度スコアリング
  4. グラフ出力（PNG）
"""

import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib
from fugashi import Tagger
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# =====================
# 設定
# =====================
import os
from pathlib import Path

CSV_PATH     = "data.csv"
TEXT_COLUMN  = "テキスト"
LABEL_COLUMN = "判定"

# スクリプトと同じフォルダに outputs/ を自動作成（Windows/Mac/Linux 共通）
OUTPUT_DIR = str(Path(__file__).parent / "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_POS = {"名詞", "動詞", "形容詞", "副詞"}
STOPWORDS = {
    "の","に","は","を","が","と","で","も","な","て","た","し",
    "する","ある","いる","なる","れる","られる","こと","もの",
    "そう","よう","さ","ない","いう","いい","なっ","やっ","あり",
    "思い","言っ","言う","思っ","でき","なく","おり",
}
NOISE_PATTERN = re.compile(r"\[.*?\]|[^\w\u3040-\u30FF\u4E00-\u9FFF]")
ALNUM_ONLY    = re.compile(r"^[a-zA-Z0-9]+$")

AGGRESSION_DICT = {
    "脅迫・暴力": [
        # 直接的な危害予告
        "殺す", "殺せ", "殺害", "ぶっ殺", "死ね", "死んで", "死ぬまで",
        # 身体的暴力
        "暴力", "暴行", "殴る", "蹴る", "刺す", "爆破", "リンチ",
        "傷害", "骨折", "撲殺", "刃物",
        # 脅迫・強制
        "脅迫", "脅す", "消す", "排除", "制裁", "報復", "天誅",
        # ハラスメント系暴力
        "パワハラ", "モラハラ", "監禁", "拘束",
        # 自殺誘導・示唆
        "飛び降り", "首吊り", "自殺しろ",
    ],

    "人格攻撃・侮辱": [
        # 定番侮辱語
        "バカ", "馬鹿", "アホ", "クズ", "ゴミ", "カス", "ゴミカス",
        "最低", "最悪", "サイコパス", "キチガイ", "基地外",
        # 知的侮辱
        "知恵遅れ", "池沼", "ガイジ", "発達障害", "無能", "役立たず",
        "頭おかし", "頭悪い", "中二病",
        # 外見・生理的侮辱
        "キモい", "気持ち悪", "ブサイク", "不細工", "臭い", "下品",
        "雌豚", "豚野郎", "ゴキブリ",
        # 行動・性格攻撃
        "卑怯", "陰湿", "滑稽", "惨め", "哀れ", "恥知らず",
        "イカレ", "狂人", "異常者",
    ],

    "犯罪者認定": [
        # 犯罪ラベリング
        "犯罪者", "詐欺師", "犯人", "容疑者", "前科",
        "窃盗", "横領", "脱税", "恐喝", "詐欺",
        # 法的断定
        "逮捕", "有罪", "起訴", "告訴", "告発",
        "違法", "脱法", "不正", "背任",
        # 制裁要求
        "厳罰", "天罰", "通報", "裁く", "訴えろ",
        # 暴力犯罪認定
        "暴行", "傷害", "殺人犯", "強盗", "放火犯",
    ],

    "虚偽情報流布": [
        # デマ・虚偽
        "嘘", "デマ", "捏造", "偽", "虚偽", "フェイク",
        "嘘松", "虚言癖", "作り話",
        # 悪評流布
        "誹謗", "中傷", "悪評", "風説", "流布",
        "侮辱", "罵声", "貶める", "揶揄",
        # 拡散依頼
        "拡散希望", "拡散して", "シェアして", "広めて",
        # 孤立化工作
        "陰湿", "イジメ", "孤立", "晒し者", "吊るし上げ",
        # 罵倒表現
        "罵倒", "罵る", "嘲る", "こき下ろす",
    ],

    "晒し・プライバシー侵害": [
        # 個人情報暴露
        "本名", "住所", "勤務先", "電話番号", "顔写真",
        "身元", "個人情報", "特定", "身バレ",
        # 晒し行為
        "晒す", "晒し", "晒し依頼", "晒しで", "晒し者",
        "晒されて", "晒してください",
        # 拡散依頼
        "拡散希望", "拡散お願い", "拡散して", "RTして",
        # アカウント特定
        "裏垢", "サブ垢", "アカウント特定", "垢特定",
        # 暴露・流出
        "暴露", "流出", "リーク", "スクショ", "コピペ",
    ],

    "性的暴力・性的侮辱": [
        # 性犯罪
        "レイプ", "強姦", "強制わいせつ", "準強制", "性行為強要",
        "痴漢", "盗撮", "児童買春", "児童ポルノ",
        # わいせつ表現
        "わいせつ", "猥褻", "卑猥", "淫行", "淫",
        "露出", "陰部", "性器",
        # 性的侮辱語
        "肉便器", "ヤリマン", "ビッチ", "娼婦", "売女",
        "雌豚", "股開く", "オナホ",
        # 性的行為の押しつけ・示唆
        "セックス", "やりたい", "やらせろ", "騎乗位",
        "フェラ", "中出し", "尻穴",
        # 児童・未成年関連
        "ロリコン", "ロリ", "幼女", "小学生に",
    ],
}

# =====================
# 前処理
# =====================
tagger = Tagger()

def clean_text(text):
    return NOISE_PATTERN.sub(" ", str(text))

def tokenize(text):
    tokens = []
    for word in tagger(clean_text(text)):
        s = word.surface
        if word.feature.pos1 not in TARGET_POS: continue
        if s in STOPWORDS: continue
        if len(s) < 2: continue
        if ALNUM_ONLY.match(s): continue
        tokens.append(s)
    return tokens

def tokenize_str(text):
    return " ".join(tokenize(text))

# =====================
# 特徴量エンジニアリング
# =====================
def build_features(df):
    feats = pd.DataFrame()
    feats["text_len"]       = df[TEXT_COLUMN].str.len()
    feats["excl_count"]     = df[TEXT_COLUMN].str.count(r"[！!]")
    feats["question_count"] = df[TEXT_COLUMN].str.count(r"[？?]")
    feats["laugh_count"]    = df[TEXT_COLUMN].str.count(r"笑|ww|ｗ|草")
    feats["symbol_ratio"]   = df[TEXT_COLUMN].str.count(r"[^\w\s]") / (feats["text_len"] + 1)

    total_score = np.zeros(len(df))
    for cat, words in AGGRESSION_DICT.items():
        pattern = "|".join(words)
        scores = df[TEXT_COLUMN].str.count(pattern).values.astype(float)
        feats[f"agg_{cat}"] = scores
        total_score += scores
    feats["aggression_score"] = total_score
    return feats

# =====================
# 分類器
# =====================
def build_classifier(df):
    X_text = df[TEXT_COLUMN].apply(tokenize_str)
    y      = (df[LABEL_COLUMN] == "違法").astype(int)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=500, ngram_range=(1,2))),
        ("clf",   LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")),
    ])

    n_min = int(y.value_counts().min())
    n_splits = min(5, n_min)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipeline, X_text, y, cv=cv)

    print("\n" + "="*50)
    print(f"【分類器評価】TF-IDF + ロジスティック回帰（{n_splits}-fold CV）")
    print("="*50)
    print(classification_report(y, y_pred, target_names=["合法","違法"]))

    pipeline.fit(X_text, y)
    tfidf = pipeline.named_steps["tfidf"]
    clf   = pipeline.named_steps["clf"]
    fnames = tfidf.get_feature_names_out()
    coefs  = clf.coef_[0]
    top_illegal = pd.Series(coefs, index=fnames).nlargest(15)
    top_legal   = pd.Series(coefs, index=fnames).nsmallest(15)

    return y, y_pred, top_illegal, top_legal

# =====================
# グラフ出力
# =====================
def plot_all(df, feats, y, y_pred, top_illegal, top_legal, clf_available):
    fig = plt.figure(figsize=(18, 22))
    fig.patch.set_facecolor("#0f0f1a")

    title_style = dict(color="#e8e0ff", fontsize=13, fontweight="bold", pad=12)
    label_style = dict(color="#b0a8cc", fontsize=10)
    tick_style  = dict(colors="#8880aa", labelsize=9)

    def style_ax(ax, title):
        ax.set_facecolor("#1a1a2e")
        ax.set_title(title, **title_style)
        ax.tick_params(axis="x", **tick_style)
        ax.tick_params(axis="y", **tick_style)
        for spine in ax.spines.values():
            spine.set_edgecolor("#3a3a5c")

    labels_present = df[LABEL_COLUMN].unique()

    # 1. 攻撃度スコア分布（箱ひげ図）
    ax1 = fig.add_subplot(4, 2, 1)
    data_groups = [feats.loc[df[LABEL_COLUMN]==l, "aggression_score"] for l in labels_present]
    bp = ax1.boxplot(data_groups, labels=labels_present, patch_artist=True,
                     medianprops=dict(color="#ff6b9d", linewidth=2))
    colors = ["#4a9eff44", "#ff6b6b44"]
    for box, c in zip(bp["boxes"], colors):
        box.set_facecolor(c)
    style_ax(ax1, "攻撃度スコア分布")
    ax1.set_ylabel("攻撃度スコア", **label_style)

    # 2. 攻撃カテゴリ別平均スコア
    ax2 = fig.add_subplot(4, 2, 2)
    cats = list(AGGRESSION_DICT.keys())
    cols = [f"agg_{c}" for c in cats]
    x = np.arange(len(cats))
    w = 0.8 / max(len(labels_present), 1)
    clrs = ["#4a9eff", "#ff6b6b"]
    for i, (label, clr) in enumerate(zip(labels_present, clrs)):
        means = feats.loc[df[LABEL_COLUMN]==label, cols].mean().values
        ax2.bar(x + (i - len(labels_present)/2 + 0.5)*w, means, w, label=label, color=clr, alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, rotation=25, ha="right", fontsize=8, color="#b0a8cc")
    ax2.legend(facecolor="#1a1a2e", labelcolor="#e8e0ff", fontsize=9)
    style_ax(ax2, "攻撃カテゴリ別 平均スコア")
    ax2.set_ylabel("平均出現回数", **label_style)

    # 3. 混同行列
    ax3 = fig.add_subplot(4, 2, 3)
    if clf_available:
        cm = confusion_matrix(y, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["合法","違法"])
        disp.plot(ax=ax3, colorbar=False, cmap="Blues")
        style_ax(ax3, "混同行列（CV）")
        ax3.set_xlabel("予測ラベル", **label_style)
        ax3.set_ylabel("正解ラベル", **label_style)
    else:
        ax3.text(0.5, 0.5, "本番データで\n分類器を評価します",
                 ha="center", va="center", color="#888", fontsize=12, transform=ax3.transAxes)
        style_ax(ax3, "混同行列（データ不足）")

    # 4. テキスト長の分布
    ax4 = fig.add_subplot(4, 2, 4)
    for label, color in zip(labels_present, ["#4a9eff", "#ff6b6b"]):
        vals = feats.loc[df[LABEL_COLUMN]==label, "text_len"]
        ax4.hist(vals, bins=20, alpha=0.6, color=color, label=label)
    ax4.legend(facecolor="#1a1a2e", labelcolor="#e8e0ff", fontsize=9)
    style_ax(ax4, "テキスト長の分布")
    ax4.set_xlabel("文字数", **label_style)
    ax4.set_ylabel("件数", **label_style)

    # 5. 違法を示す上位特徴語
    ax5 = fig.add_subplot(4, 2, 5)
    if clf_available and len(top_illegal):
        ax5.barh(top_illegal.index[::-1], top_illegal.values[::-1], color="#ff6b6b", alpha=0.85)
        style_ax(ax5, "違法を示す上位特徴語（TF-IDF係数）")
        ax5.set_xlabel("係数", **label_style)
    else:
        ax5.text(0.5, 0.5, "本番データで算出", ha="center", va="center",
                 color="#888", fontsize=12, transform=ax5.transAxes)
        style_ax(ax5, "違法を示す上位特徴語")

    # 6. 合法を示す上位特徴語
    ax6 = fig.add_subplot(4, 2, 6)
    if clf_available and len(top_legal):
        ax6.barh(top_legal.index[::-1], np.abs(top_legal.values[::-1]), color="#4a9eff", alpha=0.85)
        style_ax(ax6, "合法を示す上位特徴語（TF-IDF係数の絶対値）")
        ax6.set_xlabel("|係数|", **label_style)
    else:
        ax6.text(0.5, 0.5, "本番データで算出", ha="center", va="center",
                 color="#888", fontsize=12, transform=ax6.transAxes)
        style_ax(ax6, "合法を示す上位特徴語")

    # 7. 記号・感嘆符の比較
    ax7 = fig.add_subplot(4, 2, 7)
    metrics = ["excl_count", "question_count", "laugh_count"]
    xlabels = ["感嘆符(!)", "疑問符(?)", "笑い表現"]
    x = np.arange(len(metrics))
    for i, (label, clr) in enumerate(zip(labels_present, ["#4a9eff","#ff6b6b"])):
        means = feats.loc[df[LABEL_COLUMN]==label, metrics].mean().values
        ax7.bar(x + (i - len(labels_present)/2 + 0.5)*0.35, means, 0.35, label=label, color=clr, alpha=0.8)
    ax7.set_xticks(x)
    ax7.set_xticklabels(xlabels, color="#b0a8cc", fontsize=9)
    ax7.legend(facecolor="#1a1a2e", labelcolor="#e8e0ff", fontsize=9)
    style_ax(ax7, "文体特徴（記号・感嘆符）の比較")
    ax7.set_ylabel("平均出現回数", **label_style)

    # 8. テキスト長 vs 攻撃度スコア
    ax8 = fig.add_subplot(4, 2, 8)
    for label, clr, marker in zip(labels_present, ["#4a9eff","#ff6b6b"], ["o","^"]):
        mask = df[LABEL_COLUMN] == label
        ax8.scatter(feats.loc[mask,"text_len"], feats.loc[mask,"aggression_score"],
                    c=clr, alpha=0.6, label=label, marker=marker, s=40)
    ax8.legend(facecolor="#1a1a2e", labelcolor="#e8e0ff", fontsize=9)
    style_ax(ax8, "テキスト長 vs 攻撃度スコア")
    ax8.set_xlabel("文字数", **label_style)
    ax8.set_ylabel("攻撃度スコア", **label_style)

    plt.suptitle("誹謗中傷テキスト分析レポート", fontsize=17,
                 fontweight="bold", color="#e8e0ff", y=1.01)
    plt.tight_layout(pad=2.5)
    path = f"{OUTPUT_DIR}/analysis_report.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\nグラフを保存: {path}")

# =====================
# メイン
# =====================
def main():
    df    = pd.read_csv(CSV_PATH)
    feats = build_features(df)

    print("\n" + "="*50)
    print("【攻撃度スコア 統計サマリ】")
    print("="*50)
    for label in df[LABEL_COLUMN].unique():
        mask = df[LABEL_COLUMN] == label
        s = feats.loc[mask, "aggression_score"]
        print(f"\n  {label}（n={mask.sum()}）")
        print(f"    平均: {s.mean():.2f}  中央値: {s.median():.1f}  最大: {s.max():.0f}")

    n_classes = df[LABEL_COLUMN].nunique()
    if n_classes >= 2:
        y, y_pred, top_illegal, top_legal = build_classifier(df)
        clf_available = True
    else:
        print("\n※ 分類器はクラスが2種類以上必要です。本番データで実行してください。")
        y = (df[LABEL_COLUMN] == "違法").astype(int)
        y_pred = y.copy()
        top_illegal = pd.Series(dtype=float)
        top_legal   = pd.Series(dtype=float)
        clf_available = False

    plot_all(df, feats, y, y_pred, top_illegal, top_legal, clf_available)

    # 出力列を固定（判定・テキスト・6軸スコア・合計スコアのみ）
    score_cols = [f"agg_{cat}" for cat in AGGRESSION_DICT.keys()]
    out_cols   = [LABEL_COLUMN, TEXT_COLUMN] + score_cols + ["aggression_score"]
    result_df  = df[[LABEL_COLUMN, TEXT_COLUMN]].copy()
    for col in score_cols + ["aggression_score"]:
        result_df[col] = feats[col].values
    result_df = result_df[out_cols]
    csv_path = f"{OUTPUT_DIR}/analysis_features.csv"
    result_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"特徴量CSVを保存: {csv_path}")

if __name__ == "__main__":
    main()