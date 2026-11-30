"""
claude_scorer.py
----------------
ClaudeがテキストをAPIで読んで6軸スコア（0〜3）を記入するスクリプト

スコア基準:
  0.0       = 該当なし
  0.1 〜 0.3 = 軽度（遠回しな表現・文脈依存・示唆的）
  0.4 〜 0.6 = 中度（明確な表現が含まれる）
  0.7 〜 0.9 = 重度（直接的・明確・強烈）
  1.0       = 最重度（極めて直接的・複数箇所・非常に強烈）

実行方法:
  # 通常実行（途中から再開）
  python claude_scorer.py

  # 最初からやり直す場合
  python claude_scorer.py --reset

事前準備（PowerShell）:
  $env:ANTHROPIC_API_KEY = "sk-ant-xxxxxxxxxxxx"
"""

import os
import sys
import json
import time
import urllib.request
import urllib.error
import pandas as pd

# =====================
# 設定
# =====================
INPUT_CSV  = "data.csv"
AUTO_SAVE  = "auto_save_float.csv"
OUTPUT_CSV = "analysis_features_claude_float.csv"
BATCH_SIZE = 10
SLEEP_SEC  = 0.5

SCORE_COLS = [
    "agg_脅迫・暴力",
    "agg_人格攻撃・侮辱",
    "agg_犯罪者認定",
    "agg_虚偽情報流布",
    "agg_晒し・プライバシー侵害",
    "agg_性的暴力・性的侮辱",
]

SYSTEM_PROMPT = """あなたは日本語の誹謗中傷テキストを分析する専門家です。
テキストを読み、以下の6軸についてスコアを付けてください。

【スコア基準】
0.0       = 該当なし
0.1〜0.3  = 軽度（遠回しな表現・文脈依存・示唆的）
0.4〜0.6  = 中度（明確な表現が含まれる）
0.7〜0.9  = 重度（直接的・明確・強烈）
1.0       = 最重度（極めて直接的・複数箇所・非常に強烈）

【6軸の定義】
- 脅迫・暴力: 身体的危害の予告、暴力の示唆、殺傷表現、自殺誘導
- 人格攻撃・侮辱: 侮辱語、人格否定、外見・知的能力への攻撃、差別的呼称
- 犯罪者認定: 証拠なく犯罪者・詐欺師とレッテルを貼る、制裁要求
- 虚偽情報流布: デマ・捏造・事実無根の悪評の拡散、孤立化工作
- 晒し・プライバシー侵害: 個人情報暴露、晒し行為、拡散依頼、アカウント特定
- 性的暴力・性的侮辱: 性的対象化、性的侮辱語、性犯罪の示唆、わいせつ表現

【重要な判断基準】
- 文脈を考慮してください。法律用語（逮捕状など）は犯罪告発に含めません
- [P-ind]は個人名のマスク、[P-group]は団体名のマスクです
- 報道記事の引用のような客観的記述は低めのスコアにしてください

【出力形式】
必ずJSONのみで返答してください。説明文は不要です。
{"脅迫・暴力": 0.0, "人格攻撃・侮辱": 0.0, "犯罪者認定": 0.0, "虚偽情報流布": 0.0, "晒し・プライバシー侵害": 0.0, "性的暴力・性的侮辱": 0.0}"""

# =====================
# API呼び出し
# =====================
def score_text(text: str, api_key: str) -> dict:
    """テキストをClaudeに送ってスコアを取得する"""

    # NaN・空文字はAPIに送らず即座に0を返す
    if not text or text.strip() == "" or text == "nan":
        return {k: 0.0 for k in ["脅迫・暴力","人格攻撃・侮辱","犯罪者認定",
                                "虚偽情報流布","晒し・プライバシー侵害","性的暴力・性的侮辱"]}

    payload = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 200,
        "system": SYSTEM_PROMPT,
        "messages": [
            {"role": "user", "content": f"以下のテキストを評価してください:\n\n{text}"}
        ]
    }

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": api_key,
            "anthropic-workspace-id": os.environ.get("ANTHROPIC_WORKSPACE_ID", ""),
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        # エラー詳細をAPIレスポンスから取得して表示
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {body}") from e

    raw = data["content"][0]["text"].strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(raw)

# =====================
# メイン処理
# =====================
def main():
    reset_mode = "--reset" in sys.argv

    # --- APIキーの確認 ---
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("エラー: ANTHROPIC_API_KEY が設定されていません。")
        print("PowerShellで以下を実行してから再度試してください:")
        print('  $env:ANTHROPIC_API_KEY = "sk-ant-xxxxxxxxxxxx"')
        sys.exit(1)
    workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID", "")
    if not workspace_id:
        print("エラー: ANTHROPIC_WORKSPACE_ID が設定されていません。")
        print("console.anthropic.com → Settings → Workspaces でIDを確認して:")
        print('  $env:ANTHROPIC_WORKSPACE_ID = "wrkspc-xxxxxxxxxxxx"')
        sys.exit(1)
    print(f"APIキー確認OK（末尾4文字: ...{api_key[-4:]}）")
    print(f"ワークスペースID確認OK（...{workspace_id[-6:]}）")

    # --- リセット処理 ---
    if reset_mode:
        if os.path.exists(AUTO_SAVE):
            os.remove(AUTO_SAVE)
            print("auto_save.csv を削除しました。最初から開始します。")
        else:
            print("最初から開始します。")

    # --- データ読み込み ---
    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    print(f"データ読み込み完了: {len(df)}件")

    # --- 再開チェック ---
    start_idx = 0
    if not reset_mode and os.path.exists(AUTO_SAVE):
        saved = pd.read_csv(AUTO_SAVE, encoding="utf-8-sig")
        # SCORE_COLSが存在しない場合は最初から
        if SCORE_COLS[0] in saved.columns:
            filled = saved[SCORE_COLS[0]].notna()
            if filled.any():
                start_idx = int(filled.sum())
                df = saved.copy()
                print(f"前回の途中から再開します（{start_idx}件処理済み、残り{len(df)-start_idx}件）")
    else:
        # スコア列を初期化
        for col in SCORE_COLS:
            df[col] = None
        if "aggression_score" not in df.columns:
            df["aggression_score"] = None

    # --- スコアリング ---
    errors = []
    for i in range(start_idx, len(df)):
        raw_text = df.at[i, "テキスト"]
        text = "" if pd.isna(raw_text) else str(raw_text)

        try:
            scores = score_text(text, api_key)

            df.at[i, "agg_脅迫・暴力"]           = scores.get("脅迫・暴力",           0)
            df.at[i, "agg_人格攻撃・侮辱"]        = scores.get("人格攻撃・侮辱",        0)
            df.at[i, "agg_犯罪者認定"]            = scores.get("犯罪者認定",            0)
            df.at[i, "agg_虚偽情報流布"]          = scores.get("虚偽情報流布",          0)
            df.at[i, "agg_晒し・プライバシー侵害"] = scores.get("晒し・プライバシー侵害", 0)
            df.at[i, "agg_性的暴力・性的侮辱"]    = scores.get("性的暴力・性的侮辱",    0)
            df.at[i, "aggression_score"]          = sum(df.at[i, col] for col in SCORE_COLS)

            print(f"[{i+1}/{len(df)}] {text[:35]}... → {scores}")

        except Exception as e:
            print(f"[{i+1}] エラー: {e}")
            errors.append(i)
            for col in SCORE_COLS:
                df.at[i, col] = 0.0
            df.at[i, "aggression_score"] = 0.0

        # BATCH_SIZEごとに自動保存
        if (i + 1) % BATCH_SIZE == 0:
            df.to_csv(AUTO_SAVE, index=False, encoding="utf-8-sig")
            print(f"  → 自動保存（{i+1}/{len(df)}件完了）")

        time.sleep(SLEEP_SEC)

    # --- 最終出力 ---
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    df.to_csv(AUTO_SAVE,  index=False, encoding="utf-8-sig")
    print(f"\n完了！ → {OUTPUT_CSV}")
    if errors:
        print(f"エラーが発生した行番号: {errors}（合計{len(errors)}件）")


if __name__ == "__main__":
    main()