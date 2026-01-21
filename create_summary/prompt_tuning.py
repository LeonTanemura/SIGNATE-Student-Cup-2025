import pandas as pd
import numpy as np
import time
import os
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from google.api_core import exceptions

# ==========================================
# 1. 基本設定（絶対パスとAPIキー）
# ==========================================
GOOGLE_API_KEY = "AIzaSyCPgBu5Pob1IcCqCw2MouwTHOBcOXH-CN8"
MODEL_NAME = "models/gemini-1.5-flash" # 安定性の高い1.5-flashを使用（2.5より制限が緩い）

# パス設定
BASE_STORIES_PATH = "/home/hayashilabo/leon/SIGNATE-Student-Cup-2025/raw_dataset/base_stories.tsv"
PRACTICE_STORIES_PATH = "/home/hayashilabo/leon/SIGNATE-Student-Cup-2025/raw_dataset/fiction_stories_practice.tsv"
OUTPUT_CSV_PATH = "/home/hayashilabo/leon/SIGNATE-Student-Cup-2025/output/optimized_tuning_results.csv"

# API初期化
genai.configure(api_key=GOOGLE_API_KEY)

# 制限回避のためのクールダウン時間（秒）
# 無料枠は1分あたりのトークン数制限が厳しいため、1件ごとにしっかり時間を空けます
REQUEST_INTERVAL = 45 

# 検証対象のペア（Practiceに含まれるもの）
target_pairs = [(29, 23), (3, 35), (11, 43)]

# ==========================================
# 2. 究極のプロンプト定義（Practiceデータの逆解析結果）
# ==========================================
SYSTEM_INSTRUCTION = """あなたは物語の構造を解体し、冷徹な観察者の視点で再構築する専門家です。"""

PROMPT_TMPL = """【指示】
以下の2つの物語を融合し、350文字程度のあらすじを生成せよ。

【文体と構造のガイドライン】
1. 視点：個人の感情を排除し、「社会システム」「インフラ」「組織の論理」がいかに人間を支配するかを描くこと。
2. 表現：『インフラ』『装置』『論理』『規律』『瓦解』『均衡』といった硬質な言葉を用いる。
3. 禁則：タイトル、人名、地名は厳禁。すべて一般名詞（若者、巨大都市、輸送体など）に置換。
4. 結末：希望は語らず、人格の消失やシステムの完成といった、冷徹な結末で締めること。

【参考にする文体例】
「治安を名目に臨時の部隊が編成され、訓練は従順さを最優先し、人間性をそぎ落としていく。号令と査定だけが基準となり、迷いと共感は排除される。人格が壊れていく過程が、彼の視界で静かに完結する。」

作品1: {story_a}
作品2: {story_b}

混合あらすじ："""

# ==========================================
# 3. 生成関数の定義（リトライロジック強化）
# ==========================================
def generate_story(prompt):
    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        system_instruction=SYSTEM_INSTRUCTION
    )
    
    # セーフティ設定（物語の描写でブロックされないようにする）
    safety = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
    ]

    for attempt in range(1, 4):
        try:
            # 送信前に待機（これが429回避に最も有効）
            time.sleep(REQUEST_INTERVAL)
            
            response = model.generate_content(prompt, safety_settings=safety)
            if response.text:
                return response.text.strip()
            return "ERROR: EMPTY"
        except exceptions.ResourceExhausted:
            wait = REQUEST_INTERVAL * (attempt + 1)
            print(f"   [!] 制限エラー(429)。{wait}秒待機して再開します。")
            time.sleep(wait)
        except Exception as e:
            print(f"   [!] エラー: {e}")
            time.sleep(10)
    return None

# ==========================================
# 4. メイン処理
# ==========================================
def main():
    os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
    base_df = pd.read_csv(BASE_STORIES_PATH, sep='\t')
    practice_df = pd.read_csv(PRACTICE_STORIES_PATH, sep='\t')

    print("Embeddingモデルをロード中...")
    embed_model = SentenceTransformer('intfloat/multilingual-e5-base', device='cuda')
    
    results = []
    print(f"\n--- 検証開始 (モデル: {MODEL_NAME}) ---")

    for id_a, id_b in target_pairs:
        pair_key = f"{id_a}-{id_b}"
        print(f"\nProcessing: {pair_key}")

        story_a = base_df[base_df['id'] == id_a]['story'].values[0]
        story_b = base_df[base_df['id'] == id_b]['story'].values[0]
        gt_mask = ((practice_df['id_a'] == id_a) & (practice_df['id_b'] == id_b)) | \
                  ((practice_df['id_a'] == id_b) & (practice_df['id_b'] == id_a))
        ground_truth = practice_df[gt_mask]['story'].values[0]

        prompt = PROMPT_TMPL.format(story_a=story_a, story_b=story_b)
        generated = generate_story(prompt)

        if generated and not generated.startswith("ERROR"):
            # 評価
            embs = embed_model.encode([f"passage: {ground_truth}", f"passage: {generated}"], normalize_embeddings=True)
            score = float(cosine_similarity([embs[0]], [embs[1]])[0][0])
            
            print(f"   Success! 類似度: {score:.4f}")
            results.append({"pair": pair_key, "score": score, "text": generated})
        else:
            print("   生成に失敗しました。")

    if results:
        df_res = pd.DataFrame(results)
        print(f"\n平均類似度: {df_res['score'].mean():.4f}")
        df_res.to_csv(OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
        print(f"結果を保存しました: {OUTPUT_CSV_PATH}")

if __name__ == "__main__":
    main()