import os
import time
import random
import json
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List

import numpy as np
import pandas as pd
import requests


# ========= ユーザー指定：パス固定 =========
GOOGLE_API_KEY = "AIzaSyCPgBu5Pob1IcCqCw2MouwTHOBcOXH-CN8"
BASE_STORIES_PATH = "/home/hayashilabo/leon/SIGNATE-Student-Cup-2025/raw_dataset/base_stories.tsv"
PRACTICE_STORIES_PATH = "/home/hayashilabo/leon/SIGNATE-Student-Cup-2025/raw_dataset/fiction_stories_practice.tsv"
OUTPUT_CSV_PATH = "/home/hayashilabo/leon/SIGNATE-Student-Cup-2025/output/optimized_tuning_results.csv"

# 対象ペア（practiceのペア）
PAIRS: List[Tuple[int, int]] = [
    (29, 23), (3, 35), (11, 43), (19, 5), (2, 19),
    (26, 19), (16, 21), (24, 18), (13, 28), (26, 30),
    (41, 10), (34, 8), (30, 5), (40, 50), (19, 8),
    (32, 50), (36, 10), (49, 48), (43, 11), (8, 50)
]

# ========= あなた指定のプロンプト（そのまま） =========
SYSTEM_INSTRUCTION = """あなたは物語の構造を解体し、社会批評的な視点で再構築する「文芸編集者」です。
感情的な形容詞を排し、冷徹で密度のある文章を作成します。"""

PROMPT_TMPL = """【指令】
提供された【作品1】と【作品2】を融合し、批評性の高い「合成あらすじ」を作成してください。
以下の厳格なルールに従い、出力例のトーンを再現すること。

# 厳守すべきルール

1. **構造の決定（非対称な融合）**:
   - 2つの作品のうち、より「環境・舞台設定」が強力な方を**【ベース世界】**として選んでください。
   - もう一方の作品から「対立構造」や「ガジェット（特殊な道具）」を抽出し、**【異物】**としてベース世界に配置してください。
   - （例：『雪山』というベースに、『未来予知システム』という異物を置く）

2. **記述の具体性（小道具の使用）**:
   - 固有名詞（人名・地名）は全廃してください。
   - 代わりに、その世界の実在感を高める**「具体的な小道具」**を描写してください。
     - OK例：「手にはめて操作するグローブ」「軋む木の床」「水槽の中の予言者」
     - NG例：「すごい装置」「魔法のような力」

3. **文体と視点（社会批評トーン）**:
   - 文体は「だ・である」調の客観描写に徹してください。
   - 単なるストーリー紹介ではなく、その世界が抱える「構造的な歪み」「倫理的な矛盾」に焦点を当ててください。
   - キーワード例：「システム」「搾取」「責任」「連帯」「逆説」「尊厳」

4. **構成（3段落構成）**:
   - **導入**: インフラ、制度、環境などの「冷たいシステム」の描写から始める。
   - **展開**: 主人公がシステムの中で直面する葛藤。具体的な行動や選択。
   - **結末**: 勝敗の結果よりも、その出来事が突きつけた「哲学的・倫理的な問い」で締めくくる。

5. **物理的制約**:
   - **文字数**: 300〜400文字。
   - 接続詞（〜が、〜ので）を減らし、体言止めや短い言い切りを多用して情報の密度を高めること。
   - 出力前に必ず文字数を数え、範囲外なら書き直すこと。
   - 文字数の数値や注記は出力しないこと。

# 入力データ
作品1: {story_a}
作品2: {story_b}

# 出力（混合あらすじ）
"""

MIN_CHARS = 300
MAX_CHARS = 400
LEN_RETRY_MAX = int(os.getenv("LEN_RETRY_MAX", "2"))
DAILY_REQUEST_CAP = int(os.getenv("DAILY_REQUEST_CAP", "20"))
RATE_STATE_PATH = "/home/hayashilabo/leon/SIGNATE-Student-Cup-2025/output/optimized_rate_state.json"

LENGTH_FIX_TMPL = """以下の文章を{min_len}〜{max_len}文字に調整せよ。
- 内容の核と文体は維持。
- 構成は3段落のまま。
- 文字数や注記は出力しない。
- 本文のみを出力すること。

現在の文字数: {cur_len}
文章:
{text}
"""



# ========= リトライ（指数バックオフ + ジッタ + 適切なスリープ） =========
@dataclass
class RetryConfig:
    max_retries: int = 6
    base_sleep: float = 1.0
    max_sleep: float = 20.0
    jitter: float = 0.25
    per_request_sleep: float = 0.6  # 通常時の間引き（レート制限対策）

def exp_backoff_sleep(attempt: int, cfg: RetryConfig, retry_after: Optional[float] = None) -> None:
    if retry_after is not None:
        wait = min(cfg.max_sleep, max(0.0, float(retry_after)))
    else:
        wait = min(cfg.max_sleep, cfg.base_sleep * (2 ** attempt))
    wait += random.uniform(0, cfg.jitter)
    time.sleep(wait)

def safe_text(s: str) -> str:
    return " ".join(str(s).replace("\u3000", " ").split()).strip()

class DailyQuotaExceeded(RuntimeError):
    pass

def load_rate_state() -> Dict[str, int]:
    today = datetime.now(timezone.utc).date().isoformat()
    if not os.path.exists(RATE_STATE_PATH):
        return {"date": today, "count": 0}
    try:
        with open(RATE_STATE_PATH, "r", encoding="utf-8") as f:
            state = json.load(f)
    except Exception:
        return {"date": today, "count": 0}
    if state.get("date") != today:
        return {"date": today, "count": 0}
    return {"date": today, "count": int(state.get("count", 0))}

def save_rate_state(state: Dict[str, int]) -> None:
    try:
        os.makedirs(os.path.dirname(RATE_STATE_PATH), exist_ok=True)
        with open(RATE_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=True)
    except Exception:
        pass

def consume_quota(state: Dict[str, int]) -> None:
    if state["count"] >= DAILY_REQUEST_CAP:
        raise DailyQuotaExceeded("Daily request quota reached.")
    state["count"] += 1
    save_rate_state(state)


# ========= Gemini生成（SDK優先、ダメならRESTフォールバック） =========
def gen_gemini(
    prompt: str,
    model: str,
    temperature: float,
    cfg: RetryConfig,
    rate_state: Dict[str, int],
) -> str:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY（または GEMINI_API_KEY）が未設定です。")

    # SDK（google-genai）
    try:
        from google import genai
        client = genai.Client(api_key=api_key)

        for attempt in range(cfg.max_retries):
            try:
                time.sleep(cfg.per_request_sleep)
                consume_quota(rate_state)
                contents = f"{SYSTEM_INSTRUCTION}\n\n{prompt}"
                resp = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config={"temperature": temperature},
                )
                text = getattr(resp, "text", "") or ""
                text = safe_text(text)
                if not text:
                    raise RuntimeError("Gemini SDK returned empty text.")
                return text
            except Exception as e:
                msg = str(e).lower()
                if "generate_content_free_tier_requests" in msg or "quota exceeded" in msg:
                    raise DailyQuotaExceeded("Daily request quota reached.") from e
                retryable = any(k in msg for k in ["429", "rate", "timeout", "overloaded", "unavailable", "5"])
                if attempt >= cfg.max_retries - 1 or not retryable:
                    raise
                exp_backoff_sleep(attempt, cfg)
    except ImportError:
        pass  # SDKなし → RESTへ

    # REST fallback
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload = {
        "contents": [{"parts": [{"text": f"{SYSTEM_INSTRUCTION}\n\n{prompt}"}]}],
        "generationConfig": {"temperature": temperature},
    }

    for attempt in range(cfg.max_retries):
        try:
            time.sleep(cfg.per_request_sleep)
            consume_quota(rate_state)
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            if r.status_code in (429, 500, 502, 503, 504):
                if r.status_code == 429:
                    msg = r.text.lower()
                    if "generate_content_free_tier_requests" in msg or "quota exceeded" in msg:
                        raise DailyQuotaExceeded("Daily request quota reached.")
                exp_backoff_sleep(attempt, cfg, retry_after=r.headers.get("retry-after"))
                continue
            r.raise_for_status()
            j = r.json()
            cand = (j.get("candidates") or [{}])[0]
            parts = ((cand.get("content") or {}).get("parts") or [])
            text = safe_text("".join(p.get("text", "") for p in parts))
            if not text:
                raise RuntimeError("Gemini REST returned empty text.")
            return text
        except Exception:
            if attempt >= cfg.max_retries - 1:
                raise
            exp_backoff_sleep(attempt, cfg)

    raise RuntimeError("Gemini generation failed.")

def generate_with_length_guard(
    prompt: str,
    model: str,
    temperature: float,
    cfg: RetryConfig,
    rate_state: Dict[str, int],
    min_len: int = MIN_CHARS,
    max_len: int = MAX_CHARS,
    max_retries: int = LEN_RETRY_MAX,
) -> str:
    text = gen_gemini(
        prompt=prompt,
        model=model,
        temperature=temperature,
        cfg=cfg,
        rate_state=rate_state,
    )
    for _ in range(max_retries):
        text = safe_text(text)
        if min_len <= len(text) <= max_len:
            return text
        fix_prompt = LENGTH_FIX_TMPL.format(
            min_len=min_len,
            max_len=max_len,
            cur_len=len(text),
            text=text,
        )
        text = gen_gemini(
            prompt=fix_prompt,
            model=model,
            temperature=temperature,
            cfg=cfg,
            rate_state=rate_state,
        )
    return safe_text(text)


# ========= 類似度（ローカル埋め込み E5 + cosine） =========
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)

def embed_local_e5(texts: List[str], model_name: str = "intfloat/multilingual-e5-large") -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    embs = model.encode(texts, normalize_embeddings=True, batch_size=8, show_progress_bar=False)
    return np.asarray(embs)


# ========= データロード =========
def load_data() -> Tuple[Dict[int, str], pd.DataFrame]:
    if not os.path.exists(BASE_STORIES_PATH):
        raise FileNotFoundError(f"base_stories.tsv が見つかりません: {BASE_STORIES_PATH}")
    if not os.path.exists(PRACTICE_STORIES_PATH):
        raise FileNotFoundError(f"fiction_stories_practice.tsv が見つかりません: {PRACTICE_STORIES_PATH}")

    base = pd.read_csv(BASE_STORIES_PATH, sep="\t")
    practice = pd.read_csv(PRACTICE_STORIES_PATH, sep="\t")

    base_map = {int(r["id"]): str(r["story"]) for _, r in base.iterrows()}
    return base_map, practice

def get_target(practice_df: pd.DataFrame, a: int, b: int) -> str:
    row = practice_df[(practice_df["id_a"] == a) & (practice_df["id_b"] == b)]
    if len(row) == 0:
        row = practice_df[(practice_df["id_a"] == b) & (practice_df["id_b"] == a)]
    if len(row) == 0:
        raise ValueError(f"practiceにペア({a},{b})が見つかりません。")
    return safe_text(row.iloc[0]["story"])


def main():
    # 生成設定（必要ならここだけ調整）
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")  # 手元で使えるモデル名に変更OK
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
    E5_MODEL = os.getenv("E5_MODEL", "intfloat/multilingual-e5-large")

    cfg = RetryConfig()
    base_map, practice_df = load_data()
    rate_state = load_rate_state()

    records = []
    for a, b in PAIRS:
        if rate_state["count"] >= DAILY_REQUEST_CAP:
            print("[quota] Daily request quota reached. Stop.")
            break
        story_a = base_map[a]
        story_b = base_map[b]
        target = get_target(practice_df, a, b)

        prompt = PROMPT_TMPL.format(story_a=story_a, story_b=story_b)
        try:
            generated = generate_with_length_guard(
                prompt=prompt,
                model=GEMINI_MODEL,
                temperature=TEMPERATURE,
                cfg=cfg,
                rate_state=rate_state,
            )
        except DailyQuotaExceeded:
            print("[quota] Daily request quota reached. Stop.")
            break
        gen_len = len(generated)
        if not (MIN_CHARS <= gen_len <= MAX_CHARS):
            print(f"[{a},{b}] length_out_of_range={gen_len}")

        # E5は query/passsage prefix が安定しやすい
        emb = embed_local_e5([f"query: {generated}", f"passage: {target}"], model_name=E5_MODEL)
        sim = cosine_sim(emb[0], emb[1])

        records.append({
            "id_a": a,
            "id_b": b,
            "provider": "gemini",
            "model": GEMINI_MODEL,
            "temperature": TEMPERATURE,
            "similarity": sim,
            "gen_len": gen_len,
            "target_len": len(target),
            "generated": generated,
            "target": target,
        })

        print(f"[{a},{b}] gemini/{GEMINI_MODEL} similarity={sim:.4f} gen_len={gen_len}")

    os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
    df = pd.DataFrame(records).sort_values(["id_a", "id_b"], ascending=[True, True])
    df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8")
    print(f"\nSaved: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
