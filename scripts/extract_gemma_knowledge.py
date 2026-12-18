"""
Reproducible Offline Knowledge Extraction Script (Local Gemma 4 E2B).

Documents and reproduces the exact prompts, model configuration, and decoding settings
used to generate `data/raw/knowledge/{ml1m_gemma, amz_gemma}/{user.klg, item.klg}`:
- Model: `google/gemma-4-e2b` (`gemma-4-E2B-it-Q8_0.gguf`, local OpenAI-compatible endpoint)
- Decoding: `temperature=0.1`, `max_tokens=180`, `reasoning_effort="none"`
- Leak-free guarantee: user prompts include ONLY interactions strictly before `begin_index`.

Usage (only needed to regenerate cached `.klg` files from scratch):
    python scripts/extract_gemma_knowledge.py --dataset ml1m --endpoint http://127.0.0.1:1234/v1/chat/completions
"""

import argparse
import json
import re
from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROMPTS = {
    "ml1m": {
        "item": (
            "You are a precise film encyclopedia for a movie recommendation system. "
            "Write a single concise, information-dense paragraph (3-4 sentences, 80-120 words) "
            "with no bullet points, headings, or markdown asterisks. Ground your description strictly "
            "in the given movie title, release year, and official genres. Cover the core premise/themes, "
            "tone/mood, audience appeal, and era/style. CRITICAL: Only name a director, actor, or award "
            "if you are 100% certain it is factually correct; if unsure, omit names rather than guessing."
        ),
        "user": (
            "You are an expert user preference analyst for a movie recommendation system. "
            "Write a single concise, information-dense paragraph (3-4 sentences, 90-130 words) "
            "with no bullet points, headings, or markdown asterisks. Infer the user's implicit taste "
            "from their demographics and rated movie history across genres, eras, themes, pacing, and tone. "
            "CRITICAL: Explicitly contrast what the user strongly likes (4-5 star ratings) against what "
            "they rate lower or dislike (1-3 star ratings), citing only movie titles present in their history."
        ),
    },
    "amazon_vg": {
        "item": (
            "You are a precise video game and gaming hardware catalog analyst for a recommendation system. "
            "Write a single concise, information-dense paragraph (3-4 sentences, 75-115 words) "
            "with no bullet points, headings, or markdown asterisks. Ground your description strictly "
            "in the provided product title, category hierarchy, brand/publisher, price, and catalog summary. "
            "CRITICAL: Only state facts explicitly given in the metadata or 100% certain for well-known titles."
        ),
        "user": (
            "You are an expert gamer preference analyst for a recommendation system. "
            "Write a single concise, information-dense paragraph (3-4 sentences, 85-125 words) "
            "with no bullet points, headings, or markdown asterisks. Infer the user's latent taste from "
            "their chronological purchase and rating history across platforms, genres, hardware vs. software, "
            "and franchises. CRITICAL: Contrast 5-star favorites against lower-rated items (1-4 stars)."
        ),
    },
}


def query_local_gemma(endpoint: str, model: str, system_prompt: str, user_prompt: str) -> str:
    """Query local OpenAI-compatible Gemma 4 E2B server and return clean single-paragraph prose."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 180,
        "reasoning_effort": "none",
    }
    resp = requests.post(endpoint, json=payload, timeout=120)
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"]
    return re.sub(r"\s+", " ", text.replace("*", "")).strip()


def regenerate_klg(dataset: str, endpoint: str, model: str, overwrite: bool = False):
    sub = "ml1m_gemma" if dataset == "ml1m" else "amz_gemma"
    klg_dir = PROJECT_ROOT / "data" / "raw" / "knowledge" / sub
    for kind in ("item", "user"):
        path = klg_dir / f"{kind}.klg"
        data = json.loads(path.read_text(encoding="utf-8"))
        done = 0
        for key, entry in data.items():
            if not overwrite and entry.get("ans", "").strip():
                continue
            entry["ans"] = query_local_gemma(endpoint, model, PROMPTS[dataset][kind], entry["prompt"])
            done += 1
            if done % 100 == 0:
                path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                print(f"[{dataset}:{kind}] updated {done} entries...", flush=True)
        if done > 0:
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        print(f"[{dataset}:{kind}] complete ({len(data)} total, {done} regenerated).")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Reproducible Gemma 4 E2B offline knowledge extractor.")
    p.add_argument("--dataset", choices=["ml1m", "amazon_vg"], required=True)
    p.add_argument("--endpoint", default="http://127.0.0.1:1234/v1/chat/completions")
    p.add_argument("--model", default="google/gemma-4-e2b")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    regenerate_klg(args.dataset, args.endpoint, args.model, overwrite=args.overwrite)
