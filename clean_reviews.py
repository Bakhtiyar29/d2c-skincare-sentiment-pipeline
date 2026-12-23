import re
import numpy as np
import pandas as pd

# Ingredient aliases I noticed in Sephora/beauty exports
ACTIVE_PATTERNS = {
    "has_niacinamide": r"niacinamide|vitamin\s*b3|nicotinamide",
    "has_retinol": r"retinol|retinal",
    "has_salicylic_acid": r"salicylic\s*acid|\bbha\b",
}


def _strip_noise(text):
    if pd.isna(text):
        return ""
    s = str(text)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    # Keep ! and ? and negations intact for VADER
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_reviews(df):
    out = df.copy()
    start_rows = len(out)

    dedup_cols = [c for c in ["author_id", "product_id", "review_text"] if c in out.columns]
    if dedup_cols:
        out = out.drop_duplicates(subset=dedup_cols)

    req_cols = [c for c in ["rating", "review_text"] if c in out.columns]
    if req_cols:
        out = out.dropna(subset=req_cols)

    if "skin_type" in out.columns:
        out["skin_type"] = (
            out["skin_type"]
            .fillna("Not Specified")
            .astype(str)
            .str.strip()
            .replace("", "Not Specified")
            .str.title()
        )

    date_col = "submission_time" if "submission_time" in out.columns else "timestamp" if "timestamp" in out.columns else None
    if date_col:
        out["review_date"] = pd.to_datetime(out[date_col], errors="coerce")

    if "review_text" in out.columns:
        out["clean_text"] = out["review_text"].map(_strip_noise)
        out["word_count"] = out["clean_text"].str.split().str.len()

        if len(out) > 0:
            q1, q3 = out["word_count"].quantile([0.25, 0.75])
            iqr = q3 - q1
            out["is_length_outlier"] = out["word_count"] > (q3 + 1.5 * iqr)
        else:
            out["is_length_outlier"] = pd.Series(dtype=bool)

    if "ingredients" in out.columns:
        ing = out["ingredients"].fillna("").astype(str).str.lower()
        for col, pattern in ACTIVE_PATTERNS.items():
            out[col] = ing.str.contains(pattern, regex=True)

    print(f"cleaned rows: {start_rows} -> {len(out)}")
    return out