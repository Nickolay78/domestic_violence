"""
Крок 2а: Пре-LLM гігієна та формування очищеної черги вироків за ст. 126-1 КК України.

Що робить скрипт:
1. Перевіряє заголовки (перші 12 непорожніх рядків) усіх завантажених текстів у:
   - `texts/verdicts/`
   - `texts/postanovy/`
   - `texts/other/`
2. За строгою класифікацією заголовка:
   - відокремлює справжні повні вироки (`verdict_full`) та скорочені вироки за п. 15 ст. 615 КПК (`verdict_operative_only`);
   - «рятує» приховані вироки, помилково марковані в ЄДРСР як `Постанова` або `Рішення`;
   - виключає помилково занесені як «Вирок» ухвали / постанови / заборонені до оприлюднення документи,
     фіксуючи кожне виключення в `metadata/excluded_non_verdicts_pre_llm.csv`.
3. Дедуплікує за `doc_id` і формує готову чергу `queues/verdicts_clean_for_llm.csv`
   та звіт `metadata/pre_llm_hygiene_summary.json`.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_DIR = Path(r"D:\Projects_Antigravity\court_analytics\domestic_violence_126_1")
META_DIR = PROJECT_DIR / "metadata"
QUEUES_DIR = PROJECT_DIR / "queues"
TEXTS_DIR = PROJECT_DIR / "texts"


def load_meta_index() -> Dict[str, Dict[str, str]]:
    idx: Dict[str, Dict[str, str]] = {}
    with (META_DIR / "all_decisions_126_1_criminal_all_years.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            idx[r["doc_id"].strip()] = r
    return idx


def classify_document_title(text: str) -> Tuple[str, str]:
    """
    Класифікує реальну форму документа за першими 12 непорожніми рядками (заголовком),
    а не за згадками «на вирок суду» в описовій частині.
    Повертає (doc_class, reason).
    """
    if not text or not text.strip():
        return "empty", "empty_text"

    head_full = text[:800].upper()
    if "ЗАБОРОНЕНО" in head_full and "ОПРИЛЮДНЕННЯ" in head_full:
        return "closed_by_law", "prohibited_publication"

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:12]
    # Join lines normalized without spaces to catch spaced-out headers like "В И Р О К"
    norm_lines = [re.sub(r"[\s`'\u2019\-–—]+", "", ln.upper()) for ln in lines]
    # Also check concatenated pairs of adjacent lines (for broken headers like "П\nОСТАНОВА")
    pairs = [norm_lines[i] + norm_lines[i + 1] for i in range(len(norm_lines) - 1)]
    all_candidates = norm_lines + pairs

    # Check exact standalone title lines first
    has_verdict_title = any(
        c in {"ВИРОК", "ВИРОКІМЕНЕМУКРАЇНИ", "ВИРОКІМЕНЕМУКРАІНИ"}
        or c.startswith("ВИРОКІМЕНЕМ")
        or (c.startswith("ВИРОК") and len(c) <= 35 and "НАВИРОК" not in c)
        for c in all_candidates
    )
    has_ukhvala_title = any(
        c in {"УХВАЛА", "УХВАЛАІМЕНЕМУКРАЇНИ", "ОКРЕМАУХВАЛА"}
        or (c.startswith("УХВАЛА") and len(c) <= 45 and "НАУХВАЛУ" not in c)
        for c in all_candidates
    )
    has_postanova_title = any(
        c in {"ПОСТАНОВА", "ПОСТАНОВАІМЕНЕМУКРАЇНИ"}
        or (c.startswith("ПОСТАНОВА") and len(c) <= 45 and "НАПОСТАНОВУ" not in c)
        for c in all_candidates
    )
    has_dissent_title = any("ОКРЕМАДУМКА" in c for c in all_candidates)

    if has_dissent_title and not has_verdict_title:
        return "dissent", "title_okrema_dumka"
    if has_verdict_title and not has_ukhvala_title and not has_postanova_title:
        head_nospace = re.sub(r"\s+", "", text[:1500].upper())
        if (
            "РЕЗОЛЮТИВНАЧАСТИНА" in head_nospace
            or "РЕЗОЛЮТИВНОЇЧАСТИНИ" in head_nospace
            or ("СТ.615" in head_nospace and len(text) < 5000 and "ОБМЕЖИТИСЯПРОГОЛОШЕННЯМ" in head_nospace)
        ):
            return "verdict_operative_only", "title_vyrok_615_operative_only"
        return "verdict_full", "title_vyrok"
    if has_ukhvala_title:
        return "ukhvala", "title_ukhvala"
    if has_postanova_title:
        return "postanova", "title_postanova"

    # Fallback check in first 300 chars
    first300 = re.sub(r"\s+", "", text[:300].upper())
    if "ВИРОК" in first300 and "НАВИРОК" not in first300:
        return "verdict_full", "fallback_vyrok"
    if "УХВАЛА" in first300:
        return "ukhvala", "fallback_ukhvala"
    if "ПОСТАНОВА" in first300:
        return "postanova", "fallback_postanova"
    return "unknown", "unrecognized_header"


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    meta_idx = load_meta_index()
    segments = [
        ("verdicts", TEXTS_DIR / "verdicts"),
        ("postanovy", TEXTS_DIR / "postanovy"),
        ("other", TEXTS_DIR / "other"),
    ]

    clean_verdicts: List[Dict[str, Any]] = []
    excluded_from_verdicts: List[Dict[str, Any]] = []
    rescued_verdicts: List[Dict[str, Any]] = []
    seen_ids: set = set()
    stats_by_seg: Dict[str, Counter] = {}

    for seg_name, seg_dir in segments:
        c = Counter()
        if not seg_dir.exists():
            continue
        for p in sorted(seg_dir.glob("*.txt")):
            doc_id = p.stem.strip()
            if doc_id in seen_ids:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            doc_class, reason = classify_document_title(text)
            c[doc_class] += 1
            m = meta_idx.get(doc_id, {})

            if doc_class in {"verdict_full", "verdict_operative_only"}:
                seen_ids.add(doc_id)
                row = {
                    "doc_id": doc_id,
                    "cause_num": m.get("cause_num", ""),
                    "adjudication_date": m.get("adjudication_date", ""),
                    "ds_year": m.get("ds_year", ""),
                    "instance_code": m.get("instance_code", ""),
                    "instance_name": m.get("instance_name", ""),
                    "court_name": m.get("court_name", ""),
                    "region_name": m.get("region_name", ""),
                    "edrsr_judgment_name": m.get("judgment_name", ""),
                    "source_segment": seg_name,
                    "header_type": doc_class,
                    "txt_path": str(p),
                    "char_len": len(text),
                }
                clean_verdicts.append(row)
                if seg_name != "verdicts":
                    rescued_verdicts.append(row)
            elif seg_name == "verdicts":
                excluded_from_verdicts.append({
                    "doc_id": doc_id,
                    "cause_num": m.get("cause_num", ""),
                    "adjudication_date": m.get("adjudication_date", ""),
                    "court_name": m.get("court_name", ""),
                    "edrsr_judgment_name": m.get("judgment_name", ""),
                    "detected_class": doc_class,
                    "reason": reason,
                    "char_len": len(text),
                    "txt_path": str(p),
                })
        stats_by_seg[seg_name] = c

    # Sort clean queue: newest first
    clean_verdicts.sort(key=lambda r: (r["adjudication_date"], r["doc_id"]), reverse=True)

    q_cols = [
        "doc_id", "cause_num", "adjudication_date", "ds_year",
        "instance_code", "instance_name", "court_name", "region_name",
        "edrsr_judgment_name", "source_segment", "header_type", "txt_path", "char_len",
    ]
    write_csv(QUEUES_DIR / "verdicts_clean_for_llm.csv", q_cols, clean_verdicts)

    if excluded_from_verdicts:
        write_csv(
            META_DIR / "excluded_non_verdicts_pre_llm.csv",
            list(excluded_from_verdicts[0].keys()),
            excluded_from_verdicts,
        )
    if rescued_verdicts:
        write_csv(
            META_DIR / "rescued_hidden_verdicts.csv",
            q_cols,
            rescued_verdicts,
        )

    char_lens = [r["char_len"] for r in clean_verdicts]
    over_24k = sum(1 for x in char_lens if x > 24000)
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "clean_verdicts_total": len(clean_verdicts),
        "verdict_full": sum(1 for r in clean_verdicts if r["header_type"] == "verdict_full"),
        "verdict_operative_only": sum(1 for r in clean_verdicts if r["header_type"] == "verdict_operative_only"),
        "rescued_from_other_segments": len(rescued_verdicts),
        "excluded_from_verdicts_dir": len(excluded_from_verdicts),
        "char_len_median": sorted(char_lens)[len(char_lens) // 2] if char_lens else 0,
        "char_len_p95": sorted(char_lens)[int(len(char_lens) * 0.95)] if char_lens else 0,
        "char_len_over_24k": over_24k,
        "by_source_segment": {k: dict(v) for k, v in stats_by_seg.items()},
    }
    (META_DIR / "pre_llm_hygiene_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
