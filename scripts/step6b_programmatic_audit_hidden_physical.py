"""
Крок 6б: Цільова програмна верифікація всіх 1 721 вироків,
де LLM зафіксувала `physical_violence_in_facts = True`, але без «фізичне» у `violence_types_qualified`.

Мета: точно розмежувати:
1. Реальне «приховане фізичне насильство» (у фабулі є фізичні дії щодо тіла потерпілого,
   а у формулі кваліфікації за ст. 126-1 КК — лише психологічне/економічне, БЕЗ супутньої ст. 125/126 КК).
2. Фізичні дії у фабулі, але кваліфіковані окремо за сукупністю (ст. 125 / ст. 126 / ст. 122 / ст. 115 КК).
3. Помилка недо-екстракції LLM у кваліфікації (у формулі обвинувачення/кваліфікації суду
   НАСПРАВДІ прямо зазначено «фізичне насильство» за ст. 126-1 КК).
4. Хибне спрацювання LLM на слові «фізичне» (у фабулі є лише «погрожував фізичною розправою»
   або шаблон «фізичний дискомфорт / фізична безпорадність», без фактичних фізичних дій).
5. Межові / непрямі фізичні дії (кидання предметів, псування майна, перешкоджання входу/виходу,
   замахування без доведеного удару) або непідтверджені regex випадки.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

PROJECT_DIR = Path(r"D:\Projects_Antigravity\court_analytics\domestic_violence_126_1")
CLEAN_CSV = PROJECT_DIR / "analytics" / "schema_a_report" / "dataset_126_1_clean_unique.csv"
QUEUE_CSV = PROJECT_DIR / "queues" / "verdicts_clean_for_llm.csv"
OUT_CSV = PROJECT_DIR / "analytics" / "schema_a_report" / "programmatic_audit_1721.csv"
OUT_JSON = PROJECT_DIR / "analytics" / "schema_a_report" / "programmatic_audit_1721_summary.json"

# 1. Explicit physical violence IN THE COURT'S QUALIFICATION FORMULA (excluding generic law quotes)
# Looks for "умисно(му) систематично(му) вчиненн(я/і) ... фізичного ... насильства" or "кваліфік... фізичн... насильств"
QUAL_HAS_PHYS_RE = re.compile(
    r"(?:"
    r"(?:умисн\w+\s+(?:та\s+)?систематичн\w+\s+вчиненн\w+|систематичн\w+\s+вчиня\w+)\s+"
    r"(?:психологічн\w+\s+(?:та|і)\s+фізичн\w+|фізичн\w+\s+(?:та|і)\s+психологічн\w+|"
    r"психологічн\w+,\s*фізичн\w+|фізичн\w+,\s*психологічн\w+|фізичн\w+)\s+(?:домашн\w+\s+)?насильств"
    r"|"
    r"дії\s+[\w\s`']{0,45}кваліфік\w+[^\.]{0,220}фізичн\w+\s+(?:(?:та|і)\s+\w+\s+)?насильств"
    r"|"
    r"обвинувачу\w+\s+у\s+вчиненні\s+домашнього\s+насильства[^\.]{0,180}фізичн\w+\s+(?:(?:та|і)\s+\w+\s+)?насильств"
    r")",
    re.IGNORECASE,
)

# 2. Direct physical contact / violence against victim's body in facts
DIRECT_PHYS_RE = re.compile(
    r"(?:"
    r"вдари\w*|завда\w*\s+(?:[\w\s]{0,25})?(?:удар|побо|тілесн)|нан[іе]с\w*\s+(?:[\w\s]{0,30})?удар|"
    r"штовх\w*|відштовх\w*|повали\w*\s+на|кину\w*\s+(?:її|його|потерпіл\w*)\s+на|"
    r"схопи\w*\s+(?:[\w\s]{0,20})?(?:ши|горл|волосс|рук|плеч|одяг|груд|обличч)|"
    r"шарпа\w*|тяг\w*\s+(?:за\s+)?(?:волосс|рук|одяг)|смика\w*\s+за|"
    r"души\w*|придуш\w*|стиска\w*\s+(?:ши|горл|рук)|здавл\w*\s+(?:ши|горл)|"
    r"ляпас\w*|поби\w*|бив\s+(?:рук|ног|кулак|головою|по\s|об\s|її|його)|"
    r"копну\w*|вдар\w*\s+ног|залам\w*\s+рук|викруч\w*\s+рук|притис\w*\s+до|утримува\w*\s+силою|"
    r"плюну\w*|обли\w*\s+(?:водою|окропом|пивом|спирт)|подряпа\w*|вкуси\w*|"
    r"кину\w*\s+(?:в\s+неї|в\s+нього|у\s+неї|у\s+нього|в\s+потерпіл|у\s+потерпіл|в\s+бік\s+потерпіл)|"
    r"побо[їїв]|синець|синц[іів]|садно|садн[ао]|струс\s+головн|перелом|крововилив|забій\w*\s+м|легк\w+\s+тілесн\w+\s+ушкоджен"
    r")",
    re.IGNORECASE,
)

# 3. Indirect / borderline physical intimidation (throwing objects, breaking furniture, blocking door, trying to fight)
INDIRECT_PHYS_RE = re.compile(
    r"(?:"
    r"кида\w*\s+(?:предмет|реч|посуд|тарілк|чашк|стільц|телефон|пляшк|камін|нож)|"
    r"трощи\w*|лама\w*\s+(?:двер|мебл|вікн)|пошкоди\w*\s+(?:двер|мебл|майно|телефон)|"
    r"розмахува\w*\s+(?:нож|сокир|палиц|кулак)|замах\w*\s+(?:рук|кулак|нож|вдари)|"
    r"намага\w*\s+(?:вчинити\s+бійк|вдари|поби|завдати\s+удар)|"
    r"виштовх\w*|виганя\w*\s+з\s+(?:будинк|квартир|житл)|не\s+пуска\w*\s+(?:до|в)\s+(?:будинк|квартир)|"
    r"перешкоджа\w*\s+(?:виходу|входу|проживанн)|зачиня\w*\s+у\s+(?:кімнат|будинк)"
    r")",
    re.IGNORECASE,
)

THREAT_PHYS_RE = re.compile(r"погрож\w*\s+(?:[\w\s]{0,15})?фізичн\w+\s+розправ|погроз\w*\s+фізичн\w+\s+розправ", re.IGNORECASE)
DISCOMFORT_RE = re.compile(r"фізичн\w+\s+(?:дискомфорт|безпорадност|переваг)", re.IGNORECASE)
CONCURRENT_VIOL_RE = re.compile(r"ст\.\s*(?:115|121|122|125|126)(?!-1)")


def main() -> None:
    q_idx = {r["doc_id"]: r["txt_path"] for r in csv.DictReader(QUEUE_CSV.open(encoding="utf-8-sig"))}
    rows = list(csv.DictReader(CLEAN_CSV.open(encoding="utf-8-sig")))

    target = [
        r for r in rows
        if r["is_guilty_126_1"] == "True"
        and r["doc_actual_type"] == "вирок_повний"
        and r["physical_violence_in_facts"] == "True"
        and "фізичне" not in [x.strip() for x in r["violence_types_qualified"].split(";") if x.strip()]
    ]

    cat_counts = Counter()
    samples: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    out_rows: List[Dict[str, str]] = []

    for r in target:
        did = r["doc_id"]
        txt = Path(q_idx[did]).read_text(encoding="utf-8", errors="ignore")

        m_qual = QUAL_HAS_PHYS_RE.search(txt)
        m_dir = DIRECT_PHYS_RE.search(txt)
        m_ind = INDIRECT_PHYS_RE.search(txt)
        has_threat = bool(THREAT_PHYS_RE.search(txt))
        has_disc = bool(DISCOMFORT_RE.search(txt))
        has_co_viol = bool(CONCURRENT_VIOL_RE.search(r.get("other_articles_concurrent", "")))

        if m_qual:
            cat = "1_LLM_пропустила_фізичне_у_кваліфікації"
            evidence = re.sub(r"\s+", " ", txt[max(0, m_qual.start() - 40): min(len(txt), m_qual.end() + 60)])
        elif m_dir and has_co_viol:
            cat = "2_Фізичні_дії_кваліфіковано_окремо_ст125_126"
            evidence = re.sub(r"\s+", " ", txt[max(0, m_dir.start() - 60): min(len(txt), m_dir.end() + 100)])
        elif m_dir:
            cat = "3_Підтверджене_приховане_фізичне_насильство"
            evidence = re.sub(r"\s+", " ", txt[max(0, m_dir.start() - 60): min(len(txt), m_dir.end() + 100)])
        elif m_ind:
            cat = "4_Непрямі_агресивні_дії_без_прямих_ударів"
            evidence = re.sub(r"\s+", " ", txt[max(0, m_ind.start() - 60): min(len(txt), m_ind.end() + 100)])
        elif has_threat or has_disc:
            cat = "5_Помилка_LLM_лише_погроза_або_шаблон_фізичний_дискомфорт"
            m_t = THREAT_PHYS_RE.search(txt) or DISCOMFORT_RE.search(txt)
            evidence = re.sub(r"\s+", " ", txt[max(0, m_t.start() - 60): min(len(txt), m_t.end() + 100)]) if m_t else ""
        else:
            cat = "6_Інше_непідтверджено_regex"
            evidence = r.get("evidence_quote", "")[:180]

        cat_counts[cat] += 1
        rec = {
            "doc_id": did,
            "adjudication_date": r["adjudication_date"],
            "edrsr_url": f"https://reyestr.court.gov.ua/Review/{did}",
            "verified_category": cat,
            "violence_types_qualified": r["violence_types_qualified"],
            "bodily_injury_severity": r["bodily_injury_severity"],
            "other_articles_concurrent": r["other_articles_concurrent"],
            "evidence_snippet": evidence[:260],
        }
        out_rows.append(rec)
        if len(samples[cat]) < 3:
            samples[cat].append(rec)

    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    n = len(target)
    summary = {
        "total_analyzed": n,
        "breakdown": {k: {"count": v, "pct_of_1721": round(v / n * 100, 2), "pct_of_8239_full": round(v / 8239 * 100, 2)} for k, v in sorted(cat_counts.items())},
        "samples": dict(samples),
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== PROGRAMMATIC VERIFICATION OF ALL {n} VERDICTS ===")
    for k, info in summary["breakdown"].items():
        print(f"  {k:60s}: {info['count']:4d} ({info['pct_of_1721']:5.1f}% of 1721 | {info['pct_of_8239_full']:4.1f}% of 8239)")
    print("\n=== SAMPLES PER CATEGORY ===")
    for k in sorted(samples.keys()):
        print(f"\n--- {k} ---")
        for s in samples[k]:
            print(f"  [{s['doc_id']}] inj={s['bodily_injury_severity']} co={s['other_articles_concurrent']} | {s['evidence_snippet'][:200]}")


if __name__ == "__main__":
    main()
