"""
Повна автоматизована реплікація результатів дослідження судової практики
за ст. 126-1 КК України («Домашнє насильство», ЄДРСР, 2019–2026 рр.).

Запуск з кореня реплікаційного пакета:
    python scripts/reproduce_all.py

Що робить скрипт:
1. Читає недоторканий сирий файл LLM-екстракції `data/results_126_1_raw_8664.csv`.
2. Детерміновано відтворює пост-екстракційне очищення й дедуплікацію:
   - вилучає 2 сторонні вироки (`verdict_outcome == 'не_вирок'`),
   - дедуплікує 383 дублікати за `(cause_num, adjudication_date, court_name)`
     (залишаючи повний текст замість скороченої резолютивної частини за п. 15 ст. 615 КПК),
   - зберігає `data/results_126_1_clean_8279.csv` та `data/excluded_duplicates_and_noise.csv`.
3. Перераховує всі аналітичні таблиці в `results/tables/`:
   - `table1_by_year.csv`
   - `table2_by_region.csv`
   - `table3_punishments_by_year.csv`
   - `table4_military_ubd_comparison.csv`
   - `analytics_summary_126_1.json`
4. Генерує всі 5 наукових графіків (300 DPI) у `results/charts/`.
5. Виконує автоматичну перевірку контрольних показників статті (assert).
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "results" / "tables"
CHARTS_DIR = ROOT / "results" / "charts"

RAW_CSV = DATA_DIR / "results_126_1_raw_8664.csv"
CLEAN_CSV = DATA_DIR / "results_126_1_clean_8279.csv"
EXCLUDED_CSV = DATA_DIR / "excluded_duplicates_and_noise.csv"


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def split_semi(val: str) -> List[str]:
    return [x.strip() for x in (val or "").split(";") if x.strip()]


def num_stats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "min": None, "p25": None, "median": None, "mean": None, "p75": None, "max": None}
    sv = sorted(vals)
    n = len(sv)
    return {
        "n": n,
        "min": round(sv[0], 2),
        "p25": round(sv[int(n * 0.25)], 2),
        "median": round(statistics.median(sv), 2),
        "mean": round(statistics.mean(sv), 2),
        "p75": round(sv[int(n * 0.75)], 2),
        "max": round(sv[-1], 2),
    }


def pct(cnt: int, denom: int) -> float:
    return round(cnt / denom * 100, 2) if denom else 0.0


def reproduce() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_rows = list(csv.DictReader(RAW_CSV.open("r", encoding="utf-8-sig", newline="")))
    print(f"[1/4] Завантажено сирий масив LLM-екстракції: {len(raw_rows):,} записів.")

    # Step 1: deterministic filtering & deduplication
    excluded: List[Dict[str, Any]] = []
    candidates: List[Dict[str, str]] = []
    for r in raw_rows:
        if r.get("verdict_outcome") == "не_вирок":
            excluded.append({
                "doc_id": r["doc_id"],
                "cause_num": r["cause_num"],
                "adjudication_date": r["adjudication_date"],
                "court_name": r["court_name"],
                "reason": "unrelated_article_not_126_1",
                "summary": (r.get("short_summary") or "")[:160],
            })
            continue
        candidates.append(r)

    groups: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    no_key: List[Dict[str, str]] = []
    for r in candidates:
        if r.get("cause_num") and r.get("adjudication_date"):
            groups[(r["cause_num"], r["adjudication_date"], r["court_name"])].append(r)
        else:
            no_key.append(r)

    clean: List[Dict[str, str]] = list(no_key)
    for _key, grp in groups.items():
        if len(grp) == 1:
            clean.append(grp[0])
        else:
            grp_sorted = sorted(
                grp,
                key=lambda x: (
                    1 if x.get("doc_actual_type") == "вирок_повний" else 0,
                    int(x.get("char_len") or 0),
                    int(x["doc_id"]),
                ),
                reverse=True,
            )
            winner = grp_sorted[0]
            clean.append(winner)
            for loser in grp_sorted[1:]:
                excluded.append({
                    "doc_id": loser["doc_id"],
                    "cause_num": loser["cause_num"],
                    "adjudication_date": loser["adjudication_date"],
                    "court_name": loser["court_name"],
                    "reason": f"duplicate_of_{winner['doc_id']} ({loser.get('doc_actual_type')})",
                    "summary": (loser.get("short_summary") or "")[:120],
                })

    for r in clean:
        r["adj_year"] = r["adjudication_date"][:4] if r.get("adjudication_date") else r.get("ds_year", "")
    clean.sort(key=lambda r: (r["adjudication_date"], r["doc_id"]), reverse=True)

    write_csv(EXCLUDED_CSV, ["doc_id", "cause_num", "adjudication_date", "court_name", "reason", "summary"], excluded)
    write_csv(CLEAN_CSV, list(clean[0].keys()), clean)

    N = len(clean)
    guilty = [r for r in clean if r.get("is_guilty_126_1") == "True"]
    guilty_full = [r for r in guilty if r.get("doc_actual_type") == "вирок_повний"]
    N_g, N_gf = len(guilty), len(guilty_full)
    print(f"[2/4] Очищений корпус: N={N:,} (вилучено {len(excluded)}), обвинувальних={N_g:,}, повних={N_gf:,}.")

    # Step 2: compute tables
    years = sorted({r["adj_year"] for r in clean})
    by_year = []
    for yr in years:
        sub = [r for r in clean if r["adj_year"] == yr]
        sub_g = [r for r in sub if r["is_guilty_126_1"] == "True"]
        by_year.append({
            "year": yr,
            "total_verdicts": len(sub),
            "guilty_126_1": len(sub_g),
            "acquittals": sum(1 for r in sub if r["verdict_outcome"] == "виправдувальний"),
            "reclassified_no_126_1": sum(1 for r in sub if r["verdict_outcome"] == "перекваліфіковано_без_126_1"),
            "share_of_total_pct": pct(len(sub), N),
        })
    write_csv(TABLES_DIR / "table1_by_year.csv", list(by_year[0].keys()), by_year)

    reg_cnt = Counter(r["region_name"] or "(не вказано)" for r in clean)
    by_region = []
    for reg, cnt in reg_cnt.most_common():
        sub = [r for r in clean if (r["region_name"] or "(не вказано)") == reg]
        by_region.append({
            "region": reg,
            "total_verdicts": cnt,
            "share_pct": pct(cnt, N),
            "guilty_126_1": sum(1 for r in sub if r["is_guilty_126_1"] == "True"),
            "acquittals": sum(1 for r in sub if r["verdict_outcome"] == "виправдувальний"),
        })
    write_csv(TABLES_DIR / "table2_by_region.csv", list(by_region[0].keys()), by_region)

    pun_by_year = []
    mil_by_year_pct = []
    for yr in years:
        sub_g = [r for r in guilty if r["adj_year"] == yr]
        c_p = Counter(r["punishment_126_1_type"] for r in sub_g)
        c_91 = sum(1 for r in sub_g if r["restrictive_measures_91_1"].strip())
        c_real_pv = sum(1 for r in sub_g if r["final_punishment_type"] == "позбавлення_волі" and r["probation_release_75"] != "True")
        c_mil = sum(1 for r in sub_g if r["offender_military_or_ubd"] in {"діючий_військовослужбовець", "ветеран_УБД_мобілізований_раніше"})
        mil_by_year_pct.append(pct(c_mil, len(sub_g)))
        pun_by_year.append({
            "year": yr,
            "guilty_n": len(sub_g),
            "громадські_роботи": c_p["громадські_роботи"],
            "арешт": c_p["арешт"],
            "пробаційний_нагляд": c_p["пробаційний_нагляд"],
            "обмеження_волі": c_p["обмеження_волі"],
            "позбавлення_волі": c_p["позбавлення_волі"],
            "штраф_ст_69": c_p["штраф_ст_69"],
            "real_prison_final": c_real_pv,
            "st_91_1_applied": c_91,
            "st_91_1_pct": pct(c_91, len(sub_g)),
            "military_ubd_n": c_mil,
            "military_ubd_pct": pct(c_mil, len(sub_g)),
        })
    write_csv(TABLES_DIR / "table3_punishments_by_year.csv", list(pun_by_year[0].keys()), pun_by_year)

    # Military/UBD comparison table
    grp_defs = [
        ("Діючі військовослужбовці", [r for r in guilty if r["offender_military_or_ubd"] == "діючий_військовослужбовець"]),
        ("Ветерани / УБД / раніше мобілізовані", [r for r in guilty if r["offender_military_or_ubd"] == "ветеран_УБД_мобілізований_раніше"]),
        ("Цивільні", [r for r in guilty if r["offender_military_or_ubd"] == "ні"]),
    ]
    mil_rows = []
    for gname, g in grp_defs:
        ng = len(g)
        c_p = Counter(r["punishment_126_1_type"] for r in g)
        s75 = sum(1 for r in g if r["probation_release_75"] == "True")
        s75_pv = sum(1 for r in g if r["punishment_126_1_type"] == "позбавлення_волі" and r["probation_release_75"] == "True")
        s75_ov = sum(1 for r in g if r["punishment_126_1_type"] == "обмеження_волі" and r["probation_release_75"] == "True")
        real_pv = sum(1 for r in g if r["final_punishment_type"] == "позбавлення_волі" and r["probation_release_75"] != "True")
        st91 = sum(1 for r in g if r["restrictive_measures_91_1"].strip())
        ug = sum(1 for r in g if r["procedure_type"] == "угода_про_примирення")
        phys = sum(1 for r in g if r["physical_violence_in_facts"] == "True")
        mil_rows.append({
            "group": gname,
            "n": ng,
            "community_service_pct": pct(c_p["громадські_роботи"], ng),
            "probation_supervision_pct": pct(c_p["пробаційний_нагляд"], ng),
            "restriction_of_liberty_pct": pct(c_p["обмеження_волі"], ng),
            "imprisonment_126_1_pct": pct(c_p["позбавлення_волі"], ng),
            "arrest_pct": pct(c_p["арешт"], ng),
            "fine_69_pct": pct(c_p["штраф_ст_69"], ng),
            "probation_75_total_pct": pct(s75, ng),
            "probation_75_from_imprisonment_n": s75_pv,
            "probation_75_from_restriction_n": s75_ov,
            "real_prison_final_pct": pct(real_pv, ng),
            "st_91_1_pct": pct(st91, ng),
            "reconciliation_agreement_pct": pct(ug, ng),
            "physical_in_facts_pct": pct(phys, ng),
        })
    write_csv(TABLES_DIR / "table4_military_ubd_comparison.csv", list(mil_rows[0].keys()), mil_rows)

    # Core summary metrics & programmatic audits
    st91_total = sum(1 for r in guilty if r["restrictive_measures_91_1"].strip())
    mil_total = sum(1 for r in guilty if r["offender_military_or_ubd"] in {"діючий_військовослужбовець", "ветеран_УБД_мобілізований_раніше"})
    acq_total = sum(1 for r in clean if r["verdict_outcome"] == "виправдувальний")
    phys_fact_raw = sum(1 for r in guilty_full if r["physical_violence_in_facts"] == "True")
    phys_qual_raw = sum(1 for r in guilty_full if "фізичне" in split_semi(r["violence_types_qualified"]))
    phys_gap_raw = sum(1 for r in guilty_full if r["physical_violence_in_facts"] == "True" and "фізичне" not in split_semi(r["violence_types_qualified"]))

    # Load deterministic full-text programmatic audits
    phys_audit_path = DATA_DIR / "programmatic_audit_1721.csv"
    fp_phys_ids, missed_phys_ids, confirmed_gap_ids = set(), set(), set()
    with phys_audit_path.open("r", encoding="utf-8-sig") as f:
        for ar in csv.DictReader(f):
            did = str(ar["doc_id"]).strip()
            cat = ar["verified_category"]
            if cat == "5_Помилка_LLM_лише_погроза_або_шаблон_фізичний_дискомфорт":
                fp_phys_ids.add(did)
            elif cat == "1_LLM_пропустила_фізичне_у_кваліфікації":
                missed_phys_ids.add(did)
            elif cat == "3_Підтверджене_приховане_фізичне_насильство":
                confirmed_gap_ids.add(did)

    phys_fact_post = phys_fact_raw - len(fp_phys_ids)
    phys_qual_post = phys_qual_raw + len(missed_phys_ids)
    phys_gap_post = len(confirmed_gap_ids)

    minor_audit_path = DATA_DIR / "programmatic_audit_minor_victims.csv"
    confirmed_minor_n = 0
    fp_minor_n = 0
    with minor_audit_path.open("r", encoding="utf-8-sig") as f:
        for mr in csv.DictReader(f):
            c = mr["audit_category"]
            if c in {"confirmed_child_relation", "confirmed_minor_in_text_multi_or_other", "adult_rel_but_minor_text"}:
                confirmed_minor_n += 1
            elif c.startswith("false_positive"):
                fp_minor_n += 1

    # Same-period 2024-2026 Military / Veterans / Civilians comparison (Table 2 in article)
    mil_2426_rows = []
    for grp_lbl, grp_val in [
        ("Діючі військові (2024-2026)", "діючий_військовослужбовець"),
        ("Ветерани / УБД (2024-2026)", "ветеран_УБД_мобілізований_раніше"),
        ("Цивільні (2024-2026)", "ні"),
    ]:
        sub = [r for r in guilty_full if r["offender_military_or_ubd"] == grp_val and r["adj_year"] in {"2024", "2025", "2026"}]
        nc = [r for r in sub if r["cumulation_70_71_applied"] == "ні"]
        n_s = len(sub)
        n_nc = len(nc)
        mil_2426_rows.append({
            "group": grp_lbl,
            "n": n_s,
            "community_service_pct": round(sum(1 for r in sub if r["punishment_126_1_type"] == "громадські_роботи") / n_s * 100, 2),
            "probation_supervision_pct": round(sum(1 for r in sub if r["punishment_126_1_type"] == "пробаційний_нагляд") / n_s * 100, 2),
            "imprisonment_126_1_pct": round(sum(1 for r in sub if r["punishment_126_1_type"] == "позбавлення_волі") / n_s * 100, 2),
            "probation_75_total_pct": round(sum(1 for r in sub if r["probation_release_75"] == "True") / n_s * 100, 2),
            "real_prison_final_pct": round(sum(1 for r in sub if r["final_punishment_type"] == "позбавлення_волі" and r["probation_release_75"] != "True") / n_s * 100, 2),
            "real_prison_no_cumul_pct": round(sum(1 for r in nc if r["final_punishment_type"] == "позбавлення_волі" and r["probation_release_75"] != "True") / n_nc * 100, 2),
            "st_91_1_pct": round(sum(1 for r in sub if r["restrictive_measures_91_1"].strip()) / n_s * 100, 2),
            "reconciliation_pct": round(sum(1 for r in sub if r["procedure_type"] == "угода_про_примирення") / n_s * 100, 2),
            "phys_in_facts_post_pct": round(sum(1 for r in sub if r["physical_violence_in_facts"] == "True" and str(r["doc_id"]).strip() not in fp_phys_ids) / n_s * 100, 2),
        })
    write_csv(TABLES_DIR / "table4_military_ubd_2024_2026.csv", list(mil_2426_rows[0].keys()), mil_2426_rows)

    v_rel = Counter()
    v_vuln = Counter()
    p173_buckets = Counter()
    for r in guilty_full:
        for rel in (split_semi(r["victim_relations"]) or ["не_вказано"]):
            v_rel[rel] += 1
        for vl in split_semi(r["victim_vulnerability"]):
            v_vuln[vl] += 1
        if r.get("prior_173_2_count"):
            cnt = int(float(r["prior_173_2_count"]))
            p173_buckets[str(cnt) if cnt <= 4 else "5+"] += 1

    summary = {
        "replicated_at": datetime.now().isoformat(timespec="seconds"),
        "N_raw": len(raw_rows),
        "N_excluded": len(excluded),
        "N_clean_unique": N,
        "N_guilty_126_1": N_g,
        "N_guilty_full": N_gf,
        "acquittals": acq_total,
        "military_ubd_total": mil_total,
        "st_91_1_total": st91_total,
        "physical_in_facts_raw": phys_fact_raw,
        "physical_in_facts_post_audit": phys_fact_post,
        "physical_qualified_raw": phys_qual_raw,
        "physical_qualified_post_audit": phys_qual_post,
        "physical_gap_raw": phys_gap_raw,
        "physical_gap_confirmed_post_audit": phys_gap_post,
        "minor_victims_confirmed_post_audit": confirmed_minor_n,
        "minor_victims_fp_witness_confusion": fp_minor_n,
    }
    (TABLES_DIR / "analytics_summary_126_1.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[3/4] Таблиці збережено у results/tables/. Генерація 5 графіків...")

    # Step 3: generate all 5 charts (300 DPI)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8
    x = np.arange(len(years))

    # Fig 1
    guilty_n = [r["guilty_n"] for r in pun_by_year]
    st91_pct = [r["st_91_1_pct"] for r in pun_by_year]
    fig, ax1 = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    bars = ax1.bar(x, guilty_n, width=0.58, color="#2563EB", alpha=0.82, label="Обвинувальні вироки (ст. 126-1 КК)")
    for b, val in zip(bars, guilty_n):
        ax1.text(b.get_x() + b.get_width() / 2, val + 28, f"{val:,}".replace(",", " "), ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1E3A8A")
    ax1.set_ylabel("Кількість унікальних обвинувальних вироків", fontsize=10.5, color="#1E3A8A", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(years, fontsize=10)
    ax1.set_ylim(0, 1850)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax2 = ax1.twinx()
    l1 = ax2.plot(x, st91_pct, color="#DC2626", marker="o", linewidth=2.4, markersize=6.5, label="Застосування ст. 91-1 КК (%)")
    l2 = ax2.plot(x, mil_by_year_pct, color="#059669", marker="s", linewidth=2.2, linestyle="--", markersize=6, label="Частка військовослужбовців та УБД (%)")
    for xi, yv in zip(x, st91_pct):
        ax2.text(xi, yv + 2.6, f"{yv:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#B91C1C", fontweight="bold")
    for xi, yv in zip(x, mil_by_year_pct):
        ax2.text(xi, yv + (-4.2 if xi < 4 else 2.4), f"{yv:.1f}%", ha="center", va="bottom", fontsize=8.3, color="#047857", fontweight="bold")
    ax2.set_ylabel("Частка у структурі вироків (%)", fontsize=10.5, color="#334155", fontweight="bold")
    ax2.set_ylim(0, 82)
    lines = [bars] + l1 + l2
    ax1.legend(lines, [h.get_label() for h in lines], loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)
    ax1.set_title("Рис. 1. Динаміка обвинувальних вироків за ст. 126-1 КК України (2019–2026 рр.),\nпоширення обмежувальних заходів (ст. 91-1 КК) та частки військових / УБД", fontsize=11.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig1_yearly_dynamics_and_91_1.png", dpi=300)
    plt.close(fig)

    # Fig 2
    top15 = by_region[:15]
    reg_names = [r["region"].replace(" область", " обл.") for r in top15][::-1]
    reg_vals = [int(r["total_verdicts"]) for r in top15][::-1]
    reg_pcts = [float(r["share_pct"]) for r in top15][::-1]
    fig, ax = plt.subplots(figsize=(10.0, 5.8), dpi=300)
    bars = ax.barh(reg_names, reg_vals, color=["#1D4ED8" if i >= 10 else "#3B82F6" for i in range(len(reg_vals))], alpha=0.88, height=0.68)
    for b, val, pval in zip(bars, reg_vals, reg_pcts):
        ax.text(val + 10, b.get_y() + b.get_height() / 2, f"{val} ({pval:.1f}%)", va="center", ha="left", fontsize=9, color="#1E293B")
    ax.set_xlabel("Кількість унікальних вироків у ЄДРСР (2019–2026 рр.)", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 890)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.set_title("Рис. 2. Регіональний розподіл унікальних вироків за ст. 126-1 КК України (топ-15 регіонів, N = 8 279)", fontsize=11.2, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig2_regions_top15.png", dpi=300)
    plt.close(fig)

    # Fig 3 (with audited minor victims = 203)
    rel_map = {"мати": "Мати", "співмешканка": "Співмешканка", "дружина": "Дружина", "колишня_дружина": "Колишня дружина", "інший_родич": "Інший родич", "батько": "Батько", "сестра_брат": "Сестра / брат", "дочка": "Дочка", "син": "Син", "чоловік_або_колишній": "Чоловік / колишній"}
    rel_items = sorted([(rel_map[k], v_rel[k]) for k in rel_map if k in v_rel], key=lambda item: item[1])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.15], "wspace": 0.24})
    bars1 = ax1.barh([i[0] for i in rel_items], [i[1] for i in rel_items], color="#0284C7", alpha=0.88, height=0.68)
    for b, val in zip(bars1, [i[1] for i in rel_items]):
        ax1.text(val + 30, b.get_y() + b.get_height() / 2, f"{val:,} ({val/N_gf*100:.1f}%)".replace(",", " "), va="center", fontsize=8.5)
    ax1.set_xlim(0, 2900)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.set_title("А. Родинний зв'язок потерпілого щодо кривдника", fontsize=10.5, fontweight="bold")
    ch_pres = sum(1 for r in guilty_full if r["children_present_or_witnessed"] == "True")
    v_labels = ["Особи\nпохилого\nвіку", "Діти як\nочевидці*", "Малолітні /\nнеповнолітні\nпотерпілі**", "Особи з\nінвалідністю", "Вагітні /\nбезпорадний\nстан"]
    v_vals = [v_vuln["похилий_вік"], ch_pres, confirmed_minor_n, v_vuln["інвалідність"], v_vuln["вагітність"] + v_vuln["безпорадний_стан"]]
    bars2 = ax2.bar(v_labels, v_vals, color=["#DC2626", "#F59E0B", "#EA580C", "#7C3AED", "#64748B"], alpha=0.88, width=0.52)
    for b, val in zip(bars2, v_vals):
        ax2.text(b.get_x() + b.get_width() / 2, val + 28, f"{val:,}\n({val/N_gf*100:.1f}%)".replace(",", " "), ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax2.set_ylim(0, 1850)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.tick_params(axis="x", labelsize=8.4)
    ax2.set_title("Б. Вразливі групи та присутність дітей (після аудиту)", fontsize=10.3, fontweight="bold")
    fig.suptitle("Рис. 3. Профіль потерпілих у вироках за ст. 126-1 КК України (2019-2026 рр.)", fontsize=11.8, fontweight="bold", y=0.97)
    fig.text(0.5, 0.015, "*«Діти як очевидці» - вчинення насильства в присутності дітей. **«Малолітні/неповнолітні потерпілі» - підтверджені після аудиту (вилучено 700 випадків із дорослим потерпілим).", ha="center", fontsize=8.1, color="#64748B", style="italic")
    fig.subplots_adjust(left=0.14, right=0.98, top=0.87, bottom=0.19, wspace=0.25)
    fig.savefig(CHARTS_DIR / "fig3_victims_and_relations.png", dpi=300)
    plt.close(fig)

    # Fig 4 (post-audit physical violence: 3 581 / 2 339 / 1 132)
    psych_q = sum(1 for r in guilty_full if "психологічне" in split_semi(r["violence_types_qualified"]))
    econ_q = sum(1 for r in guilty_full if "економічне" in split_semi(r["violence_types_qualified"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=300)
    cats = ["Психологічне\n(кваліфікація)", "Фізичне\n(у фабулі\nфактично)", "Фізичне\n(у кваліфікації\nсуду)", "Економічне\n(кваліфікація)", "Сексуальне\n(кваліфікація)"]
    vals = [psych_q, phys_fact_post, phys_qual_post, econ_q, 0]
    bars = ax1.bar(cats, vals, color=["#2563EB", "#DC2626", "#F97316", "#8B5CF6", "#94A3B8"], alpha=0.88, width=0.58)
    for b, val in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, val + 130, f"{val:,}\n({val/N_gf*100:.1f}%)".replace(",", " "), ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax1.set_ylim(0, 9600)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.set_title("А. Види насильства: кваліфікація vs фабула (після аудиту)", fontsize=10.3, fontweight="bold")
    ax1.annotate(f"Підтверджений розрив:\n{phys_gap_post:,} вироки ({phys_gap_post/N_gf*100:.1f}%)\nбез кваліф. «фізичне»".replace(",", " ").replace(".", ","),
                 xy=(2.24, phys_qual_post), xytext=(2.15, 5600),
                 arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.3), fontsize=8.4, color="#B91C1C", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#FCA5A5"))
    b_keys = ["1", "2", "3", "4", "5+"]
    b_vals = [p173_buckets[k] for k in b_keys]
    tot_b = sum(b_vals)
    bars2 = ax2.bar(b_keys, b_vals, color="#0D9488", alpha=0.88, width=0.55)
    for b, val in zip(bars2, b_vals):
        ax2.text(b.get_x() + b.get_width() / 2, val + 55, f"{val:,}\n({val/tot_b*100:.1f}%)".replace(",", " "), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 3850)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.set_title("Б. Попередні адмінпостанови ст. 173-2 КУпАП", fontsize=10.5, fontweight="bold")
    fig.suptitle("Рис. 4. Характер дій і доведення систематичності у вироках за ст. 126-1 КК України", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(CHARTS_DIR / "fig4_violence_types_and_gap.png", dpi=300)
    plt.close(fig)

    # Fig 5 (Panel B: same-period 2024-2026 comparison)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.7), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.25]})
    p_types = [("громадські_роботи", "Громадські роботи", "#3B82F6"), ("пробаційний_нагляд", "Пробаційний нагляд", "#10B981"), ("обмеження_волі", "Обмеження волі", "#F59E0B"), ("позбавлення_волі", "Позбавлення волі", "#EF4444"), ("арешт", "Арешт (до 2024)", "#6366F1"), ("штраф_ст_69", "Штраф (ст. 69)", "#94A3B8")]
    bottom = np.zeros(len(years))
    for key, label, col in p_types:
        shares = np.array([r[key] / r["guilty_n"] * 100 for r in pun_by_year])
        ax1.bar(x, shares, bottom=bottom, width=0.62, label=label, color=col, alpha=0.9)
        bottom += shares
    ax1.set_xticks(x)
    ax1.set_xticklabels(years, fontsize=9.5)
    ax1.set_ylim(0, 105)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.3)
    ax1.set_title("А. Трансформація покарань за ст. 126-1 КК (2019-2026)", fontsize=10.3, fontweight="bold")
    metrics_lbl = ["Громадські\nроботи", "Пробаційний\nнагляд", "Позбавлення\nволі\n(ст. 126-1)", "Позбавлення\nволі\n(реальне)", "Звільнення\nза ст. 75 КК", "Заходи\nза ст. 91-1 КК"]
    keys_m = ["community_service_pct", "probation_supervision_pct", "imprisonment_126_1_pct", "real_prison_final_pct", "probation_75_total_pct", "st_91_1_pct"]
    xm = np.arange(len(metrics_lbl))
    w = 0.25
    ax2.bar(xm - w, [mil_2426_rows[0][k] for k in keys_m], width=w, color="#047857", label=f"Діючі військові (n={mil_2426_rows[0]['n']})")
    ax2.bar(xm, [mil_2426_rows[1][k] for k in keys_m], width=w, color="#0EA5E9", label=f"Ветерани / УБД (n={mil_2426_rows[1]['n']})")
    ax2.bar(xm + w, [mil_2426_rows[2][k] for k in keys_m], width=w, color="#64748B", label=f"Цивільні (n={mil_2426_rows[2]['n']:,})".replace(",", " "))
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics_lbl, fontsize=8.2)
    ax2.set_ylabel("Частка у групі, 2024-2026 рр. (%)", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 68)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8.4)
    ax2.set_title("Б. Покарання: військові / УБД vs цивільні (2024-2026 рр.)", fontsize=10.3, fontweight="bold")
    fig.suptitle("Рис. 5. Еволюція системи покарань за ст. 126-1 КК України та специфіка військових/УБД", fontsize=11.8, fontweight="bold", y=0.96)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.25, wspace=0.18)
    fig.savefig(CHARTS_DIR / "fig5_punishment_evolution_and_military.png", dpi=300)
    plt.close(fig)

    # Step 3b: Self-contained logistic regression models (OR & 95% CI) directly from CSV
    import math

    def fit_logit(X_arr, y_arr, names):
        Xd = np.column_stack([np.ones(len(y_arr)), X_arr])
        k = Xd.shape[1]
        beta = np.zeros(k, dtype=float)
        for _ in range(50):
            z = np.clip(Xd @ beta, -30, 30)
            p = 1.0 / (1.0 + np.exp(-z))
            W = np.clip(p * (1.0 - p), 1e-9, None)
            step = np.linalg.solve(Xd.T @ (Xd * W[:, None]) + 1e-8 * np.eye(k), Xd.T @ (y_arr - p))
            beta += step
            if np.max(np.abs(step)) < 1e-8:
                break
        z = np.clip(Xd @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        W = np.clip(p * (1.0 - p), 1e-9, None)
        se = np.sqrt(np.diag(np.linalg.inv(Xd.T @ (Xd * W[:, None]))))
        out = {}
        for idx, nm in enumerate(["intercept"] + names):
            b, s = float(beta[idx]), float(se[idx])
            out[nm] = {
                "OR": round(math.exp(max(-20, min(20, b))), 2),
                "CI95_low": round(math.exp(max(-20, min(20, b - 1.96 * s))), 2),
                "CI95_high": round(math.exp(max(-20, min(20, b + 1.96 * s))), 2),
            }
        return out

    def is_real_imp(r):
        return r["final_punishment_type"] == "позбавлення_волі" and r["probation_release_75"] != "True"

    def has_sep(r):
        return any(tok in r["restrictive_measures_91_1"] for tok in ("п1_", "п3_", "п4_"))

    def is_phys_post(r):
        return r["physical_violence_in_facts"] == "True" and str(r["doc_id"]).strip() not in fp_phys_ids

    # Mothers vs Partners models (real imprisonment OR=1.75, separation measures OR=0.64)
    p_toks = ("співмешканка", "дружина", "колишня_дружина", "чоловік", "колишній_чоловік")
    mothers = [r for r in guilty_full if "мати" in r["victim_relations"] and not any(t in r["victim_relations"] for t in p_toks)]
    partners = [r for r in guilty_full if any(t in r["victim_relations"] for t in p_toks) and "мати" not in r["victim_relations"]]
    mp_all = mothers + partners
    mp_yrs = sorted(set(r["adj_year"] for r in mp_all))
    X_mp = np.array([
        [
            1.0 if "мати" in r["victim_relations"] else 0.0,
            1.0 if r["prior_conviction_status"] == "судимий" else 0.0,
            1.0 if r["cumulation_70_71_applied"] != "ні" else 0.0,
        ] + [1.0 if r["adj_year"] == y else 0.0 for y in mp_yrs[1:]]
        for r in mp_all
    ])
    logit_mp_imp = fit_logit(X_mp, np.array([1.0 if is_real_imp(r) else 0.0 for r in mp_all]), ["mother", "prior", "cum"] + mp_yrs[1:])["mother"]
    logit_mp_sep = fit_logit(X_mp, np.array([1.0 if has_sep(r) else 0.0 for r in mp_all]), ["mother", "prior", "cum"] + mp_yrs[1:])["mother"]

    # Active military vs Civilians 2024-2026 models (Art 91-1 main + sensitivity + concurrency real imprisonment)
    mc = [r for r in guilty_full if r["offender_military_or_ubd"] in {"діючий_військовослужбовець", "ні"} and r["adj_year"] in {"2024", "2025", "2026"}]

    def run_mil_91(sub):
        X = np.array([
            [
                1.0 if r["offender_military_or_ubd"] == "діючий_військовослужбовець" else 0.0,
                1.0 if r["adj_year"] == "2025" else 0.0,
                1.0 if r["adj_year"] == "2026" else 0.0,
                1.0 if r["prior_conviction_status"] == "судимий" else 0.0,
                1.0 if r["cumulation_70_71_applied"] != "ні" else 0.0,
                1.0 if is_phys_post(r) else 0.0,
            ]
            for r in sub
        ])
        y = np.array([1.0 if r["restrictive_measures_91_1"].strip() else 0.0 for r in sub])
        return fit_logit(X, y, ["mil", "y25", "y26", "prior", "cum", "phys"])["mil"]

    logit_mil_91 = run_mil_91(mc)
    logit_mil_91_no56 = run_mil_91([r for r in mc if not (r["offender_military_or_ubd"] == "діючий_військовослужбовець" and r["offender_employment"] == "не_працює")])
    logit_mil_91_noncust = run_mil_91([r for r in mc if not (r["final_punishment_type"] in {"позбавлення_волі", "обмеження_волі"} and r["probation_release_75"] != "True")])

    mc_cum = [r for r in mc if r["cumulation_70_71_applied"] != "ні"]
    X_cum = np.array([
        [
            1.0 if r["offender_military_or_ubd"] == "діючий_військовослужбовець" else 0.0,
            1.0 if r["adj_year"] == "2025" else 0.0,
            1.0 if r["adj_year"] == "2026" else 0.0,
            1.0 if r["prior_conviction_status"] == "судимий" else 0.0,
            1.0 if r["cumulation_70_71_applied"] == "ст_71_сукупність_вироків" else 0.0,
        ]
        for r in mc_cum
    ])
    logit_mil_cum_imp = fit_logit(X_cum, np.array([1.0 if is_real_imp(r) else 0.0 for r in mc_cum]), ["mil", "y25", "y26", "prior", "st71"])["mil"]

    models_out = {
        "mothers_real_imprisonment": logit_mp_imp,
        "mothers_separation_measures": logit_mp_sep,
        "military_art91_2024_2026": logit_mil_91,
        "military_art91_excl_56_unemployed": logit_mil_91_no56,
        "military_art91_non_custodial": logit_mil_91_noncust,
        "military_concurrency_real_imprisonment": logit_mil_cum_imp,
    }
    (TABLES_DIR / "logistic_models_summary.json").write_text(
        json.dumps(models_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Step 4: strict assertions verifying exact match with published manuscript
    assert N == 8279, f"Expected N=8279, got {N}"
    assert N_g == 8243, f"Expected guilty=8243, got {N_g}"
    assert acq_total == 17, f"Expected acquittals=17, got {acq_total}"
    assert mil_total == 612, f"Expected military+UBD=612, got {mil_total}"
    assert st91_total == 2539, f"Expected st91-1=2539, got {st91_total}"
    assert phys_fact_post == 3581, f"Expected post-audit phys_fact=3581, got {phys_fact_post}"
    assert phys_qual_post == 2339, f"Expected post-audit phys_qual=2339, got {phys_qual_post}"
    assert phys_gap_post == 1132, f"Expected post-audit phys_gap=1132, got {phys_gap_post}"
    assert confirmed_minor_n == 203, f"Expected confirmed minor victims=203, got {confirmed_minor_n}"
    assert abs(logit_mp_imp["OR"] - 1.75) <= 0.015, f"Expected mother imp OR~1.75, got {logit_mp_imp}"
    assert abs(logit_mp_sep["OR"] - 0.64) <= 0.015, f"Expected mother sep OR~0.64, got {logit_mp_sep}"
    assert abs(logit_mil_91["OR"] - 0.54) <= 0.015, f"Expected mil 91-1 OR~0.54, got {logit_mil_91}"
    assert abs(logit_mil_91_no56["OR"] - 0.48) <= 0.015, f"Expected mil 91-1 no56 OR~0.48, got {logit_mil_91_no56}"
    assert abs(logit_mil_91_noncust["OR"] - 0.47) <= 0.015, f"Expected mil 91-1 noncust OR~0.47, got {logit_mil_91_noncust}"
    assert abs(logit_mil_cum_imp["OR"] - 1.98) <= 0.015, f"Expected mil cum imp OR~1.98, got {logit_mil_cum_imp}"
    print("[4/4] РЕПЛІКАЦІЯ ПРОЙШЛА УСПІШНО! Усі контрольні показники статті (включно з аудитом, 2024-2026 та логістичними моделями OR) підтверджено на 100%.")


if __name__ == "__main__":
    reproduce()
