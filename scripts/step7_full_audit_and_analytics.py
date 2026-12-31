"""
Step 7: Full deterministic audits & analytical models for Art. 126-1 CCU study.
Verifies and computes:
1. Minor victims audit (separating real minor victims from child witnesses).
2. Military 56 'unemployed' audit & Art. 58 CCU ('службове обмеження') full-text scan.
3. Table 2: Military / Veterans / Civilians (2024-2026 & year-weighted + no-cumulation split).
4. Mothers vs Partners profile, sentencing, separation measures, and logistic regressions (OR, 95% CI).
5. Military vs Civilians logistic regression for Art. 91-1 (OR, 95% CI) & Veterans profile.
6. Bodily injury trend (2019-2026) and forensic expertise / concurrent Art. 125/126 trend.
Outputs structured JSON summary + audit CSVs for 100% reproducibility.
"""
import csv
import json
import math
import os
import re
from collections import Counter

import numpy as np

BASE = r"D:\Projects_Antigravity\court_analytics\domestic_violence_126_1"
CSV_PATH = os.path.join(BASE, r"analytics\schema_a_report\dataset_126_1_clean_unique.csv")
AUDIT_PHYS_PATH = os.path.join(BASE, r"analytics\schema_a_report\programmatic_audit_1721.csv")
TEXT_DIRS = [
    os.path.join(BASE, r"texts\verdicts"),
    os.path.join(BASE, r"texts\postanovy"),
    os.path.join(BASE, r"texts\other"),
]
OUT_DIR = os.path.join(BASE, r"analytics\schema_a_report")


def load_text(doc_id: str) -> str:
    for d in TEXT_DIRS:
        p = os.path.join(d, f"{doc_id}.txt")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
    return ""


def fit_logit(X: np.ndarray, y: np.ndarray, names: list[str]) -> dict:
    """Fit binary logistic regression via IRLS (Newton-Raphson) and compute OR & 95% Wald CI."""
    n = len(y)
    Xd = np.column_stack([np.ones(n), X])
    k = Xd.shape[1]
    beta = np.zeros(k, dtype=float)
    converged = False
    for _ in range(50):
        z = np.clip(Xd @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        W = np.clip(p * (1.0 - p), 1e-9, None)
        H = Xd.T @ (Xd * W[:, None])
        g = Xd.T @ (y - p)
        step = np.linalg.solve(H + 1e-8 * np.eye(k), g)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            converged = True
            break
    z = np.clip(Xd @ beta, -30, 30)
    p = 1.0 / (1.0 + np.exp(-z))
    W = np.clip(p * (1.0 - p), 1e-9, None)
    H = Xd.T @ (Xd * W[:, None])
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))

    out = {"n": int(n), "events": int(np.sum(y)), "converged": converged, "terms": {}}
    for i, nm in enumerate(["intercept"] + names):
        b, s = float(beta[i]), float(se[i])
        out["terms"][nm] = {
            "beta": round(b, 4),
            "se": round(s, 4),
            "OR": round(math.exp(max(-20, min(20, b))), 3),
            "CI95_low": round(math.exp(max(-20, min(20, b - 1.96 * s))), 3),
            "CI95_high": round(math.exp(max(-20, min(20, b + 1.96 * s))), 3),
        }
    return out


def main():
    # Load physical audit FPs and missed qualified
    fp_phys = set()
    missed_phys = set()
    with open(AUDIT_PHYS_PATH, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            did = str(r["doc_id"]).strip()
            cat = r["verified_category"]
            if cat == "5_Помилка_LLM_лише_погроза_або_шаблон_фізичний_дискомфорт":
                fp_phys.add(did)
            elif cat == "1_LLM_пропустила_фізичне_у_кваліфікації":
                missed_phys.add(did)

    # Load full guilty verdicts (N = 8,239)
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    guilty = [r for r in all_rows if r["verdict_outcome"] == "обвинувальний"]
    full = [r for r in guilty if r["doc_actual_type"] == "вирок_повний"]
    assert len(full) == 8239, f"Expected 8239 full guilty verdicts, got {len(full)}"
    print(f"Guilty total={len(guilty)}, Full analyzed={len(full)}")

    # Helper functions
    def is_true(v): return str(v).strip().lower() == "true"
    def has_91_1(r): return r["restrictive_measures_91_1"].strip() != ""
    def has_sep_91_1(r):
        s = r["restrictive_measures_91_1"]
        return any(k in s for k in ("п1_", "п3_", "п4_"))
    def is_real_imp(r):
        return r["final_punishment_type"] == "позбавлення_волі" and not is_true(r["probation_release_75"])
    def is_phys_post(r):
        return is_true(r["physical_violence_in_facts"]) and str(r["doc_id"]).strip() not in fp_phys

    results = {"n_full": len(full)}

    # =========================================================================
    # 1. MINOR VICTIMS AUDIT (full-text + relation check)
    # =========================================================================
    minor_tagged = [r for r in full if "малолітня_неповнолітня_дитина" in r["victim_vulnerability"]]
    adult_only_rels = {"співмешканка", "дружина", "колишня_дружина", "мати", "батько", "чоловік", "колишній_чоловік"}
    child_rel_tokens = ("дочка", "син", "дитина", "пасинок", "падчерка", "онук")

    re_minor_victim_txt = re.compile(
        r"(?:потерпіл\w{1,3}\s+(?:малолітн|неповнолітн)\w+|"
        r"(?:малолітн|неповнолітн)\w+\s+потерпіл\w{1,3}|"
        r"щодо\s+(?:своєї|свого|її|його)?\s*(?:малолітн|неповнолітн)\w+\s+(?:доньк|дочк|син|дитин|діт|онук|пасинк|падчерк)|"
        r"відносно\s+(?:своєї|свого|її|його)?\s*(?:малолітн|неповнолітн)\w+\s+(?:доньк|дочк|син|дитин|діт|онук|пасинк|падчерк)|"
        r"насильств\w*\s+(?:щодо|відносно|над)\s+(?:малолітн|неповнолітн)\w+)",
        re.IGNORECASE,
    )
    re_witness_txt = re.compile(
        r"(?:у\s+присутності|в\s+присутності|на\s+очах|при\s+)(?:своїх\s+|їхніх\s+|спільних\s+)?(?:малолітн|неповнолітн|діт)",
        re.IGNORECASE,
    )

    minor_audit_rows = []
    minor_cats = Counter()
    for r in minor_tagged:
        did = r["doc_id"]
        vc = r["victims_count"]
        rels = [x.strip() for x in r["victim_relations"].split(";") if x.strip()]
        has_child_rel = any(any(t in rel for t in child_rel_tokens) for rel in rels)
        all_adult_rel = len(rels) > 0 and all(rel in adult_only_rels for rel in rels)

        if has_child_rel:
            cat = "confirmed_child_relation"
        elif vc == "1" and all_adult_rel:
            # Double-check text just in case
            txt = load_text(did)
            if re_minor_victim_txt.search(txt) and not re_witness_txt.search(txt):
                cat = "adult_rel_but_minor_text"
            else:
                cat = "false_positive_single_adult_victim"
        else:
            # Multiple victims or other_relative / sibling -> check text
            txt = load_text(did)
            if re_minor_victim_txt.search(txt):
                cat = "confirmed_minor_in_text_multi_or_other"
            elif re_witness_txt.search(txt) and all_adult_rel:
                cat = "false_positive_multi_adult_witness_only"
            else:
                cat = "ambiguous_other_rel_or_multi"
        minor_cats[cat] += 1
        minor_audit_rows.append({
            "doc_id": did,
            "victims_count": vc,
            "victim_relations": r["victim_relations"],
            "children_present_or_witnessed": r["children_present_or_witnessed"],
            "audit_category": cat,
        })

    minor_audit_csv = os.path.join(OUT_DIR, "programmatic_audit_minor_victims.csv")
    with open(minor_audit_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(minor_audit_rows[0].keys()))
        w.writeheader()
        w.writerows(minor_audit_rows)

    confirmed_minors = minor_cats["confirmed_child_relation"] + minor_cats["confirmed_minor_in_text_multi_or_other"] + minor_cats["adult_rel_but_minor_text"]
    fp_minors = minor_cats["false_positive_single_adult_victim"] + minor_cats["false_positive_multi_adult_witness_only"]
    results["minor_victims_audit"] = {
        "raw_llm_tagged": len(minor_tagged),
        "categories": dict(minor_cats),
        "confirmed_minor_victims": confirmed_minors,
        "confirmed_pct": round(confirmed_minors / len(full) * 100, 2),
        "false_positives_witness_confusion": fp_minors,
        "ambiguous": minor_cats["ambiguous_other_rel_or_multi"],
    }

    # =========================================================================
    # 2. ART. 58 CCU ('службове обмеження') & 56 UNEMPLOYED MILITARY AUDIT
    # =========================================================================
    re_art58_op = re.compile(r"службов\w+\s+обмеженн\w+|ст\.?\s*58\s*кк", re.IGNORECASE)
    art58_hits = []
    mil_unemp_audit = Counter()

    for r in full:
        did = r["doc_id"]
        is_mil = r["offender_military_or_ubd"] == "діючий_військовослужбовець"
        if is_mil or "службове обмеження" in r["short_summary"].lower():
            txt = load_text(did)
            # Check operative part (after 'ухвалив' or last 40% of text)
            low = txt.lower()
            idx = low.rfind("ухвалив")
            if idx == -1:
                idx = low.rfind("у х в а л и в")
            op = txt[idx:] if idx != -1 else txt[int(len(txt)*0.6):]
            if re_art58_op.search(op):
                art58_hits.append({"doc_id": did, "coded_type": r["punishment_126_1_type"], "mil_status": r["offender_military_or_ubd"]})

            if is_mil and r["offender_employment"] == "не_працює":
                if re.search(r"військовослужбов\w+|військов\w+\s+частин\w+|проходить\s+військову\s+службу|мобілізован", txt, re.I):
                    if re.search(r"не\s+працююч|офіційно\s+не\s+працює|не\s+працює", txt, re.I):
                        mil_unemp_audit["text_says_both_unemployed_and_military"] += 1
                    else:
                        mil_unemp_audit["llm_error_active_military_not_unemployed"] += 1
                else:
                    mil_unemp_audit["no_active_service_marker"] += 1

    results["art_58_audit"] = {
        "operative_part_hits": len(art58_hits),
        "coded_as": dict(Counter(x["coded_type"] for x in art58_hits)),
        "sample_ids": [x["doc_id"] for x in art58_hits[:10]],
    }
    results["military_56_unemployed_audit"] = dict(mil_unemp_audit)

    # =========================================================================
    # 3. TABLE 2: 2024-2026, YEAR-WEIGHTED CIVILIANS, AND NO-CUMULATION SPLIT
    # =========================================================================
    def group_metrics(sub):
        n = len(sub)
        if n == 0:
            return {}
        return {
            "n": n,
            "community_service": round(sum(1 for r in sub if r["punishment_126_1_type"] == "громадські_роботи") / n * 100, 2),
            "probation_supervision": round(sum(1 for r in sub if r["punishment_126_1_type"] == "пробаційний_нагляд") / n * 100, 2),
            "imprisonment_126_1": round(sum(1 for r in sub if r["punishment_126_1_type"] == "позбавлення_волі") / n * 100, 2),
            "real_imprisonment_final": round(sum(1 for r in sub if is_real_imp(r)) / n * 100, 2),
            "art_75": round(sum(1 for r in sub if is_true(r["probation_release_75"])) / n * 100, 2),
            "art_91_1": round(sum(1 for r in sub if has_91_1(r)) / n * 100, 2),
            "reconciliation_agreement": round(sum(1 for r in sub if r["procedure_type"] == "угода_про_примирення") / n * 100, 2),
            "phys_in_facts_post": round(sum(1 for r in sub if is_phys_post(r)) / n * 100, 2),
            "cumulation_70_71": round(sum(1 for r in sub if r["cumulation_70_71_applied"] != "ні") / n * 100, 2),
        }

    mil_all = [r for r in full if r["offender_military_or_ubd"] == "діючий_військовослужбовець"]
    vet_all = [r for r in full if r["offender_military_or_ubd"] == "ветеран_УБД_мобілізований_раніше"]
    civ_all = [r for r in full if r["offender_military_or_ubd"] == "ні"]

    mil_2426 = [r for r in mil_all if r["adj_year"] in ("2024", "2025", "2026")]
    vet_2426 = [r for r in vet_all if r["adj_year"] in ("2024", "2025", "2026")]
    civ_2426 = [r for r in civ_all if r["adj_year"] in ("2024", "2025", "2026")]

    # Year-weighted civilians (weighted to active military year distribution across 2019-2026)
    mil_yr_counts = Counter(r["adj_year"] for r in mil_all)
    mil_n = len(mil_all)
    civ_by_yr = {y: [r for r in civ_all if r["adj_year"] == y] for y in mil_yr_counts}
    weighted_civ = {}
    metric_keys = list(group_metrics(mil_all).keys())
    metric_keys.remove("n")
    for k in metric_keys:
        val = 0.0
        for y, cnt in mil_yr_counts.items():
            w = cnt / mil_n
            val += w * group_metrics(civ_by_yr[y])[k]
        weighted_civ[k] = round(val, 2)

    # No-cumulation 2024-2026
    mil_2426_nc = [r for r in mil_2426 if r["cumulation_70_71_applied"] == "ні"]
    vet_2426_nc = [r for r in vet_2426 if r["cumulation_70_71_applied"] == "ні"]
    civ_2426_nc = [r for r in civ_2426 if r["cumulation_70_71_applied"] == "ні"]

    # Veterans disability in 2025-2026 & mother victim
    vet_2526 = [r for r in vet_all if r["adj_year"] in ("2025", "2026")]
    civ_2526 = [r for r in civ_all if r["adj_year"] in ("2025", "2026")]
    vet_dis_2526 = sum(1 for r in vet_2526 if r["offender_disability_or_mental"] == "інвалідність") / len(vet_2526) * 100
    civ_dis_2526 = sum(1 for r in civ_2526 if r["offender_disability_or_mental"] == "інвалідність") / len(civ_2526) * 100
    vet_mother = sum(1 for r in vet_all if "мати" in r["victim_relations"]) / len(vet_all) * 100
    civ_mother = sum(1 for r in civ_all if "мати" in r["victim_relations"]) / len(civ_all) * 100

    # Yearly shares of active military vs veterans (2023 vs 2026)
    yr_mil_share = {}
    for y in ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"):
        sub = [r for r in full if r["adj_year"] == y]
        m_c = sum(1 for r in sub if r["offender_military_or_ubd"] == "діючий_військовослужбовець")
        v_c = sum(1 for r in sub if r["offender_military_or_ubd"] == "ветеран_УБД_мобілізований_раніше")
        yr_mil_share[y] = {"n": len(sub), "active_mil_pct": round(m_c/len(sub)*100, 2), "vet_pct": round(v_c/len(sub)*100, 2)}

    # Logistic regression: Active military vs Civilians -> Art 91-1 (controlling for year dummies, prior conv, cumulation, phys_post)
    mc_sub = [r for r in full if r["offender_military_or_ubd"] in ("діючий_військовослужбовець", "ні") and r["adj_year"] in ("2024", "2025", "2026")]
    X_m = np.array([
        [
            1.0 if r["offender_military_or_ubd"] == "діючий_військовослужбовець" else 0.0,
            1.0 if r["adj_year"] == "2025" else 0.0,
            1.0 if r["adj_year"] == "2026" else 0.0,
            1.0 if r["prior_conviction_status"] == "судимий" else 0.0,
            1.0 if r["cumulation_70_71_applied"] != "ні" else 0.0,
            1.0 if is_phys_post(r) else 0.0,
        ]
        for r in mc_sub
    ])
    y_m91 = np.array([1.0 if has_91_1(r) else 0.0 for r in mc_sub])
    logit_mil_91 = fit_logit(X_m, y_m91, ["active_military", "yr2025", "yr2026", "prior_conv", "cumulation", "phys_post"])

    results["table2_recalculated"] = {
        "all_years_active_mil": group_metrics(mil_all),
        "all_years_veterans": group_metrics(vet_all),
        "all_years_civilians": group_metrics(civ_all),
        "year_weighted_civilians": weighted_civ,
        "2024_2026_active_mil": group_metrics(mil_2426),
        "2024_2026_veterans": group_metrics(vet_2426),
        "2024_2026_civilians": group_metrics(civ_2426),
        "2024_2026_no_cumul_active_mil": group_metrics(mil_2426_nc),
        "2024_2026_no_cumul_veterans": group_metrics(vet_2426_nc),
        "2024_2026_no_cumul_civilians": group_metrics(civ_2426_nc),
        "veterans_profile": {
            "disability_2526_vet_pct": round(vet_dis_2526, 2),
            "disability_2526_civ_pct": round(civ_dis_2526, 2),
            "mother_victim_vet_pct": round(vet_mother, 2),
            "mother_victim_civ_pct": round(civ_mother, 2),
        },
        "yearly_mil_vet_shares": yr_mil_share,
        "logit_mil_art91_2024_2026": logit_mil_91["terms"]["active_military"],
    }

    # =========================================================================
    # 4. MOTHERS vs PARTNERS ANALYTICS + LOGISTIC REGRESSIONS
    # =========================================================================
    partner_tokens = ("співмешканка", "дружина", "колишня_дружина", "чоловік", "колишній_чоловік")
    def is_mother_case(r): return "мати" in r["victim_relations"] and not any(t in r["victim_relations"] for t in partner_tokens)
    def is_partner_case(r): return any(t in r["victim_relations"] for t in partner_tokens) and "мати" not in r["victim_relations"]

    mothers = [r for r in full if is_mother_case(r)]
    partners = [r for r in full if is_partner_case(r)]

    def mp_profile(sub):
        n = len(sub)
        known_mar = [r for r in sub if r["offender_marital_status"] not in ("не_вказано", "")]
        known_emp = [r for r in sub if r["offender_employment"] not in ("не_вказано", "")]
        known_coh = [r for r in sub if r["cohabitation_status"] not in ("не_вказано", "")]
        known_pos = [r for r in sub if r["victim_position_in_court"] not in ("не_вказано", "")]
        return {
            "n": n,
            "unmarried_pct_all": round(sum(1 for r in sub if r["offender_marital_status"] == "неодружений") / n * 100, 1),
            "unmarried_pct_known": round(sum(1 for r in known_mar if r["offender_marital_status"] == "неодружений") / len(known_mar) * 100, 1),
            "unemployed_pct_all": round(sum(1 for r in sub if r["offender_employment"] == "не_працює") / n * 100, 1),
            "unemployed_pct_known": round(sum(1 for r in known_emp if r["offender_employment"] == "не_працює") / len(known_emp) * 100, 1),
            "prior_conv_pct": round(sum(1 for r in sub if r["prior_conviction_status"] == "судимий") / n * 100, 1),
            "narcologist_pct": round(sum(1 for r in sub if r["narcologist_registry"] == "перебуває") / n * 100, 1),
            "cohabitation_pct_known": round(sum(1 for r in known_coh if "спільн" in r["cohabitation_status"]) / len(known_coh) * 100, 1),
            "reconciled_or_lenient_pct_known": round(sum(1 for r in known_pos if r["victim_position_in_court"] == "примирилась_або_просила_не_карати_суворо") / len(known_pos) * 100, 1),
            "real_imp_pct": round(sum(1 for r in sub if is_real_imp(r)) / n * 100, 1),
        }

    # Elderly mothers leniency
    eld_m = [r for r in mothers if "похилий_вік" in r["victim_vulnerability"] and r["victim_position_in_court"] not in ("не_вказано", "")]
    eld_m_lenient = round(sum(1 for r in eld_m if r["victim_position_in_court"] == "примирилась_або_просила_не_карати_суворо") / len(eld_m) * 100, 1)

    # 2025-2026 cohabiting mothers without real prison/restriction -> separation measures (p1/p3/p4)
    m_2526_coh_free = [
        r for r in mothers
        if r["adj_year"] in ("2025", "2026")
        and "спільн" in r["cohabitation_status"]
        and not (r["final_punishment_type"] in ("позбавлення_волі", "обмеження_волі") and not is_true(r["probation_release_75"]))
    ]
    m_no_sep = sum(1 for r in m_2526_coh_free if not has_sep_91_1(r))

    # Logistic regressions: Mothers vs Partners on Real Imprisonment & Separation Measures
    mp_all = mothers + partners
    yrs = sorted(set(r["adj_year"] for r in mp_all))
    X_mp = np.array([
        [
            1.0 if is_mother_case(r) else 0.0,
            1.0 if r["prior_conviction_status"] == "судимий" else 0.0,
            1.0 if r["cumulation_70_71_applied"] != "ні" else 0.0,
        ] + [1.0 if r["adj_year"] == y else 0.0 for y in yrs[1:]]
        for r in mp_all
    ])
    y_mp_imp = np.array([1.0 if is_real_imp(r) else 0.0 for r in mp_all])
    y_mp_sep = np.array([1.0 if has_sep_91_1(r) else 0.0 for r in mp_all])
    logit_mp_imp = fit_logit(X_mp, y_mp_imp, ["mother", "prior_conv", "cumulation"] + [f"yr_{y}" for y in yrs[1:]])
    logit_mp_sep = fit_logit(X_mp, y_mp_sep, ["mother", "prior_conv", "cumulation"] + [f"yr_{y}" for y in yrs[1:]])

    results["mothers_vs_partners"] = {
        "mothers_profile": mp_profile(mothers),
        "partners_profile": mp_profile(partners),
        "elderly_mothers_lenient_pct_known": eld_m_lenient,
        "2025_2026_cohab_non_custodial_mothers_n": len(m_2526_coh_free),
        "2025_2026_no_separation_measure_n": m_no_sep,
        "2025_2026_no_separation_measure_pct": round(m_no_sep / len(m_2526_coh_free) * 100, 1),
        "logit_real_imprisonment_mother": logit_mp_imp["terms"]["mother"],
        "logit_separation_measures_mother": logit_mp_sep["terms"]["mother"],
    }

    # =========================================================================
    # 5. BODILY INJURIES & EXPERTISE TREND (2019-2026)
    # =========================================================================
    inj_trend = {}
    for y in sorted(set(r["adj_year"] for r in full)):
        sub = [r for r in full if r["adj_year"] == y]
        inj = sum(1 for r in sub if r["bodily_injury_severity"] in ("легкі_тілесні", "середньої_тяжкості_або_тяжкі"))
        sme = sum(1 for r in sub if "судово_медична" in r["victim_expertise_conducted"])
        conc125 = sum(1 for r in sub if re.search(r"125|126(?!-1)|122", r["other_articles_concurrent"]))
        inj_trend[y] = {
            "n": len(sub),
            "injuries_pct": round(inj / len(sub) * 100, 1),
            "sme_pct": round(sme / len(sub) * 100, 1),
            "conc_125_126_pct": round(conc125 / len(sub) * 100, 1),
        }
    results["bodily_injury_trend"] = inj_trend

    out_json = os.path.join(OUT_DIR, "step7_full_audit_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
