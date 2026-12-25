"""
Крок 1: Дослідження загальної бази ЄДРСР (`edrsr.duckdb`, усі роки 2006–2026)
за статтею 126-1 КК України (Домашнє насильство, category_code = '12591')
та побудова відтворюваного корпусу судових рішень.

Що робить скрипт:
1. Витягує 100% дедуплікованих метаданих рішень за кодом категорії `12591` ("Домашнє насильство"),
   включно з відновленням `doc_url` із попередніх зрізів бази, якщо в останньому зрізі поле порожнє.
2. Відокремлює кримінальне судочинство (`justice_kind = '2'`) від можливих некримінальних аномалій реєстру.
3. Генерує повні статистичні зрізи (за роками, формами рішень, інстанціями, регіонами, судами).
4. Завантажує повні тексти (UTF-8 `.txt`, із підтримкою resume) для:
   - усіх доступних вироків (`texts/verdicts/`),
   - усіх доступних постанов (`texts/postanovy/`),
   - усіх інших рідкісних форм (`texts/other/` — Рішення, Судовий наказ, Окрема думка),
   - опційно: стратифікованої вибірки ухвал (`texts/ukhvaly_sample/`) або всіх ухвал (`texts/ukhvaly/`).
5. Формує готові індекси/черги (`queues/`) для подальшого аналізу та LLM-екстракції.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import requests

DOWNLOADER_ROOT = Path(r"D:\Projects_Antigravity\court_analytics\edrsr_downloader")
sys.path.insert(0, str(DOWNLOADER_ROOT))
from app.config import USER_AGENT  # noqa: E402
from app.text_extractor import extract_text_from_bytes  # noqa: E402

DB_PATH = DOWNLOADER_ROOT / "data" / "edrsr.duckdb"
PROJECT_DIR = Path(r"D:\Projects_Antigravity\court_analytics\domestic_violence_126_1")

META_DIR = PROJECT_DIR / "metadata"
ANALYTICS_DIR = PROJECT_DIR / "analytics"
TEXTS_VERDICTS_DIR = PROJECT_DIR / "texts" / "verdicts"
TEXTS_POSTANOVY_DIR = PROJECT_DIR / "texts" / "postanovy"
TEXTS_OTHER_DIR = PROJECT_DIR / "texts" / "other"
TEXTS_UKHVALY_SAMPLE_DIR = PROJECT_DIR / "texts" / "ukhvaly_sample"
TEXTS_UKHVALY_ALL_DIR = PROJECT_DIR / "texts" / "ukhvaly"
LOGS_DIR = PROJECT_DIR / "logs"
QUEUES_DIR = PROJECT_DIR / "queues"

TARGET_CODES: Dict[str, Tuple[str, str, str]] = {
    "12591": ("ст. 126-1", "Домашнє насильство", "current"),
}

DECISION_COLS = [
    "doc_id", "cause_num", "adjudication_date", "receipt_date", "ds_year",
    "justice_kind", "justice_name", "judgment_code", "judgment_name",
    "court_code", "court_name", "instance_code", "instance_name",
    "region_code", "region_name", "category_code", "category_name",
    "article", "article_title", "judge", "doc_url", "url_recovered_from_earlier_slice",
]


def setup_directories() -> None:
    for d in [
        META_DIR, ANALYTICS_DIR, TEXTS_VERDICTS_DIR, TEXTS_POSTANOVY_DIR,
        TEXTS_OTHER_DIR, TEXTS_UKHVALY_SAMPLE_DIR, LOGS_DIR, QUEUES_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def export_metadata_and_stats() -> Tuple[
    List[Dict[str, str]],
    List[Dict[str, str]],
    List[Dict[str, str]],
    List[Dict[str, str]],
    Dict[str, Any],
]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("PRAGMA disable_progress_bar;")

    con.execute("CREATE TEMP TABLE target_cats (category_code VARCHAR, article VARCHAR, article_title VARCHAR, vocab VARCHAR)")
    con.executemany(
        "INSERT INTO target_cats VALUES (?, ?, ?, ?)",
        [(code, art, title, vocab) for code, (art, title, vocab) in TARGET_CODES.items()],
    )

    map_rows = con.execute("""
        SELECT tc.article, tc.article_title, tc.category_code, cc.name AS db_category_name, tc.vocab
        FROM target_cats tc
        LEFT JOIN cause_categories cc ON tc.category_code = cc.category_code
        ORDER BY tc.article, CAST(tc.category_code AS INTEGER)
    """).fetchall()
    write_csv(
        META_DIR / "category_mapping.csv",
        ["article", "article_title", "category_code", "db_category_name", "vocab"],
        [dict(zip(["article", "article_title", "category_code", "db_category_name", "vocab"], r)) for r in map_rows],
    )

    sql = """
        WITH matched AS (
            SELECT
                d.doc_id,
                d.cause_num,
                CAST(d.adjudication_date AS VARCHAR) AS adjudication_date,
                CAST(d.receipt_date AS VARCHAR) AS receipt_date,
                dm.year AS ds_year,
                CAST(d.dataset_id AS INTEGER) AS ds_id_int,
                d.justice_kind,
                jk.name AS justice_name,
                d.judgment_code,
                jf.name AS judgment_name,
                d.court_code,
                c.name AS court_name,
                c.instance_code,
                i.name AS instance_name,
                c.region_code,
                r.name AS region_name,
                d.category_code,
                cc.name AS category_name,
                tc.article,
                tc.article_title,
                d.judge,
                coalesce(trim(d.doc_url), '') AS doc_url
            FROM documents d
            JOIN datasets_meta dm ON d.dataset_id = dm.dataset_id
            JOIN target_cats tc ON d.category_code = tc.category_code
            LEFT JOIN cause_categories cc ON d.category_code = cc.category_code
            LEFT JOIN justice_kinds jk ON d.justice_kind = jk.justice_kind
            LEFT JOIN courts c ON d.court_code = c.court_code
            LEFT JOIN instances i ON c.instance_code = i.instance_code
            LEFT JOIN regions r ON c.region_code = r.region_code
            LEFT JOIN judgment_forms jf ON d.judgment_code = jf.judgment_code
        ),
        url_best AS (
            SELECT
                doc_id,
                ARG_MAX(doc_url, ds_year * 100000 + ds_id_int) FILTER (WHERE doc_url != '') AS best_url
            FROM matched
            GROUP BY doc_id
        ),
        ranked AS (
            SELECT
                m.*,
                coalesce(ub.best_url, '') AS best_url,
                ROW_NUMBER() OVER (PARTITION BY m.doc_id ORDER BY m.ds_year DESC, m.ds_id_int DESC) AS rn
            FROM matched m
            LEFT JOIN url_best ub ON m.doc_id = ub.doc_id
        )
        SELECT
            doc_id, cause_num, adjudication_date, receipt_date, ds_year,
            justice_kind, justice_name, judgment_code, judgment_name,
            court_code, court_name, instance_code, instance_name,
            region_code, region_name, category_code, category_name,
            article, article_title, judge,
            CASE WHEN doc_url != '' THEN doc_url ELSE best_url END AS final_url,
            CASE WHEN doc_url = '' AND best_url != '' THEN 1 ELSE 0 END AS url_recovered_from_earlier_slice
        FROM ranked
        WHERE rn = 1
        ORDER BY ds_year DESC, adjudication_date DESC, doc_id DESC
    """
    rows_raw = con.execute(sql).fetchall()
    db_years = con.execute("SELECT MIN(year), MAX(year), COUNT(*), SUM(row_count) FROM datasets_meta").fetchone()
    con.close()

    all_dedup = [dict(zip(DECISION_COLS, ["" if v is None else str(v) for v in r])) for r in rows_raw]
    crim_rows = [r for r in all_dedup if r["justice_kind"] == "2"]
    non_crim_rows = [r for r in all_dedup if r["justice_kind"] != "2"]

    verdicts_all = [r for r in crim_rows if r["judgment_code"] == "1"]
    verdicts_url = [r for r in verdicts_all if r["doc_url"]]
    postanovy_all = [r for r in crim_rows if r["judgment_code"] == "2"]
    postanovy_url = [r for r in postanovy_all if r["doc_url"]]
    ukhvaly_all = [r for r in crim_rows if r["judgment_code"] == "5"]
    ukhvaly_url = [r for r in ukhvaly_all if r["doc_url"]]
    other_all = [r for r in crim_rows if r["judgment_code"] not in {"1", "2", "5"}]
    other_url = [r for r in other_all if r["doc_url"]]

    write_csv(META_DIR / "all_decisions_126_1_criminal_all_years.csv", DECISION_COLS, crim_rows)
    write_csv(META_DIR / "non_criminal_anomalies.csv", DECISION_COLS, non_crim_rows)
    write_csv(META_DIR / "verdicts_126_1_all_meta.csv", DECISION_COLS, verdicts_all)
    write_csv(META_DIR / "verdicts_126_1_with_url.csv", DECISION_COLS, verdicts_url)
    write_csv(META_DIR / "postanovy_126_1_all_meta.csv", DECISION_COLS, postanovy_all)
    write_csv(META_DIR / "postanovy_126_1_with_url.csv", DECISION_COLS, postanovy_url)
    write_csv(META_DIR / "ukhvaly_126_1_all_meta.csv", DECISION_COLS, ukhvaly_all)
    write_csv(META_DIR / "ukhvaly_126_1_with_url.csv", DECISION_COLS, ukhvaly_url)
    write_csv(META_DIR / "other_forms_126_1_all_meta.csv", DECISION_COLS, other_all)

    # 1. By year
    years_all = sorted({int(r["ds_year"]) for r in crim_rows if r["ds_year"].isdigit()})
    by_year_rows = []
    for yr in years_all:
        sub = [r for r in crim_rows if r["ds_year"] == str(yr)]
        v_sub = [r for r in sub if r["judgment_code"] == "1"]
        p_sub = [r for r in sub if r["judgment_code"] == "2"]
        u_sub = [r for r in sub if r["judgment_code"] == "5"]
        o_sub = [r for r in sub if r["judgment_code"] not in {"1", "2", "5"}]
        by_year_rows.append({
            "year": yr,
            "total_decisions": len(sub),
            "unique_cases": len({r["cause_num"] for r in sub if r["cause_num"]}),
            "with_url": sum(1 for r in sub if r["doc_url"]),
            "verdicts_total": len(v_sub),
            "verdicts_with_url": sum(1 for r in v_sub if r["doc_url"]),
            "postanovy_total": len(p_sub),
            "postanovy_with_url": sum(1 for r in p_sub if r["doc_url"]),
            "ukhvaly_total": len(u_sub),
            "ukhvaly_with_url": sum(1 for r in u_sub if r["doc_url"]),
            "other_forms_total": len(o_sub),
        })
    write_csv(ANALYTICS_DIR / "stats_by_year.csv", list(by_year_rows[0].keys()), by_year_rows)

    # 2. By judgment form
    jf_counter = Counter((r["judgment_code"], r["judgment_name"]) for r in crim_rows)
    jf_rows = []
    for (jc, jn), cnt in jf_counter.most_common():
        sub = [r for r in crim_rows if r["judgment_code"] == jc]
        jf_rows.append({
            "judgment_code": jc,
            "judgment_name": jn,
            "total_decisions": cnt,
            "with_url": sum(1 for r in sub if r["doc_url"]),
            "share_pct": round(cnt / len(crim_rows) * 100, 2) if crim_rows else 0.0,
        })
    write_csv(ANALYTICS_DIR / "stats_by_judgment_form.csv", list(jf_rows[0].keys()), jf_rows)

    # 3. By instance
    inst_counter = Counter((r["instance_code"], r["instance_name"]) for r in crim_rows)
    inst_rows = []
    for (ic, iname), cnt in inst_counter.most_common():
        sub = [r for r in crim_rows if r["instance_code"] == ic]
        inst_rows.append({
            "instance_code": ic,
            "instance_name": iname,
            "total_decisions": cnt,
            "verdicts_total": sum(1 for r in sub if r["judgment_code"] == "1"),
            "postanovy_total": sum(1 for r in sub if r["judgment_code"] == "2"),
            "ukhvaly_total": sum(1 for r in sub if r["judgment_code"] == "5"),
            "other_forms_total": sum(1 for r in sub if r["judgment_code"] not in {"1", "2", "5"}),
        })
    write_csv(ANALYTICS_DIR / "stats_by_instance.csv", list(inst_rows[0].keys()), inst_rows)

    # 4. By region
    reg_counter = Counter(r["region_name"] or "(не вказано)" for r in crim_rows)
    reg_rows = []
    for reg, cnt in reg_counter.most_common():
        sub = [r for r in crim_rows if (r["region_name"] or "(не вказано)") == reg]
        reg_rows.append({
            "region_name": reg,
            "total_decisions": cnt,
            "unique_cases": len({r["cause_num"] for r in sub if r["cause_num"]}),
            "verdicts_total": sum(1 for r in sub if r["judgment_code"] == "1"),
            "verdicts_with_url": sum(1 for r in sub if r["judgment_code"] == "1" and r["doc_url"]),
            "postanovy_total": sum(1 for r in sub if r["judgment_code"] == "2"),
            "ukhvaly_total": sum(1 for r in sub if r["judgment_code"] == "5"),
        })
    write_csv(ANALYTICS_DIR / "stats_by_region.csv", list(reg_rows[0].keys()), reg_rows)

    # 5. Top courts
    court_counter = Counter((r["court_code"], r["court_name"], r["region_name"]) for r in crim_rows)
    court_rows = []
    for (ccode, cname, rname), cnt in court_counter.most_common(50):
        sub = [r for r in crim_rows if r["court_code"] == ccode]
        court_rows.append({
            "court_code": ccode,
            "court_name": cname,
            "region_name": rname,
            "total_decisions": cnt,
            "verdicts_total": sum(1 for r in sub if r["judgment_code"] == "1"),
            "postanovy_total": sum(1 for r in sub if r["judgment_code"] == "2"),
            "ukhvaly_total": sum(1 for r in sub if r["judgment_code"] == "5"),
        })
    write_csv(ANALYTICS_DIR / "stats_top_courts.csv", list(court_rows[0].keys()), court_rows)

    summary: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "database_span": {
            "min_year": db_years[0],
            "max_year": db_years[1],
            "datasets_count": db_years[2],
            "total_raw_rows_in_db": db_years[3],
        },
        "criminal_corpus": {
            "total_decisions": len(crim_rows),
            "unique_cases": len({r["cause_num"] for r in crim_rows if r["cause_num"]}),
            "with_url": sum(1 for r in crim_rows if r["doc_url"]),
            "url_recovered_from_earlier_slice": sum(1 for r in crim_rows if r["url_recovered_from_earlier_slice"] == "1"),
            "verdicts_total": len(verdicts_all),
            "verdicts_with_url": len(verdicts_url),
            "postanovy_total": len(postanovy_all),
            "postanovy_with_url": len(postanovy_url),
            "ukhvaly_total": len(ukhvaly_all),
            "ukhvaly_with_url": len(ukhvaly_url),
            "other_forms_total": len(other_all),
            "other_forms_with_url": len(other_url),
        },
        "non_criminal_anomalies": len(non_crim_rows),
        "by_year": by_year_rows,
        "by_judgment_form": jf_rows,
        "by_instance": inst_rows,
    }
    return verdicts_url, postanovy_url, other_url, ukhvaly_url, summary


class TextDownloader:
    def __init__(self, out_dir: Path, log_path: Path, workers: int = 20, timeout_sec: int = 25, max_retries: int = 3):
        self.out_dir = out_dir
        self.log_path = log_path
        self.workers = workers
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._tl = threading.local()

    def _session(self) -> requests.Session:
        s = getattr(self._tl, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"User-Agent": USER_AGENT})
            adapter = requests.adapters.HTTPAdapter(pool_connections=self.workers, pool_maxsize=self.workers * 2)
            s.mount("http://", adapter)
            s.mount("https://", adapter)
            self._tl.session = s
        return s

    def _process_one(self, row: Dict[str, str]) -> Tuple[str, str, str, str, str]:
        doc_id = row["doc_id"].strip()
        jname = row["judgment_name"].strip()
        url = row["doc_url"].strip()
        out_path = self.out_dir / f"{doc_id}.txt"

        if out_path.exists() and out_path.stat().st_size > 0:
            return doc_id, jname, "already_present", str(out_path), ""

        if not url:
            return doc_id, jname, "no_url", "", "empty url"

        sess = self._session()
        raw_bytes = None
        ctype = ""
        err = ""
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = sess.get(url, timeout=self.timeout_sec, allow_redirects=True)
                if resp.ok:
                    raw_bytes = resp.content
                    ctype = resp.headers.get("Content-Type", "")
                    break
                err = f"HTTP {resp.status_code}"
                if resp.status_code == 404:
                    break
            except Exception as e:
                err = str(e)
            time.sleep(min(2 ** (attempt - 1), 6) * 0.4)

        if raw_bytes is None:
            return doc_id, jname, "http_error", "", err

        try:
            text, _ext = extract_text_from_bytes(raw_bytes, url=url, content_type=ctype)
        except Exception as e:
            return doc_id, jname, "parse_error", "", str(e)

        if not text or not text.strip():
            return doc_id, jname, "empty_text", "", "empty after extract"

        out_path.write_text(text, encoding="utf-8")
        return doc_id, jname, "downloaded_ok", str(out_path), ""

    def run(self, rows: List[Dict[str, str]], progress_every: int = 500) -> Dict[str, Any]:
        status_counts = Counter()
        ready_total = 0
        errors: List[Dict[str, str]] = []
        done = 0
        total = len(rows)
        t_start = time.time()

        self.out_dir.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", encoding="utf-8-sig", newline="") as lf:
            w = csv.writer(lf)
            w.writerow(["timestamp", "doc_id", "judgment_name", "status", "path", "error"])
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futs = [pool.submit(self._process_one, r) for r in rows]
                for fut in as_completed(futs):
                    doc_id, jname, status, fpath, err = fut.result()
                    done += 1
                    status_counts[status] += 1
                    if status in {"already_present", "downloaded_ok"}:
                        ready_total += 1
                    else:
                        errors.append({"doc_id": doc_id, "judgment_name": jname, "status": status, "error": err})
                    w.writerow([datetime.now().isoformat(timespec="seconds"), doc_id, jname, status, fpath, err])
                    if progress_every and done % progress_every == 0:
                        elapsed = time.time() - t_start
                        rate = done / elapsed if elapsed > 0 else 0
                        print(f"   ... {done}/{total} ({rate:.1f} docs/s) | ok={ready_total} err={len(errors)}", flush=True)

        return {
            "requested": total,
            "status_counts": dict(status_counts),
            "ready_texts_total": ready_total,
            "error_count": len(errors),
            "elapsed_sec": round(time.time() - t_start, 2),
            "errors_sample": errors[:15],
        }


def build_queue(rows: List[Dict[str, str]], texts_dir: Path, out_csv: Path, segment: str) -> List[Dict[str, str]]:
    queue_cols = [
        "doc_id", "cause_num", "adjudication_date", "ds_year", "article", "article_title",
        "judgment_code", "judgment_name", "court_name", "region_name", "instance_code",
        "instance_name", "segment", "txt_path", "char_len",
    ]
    queue_rows = []
    for r in rows:
        txt_path = texts_dir / f"{r['doc_id']}.txt"
        if txt_path.exists() and txt_path.stat().st_size > 0:
            char_len = len(txt_path.read_text(encoding="utf-8", errors="ignore"))
            queue_rows.append({
                "doc_id": r["doc_id"],
                "cause_num": r["cause_num"],
                "adjudication_date": r["adjudication_date"],
                "ds_year": r["ds_year"],
                "article": r["article"],
                "article_title": r["article_title"],
                "judgment_code": r["judgment_code"],
                "judgment_name": r["judgment_name"],
                "court_name": r["court_name"],
                "region_name": r["region_name"],
                "instance_code": r["instance_code"],
                "instance_name": r["instance_name"],
                "segment": segment,
                "txt_path": str(txt_path),
                "char_len": str(char_len),
            })
    write_csv(out_csv, queue_cols, queue_rows)
    return queue_rows


def select_stratified_ukhvaly(ukhvaly_url: List[Dict[str, str]], n: int = 60, seed: int = 42) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    # Focus on 2024-2026 across all 3 instances
    recent = [r for r in ukhvaly_url if r["ds_year"] in {"2026", "2025", "2024"}]
    by_inst: Dict[str, List[Dict[str, str]]] = {"3": [], "2": [], "1": []}
    for r in recent:
        ic = r["instance_code"]
        if ic in by_inst:
            by_inst[ic].append(r)
    chosen: List[Dict[str, str]] = []
    quotas = {"3": int(n * 0.5), "2": int(n * 0.3), "1": n - int(n * 0.5) - int(n * 0.3)}
    for ic, q in quotas.items():
        pool = by_inst[ic]
        rng.shuffle(pool)
        chosen.extend(pool[:q])
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true", help="Only export metadata and statistics")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument(
        "--segments",
        nargs="+",
        default=["verdicts", "postanovy", "other", "ukhvaly_sample"],
        choices=["verdicts", "postanovy", "other", "ukhvaly_sample", "ukhvaly_all"],
    )
    parser.add_argument("--sample-ukhvaly", type=int, default=60)
    args = parser.parse_args()

    t0 = time.time()
    setup_directories()
    print("[1/3] Exporting deduplicated metadata & macro statistics from edrsr.duckdb...", flush=True)
    verdicts_url, postanovy_url, other_url, ukhvaly_url, summary = export_metadata_and_stats()
    cc = summary["criminal_corpus"]
    print(
        f"Done metadata: {cc['total_decisions']:,} criminal decisions "
        f"({cc['unique_cases']:,} unique cases, {cc['with_url']:,} with URL; "
        f"URL recovered from earlier slice: {cc['url_recovered_from_earlier_slice']}).",
        flush=True,
    )
    print(
        f"Verdicts: {cc['verdicts_total']:,} ({cc['verdicts_with_url']:,} with URL) | "
        f"Postanovy: {cc['postanovy_total']:,} ({cc['postanovy_with_url']:,} with URL) | "
        f"Ukhvaly: {cc['ukhvaly_total']:,} ({cc['ukhvaly_with_url']:,} with URL) | "
        f"Other: {cc['other_forms_total']:,} ({cc['other_forms_with_url']:,} with URL).",
        flush=True,
    )

    if not args.skip_download:
        segs = set(args.segments)
        queues_summary: Dict[str, int] = {}
        all_final: List[Dict[str, str]] = []

        if "verdicts" in segs:
            print(f"[2a] Downloading {len(verdicts_url):,} verdicts -> {TEXTS_VERDICTS_DIR} ...", flush=True)
            dl_v = TextDownloader(TEXTS_VERDICTS_DIR, LOGS_DIR / "download_verdicts.csv", workers=args.workers).run(verdicts_url)
            print("Verdicts download:", json.dumps(dl_v, ensure_ascii=False), flush=True)
            summary["download_verdicts"] = dl_v
            qv = build_queue(verdicts_url, TEXTS_VERDICTS_DIR, QUEUES_DIR / "corpus_verdicts_ready.csv", "verdict")
            queues_summary["verdicts_ready"] = len(qv)
            all_final.extend(qv)

        if "postanovy" in segs:
            print(f"[2b] Downloading {len(postanovy_url):,} postanovy -> {TEXTS_POSTANOVY_DIR} ...", flush=True)
            dl_p = TextDownloader(TEXTS_POSTANOVY_DIR, LOGS_DIR / "download_postanovy.csv", workers=args.workers).run(postanovy_url)
            print("Postanovy download:", json.dumps(dl_p, ensure_ascii=False), flush=True)
            summary["download_postanovy"] = dl_p
            qp = build_queue(postanovy_url, TEXTS_POSTANOVY_DIR, QUEUES_DIR / "corpus_postanovy_ready.csv", "postanova")
            queues_summary["postanovy_ready"] = len(qp)
            all_final.extend(qp)

        if "other" in segs:
            print(f"[2c] Downloading {len(other_url):,} other forms -> {TEXTS_OTHER_DIR} ...", flush=True)
            dl_o = TextDownloader(TEXTS_OTHER_DIR, LOGS_DIR / "download_other.csv", workers=args.workers).run(other_url, progress_every=0)
            print("Other forms download:", json.dumps(dl_o, ensure_ascii=False), flush=True)
            summary["download_other"] = dl_o
            qo = build_queue(other_url, TEXTS_OTHER_DIR, QUEUES_DIR / "corpus_other_ready.csv", "other")
            queues_summary["other_ready"] = len(qo)

        if "ukhvaly_sample" in segs:
            sample_u = select_stratified_ukhvaly(ukhvaly_url, n=args.sample_ukhvaly)
            print(f"[2d] Downloading {len(sample_u)} stratified ukhvaly sample -> {TEXTS_UKHVALY_SAMPLE_DIR} ...", flush=True)
            dl_us = TextDownloader(TEXTS_UKHVALY_SAMPLE_DIR, LOGS_DIR / "download_ukhvaly_sample.csv", workers=args.workers).run(sample_u, progress_every=0)
            print("Ukhvaly sample download:", json.dumps(dl_us, ensure_ascii=False), flush=True)
            summary["download_ukhvaly_sample"] = dl_us
            qus = build_queue(sample_u, TEXTS_UKHVALY_SAMPLE_DIR, QUEUES_DIR / "corpus_ukhvaly_sample_ready.csv", "ukhvala_sample")
            queues_summary["ukhvaly_sample_ready"] = len(qus)

        if "ukhvaly_all" in segs:
            print(f"[2e] Downloading ALL {len(ukhvaly_url):,} ukhvaly -> {TEXTS_UKHVALY_ALL_DIR} ...", flush=True)
            dl_ua = TextDownloader(TEXTS_UKHVALY_ALL_DIR, LOGS_DIR / "download_ukhvaly_all.csv", workers=args.workers).run(ukhvaly_url)
            print("Ukhvaly all download:", json.dumps(dl_ua, ensure_ascii=False), flush=True)
            summary["download_ukhvaly_all"] = dl_ua
            qua = build_queue(ukhvaly_url, TEXTS_UKHVALY_ALL_DIR, QUEUES_DIR / "corpus_ukhvaly_all_ready.csv", "ukhvala")
            queues_summary["ukhvaly_all_ready"] = len(qua)

        if all_final:
            write_csv(
                QUEUES_DIR / "corpus_final_decisions_ready.csv",
                list(all_final[0].keys()),
                all_final,
            )
            queues_summary["final_decisions_ready"] = len(all_final)

        summary["ready_queues"] = queues_summary

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    (META_DIR / "corpus_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Finished in {summary['elapsed_sec']}s. Summary -> {META_DIR / 'corpus_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
