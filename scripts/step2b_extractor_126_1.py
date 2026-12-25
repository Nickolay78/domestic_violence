"""
Крок 2б: Екстрактор Схеми А для корпусу вироків за ст. 126-1 КК України (8 664 вироки).
Підтримує:
- PySide6 GUI (за замовчуванням при запуску без аргументів або через run_extractor_126_1.bat),
- Standard API (швидкий пілот на 10–100 вироків із паралелізмом),
- Gemini Batch API (-50% вартості) з авторозбиттям на чанки по 1 500 вироків і повним resume,
- Автоматичний експорт у CSV (UTF-8-SIG) та Excel (.xlsx) із метаданими ЄДРСР.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import openpyxl
from google import genai
from google.genai import types

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from schema_126_1_a import (  # noqa: E402
    AVAILABLE_MODELS,
    BATCH_RESPONSE_SCHEMA,
    SYSTEM_PROMPT,
    DomesticViolence126Extract,
    estimate_cost_usd,
    prepare_excerpt,
)

QUEUE_CSV = PROJECT_DIR / "queues" / "verdicts_clean_for_llm.csv"
OUT_DIR = PROJECT_DIR / "llm_results"
RESULTS_JSONL = OUT_DIR / "results_126_1_schema_a.jsonl"
RESULTS_CSV = OUT_DIR / "results_126_1_schema_a.csv"
RESULTS_XLSX = OUT_DIR / "results_126_1_schema_a.xlsx"
BATCH_STATE_FILE = OUT_DIR / "batch_state.json"
BATCH_REQ_FILE = OUT_DIR / "batch_requests.jsonl"
BATCH_RAW_FILE = OUT_DIR / "batch_raw_results.jsonl"

DEFAULT_CHUNK_SIZE = 1200
MAX_CHARS = 24_000


def load_queue() -> List[Dict[str, str]]:
    with QUEUE_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_done_ids() -> set:
    done: set = set()
    if not RESULTS_JSONL.is_file():
        return done
    with RESULTS_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                did = str(obj.get("doc_id") or "").strip()
                if did:
                    done.add(did)
            except Exception:
                continue
    return done


def build_gen_config(model: str) -> types.GenerateContentConfig:
    kwargs: Dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "response_mime_type": "application/json",
        "response_schema": DomesticViolence126Extract,
        "temperature": 0.0,
    }
    if "2.5" in model:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**kwargs)


def build_user_prompt(row: Dict[str, str], excerpt: str) -> str:
    return (
        f"ID рішення: {row['doc_id']} | Справа: {row.get('cause_num', '')} | "
        f"Дата: {row.get('adjudication_date', '')} | Інстанція: {row.get('instance_name', '')} | "
        f"Суд: {row.get('court_name', '')}\n\n"
        f"Текст вироку:\n{excerpt}"
    )


def test_api(api_key: str, model: str) -> Tuple[DomesticViolence126Extract, int, int]:
    client = genai.Client(api_key=api_key.strip())
    sample = (
        "ВИРОК ІМЕНЕМ УКРАЇНИ. 14.12.2026. Обвинувачений ОСОБА_1, непрацюючий, одружений, "
        "раніше не судимий, двічі притягувався за ст. 173-2 КУпАП. Систематично ображав дружину "
        "нецензурною лайкою у стані алкогольного сп'яніння, вдарив по обличчю без тілесних ушкоджень. "
        "Справу розглянуто за ч. 3 ст. 349 КПК, потерпіла примирилася. "
        "Визнати винним за ст. 126-1 КК України, призначити 2 роки пробаційного нагляду "
        "з пробаційною програмою та застосувати п. 5 ч. 1 ст. 91-1 КК — програму для кривдників на 3 місяці."
    )
    resp = client.models.generate_content(
        model=model,
        contents=f"ID рішення: TEST\nТекст вироку:\n{sample}",
        config=build_gen_config(model),
    )
    parsed = DomesticViolence126Extract.model_validate_json(resp.text)
    usage = getattr(resp, "usage_metadata", None)
    return (
        parsed,
        int(getattr(usage, "prompt_token_count", 0) or 0),
        int(getattr(usage, "candidates_token_count", 0) or 0),
    )


def flatten_record(meta_row: Dict[str, str], data: Dict[str, Any], in_tok: int = 0, out_tok: int = 0) -> Dict[str, Any]:
    flat: Dict[str, Any] = {
        "doc_id": meta_row.get("doc_id", ""),
        "cause_num": meta_row.get("cause_num", ""),
        "adjudication_date": meta_row.get("adjudication_date", ""),
        "ds_year": meta_row.get("ds_year", ""),
        "instance_name": meta_row.get("instance_name", ""),
        "region_name": meta_row.get("region_name", ""),
        "court_name": meta_row.get("court_name", ""),
        "source_segment": meta_row.get("source_segment", ""),
        "header_type": meta_row.get("header_type", ""),
        "char_len": meta_row.get("char_len", ""),
        "edrsr_url": f"https://reyestr.court.gov.ua/Review/{meta_row.get('doc_id', '')}",
    }
    for k in DomesticViolence126Extract.model_fields.keys():
        val = data.get(k)
        if isinstance(val, list):
            flat[k] = "; ".join(str(x) for x in val)
        elif val is None:
            flat[k] = ""
        else:
            flat[k] = val
    flat["in_tokens"] = in_tok
    flat["out_tokens"] = out_tok
    return flat


def export_csv_and_xlsx() -> Tuple[int, Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    queue_idx = {r["doc_id"]: r for r in load_queue()}
    records_by_id: Dict[str, Dict[str, Any]] = {}
    if RESULTS_JSONL.is_file():
        with RESULTS_JSONL.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    did = str(obj.get("doc_id") or "").strip()
                    if did and isinstance(obj.get("data"), dict):
                        records_by_id[did] = obj
                except Exception:
                    continue

    flat_rows: List[Dict[str, Any]] = []
    for did, obj in records_by_id.items():
        m = queue_idx.get(did, {"doc_id": did})
        flat_rows.append(flatten_record(m, obj["data"], obj.get("in_tokens", 0), obj.get("out_tokens", 0)))

    flat_rows.sort(key=lambda r: (str(r.get("adjudication_date", "")), str(r.get("doc_id", ""))), reverse=True)
    if not flat_rows:
        return 0, RESULTS_CSV, RESULTS_XLSX

    fieldnames = list(flat_rows[0].keys())
    with RESULTS_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flat_rows)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "126-1_Schema_A"
    ws.append(fieldnames)
    for r in flat_rows:
        ws.append([r[c] for c in fieldnames])
    ws.freeze_panes = "A2"
    wb.save(RESULTS_XLSX)
    return len(flat_rows), RESULTS_CSV, RESULTS_XLSX


class ExtractorEngine:
    def __init__(self, api_key: str, model: str, log_cb: Optional[Callable[[str], None]] = None):
        self.api_key = api_key.strip()
        self.model = model
        self.client = genai.Client(api_key=self.api_key)
        self.log = log_cb or (lambda msg: print(msg, flush=True))
        self._write_lock = threading.Lock()
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    def run_standard(self, limit: int = 20, workers: int = 6, stop_event: Optional[threading.Event] = None) -> Dict[str, int]:
        queue = load_queue()
        done = load_done_ids()
        todo = [r for r in queue if r["doc_id"] not in done]
        if limit > 0:
            todo = todo[:limit]
        if not todo:
            self.log("Немає необроблених вироків у черзі.")
            return {"processed": 0, "ok": 0, "errors": 0}

        self.log(f"[Standard API] Запуск на {len(todo)} вироків (модель: {self.model}, потоків: {workers})...")
        cfg = build_gen_config(self.model)
        ok = 0
        errs = 0

        def _one(row: Dict[str, str]) -> Tuple[str, Optional[Dict[str, Any]], str]:
            if stop_event and stop_event.is_set():
                return row["doc_id"], None, "stopped"
            txt = Path(row["txt_path"]).read_text(encoding="utf-8", errors="ignore")
            excerpt = prepare_excerpt(txt, max_chars=MAX_CHARS)
            prompt = build_user_prompt(row, excerpt)
            last_err = ""
            for attempt in range(1, 4):
                try:
                    resp = self.client.models.generate_content(
                        model=self.model, contents=prompt, config=cfg
                    )
                    parsed = DomesticViolence126Extract.model_validate_json(resp.text)
                    usage = getattr(resp, "usage_metadata", None)
                    rec = {
                        "doc_id": row["doc_id"],
                        "model": self.model,
                        "mode": "standard",
                        "extracted_at": datetime.now().isoformat(timespec="seconds"),
                        "in_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
                        "out_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
                        "data": parsed.model_dump(),
                    }
                    return row["doc_id"], rec, ""
                except Exception as e:
                    last_err = str(e)
                    time.sleep(min(2 ** attempt, 8))
            return row["doc_id"], None, last_err

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_one, r) for r in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                did, rec, err = fut.result()
                if rec is not None:
                    with self._write_lock:
                        with RESULTS_JSONL.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ok += 1
                elif err != "stopped":
                    errs += 1
                    self.log(f"  [ERR] doc_id={did}: {err[:160]}")
                if i % 10 == 0 or i == len(todo):
                    self.log(f"  Прогрес: {i}/{len(todo)} | OK={ok} | Помилок={errs}")

        total_exp, csv_p, xlsx_p = export_csv_and_xlsx()
        self.log(f"Експортовано {total_exp} записів -> {csv_p.name}, {xlsx_p.name}")
        return {"processed": ok + errs, "ok": ok, "errors": errs}

    def submit_next_batch_chunk(self, chunk_size: int = DEFAULT_CHUNK_SIZE) -> Dict[str, Any]:
        queue = load_queue()
        done = load_done_ids()
        todo = [r for r in queue if r["doc_id"] not in done]
        if not todo:
            self.log("Усі вироки вже оброблено! Новий batch не потрібен.")
            return {"status": "all_done"}

        chunk = todo[:chunk_size]
        remaining = len(todo) - len(chunk)
        self.log(f"[Batch API] Формування JSONL на {len(chunk)} вироків (залишиться після чанку: {remaining})...")

        gen_cfg: Dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": BATCH_RESPONSE_SCHEMA,
            "temperature": 0.0,
        }
        if "2.5" in self.model:
            gen_cfg["thinking_config"] = {"thinking_budget": 0}

        with BATCH_REQ_FILE.open("w", encoding="utf-8") as f:
            for row in chunk:
                txt = Path(row["txt_path"]).read_text(encoding="utf-8", errors="ignore")
                excerpt = prepare_excerpt(txt, max_chars=MAX_CHARS)
                req = {
                    "key": row["doc_id"],
                    "request": {
                        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                        "contents": [{"role": "user", "parts": [{"text": build_user_prompt(row, excerpt)}]}],
                        "generation_config": gen_cfg,
                    },
                }
                f.write(json.dumps(req, ensure_ascii=False) + "\n")

        self.log(f"[Batch API] Завантаження {BATCH_REQ_FILE.name} ({BATCH_REQ_FILE.stat().st_size / 1e6:.1f} МБ)...")
        uploaded = self.client.files.upload(
            file=str(BATCH_REQ_FILE),
            config=types.UploadFileConfig(display_name=f"dv126_1_batch_{int(time.time())}", mime_type="jsonl"),
        )
        job = self.client.batches.create(
            model=self.model,
            src=uploaded.name,
            config={"display_name": f"dv126_1_schema_a_{datetime.now().strftime('%Y%m%d_%H%M')}"},
        )
        state = {
            "job_name": job.name,
            "state": str(job.state),
            "model": self.model,
            "submitted_at": datetime.now().isoformat(timespec="seconds"),
            "request_count": len(chunk),
            "remaining_after_chunk": remaining,
            "total_queue": len(queue),
        }
        BATCH_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log(f"[Batch API] Відправлено! Job: {job.name} | Стан: {job.state}")
        return state

    def check_and_collect_batch(self) -> Dict[str, Any]:
        if not BATCH_STATE_FILE.is_file():
            self.log("Активного Batch-завдання не знайдено (batch_state.json відсутній).")
            return {"status": "no_job"}

        state = json.loads(BATCH_STATE_FILE.read_text(encoding="utf-8"))
        job_name = state["job_name"]
        job = self.client.batches.get(name=job_name)
        st_str = str(job.state)
        state["state"] = st_str
        state["checked_at"] = datetime.now().isoformat(timespec="seconds")
        BATCH_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log(f"[Batch API] Job {job_name} -> {st_str}")

        if "SUCCEEDED" not in st_str:
            return state

        dest = getattr(job, "dest", None)
        res_file_name = getattr(dest, "file_name", None) if dest else None
        if not res_file_name:
            self.log("[Batch API] Job завершився, але file_name результату не знайдено.")
            return state

        self.log(f"[Batch API] Завантаження результатів {res_file_name}...")
        raw_bytes = self.client.files.download(file=res_file_name)
        BATCH_RAW_FILE.write_bytes(raw_bytes)

        done_ids = load_done_ids()
        ok = 0
        errs = 0
        with BATCH_RAW_FILE.open("r", encoding="utf-8") as rf, RESULTS_JSONL.open("a", encoding="utf-8") as wf:
            for line in rf:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    did = str(item.get("key") or "").strip()
                    if not did or did in done_ids:
                        continue
                    resp = item.get("response") or {}
                    cands = resp.get("candidates") or []
                    text_out = cands[0]["content"]["parts"][0]["text"]
                    parsed = DomesticViolence126Extract.model_validate_json(text_out)
                    um = resp.get("usageMetadata") or {}
                    rec = {
                        "doc_id": did,
                        "model": state.get("model", self.model),
                        "mode": "batch",
                        "extracted_at": datetime.now().isoformat(timespec="seconds"),
                        "in_tokens": int(um.get("promptTokenCount", 0) or 0),
                        "out_tokens": int(um.get("candidatesTokenCount", 0) or 0),
                        "data": parsed.model_dump(),
                    }
                    wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done_ids.add(did)
                    ok += 1
                except Exception as e:
                    errs += 1
                    if errs <= 5:
                        self.log(f"  [PARSE ERR] {str(e)[:160]}")

        total_exp, csv_p, xlsx_p = export_csv_and_xlsx()
        self.log(f"[Batch API] Зібрано чанк: OK={ok}, помилок={errs}. Усього в базі: {total_exp} -> {csv_p.name}, {xlsx_p.name}")
        state["collected_ok"] = ok
        state["collected_err"] = errs
        BATCH_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        return state


def run_gui() -> int:
    from PySide6.QtCore import QThread, Signal
    from PySide6.QtWidgets import (
        QApplication,
        QComboBox,
        QFormLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QPushButton,
        QSpinBox,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )

    class Worker(QThread):
        log_sig = Signal(str)
        done_sig = Signal(str)

        def __init__(self, fn):
            super().__init__()
            self.fn = fn

        def run(self):
            try:
                self.fn(self.log_sig.emit)
                self.done_sig.emit("Готово.")
            except Exception as e:
                self.log_sig.emit(f"[ERROR] {e}")
                self.done_sig.emit("Завершено з помилкою.")

    class MainWin(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("ЄДРСР ст. 126-1 КК — Екстрактор Схеми А (Gemini)")
            self.resize(860, 620)
            self.worker: Optional[Worker] = None
            self.stop_event = threading.Event()

            root = QWidget()
            self.setCentralWidget(root)
            lay = QVBoxLayout(root)

            form = QFormLayout()
            self.key_edit = QLineEdit(os.environ.get("GEMINI_API_KEY", ""))
            self.key_edit.setEchoMode(QLineEdit.Password)
            self.key_edit.setPlaceholderText("Вставте GEMINI_API_KEY...")
            form.addRow("Gemini API Key:", self.key_edit)

            self.model_box = QComboBox()
            for mid, label in AVAILABLE_MODELS:
                self.model_box.addItem(label, mid)
            form.addRow("Модель:", self.model_box)

            self.pilot_spin = QSpinBox()
            self.pilot_spin.setRange(1, 500)
            self.pilot_spin.setValue(20)
            form.addRow("Пілот (Standard API), к-сть вироків:", self.pilot_spin)

            self.chunk_spin = QSpinBox()
            self.chunk_spin.setRange(100, 3000)
            self.chunk_spin.setValue(DEFAULT_CHUNK_SIZE)
            form.addRow("Розмір чанку Batch API (-50%):", self.chunk_spin)
            lay.addLayout(form)

            self.status_lbl = QLabel()
            lay.addWidget(self.status_lbl)

            btns = QHBoxLayout()
            self.btn_test = QPushButton("1. Тест API")
            self.btn_pilot = QPushButton("2. Запустити Пілот (Standard)")
            self.btn_batch_send = QPushButton("3. Відправити чанк Batch (-50%)")
            self.btn_batch_check = QPushButton("4. Перевірити / Забрати Batch")
            self.btn_export = QPushButton("Експорт CSV/XLSX")
            self.btn_stop = QPushButton("Стоп")
            for b in [self.btn_test, self.btn_pilot, self.btn_batch_send, self.btn_batch_check, self.btn_export, self.btn_stop]:
                btns.addWidget(b)
            lay.addLayout(btns)

            self.log_box = QTextEdit()
            self.log_box.setReadOnly(True)
            lay.addWidget(self.log_box)

            self.btn_test.clicked.connect(self._on_test)
            self.btn_pilot.clicked.connect(self._on_pilot)
            self.btn_batch_send.clicked.connect(self._on_batch_send)
            self.btn_batch_check.clicked.connect(self._on_batch_check)
            self.btn_export.clicked.connect(self._on_export)
            self.btn_stop.clicked.connect(lambda: self.stop_event.set())
            self.model_box.currentIndexChanged.connect(self._refresh_stats)
            self._refresh_stats()

        def _refresh_stats(self):
            q_len = len(load_queue()) if QUEUE_CSV.is_file() else 0
            done_len = len(load_done_ids())
            rem = max(0, q_len - done_len)
            model = self.model_box.currentData()
            est = estimate_cost_usd(rem, 11000, model, batch=True)
            self.status_lbl.setText(
                f"Черга вироків: {q_len:,} | Оброблено: {done_len:,} | Залишилось: {rem:,} | "
                f"Орієнтовна вартість залишку (Batch -50%): ~${est:.2f}"
            )

        def _append_log(self, msg: str):
            self.log_box.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

        def _start(self, fn):
            if self.worker and self.worker.isRunning():
                self._append_log("Зачекайте завершення поточного завдання.")
                return
            self.stop_event.clear()
            self.worker = Worker(fn)
            self.worker.log_sig.connect(self._append_log)
            self.worker.done_sig.connect(lambda s: (self._append_log(s), self._refresh_stats()))
            self.worker.start()

        def _get_key_model(self) -> Optional[Tuple[str, str]]:
            key = self.key_edit.text().strip()
            if not key:
                self._append_log("Введіть Gemini API Key.")
                return None
            return key, self.model_box.currentData()

        def _on_test(self):
            km = self._get_key_model()
            if not km:
                return
            key, model = km

            def _job(log):
                log(f"Тестування {model}...")
                parsed, itok, otok = test_api(key, model)
                log(f"OK! tokens={itok}/{otok} | outcome={parsed.verdict_outcome} | pun={parsed.punishment_126_1_type} | 91-1={parsed.restrictive_measures_91_1}")

            self._start(_job)

        def _on_pilot(self):
            km = self._get_key_model()
            if not km:
                return
            key, model = km
            lim = self.pilot_spin.value()

            def _job(log):
                eng = ExtractorEngine(key, model, log)
                eng.run_standard(limit=lim, workers=6, stop_event=self.stop_event)

            self._start(_job)

        def _on_batch_send(self):
            km = self._get_key_model()
            if not km:
                return
            key, model = km
            csz = self.chunk_spin.value()

            def _job(log):
                eng = ExtractorEngine(key, model, log)
                eng.submit_next_batch_chunk(chunk_size=csz)

            self._start(_job)

        def _on_batch_check(self):
            km = self._get_key_model()
            if not km:
                return
            key, model = km

            def _job(log):
                eng = ExtractorEngine(key, model, log)
                eng.check_and_collect_batch()

            self._start(_job)

        def _on_export(self):
            cnt, cp, xp = export_csv_and_xlsx()
            self._append_log(f"Експортовано {cnt} записів -> {cp} та {xp}")
            self._refresh_stats()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = MainWin()
    w.show()
    return app.exec()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", action="store_true", help="Run in headless CLI mode")
    parser.add_argument("--mode", choices=["test", "pilot", "batch-submit", "batch-check", "export"], default="pilot")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if not args.cli:
        return run_gui()

    if args.mode == "export":
        cnt, cp, xp = export_csv_and_xlsx()
        print(f"Exported {cnt} rows -> {cp}, {xp}")
        return 0

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: set GEMINI_API_KEY environment variable for --cli mode.", file=sys.stderr)
        return 1

    if args.mode == "test":
        parsed, itok, otok = test_api(api_key, args.model)
        print(f"OK ({itok}/{otok} tokens):", parsed.model_dump_json(indent=2))
        return 0

    eng = ExtractorEngine(api_key, args.model)
    if args.mode == "pilot":
        eng.run_standard(limit=args.limit, workers=args.workers)
    elif args.mode == "batch-submit":
        eng.submit_next_batch_chunk(chunk_size=args.chunk_size)
    elif args.mode == "batch-check":
        eng.check_and_collect_batch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
