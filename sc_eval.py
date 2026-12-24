#!/usr/bin/env python3
"""
Метрики и ONNX-инференс для замера качества коррекции диктовки.

Метрики (все в процентах):
  exact_%        полное совпадение с эталоном
  cer_%, wer_%   ошибки по символам и словам (как в colab_benchmark_and_train.py)
  cer_yo_%       CER, где «ё» и «е» считаются одной буквой
  lex_wer_%      WER только по словам: без пунктуации и регистра. Показывает, как
                 модель исправляет сами слова (опечатки, окончания), отдельно от знаков
  punct_f1_%     старая метрика: совпадение набора знаков без учёта места
  punct_pos_f1_% знак после слова засчитывается, только если стоит после того же слова
  case_acc_%     доля слов с правильной заглавной или строчной первой буквой
  harm_%         на уже правильном тексте (mode=identity): доля испорченных фраз

Использование для любой ONNX-модели в формате репозитория:
  python3 sc_eval.py --onnx-dir models/sage_ru_corrector_int8 --data eval/heldout_test.jsonl
"""

import argparse
import difflib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PUNCT_CHARS = set(".,?!:;—…")
WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+(?:[-'][0-9A-Za-zА-Яа-яЁё]+)*")


def load_jsonl(path: Path, limit: int = 0) -> List[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def levenshtein(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def _tokens_with_punct(text: str) -> List[Tuple[str, str, bool]]:
    """[(слово в нижнем регистре, знаки сразу после слова, начинается с заглавной)]"""
    out = []
    matches = list(WORD_RE.finditer(text))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        tail = "".join(ch for ch in text[m.end():end] if ch in PUNCT_CHARS)
        w = m.group(0)
        out.append((w.lower().replace("ё", "е"), tail, w[:1].isupper()))
    return out


def compute_metrics(preds: List[str], golds: List[str], modes: List[str]) -> Dict:
    n = len(preds)
    exact = 0
    cer_n = cer_d = cer_yo_n = 0
    wer_n = wer_d = lex_n = lex_d = 0
    p_tp = p_fp = p_fn = 0
    pp_tp = pp_fp = pp_fn = 0
    case_ok = case_tot = 0
    id_n = id_bad = 0
    by_mode = defaultdict(lambda: {"n": 0, "exact": 0, "cer_n": 0, "cer_d": 0})

    for pred, gold, mode in zip(preds, golds, modes):
        p, g = pred.strip(), gold.strip()
        ex = int(p == g)
        exact += ex
        d = levenshtein(p, g)
        cer_n += d
        cer_d += max(len(g), 1)
        cer_yo_n += levenshtein(p.replace("ё", "е").replace("Ё", "Е"), g.replace("ё", "е").replace("Ё", "Е"))
        wer_n += levenshtein(p.split(), g.split())
        wer_d += max(len(g.split()), 1)

        pt, gt = _tokens_with_punct(p), _tokens_with_punct(g)
        pw, gw = [t[0] for t in pt], [t[0] for t in gt]
        lex_n += levenshtein(pw, gw)
        lex_d += max(len(gw), 1)

        pc = Counter(ch for ch in p if ch in PUNCT_CHARS)
        gc = Counter(ch for ch in g if ch in PUNCT_CHARS)
        tp = sum((pc & gc).values())
        p_tp += tp
        p_fp += sum(pc.values()) - tp
        p_fn += sum(gc.values()) - tp

        # Пунктуация и регистр по выровненным словам
        sm = difflib.SequenceMatcher(a=pw, b=gw, autojunk=False)
        matched_p, matched_g = set(), set()
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                i, j = blk.a + k, blk.b + k
                matched_p.add(i)
                matched_g.add(j)
                pc_i, gc_j = Counter(pt[i][1]), Counter(gt[j][1])
                t2 = sum((pc_i & gc_j).values())
                pp_tp += t2
                pp_fp += sum(pc_i.values()) - t2
                pp_fn += sum(gc_j.values()) - t2
                case_tot += 1
                case_ok += int(pt[i][2] == gt[j][2])
        for i, t in enumerate(pt):
            if i not in matched_p:
                pp_fp += len(t[1])
        for j, t in enumerate(gt):
            if j not in matched_g:
                pp_fn += len(t[1])
                case_tot += 1

        if mode == "identity":
            id_n += 1
            id_bad += int(not ex)

        m = by_mode[mode]
        m["n"] += 1
        m["exact"] += ex
        m["cer_n"] += d
        m["cer_d"] += max(len(g), 1)

    def f1(tp, fp, fn):
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        return pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)

    pr, rc, f = f1(p_tp, p_fp, p_fn)
    ppr, prc, pf = f1(pp_tp, pp_fp, pp_fn)
    r2 = lambda x: round(100.0 * x, 2)
    return {
        "n": n,
        "exact_%": r2(exact / max(n, 1)),
        "cer_%": r2(cer_n / max(cer_d, 1)),
        "cer_yo_%": r2(cer_yo_n / max(cer_d, 1)),
        "wer_%": r2(wer_n / max(wer_d, 1)),
        "lex_wer_%": r2(lex_n / max(lex_d, 1)),
        "punct_p_%": r2(pr),
        "punct_r_%": r2(rc),
        "punct_f1_%": r2(f),
        "punct_pos_f1_%": r2(pf),
        "case_acc_%": r2(case_ok / max(case_tot, 1)),
        "harm_%": r2(id_bad / id_n) if id_n else None,
        "by_mode": {
            k: {"n": v["n"], "exact_%": r2(v["exact"] / max(v["n"], 1)), "cer_%": r2(v["cer_n"] / max(v["cer_d"], 1))}
            for k, v in sorted(by_mode.items())
        },
    }


class OnnxCorrector:
    """Жадное декодирование, ровно как в test_local_onnx.py и в LLM-dict:
    энкодер один раз, декодер каждый шаг на всей последовательности (без KV-кэша)."""

    def __init__(self, model_dir: Path, threads: int = 4,
                 encoder_name: str = "encoder_model.int8.onnx", decoder_name: str = "decoder_model.int8.onnx"):
        import numpy as np  # noqa: F401
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.start_id = int(cfg.get("decoder_start_token_id", 0))
        self.eos_id = int(cfg.get("eos_token_id", 2))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self.enc = ort.InferenceSession(str(model_dir / encoder_name), sess_options=opts, providers=prov)
        self.dec = ort.InferenceSession(str(model_dir / decoder_name), sess_options=opts, providers=prov)

    def correct(self, text: str, max_tokens: Optional[int] = None) -> str:
        import numpy as np

        ids = np.array([self.tok.encode(text).ids], dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        hidden = self.enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        limit = max_tokens or min(256, ids.shape[1] * 2 + 16)
        dec_ids = [self.start_id]
        for _ in range(limit):
            logits = self.dec.run(None, {
                "decoder_input_ids": np.array([dec_ids], dtype=np.int64),
                "encoder_hidden_states": hidden,
                "encoder_attention_mask": mask,
            })[0]
            nxt = int(np.argmax(logits[0, -1]))
            if nxt == self.eos_id:
                break
            dec_ids.append(nxt)
        return self.tok.decode(dec_ids[1:], skip_special_tokens=True).strip()

    def correct_many(self, texts: List[str], log_every: int = 100) -> Tuple[List[str], float]:
        out = []
        t0 = time.time()
        for i, t in enumerate(texts, 1):
            out.append(self.correct(t))
            if log_every and i % log_every == 0:
                print(f"  onnx {i}/{len(texts)} | {1000 * (time.time() - t0) / i:.0f} ms/фраза", flush=True)
        ms = 1000.0 * (time.time() - t0) / max(len(texts), 1)
        return out, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("eval/heldout_test.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save-preds", type=Path, default=None)
    args = ap.parse_args()

    rows = load_jsonl(args.data, args.limit)
    model = OnnxCorrector(args.onnx_dir, threads=args.threads)
    model.correct("привет как дела")  # прогрев
    preds, ms = model.correct_many([r["source"] for r in rows])
    m = compute_metrics(preds, [r["target"] for r in rows], [r.get("mode", "") for r in rows])
    m["ms_per_phrase"] = round(ms, 1)
    print(json.dumps(m, ensure_ascii=False, indent=2))
    if args.save_preds:
        with args.save_preds.open("w", encoding="utf-8") as f:
            for r, p in zip(rows, preds):
                f.write(json.dumps({**r, "pred": p}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
