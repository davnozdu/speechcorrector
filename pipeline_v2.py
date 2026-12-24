#!/usr/bin/env python3
"""
Пайплайн v2: данные -> замер текущей модели -> дообучение -> экспорт ONNX -> замер новой модели -> отчёт.

Обычно запускается через colab_run.py (см. README), но работает и сам по себе:
  python3 -u pipeline_v2.py --workdir /content/sc_run

Что делает по шагам:
  1. Берёт отложенный тест eval/heldout_test.jsonl (208 фраз, написаны вручную).
  2. Готовит чистый текст: русская Википедия (стриминг с Hugging Face) и, если
     передан --books, твой data/train.jsonl из книг.
  3. Генерирует синтетику generate_synth_v2.py, исключая цели теста.
  4. Отделяет dev-выборку (по целям, без пересечения с обучением) для выбора эпохи.
  5. Скачивает текущую опубликованную ONNX-модель и меряет её на тесте и dev ("до").
  6. Дообучает базовую ai-forever/sage-fredt5-distilled-95m (или --init-from).
  7. Экспортирует лучшую эпоху в ONNX с тем же интерфейсом, что и сейчас
     (encoder_model.int8.onnx / decoder_model.int8.onnx, lm_head в FP32), так что
     LLM-dict подхватит файлы без изменений кода.
  8. Проверяет, что ONNX выдаёт то же, что PyTorch, и меряет новую модель ("после").
  9. Пишет results/report.md и упаковывает results.tar.gz.
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_synth_v2 as gen  # noqa: E402
from sc_eval import OnnxCorrector, compute_metrics, load_jsonl  # noqa: E402

BASE_MODEL = "ai-forever/sage-fredt5-distilled-95m"
BASELINE_REPO = "davnozdubv/sage-ru-dictation-onnx"
PACKAGE_EXTRA_FILES = ("ru_lemmas.fst", "README.md")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------

def wiki_sentences(n_target: int, seed: int, out_path: Path) -> List[str]:
    """Короткие чистые отрывки (1-2 предложения) из русской Википедии."""
    if out_path.exists():
        lines = [l.strip() for l in out_path.open(encoding="utf-8") if l.strip()]
        if len(lines) >= n_target:
            log(f"Wiki: беру готовые {n_target} фраз из {out_path}")
            return lines[:n_target]
    from datasets import load_dataset
    import build_dataset as bd

    rng = random.Random(seed)
    log(f"Wiki: стриминг wikimedia/wikipedia 20231101.ru, нужно {n_target} фраз")
    ds = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    seen, out = set(), []
    bad_chars = set("()[]{}/\\|=<>@#*_^~$%&+")
    t0 = time.time()
    for art_i, art in enumerate(ds):
        for para in art["text"].split("\n"):
            para = bd.clean_paragraph(para)
            if len(para) < 40 or not bd.is_clean_russian(para):
                continue
            sents = [s for s in bd.split_sentences(para) if bd.is_clean_russian(s)]
            i = 0
            while i < len(sents):
                k = rng.choices([1, 2], weights=[0.7, 0.3])[0]
                chunk = " ".join(sents[i:i + k]).strip()
                i += k
                words = chunk.split()
                if not (4 <= len(words) <= 32 and 20 <= len(chunk) <= 240):
                    continue
                if chunk[-1] not in ".!?…" or any(c in bad_chars for c in chunk):
                    continue
                if sum(c.isdigit() for c in chunk) > 4:
                    continue
                key = gen.norm_key(chunk)
                if key in seen:
                    continue
                seen.add(key)
                out.append(chunk)
        if art_i % 500 == 0:
            log(f"  wiki: статей {art_i}, фраз {len(out)} ({time.time() - t0:.0f} с)")
        if len(out) >= n_target:
            break
    out = out[:n_target]
    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    log(f"Wiki: готово {len(out)} фраз -> {out_path}")
    return out


def split_dev(rows: List[dict], dev_size: int, seed: int):
    """Dev по целям: ни одна цель из dev не встречается в обучении."""
    rng = random.Random(seed)
    by_target: Dict[str, List[dict]] = {}
    for r in rows:
        by_target.setdefault(gen.norm_key(r["target"]), []).append(r)
    keys = list(by_target)
    rng.shuffle(keys)
    dev, train, taken = [], [], 0
    for k in keys:
        if taken < dev_size:
            pick = rng.choice(by_target[k])
            dev.append(pick)
            taken += 1
        else:
            train.extend(by_target[k])
    rng.shuffle(train)
    return train, dev


def near_duplicate_report(test_rows: List[dict], train_rows: List[dict], thr: float = 0.8) -> List[dict]:
    """Ищет обучающие цели, почти совпадающие с целями теста (Жаккар по словам)."""
    test_sets = [(r["target"], set(gen.norm_key(r["target"]).split())) for r in test_rows]
    index: Dict[str, List[int]] = {}
    for i, (_, ws) in enumerate(test_sets):
        for w in ws:
            index.setdefault(w, []).append(i)
    best = [(0.0, "")] * len(test_sets)
    for r in train_rows:
        ws = set(gen.norm_key(r["target"]).split())
        cand = set()
        for w in ws:
            if len(w) > 3:
                cand.update(index.get(w, ()))
        for i in cand:
            tws = test_sets[i][1]
            j = len(ws & tws) / max(len(ws | tws), 1)
            if j > best[i][0]:
                best[i] = (j, r["target"])
    return [{"test": test_sets[i][0], "train": b[1], "jaccard": round(b[0], 2)}
            for i, b in enumerate(best) if b[0] >= thr]


# ---------------------------------------------------------------------------
# PyTorch: обучение и генерация
# ---------------------------------------------------------------------------

def torch_generate(model, tok, texts: List[str], device: str, bs: int = 64) -> List[str]:
    import torch

    model.eval()
    out: List[str] = []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [""] * len(texts)
    with torch.inference_mode():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256,
                      return_tensors="pt").to(device)
            gen_ids = model.generate(**enc, max_new_tokens=min(256, enc["input_ids"].shape[1] * 2 + 16),
                                     num_beams=1, do_sample=False)
            for i, t in zip(idx, tok.batch_decode(gen_ids, skip_special_tokens=True)):
                res[i] = t.strip()
    out.extend(res)
    return out


def torch_greedy_like_onnx(model, tok, texts: List[str], device: str) -> List[str]:
    """По одной фразе и с тем же лимитом длины, что у OnnxCorrector: для честной сверки экспорта."""
    import torch

    model.eval()
    out = []
    with torch.inference_mode():
        for t in texts:
            enc = tok([t], return_tensors="pt").to(device)
            limit = min(256, enc["input_ids"].shape[1] * 2 + 16)
            ids = model.generate(**enc, max_new_tokens=limit, num_beams=1, do_sample=False)
            out.append(tok.decode(ids[0], skip_special_tokens=True).strip())
    return out


def logits_max_diff(model, tok, onnx_dir: Path, texts: List[str]) -> float:
    """Максимальная разница логитов PyTorch и ONNX FP32 при одинаковом входе декодера."""
    import numpy as np
    import onnxruntime as ort
    import torch

    enc_s = ort.InferenceSession(str(onnx_dir / "encoder_model.onnx"), providers=["CPUExecutionProvider"])
    dec_s = ort.InferenceSession(str(onnx_dir / "decoder_model.onnx"), providers=["CPUExecutionProvider"])
    model = model.cpu().eval()
    worst = 0.0
    with torch.inference_mode():
        for t in texts:
            e = tok([t], return_tensors="pt")
            tgt = tok([t[::-1][:40] or "а"], return_tensors="pt")["input_ids"]  # любой префикс
            dec_in = torch.cat([torch.tensor([[model.config.decoder_start_token_id]]), tgt[:, :-1]], dim=1)
            ref = model(input_ids=e["input_ids"], attention_mask=e["attention_mask"], decoder_input_ids=dec_in).logits.numpy()
            hid = enc_s.run(None, {"input_ids": e["input_ids"].numpy(), "attention_mask": e["attention_mask"].numpy()})[0]
            got = dec_s.run(None, {"decoder_input_ids": dec_in.numpy(), "encoder_hidden_states": hid,
                                   "encoder_attention_mask": e["attention_mask"].numpy()})[0]
            worst = max(worst, float(np.abs(ref - got).max()))
    return worst


def train(args, train_rows: List[dict], dev_rows: List[dict], out_dir: Path) -> Dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

    device = "cuda" if torch.cuda.is_available() else "cpu"
    init = args.init_from or args.base_model
    log(f"Обучение: init={init} device={device} rows={len(train_rows)} epochs={args.epochs} "
        f"bs={args.batch_size}x{args.grad_accum} lr={args.lr}")
    if device == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    tok = AutoTokenizer.from_pretrained(init, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(init).to(device)

    def collate(batch):
        srcs = [b["source"] for b in batch]
        tgts = [b["target"] for b in batch]
        enc = tok(srcs, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
        lab = tok(text_target=tgts, padding=True, truncation=True, max_length=args.max_len,
                  return_tensors="pt")["input_ids"]
        lab[lab == tok.pad_token_id] = -100
        enc["labels"] = lab
        return enc

    g = torch.Generator()
    g.manual_seed(args.seed)
    loader = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                        num_workers=2, pin_memory=(device == "cuda"), generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = math.ceil(len(loader) / args.grad_accum) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))
    log(f"Точность: {'bf16' if use_bf16 else ('fp16' if device == 'cuda' else 'fp32')}, шагов оптимизатора {total}")

    dev_src = [r["source"] for r in dev_rows]
    dev_tgt = [r["target"] for r in dev_rows]
    dev_mode = [r["mode"] for r in dev_rows]
    best_dir = out_dir / "best"
    history = []
    best_score = None

    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run_loss, opt_steps = 0.0, 0
        opt.zero_grad()
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                loss = model(**batch).loss / args.grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss стал {loss.item()} на шаге {step}: попробуй меньший --lr")
            (scaler.scale(loss) if scaler.is_enabled() else loss).backward()
            run_loss += loss.item() * args.grad_accum
            if step % args.grad_accum == 0 or step == len(loader):
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad()
                opt_steps += 1
            if step % 100 == 0 or step == len(loader):
                el = time.time() - t0
                eta = el / step * (len(loader) - step)
                log(f"эпоха {ep}/{args.epochs} шаг {step}/{len(loader)} loss={run_loss / step:.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} прошло {el:.0f} с, осталось ~{eta:.0f} с")
            if args.max_steps and step >= args.max_steps:
                break

        log(f"Эпоха {ep}: считаю dev ({len(dev_rows)} фраз)")
        preds = torch_generate(model, tok, dev_src, device)
        m = compute_metrics(preds, dev_tgt, dev_mode)
        score = (m["cer_%"], -m["exact_%"])
        history.append({"epoch": ep, "train_loss": round(run_loss / max(step, 1), 4), "dev": m})
        log(f"dev эпоха {ep}: CER={m['cer_%']} exact={m['exact_%']} punct_pos_f1={m['punct_pos_f1_%']} "
            f"lex_wer={m['lex_wer_%']} harm={m['harm_%']}")
        if best_score is None or score < best_score:
            best_score = score
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)
            log(f"--> лучшая эпоха {ep}, сохранено в {best_dir}")

    (out_dir / "train_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"history": history, "best_dir": str(best_dir)}


# ---------------------------------------------------------------------------
# Экспорт ONNX (тот же интерфейс, что у опубликованной модели)
# ---------------------------------------------------------------------------

def export_onnx(ckpt_dir: Path, out_fp32: Path, out_int8: Path, extra_from: Optional[Path]) -> None:
    import onnx
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    out_fp32.mkdir(parents=True, exist_ok=True)
    out_int8.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(ckpt_dir).cpu().eval()
    model.config.use_cache = False

    # transformers 5 хранит флаг масштабирования в scale_decoder_outputs, 4.x выводил его
    # из tie_word_embeddings. Повторяем ту логику, что у установленной версии.
    scale_flag = getattr(model.config, "scale_decoder_outputs", None)
    if scale_flag is None:
        scale_flag = bool(getattr(model.config, "tie_word_embeddings", False))
    log(f"Экспорт: масштаб выхода декодера = {scale_flag}")

    class Enc(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.encoder = m.encoder

        def forward(self, input_ids, attention_mask):
            return self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=False)[0]

    class Dec(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.decoder = m.decoder
            self.lm_head = m.lm_head
            self.scale = float(m.config.d_model) ** -0.5 if scale_flag else 1.0

        def forward(self, decoder_input_ids, encoder_hidden_states, encoder_attention_mask):
            h = self.decoder(input_ids=decoder_input_ids, encoder_hidden_states=encoder_hidden_states,
                             encoder_attention_mask=encoder_attention_mask, use_cache=False, return_dict=False)[0]
            if self.scale != 1.0:
                h = h * self.scale
            return self.lm_head(h)

    enc_w, dec_w = Enc(model).eval(), Dec(model).eval()
    ids = torch.randint(5, 1000, (1, 16), dtype=torch.long)
    mask = torch.ones((1, 16), dtype=torch.long)
    dids = torch.tensor([[model.config.decoder_start_token_id, 10, 20]], dtype=torch.long)
    with torch.no_grad():
        hid = enc_w(ids, mask)
    enc_f, dec_f = out_fp32 / "encoder_model.onnx", out_fp32 / "decoder_model.onnx"
    torch.onnx.export(enc_w, (ids, mask), str(enc_f), input_names=["input_ids", "attention_mask"],
                      output_names=["last_hidden_state"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "src_len"}, "attention_mask": {0: "batch", 1: "src_len"},
                                    "last_hidden_state": {0: "batch", 1: "src_len"}},
                      opset_version=14, dynamo=False)
    torch.onnx.export(dec_w, (dids, hid, mask), str(dec_f),
                      input_names=["decoder_input_ids", "encoder_hidden_states", "encoder_attention_mask"],
                      output_names=["logits"],
                      dynamic_axes={"decoder_input_ids": {0: "batch", 1: "tgt_len"},
                                    "encoder_hidden_states": {0: "batch", 1: "src_len"},
                                    "encoder_attention_mask": {0: "batch", 1: "src_len"},
                                    "logits": {0: "batch", 1: "tgt_len"}},
                      opset_version=14, dynamo=False)
    excl = [n.name for n in onnx.load(str(dec_f)).graph.node if "lm_head" in n.name.lower()]
    log(f"Узлы lm_head, оставленные в FP32: {excl}")
    if not excl:
        raise RuntimeError("не нашёл узлы lm_head в графе декодера, квантизация испортила бы выход")
    quantize_dynamic(str(enc_f), str(out_int8 / "encoder_model.int8.onnx"), weight_type=QuantType.QUInt8)
    quantize_dynamic(str(dec_f), str(out_int8 / "decoder_model.int8.onnx"), weight_type=QuantType.QUInt8,
                     nodes_to_exclude=excl)
    for d in (out_fp32, out_int8):
        tok.save_pretrained(d)
        for fname in ("config.json", "generation_config.json"):
            if (ckpt_dir / fname).exists():
                shutil.copy2(ckpt_dir / fname, d / fname)
    if extra_from:
        for fname in PACKAGE_EXTRA_FILES:
            if fname == "README.md":
                continue  # старое описание к новой модели не подходит
            src = extra_from / fname
            if src.exists():
                shutil.copy2(src, out_int8 / fname)
                log(f"Скопировал {fname} из текущей модели, чтобы пакет был полным")
    for p in sorted(out_int8.iterdir()):
        log(f"  {p.stat().st_size / 1e6:7.1f} MB  {p.name}")


# ---------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------

KEYS = [("exact_%", "Точное совпадение", True), ("cer_%", "CER", False), ("cer_yo_%", "CER без учёта ё", False),
        ("wer_%", "WER", False), ("lex_wer_%", "Ошибки в словах (без знаков)", False),
        ("punct_f1_%", "Пунктуация F1 (старая)", True), ("punct_pos_f1_%", "Пунктуация F1 по месту", True),
        ("case_acc_%", "Регистр", True), ("harm_%", "Порча правильного текста", False),
        ("ms_per_phrase", "мс на фразу (CPU Colab)", False)]


def fmt_table(before: Optional[Dict], after: Dict, title: str) -> str:
    lines = [f"### {title}", "", "| Метрика | До | После | Изменение |", "| :--- | ---: | ---: | ---: |"]
    for k, name, higher in KEYS:
        a = after.get(k)
        b = before.get(k) if before else None
        if a is None and b is None:
            continue
        if a is not None and b is not None:
            d = a - b
            good = (d > 0) == higher if abs(d) > 1e-9 else None
            mark = "" if good is None else (" ✅" if good else " ❌")
            delta = f"{d:+.2f}{mark}"
        else:
            delta = ""
        lines.append(f"| {name} | {'' if b is None else b} | {'' if a is None else a} | {delta} |")
    if before and "by_mode" in before:
        lines += ["", "| Категория | n | Exact до | Exact после | CER до | CER после |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
        for mode, ma in after["by_mode"].items():
            mb = before["by_mode"].get(mode, {})
            lines.append(f"| {mode} | {ma['n']} | {mb.get('exact_%', '')} | {ma['exact_%']} | {mb.get('cer_%', '')} | {ma['cer_%']} |")
    return "\n".join(lines)


def diff_examples(rows, before_p, after_p, limit=25) -> str:
    wins, losses = [], []
    for r, b, a in zip(rows, before_p, after_p):
        if a == r["target"] and b != r["target"]:
            wins.append((r, b, a))
        elif b == r["target"] and a != r["target"]:
            losses.append((r, b, a))
    out = [f"Стало правильно: {len(wins)}, стало неправильно: {len(losses)}", ""]
    for title, items in (("Стало правильно", wins), ("Стало неправильно", losses)):
        out.append(f"#### {title}")
        for r, b, a in items[:limit]:
            out += [f"- [{r['mode']}] `{r['source']}`", f"  - было: {b}", f"  - стало: {a}", f"  - эталон: {r['target']}"]
        out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", type=Path, default=Path("/content/sc_run"))
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--init-from", default=None, help="каталог или HF-id чекпоинта PyTorch, с которого продолжить")
    ap.add_argument("--baseline-repo", default=BASELINE_REPO, help="HF-репозиторий или локальный каталог текущей ONNX-модели ('' = не мерить)")
    ap.add_argument("--n-synth", type=int, default=150000)
    ap.add_argument("--n-wiki", type=int, default=150000)
    ap.add_argument("--books", type=Path, nargs="*", default=[], help="jsonl из build_dataset.py (поле target) или txt")
    ap.add_argument("--n-books", type=int, default=60000)
    ap.add_argument("--dev-size", type=int, default=1500)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--max-steps", type=int, default=0, help="только для отладки: обрезать эпоху")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--onnx-threads", type=int, default=4)
    ap.add_argument("--parity-n", type=int, default=80, help="на скольких фразах сверять ONNX с PyTorch")
    ap.add_argument("--skip-train", action="store_true", help="только замер текущей модели")
    args = ap.parse_args()

    random.seed(args.seed)
    wd = args.workdir
    data_dir, res_dir = wd / "data", wd / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    report: Dict = {"args": {k: str(v) for k, v in vars(args).items()}}

    # 1. Тест
    test_path = HERE / "eval" / "heldout_test.jsonl"
    if not test_path.exists():
        import runpy
        runpy.run_path(str(HERE / "eval" / "build_heldout_test.py"), run_name="__main__")
    test_rows = load_jsonl(test_path)
    log(f"Отложенный тест: {len(test_rows)} фраз")
    exclude = {gen.norm_key(r["target"]) for r in test_rows}

    # 2-4. Данные
    if not args.skip_train:
        clean: List[str] = []
        if args.books:
            books = gen._load_clean_text(args.books)
            random.Random(args.seed).shuffle(books)
            clean += books[:args.n_books]
            log(f"Книги: {len(books)} фраз, беру {min(len(books), args.n_books)}")
        if args.n_wiki > 0:
            clean += wiki_sentences(args.n_wiki, args.seed, data_dir / "wiki_ru_clean.txt")
        rows = gen.build(args.n_synth, args.seed, clean, n_clean=len(clean), exclude=exclude, max_per_target=4)
        train_rows, dev_rows = split_dev(rows, args.dev_size, args.seed)
        for name, rr in (("train_v2.jsonl", train_rows), ("dev_v2.jsonl", dev_rows)):
            with (data_dir / name).open("w", encoding="utf-8") as f:
                for r in rr:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"Данные: обучение {len(train_rows)}, dev {len(dev_rows)}")
        leak = sum(gen.norm_key(r["target"]) in exclude for r in train_rows)
        near = near_duplicate_report(test_rows, train_rows)
        report["data"] = {"train": len(train_rows), "dev": len(dev_rows), "test_exact_leak": leak,
                          "test_near_duplicates": near}
        log(f"Проверка утечки: точных совпадений с тестом {leak}, почти совпадений (Жаккар>=0.8) {len(near)}")
        if leak:
            raise RuntimeError("цели теста попали в обучение")
    else:
        dev_rows = []

    # 5. До
    baseline_dir = None
    before_test = before_dev = None
    before_test_p: List[str] = []
    if args.baseline_repo:
        if Path(args.baseline_repo).is_dir():
            baseline_dir = Path(args.baseline_repo)
        else:
            from huggingface_hub import snapshot_download

            baseline_dir = Path(snapshot_download(args.baseline_repo, local_dir=str(wd / "baseline_onnx")))
        log(f"Текущая модель скачана: {baseline_dir}")
        cur = OnnxCorrector(baseline_dir, threads=args.onnx_threads)
        cur.correct("привет как дела")
        before_test_p, ms = cur.correct_many([r["source"] for r in test_rows])
        before_test = compute_metrics(before_test_p, [r["target"] for r in test_rows], [r["mode"] for r in test_rows])
        before_test["ms_per_phrase"] = round(ms, 1)
        log(f"ДО, тест: {json.dumps({k: v for k, v in before_test.items() if k != 'by_mode'}, ensure_ascii=False)}")
        if dev_rows:
            p, _ = cur.correct_many([r["source"] for r in dev_rows], log_every=500)
            before_dev = compute_metrics(p, [r["target"] for r in dev_rows], [r["mode"] for r in dev_rows])
            log(f"ДО, dev: CER={before_dev['cer_%']} exact={before_dev['exact_%']}")
        del cur
    report["before"] = {"test": before_test, "dev": before_dev}

    if args.skip_train:
        (res_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        log("Только замер, готово")
        return

    # 6. Обучение
    tr = train(args, train_rows, dev_rows, wd / "checkpoints")
    report["train"] = tr["history"]

    # 7. Экспорт
    best = Path(tr["best_dir"])
    fp32_dir, int8_dir = wd / "onnx_fp32", res_dir / "sage_ru_corrector_int8"
    export_onnx(best, fp32_dir, int8_dir, baseline_dir)

    # 8. Проверка и замер "после"
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    dev_ = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(best)
    model = AutoModelForSeq2SeqLM.from_pretrained(best).to(dev_)
    torch_test_p = torch_generate(model, tok, [r["source"] for r in test_rows], dev_)
    par_src = [r["source"] for r in test_rows[: args.parity_n]]
    torch_par_p = torch_greedy_like_onnx(model, tok, par_src, dev_)
    max_diff = logits_max_diff(model, tok, fp32_dir, par_src[:20])
    log(f"Разница логитов PyTorch и ONNX FP32: {max_diff:.2e}")
    del model
    fp32 = OnnxCorrector(fp32_dir, threads=args.onnx_threads, encoder_name="encoder_model.onnx",
                         decoder_name="decoder_model.onnx")
    fp32_p, _ = fp32.correct_many(par_src, log_every=0)
    parity_fp32 = sum(a == b for a, b in zip(fp32_p, torch_par_p)) / len(par_src)
    del fp32
    new = OnnxCorrector(int8_dir, threads=args.onnx_threads)
    new.correct("привет как дела")
    after_test_p, ms = new.correct_many([r["source"] for r in test_rows])
    parity_int8 = sum(a == b for a, b in zip(after_test_p, torch_par_p)) / len(par_src)
    log(f"Совпадение с PyTorch: ONNX FP32 {100 * parity_fp32:.1f}%, ONNX INT8 {100 * parity_int8:.1f}%")
    after_test = compute_metrics(after_test_p, [r["target"] for r in test_rows], [r["mode"] for r in test_rows])
    after_test["ms_per_phrase"] = round(ms, 1)
    p, _ = new.correct_many([r["source"] for r in dev_rows], log_every=500)
    after_dev = compute_metrics(p, [r["target"] for r in dev_rows], [r["mode"] for r in dev_rows])
    torch_test = compute_metrics(torch_test_p, [r["target"] for r in test_rows], [r["mode"] for r in test_rows])
    report["after"] = {"test": after_test, "dev": after_dev, "test_pytorch": torch_test,
                       "parity_fp32_%": round(100 * parity_fp32, 1), "parity_int8_%": round(100 * parity_int8, 1),
                       "logits_max_diff_fp32": max_diff}
    log(f"ПОСЛЕ, тест: {json.dumps({k: v for k, v in after_test.items() if k != 'by_mode'}, ensure_ascii=False)}")

    with (res_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as f:
        for i, r in enumerate(test_rows):
            f.write(json.dumps({**r, "before": before_test_p[i] if before_test_p else None,
                                "after": after_test_p[i]}, ensure_ascii=False) + "\n")

    # 9. Отчёт
    md = ["# Результаты дообучения speechcorrector v2", "",
          f"Обучение: {len(train_rows)} пар, dev: {len(dev_rows)}, тест: {len(test_rows)} фраз, написанных вручную.",
          f"Совпадение ответов ONNX и PyTorch на {len(par_src)} фразах теста: FP32 {report['after']['parity_fp32_%']}%, "
          f"INT8 {report['after']['parity_int8_%']}% (разница логитов FP32: {max_diff:.1e}).",
          f"Утечка теста в обучение: точных совпадений {report['data']['test_exact_leak']}, "
          f"почти совпадений {len(report['data']['test_near_duplicates'])}.", "",
          fmt_table(before_test, after_test, "Отложенный тест (главная цифра)"), "",
          fmt_table(before_dev, after_dev, "Dev (та же раскладка, что у обучения, но другие фразы)"), "",
          "### По эпохам (dev, PyTorch)", "", "| Эпоха | loss | CER | Exact | Пункт. по месту |", "| ---: | ---: | ---: | ---: | ---: |"]
    for h in tr["history"]:
        md.append(f"| {h['epoch']} | {h['train_loss']} | {h['dev']['cer_%']} | {h['dev']['exact_%']} | {h['dev']['punct_pos_f1_%']} |")
    if before_test_p:
        md += ["", "### Примеры на тесте", "", diff_examples(test_rows, before_test_p, after_test_p)]
    (res_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (res_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Отчёт: {res_dir / 'report.md'}")

    tar = wd / "results.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        tf.add(res_dir, arcname="results")
    log(f"Архив: {tar} ({tar.stat().st_size / 1e6:.1f} MB)")
    print("\n" + (res_dir / "report.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
