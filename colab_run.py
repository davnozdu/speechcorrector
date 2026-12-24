#!/usr/bin/env python3
"""
Запуск всего пайплайна v2 на Colab одной командой через Google Colab CLI:

  colab run --gpu L4 --keep -s speech --timeout 0 colab_run.py
  colab download -s speech /content/sc_run/results.tar.gz results.tar.gz
  colab stop -s speech

`colab run` отправляет на машину только этот файл, поэтому он сам клонирует
репозиторий с нужной веткой, ставит недостающие пакеты и запускает pipeline_v2.py,
печатая его вывод построчно.

Аргументы после имени файла уходят в pipeline_v2.py, например:
  colab run --gpu L4 --keep -s speech --timeout 0 colab_run.py --epochs 4 --n-synth 200000
Ветку можно сменить: --branch main (по умолчанию ветка с v2).

Файл не использует __file__: в Colab он выполняется в ядре, а не как обычный скрипт.
"""

import os
import shlex
import shutil
import subprocess
import sys
import threading
import time

REPO_URL = os.environ.get("SC_REPO", "https://github.com/davnozdu/speechcorrector")
DEFAULT_BRANCH = "v2-synth-pipeline"
WORKDIR = "/content/sc_run"
CODE_DIR = "/content/speechcorrector"
PIP_PACKAGES = ["pymorphy3", "pymorphy3-dicts-ru", "onnx", "onnxruntime", "datasets", "huggingface_hub", "tokenizers"]

_last_output = [time.time()]


def say(msg: str) -> None:
    print(f"[colab_run {time.strftime('%H:%M:%S')}] {msg}", flush=True)
    _last_output[0] = time.time()


def heartbeat(stop: threading.Event, every: float = 20.0) -> None:
    # Colab CLI по умолчанию обрывает запуск после 30 с без вывода. Если долго тихо
    # (загрузка модели, экспорт ONNX), печатаем короткую строку, чтобы этого не было.
    started = time.time()
    while not stop.wait(5):
        if time.time() - _last_output[0] >= every:
            say(f"работаю... {int(time.time() - started)} с с начала запуска")


def stream(cmd, env=None) -> int:
    say("$ " + " ".join(shlex.quote(c) for c in cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in proc.stdout:
        line = line.rstrip("\n")
        if line:
            print(line, flush=True)
            _last_output[0] = time.time()
    return proc.wait()


def parse_args(argv):
    branch = os.environ.get("SC_BRANCH", DEFAULT_BRANCH)
    rest = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--branch" and i + 1 < len(argv):
            branch = argv[i + 1]
            i += 2
            continue
        if a.startswith("--branch="):
            branch = a.split("=", 1)[1]
        else:
            rest.append(a)
        i += 1
    return branch, rest


def main() -> int:
    # В `colab exec` sys.argv принадлежит ядру Jupyter, а не нам: тогда берём только переменные окружения
    argv = sys.argv[1:]
    if argv and argv[0] == "-f":
        argv = []
    branch, pipe_args = parse_args(argv)
    pipe_args += shlex.split(os.environ.get("SC_ARGS", ""))
    if os.environ.get("SC_BOOKS"):
        pipe_args += ["--books", *shlex.split(os.environ["SC_BOOKS"])]

    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    try:
        say(f"ветка {branch}, аргументы пайплайна: {pipe_args}")
        try:
            stream(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        except OSError:
            say("nvidia-smi не найден: похоже, сессия без GPU (нужен --gpu L4, A100 или T4)")
        if os.path.isdir(CODE_DIR):
            shutil.rmtree(CODE_DIR)
        rc = stream(["git", "clone", "--depth", "1", "--branch", branch, REPO_URL, CODE_DIR])
        if rc != 0:
            say("не удалось склонировать репозиторий")
            return rc
        rc = stream([sys.executable, "-m", "pip", "install", "-q", *PIP_PACKAGES])
        if rc != 0:
            say("не удалось поставить пакеты")
            return rc
        env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                   TRANSFORMERS_VERBOSITY="warning", TOKENIZERS_PARALLELISM="false")
        rc = stream([sys.executable, "-u", f"{CODE_DIR}/pipeline_v2.py", "--workdir", WORKDIR, *pipe_args], env=env)
        if rc == 0:
            say(f"Готово. Скачай результаты: colab download -s <имя сессии> {WORKDIR}/results.tar.gz results.tar.gz")
        else:
            say(f"пайплайн завершился с кодом {rc}, логи выше")
        return rc
    finally:
        stop.set()


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
