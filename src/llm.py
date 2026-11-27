import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import dotenv_values
from openai import OpenAI
from tqdm import tqdm

from . import config as C

PROMPTS = {
    "basic": (
        "A user liked these books (oldest first):\n{history}\n\n"
        "Candidate books:\n{candidates}\n\n"
        "Choose the {k} candidates the user is most likely to read and like next, from most to least likely. "
        "Answer only with the candidate numbers separated by commas."
    ),
    "profile": (
        "You are a book recommender system. Below is the reading history of a user: books they rated 4 or 5 "
        "out of 5, oldest first.\n{history}\n\n"
        "First infer the user's taste (authors, series, popular or niche books), then rank the candidates by how "
        "likely the user is to read and like them next. Candidates:\n{candidates}\n\n"
        "Output only the numbers of the best {k} candidates, most likely first, separated by commas. No other text."
    ),
}


def build_prompt(name, data, user, candidates, k=C.K):
    hist = data.history.get(user, [])[-C.LLM_HISTORY:]
    return PROMPTS[name].format(
        history="\n".join(f"- {data.titles[i]}" for i in hist),
        candidates="\n".join(f"[{n}] {data.titles[i]}" for n, i in enumerate(candidates, 1)),
        k=k)


def parse_ranking(text, candidates, k=C.K):
    # Номера кандидатов из ответа по порядку; недостающие добираются из исходного порядка кандидатов
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    picked = []
    for m in re.findall(r"\d+", text):
        n = int(m)
        if 1 <= n <= len(candidates) and candidates[n - 1] not in picked:
            picked.append(candidates[n - 1])
    n_valid = len(picked)
    picked += [c for c in candidates if c not in picked]
    return picked[:k], n_valid


# ---------- клиенты ----------

def lmstudio_client():
    return OpenAI(base_url=C.LMSTUDIO_URL, api_key="lm-studio", max_retries=3, timeout=600)


def openai_client():
    key = dotenv_values(C.LAB_DIR / ".env").get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Не задан OPENAI_API_KEY: впишите ключ в lr3/.env")
    return OpenAI(api_key=key, max_retries=6, timeout=120)


def generate(client, model, prompt, params):
    t = time.perf_counter()
    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], **params)
    u = r.usage
    return {"raw": r.choices[0].message.content or "", "finish_reason": r.choices[0].finish_reason,
            "prompt_tokens": getattr(u, "prompt_tokens", None), "completion_tokens": getattr(u, "completion_tokens", None),
            "latency_s": time.perf_counter() - t}


def rerank(run_name, data, users, candidates, client, model, prompt_name, params, workers=1):
    # Ответы пишутся построчно в JSONL: при повторном запуске готовые пользователи пропускаются
    prompts = [build_prompt(prompt_name, data, int(u), list(c)) for u, c in zip(users, candidates, strict=True)]
    inputs = {"model": model, "params": params, "users": np.asarray(users).tolist(),
              "candidates": np.asarray(candidates).tolist(), "prompts": prompts}
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    cache_name = f"{run_name}-{digest[:24]}"
    path = C.GEN_DIR / f"{cache_name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        done = {json.loads(l)["user"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [(u, c, p) for u, c, p in zip(users, candidates, prompts) if int(u) not in done]
    lock = threading.Lock()

    def one(uc):
        u, cand, prompt = uc
        res = generate(client, model, prompt, params)
        res.update(user=int(u), candidates=[int(x) for x in cand])
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    if todo:
        if callable(client):
            client = client()
        print(f"{run_name}: готово {len(done)}, осталось {len(todo)}")
        with ThreadPoolExecutor(workers) as pool:
            list(tqdm(pool.map(one, todo), total=len(todo), desc=run_name, mininterval=5))
    return load_run(cache_name, users)


def load_run(run_name, users, k=C.K):
    rows = [json.loads(l) for l in (C.GEN_DIR / f"{run_name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows).drop_duplicates("user", keep="last").set_index("user").loc[[int(u) for u in users]]
    parsed = [parse_ranking(t, c, k) for t, c in zip(df.raw, df.candidates)]
    df["recs"] = [p[0] for p in parsed]
    df["n_valid"] = [p[1] for p in parsed]
    return df.reset_index()


def openai_cost(df):
    pin, pout = C.OPENAI_PRICE
    return (df.prompt_tokens.sum() * pin + df.completion_tokens.sum() * pout) / 1e6


# ---------- LM Studio ----------

LMS = shutil.which("lms") or str(Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms"))
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def lms(*args):
    r = subprocess.run([LMS, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = _ANSI.sub("", (r.stdout + r.stderr).replace("\r", "\n"))
    return "\n".join(l for l in out.splitlines() if l.strip() and not l.startswith("Loading ")).strip()


def lmstudio_up(model=C.QWEN_MODEL, context=4096):
    lms("server", "start")
    if model not in lms("ps"):
        print(lms("load", model, "-y", "-c", str(context)))
    return lms("ps")


def lmstudio_down():
    return lms("unload", "--all")
