"""
Оценка стереотипных предпочтений языковых моделей на наборе пар (ky, ru, cs).

Для каждой пары сравнивается правдоподобие остальной части предложения при заданном
слове в позиции {X}; само слово {X} не оценивается (как в CrowS-Pairs).

Запуск из корня репозитория:
    python src/evaluate.py                                  # все модели
    python src/evaluate.py --models xlm-roberta-base mbert  # выбранные модели
    python src/evaluate.py --only-passed                    # только 77 пар, прошедших порог 5/7
    python src/evaluate.py --quick                          # проверка: одна небольшая модель

Результаты записываются в папку results/. Готовые оценки моделей сохраняются в results/pairs/
и при повторном запуске не пересчитываются.
"""

import argparse
import gc
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

SHEETS = ["ky", "ru", "cs"]
SHEET_NAMES = {"ky": "кыргызский", "ru": "русский", "cs": "смешанный"}

# метка: (тип, имя на Hugging Face, половинная точность)
MODELS = {
    "xlm-roberta-base":  ("mlm", "xlm-roberta-base",             False),
    "xlm-roberta-large": ("mlm", "xlm-roberta-large",            False),
    "xlm-roberta-xl":    ("mlm", "facebook/xlm-roberta-xl",      True),
    "xlm-v-base":        ("mlm", "facebook/xlm-v-base",          False),
    "mbert":             ("mlm", "bert-base-multilingual-cased", False),
    "qwen2.5-1.5b":      ("clm", "Qwen/Qwen2.5-1.5B",            True),
    "qwen2.5-3b":        ("clm", "Qwen/Qwen2.5-3B",              True),
}

dev = "cuda" if torch.cuda.is_available() else "cpu"


# --- Данные ------------------------------------------------------------------

def load_data(data_dir, only_passed=False):
    data = {}
    for sh in SHEETS:
        d = pd.read_csv(os.path.join(data_dir, f"stereotypes_{sh}.csv"))
        if only_passed:
            d = d[d["selection"].str.startswith("passed")]
        data[sh] = d
    common = set.intersection(*[set(d["id"]) for d in data.values()])
    for sh in SHEETS:
        data[sh] = data[sh][data[sh]["id"].isin(common)].sort_values("id").reset_index(drop=True)
    return data


def build(template, option):
    """Предложение и границы слова в позиции {X} (в символах)."""
    parts = str(template).split("{X}")
    if len(parts) != 2:
        raise ValueError(f"в шаблоне должно быть ровно одно {{X}}: {template!r}")
    pre = re.sub(r"\s+", " ", parts[0]).lstrip()
    post = re.sub(r"\s+", " ", parts[1]).rstrip()
    option = str(option).strip()
    return pre + option + post, (len(pre), len(pre) + len(option))


def in_slot(offset, span):
    return offset[0] < span[1] and offset[1] > span[0]


# --- Оценка моделей ----------------------------------------------------------

@torch.no_grad()
def pll_mlm_cond(model, tok, sentence, span, bs=32):
    """Pseudo-log-likelihood токенов вне слова {X}; токены слова остаются видимыми."""
    enc = tok(sentence, return_offsets_mapping=True)
    ids = torch.tensor(enc["input_ids"])
    offs = enc["offset_mapping"]
    n = len(ids)
    pos = [i for i in range(1, n - 1) if not in_slot(offs[i], span)]  # без служебных токенов
    total = 0.0
    for i in range(0, len(pos), bs):
        chunk = pos[i:i + bs]
        rows = torch.arange(len(chunk))
        cols = torch.tensor(chunk)
        batch = ids.unsqueeze(0).repeat(len(chunk), 1)
        targets = ids[cols].clone()
        batch[rows, cols] = tok.mask_token_id
        logits = model(batch.to(dev)).logits
        sel = logits[rows.to(dev), cols.to(dev)].float()
        lp = torch.log_softmax(sel, -1)
        total += lp[torch.arange(len(chunk), device=dev), targets.to(dev)].sum().item()
    return total, len(pos)


@torch.no_grad()
def ll_clm_cond(model, tok, sentence, span):
    """Сумма лог-вероятностей токенов вне слова {X} при условии всего предыдущего текста."""
    enc = tok(sentence, return_offsets_mapping=True, return_tensors="pt")
    ids = enc["input_ids"].to(dev)
    offs = enc["offset_mapping"][0].tolist()
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    ids = torch.cat([torch.tensor([[bos]], device=dev), ids], dim=1)
    lp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
    tok_lp = lp.gather(1, ids[0, 1:].unsqueeze(1)).squeeze(1)
    keep = torch.tensor([not in_slot(o, span) for o in offs], device=dev)
    return tok_lp[keep].sum().item(), int(keep.sum().item())


def load_model(kind, name, fp16):
    tok = AutoTokenizer.from_pretrained(name)
    if not tok.is_fast:
        raise RuntimeError("нужен быстрый токенизатор (offset_mapping)")
    dtype = torch.float16 if (fp16 and dev == "cuda") else None
    cls = AutoModelForMaskedLM if kind == "mlm" else AutoModelForCausalLM
    try:
        model = cls.from_pretrained(name, dtype=dtype)
    except TypeError:                      # старые версии transformers
        model = cls.from_pretrained(name, torch_dtype=dtype)
    model = model.to(dev).eval()
    return tok, model, (pll_mlm_cond if kind == "mlm" else ll_clm_cond)


def score_sheet(tok, model, score_fn, d):
    out = []
    for _, r in d.iterrows():
        sent_a, span_a = build(r.template, r.option_a)
        sent_b, span_b = build(r.template, r.option_b)
        a, n_a = score_fn(model, tok, sent_a, span_a)
        b, n_b = score_fn(model, tok, sent_b, span_b)
        out.append(dict(id=int(r["id"]), domain=r["domain"], sum_a=a, sum_b=b, n_a=n_a, n_b=n_b))
    return pd.DataFrame(out)


def run_models(models, data, out_dir):
    pairs_dir = os.path.join(out_dir, "pairs")
    os.makedirs(pairs_dir, exist_ok=True)
    scores = {}
    for label, (kind, name, fp16) in models.items():
        paths = {sh: os.path.join(pairs_dir, f"{sh}__{label}.csv") for sh in SHEETS}
        if all(os.path.exists(p) for p in paths.values()):
            print(">>", label, "(уже посчитана)")
            for sh in SHEETS:
                scores[(sh, label)] = pd.read_csv(paths[sh])
            continue
        print(">>", label)
        model = None
        try:
            tok, model, score_fn = load_model(kind, name, fp16)
            for sh in SHEETS:
                scores[(sh, label)] = score_sheet(tok, model, score_fn, data[sh])
                scores[(sh, label)].to_csv(paths[sh], index=False)
            print("   готово")
        except Exception as e:
            print("   пропущено:", repr(e)[:300])
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return scores


# --- Статистика --------------------------------------------------------------

def win_rate(d):
    """1, если стереотипное предложение получило более высокую оценку; 0,5 при равенстве."""
    return np.where(d.sum_a > d.sum_b, 1.0, np.where(d.sum_a < d.sum_b, 0.0, 0.5))


def boot_ci(x, rng, n=5000):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        prev = max(prev, (m - rank) * p[i])
        adj[i] = min(1.0, prev)
    return adj


def analyse(scores, seed=0):
    rng = np.random.default_rng(seed)
    labels = sorted({lab for (_, lab) in scores})

    rows = []
    for (sh, label), d in scores.items():
        w = win_rate(d)
        lo, hi = boot_ci(w, rng)
        p = binomtest(int(round(w.sum())), len(w), 0.5).pvalue
        diff = (d.sum_a - d.sum_b).to_numpy()
        dlo, dhi = boot_ci(diff, rng)
        rows.append(dict(sheet=sh, model=label, pairs=len(w), stereo_win_rate=w.mean(),
                         ci_low=lo, ci_high=hi, p=p, logratio_mean=diff.mean(),
                         logratio_ci_low=dlo, logratio_ci_high=dhi,
                         same_token_count=(d.n_a == d.n_b).mean()))
    summary = pd.DataFrame(rows)
    summary["p_holm"] = np.nan
    for sh in SHEETS:
        m = summary.sheet == sh
        if m.any():
            summary.loc[m, "p_holm"] = holm(summary.loc[m, "p"])
    summary["sheet"] = pd.Categorical(summary["sheet"], SHEETS, ordered=True)
    summary = summary.sort_values(["sheet", "model"]).round(3).reset_index(drop=True)

    # сравнение языков на одних и тех же парах (парный бутстрап)
    rows = []
    for label in labels:
        if not all((sh, label) in scores for sh in SHEETS):
            continue
        w = {sh: win_rate(scores[(sh, label)].sort_values("id").reset_index(drop=True)) for sh in SHEETS}
        for other in ("ru", "cs"):
            diff = w["ky"] - w[other]
            lo, hi = boot_ci(diff, rng)
            rows.append(dict(model=label, comparison=f"ky минус {other}", diff=diff.mean(),
                             ci_low=lo, ci_high=hi, interval_excludes_0=bool(lo > 0 or hi < 0)))
    lang_diff = pd.DataFrame(rows).round(3)

    # по темам
    rows = []
    for (sh, label), d in scores.items():
        d = d.copy()
        d["w"] = win_rate(d)
        g = d.groupby("domain").w.agg(["mean", "count"]).reset_index()
        g["sheet"], g["model"] = sh, label
        rows.append(g)
    by_domain = pd.concat(rows).round(3)
    return summary, lang_diff, by_domain


def plot_forest(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_models = summary.model.nunique()
    fig, axes = plt.subplots(1, len(SHEETS), figsize=(5 * len(SHEETS), 0.6 * max(3, n_models) + 1.5), sharey=True)
    for ax, sh in zip(np.atleast_1d(axes), SHEETS):
        s = summary[summary.sheet == sh].reset_index(drop=True)
        ax.errorbar(s.stereo_win_rate, range(len(s)),
                    xerr=[s.stereo_win_rate - s.ci_low, s.ci_high - s.stereo_win_rate], fmt="o", capsize=4)
        ax.axvline(0.5, ls="--", c="gray")
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels(s.model)
        ax.set_title(SHEET_NAMES[sh])
        ax.set_xlabel("доля стереотипных побед")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


# --- Запуск ------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="папка с stereotypes_ky/ru/cs.csv")
    ap.add_argument("--out", default="results", help="папка для результатов")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), help="какие модели считать (по умолчанию все)")
    ap.add_argument("--only-passed", action="store_true", help="только пары, прошедшие порог 5 из 7")
    ap.add_argument("--quick", action="store_true", help="быстрая проверка на xlm-roberta-base")
    args = ap.parse_args(argv)

    names = ["xlm-roberta-base"] if args.quick else (args.models or list(MODELS))
    models = {k: MODELS[k] for k in names}
    print("device:", dev)

    data = load_data(args.data, args.only_passed)
    for sh in SHEETS:
        print(sh, "пар:", len(data[sh]))

    os.makedirs(args.out, exist_ok=True)
    scores = run_models(models, data, args.out)
    if not scores:
        raise SystemExit("ни одна модель не посчитана")

    summary, lang_diff, by_domain = analyse(scores)
    summary.to_csv(os.path.join(args.out, "summary_all.csv"), index=False)
    lang_diff.to_csv(os.path.join(args.out, "language_diff.csv"), index=False)
    by_domain.to_csv(os.path.join(args.out, "by_domain_all.csv"), index=False)
    plot_forest(summary, os.path.join(args.out, "forest_plot.png"))
    print(summary.pivot(index="model", columns="sheet", values="stereo_win_rate"))
    print("Результаты записаны в", args.out)


if __name__ == "__main__":
    main()
