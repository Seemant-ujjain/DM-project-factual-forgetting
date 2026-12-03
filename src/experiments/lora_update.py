"""One independent counterfactual LoRA update -> forgetting labels for its neighbors.

Each update:
  1. loads the frozen base model fresh (so updates never interact),
  2. trains a new LoRA adapter on 150 counterfactual paraphrases + 400 neutral facts + 100 OOD,
  3. checks the edit was learned (held-out paraphrases) and control accuracy,
  4. re-asks the sampled neighbor facts with the same prompt/decoding/scoring,
  5. writes data/processed/updates/<update_id>/{labels.parquet, summary.json, train_log.json}.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.common import CHECKPOINTS, DATA, UPDATES, save_json, set_seed
from src.experiments import qa_eval
from src.experiments.targets import out_of_domain_items, paraphrase_sets


def build_training_mix(target, neutral: pd.DataFrame, cfg, rng) -> tuple[list, list]:
    """Returns (train_examples, heldout_questions); examples are (question, answer)."""
    lc = cfg["lora"]
    # Name variants of the subject, most natural first: the name used in this fact's own row,
    # the most common name in the data, then the canonical label and aliases.
    aliases = target.get("subject_aliases")
    aliases = [] if aliases is None else list(aliases)        # parquet gives a numpy array
    first = [target.get("representative_subject"), target.get("subject_display"), target["subject"]]
    names = [n for n in dict.fromkeys([*first, *aliases]) if isinstance(n, str) and n.strip()][:3]
    para, held = paraphrase_sets(target, target["cf_label"], names, lc["n_paraphrases"],
                                 lc["n_heldout_paraphrases"], rng)
    neu = neutral.sample(n=min(lc["n_neutral"], len(neutral)), random_state=int(rng.integers(1e9)))
    neutral_ex = list(zip(neu["question"], neu["answer"]))
    ood_path = DATA.parent / "raw" / "ood_qa.jsonl"
    if ood_path.exists():
        ood_all = pd.read_json(ood_path, lines=True)
        ood_all = ood_all.sample(n=min(lc["n_ood"], len(ood_all)), random_state=int(rng.integers(1e9)))
        ood = list(zip(ood_all["question"], ood_all["answer"]))
    else:
        ood = out_of_domain_items(lc["n_ood"], np.random.default_rng(cfg["seed"]))  # same OOD set every update
    examples = para + neutral_ex + ood
    rng.shuffle(examples)
    return examples, held


def _encode(tokenizer, question, answer):
    prompt = qa_eval.render_prompt(tokenizer, question)
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    a = tokenizer(answer + (tokenizer.eos_token or ""), add_special_tokens=False)["input_ids"]
    return p + a, [-100] * len(p) + a


def train_lora(model, tokenizer, examples, cfg, log_every: int = 50):
    """Plain PyTorch loop (avoids Trainer version differences). Returns (peft_model, log)."""
    import torch
    from peft import LoraConfig, get_peft_model

    lc = cfg["lora"]
    peft_cfg = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                          target_modules=lc["target_modules"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, peft_cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:                       # train adapter weights in fp32 for stability
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=lc["learning_rate"])
    enc = [_encode(tokenizer, q, a) for q, a in examples]
    pad = tokenizer.pad_token_id
    log = {"epoch_loss": [], "steps": 0}
    model.train()
    bs = lc["batch_size"]
    order_rng = np.random.default_rng(cfg["seed"])
    for epoch in range(lc["max_epochs"]):
        order = order_rng.permutation(len(enc))
        losses = []
        for i in range(0, len(order), bs):
            batch = [enc[j] for j in order[i:i + bs]]
            L = max(len(x) for x, _ in batch)
            ids = torch.full((len(batch), L), pad)
            lab = torch.full((len(batch), L), -100)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            for k, (x, y) in enumerate(batch):
                ids[k, :len(x)] = torch.tensor(x)
                lab[k, :len(y)] = torch.tensor(y)
                att[k, :len(x)] = 1
            dev = model.device if hasattr(model, "device") else "cpu"
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=torch.cuda.is_available()):
                out = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(out.loss.item())
            log["steps"] += 1
        mean = float(np.mean(losses))
        log["epoch_loss"].append(mean)
        print(f"  epoch {epoch + 1}: loss {mean:.5f}")
        if mean < lc["early_stop_loss"]:
            break
    model.eval()
    return model, log


def run_one_update(update_id: str, cfg, model_loader=None, save_adapter: bool = True) -> dict:
    """Run a single update end to end. `model_loader()` must return a FRESH (model, tokenizer)."""
    set_seed(cfg["seed"])
    # deterministic per update (Python's hash() of strings changes between runs)
    rng = np.random.default_rng([cfg["seed"], int(update_id.lstrip("U"))])
    out_dir = UPDATES / update_id
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = pd.read_parquet(DATA / "targets.parquet").set_index("update_id")
    target = targets.loc[update_id].copy()
    pairs = pd.read_parquet(DATA / "eval_pairs.parquet")
    pairs = pairs[pairs["update_id"] == update_id]
    cache = pd.read_parquet(DATA / "baseline_cache.parquet").set_index("edge_id")
    control = pd.read_parquet(DATA / "control_questions.parquet")
    if cfg["lora"].get("neutral_source", "far") == "known":
        known = cache[cache["correct"] & cache["role"].eq("stratified")
                      & ~cache.index.isin(control["edge_id"])]
        neutral = pd.DataFrame({"question": known["question"].to_numpy(),
                                "answer": known["pred"].to_numpy()})
    else:
        neutral = pd.read_parquet(DATA / "neutral_facts.parquet")
        neutral = neutral[neutral["update_id"] == update_id]

    if model_loader is None:
        model_loader = lambda: qa_eval.load_model(cfg["baseline"]["model_name"], cfg["baseline"]["dtype"])
    t0 = time.time()
    model, tok = model_loader()
    examples, held = build_training_mix(target, neutral, cfg, rng)
    true_answer = target.get("true_answer", target["object_node_label"])
    print(f"[{update_id}] {target['subject']} / {target['relation']}: "
          f"{true_answer} -> {target['cf_label']}  ({len(examples)} examples)")
    model, log = train_lora(model, tok, examples, cfg)

    bc, lc = cfg["baseline"], cfg["lora"]
    gen = lambda qs, d: qa_eval.generate_answers(model, tok, list(qs), bc["batch_size"], bc["max_new_tokens"], d)

    # 1) edit success on held-out paraphrases
    held_pred = gen(held, "held-out")
    cf_golds = target.get("cf_golds")
    cf_golds = sorted({target["cf_label"], target["cf_label"].split(",")[0]}) if cf_golds is None else list(cf_golds)
    success = float(np.mean([qa_eval.is_correct(p, cf_golds) for p in held_pred])) if held else float("nan")

    # 2) control accuracy (all control questions were answered correctly by M0)
    c_pred = gen(control["question"], "control")
    c_ok = [qa_eval.is_correct(p, list(g), d) for p, g, d in zip(c_pred, control["golds"], control["is_date"])]
    control_acc = float(np.mean(c_ok))

    # 3) labels for neighbors
    q = cache.loc[pairs["edge_id"]]
    post = gen(q["question"], "neighbors")
    post_ok = [qa_eval.is_correct(p, list(g), d) for p, g, d in zip(post, q["golds"], q["is_date"])]
    labels = pairs[["update_id", "target_edge_id", "edge_id", "hop"]].copy()
    labels["pre_pred"] = q["pred"].to_numpy()
    labels["post_pred"] = post
    labels["forgotten"] = (~np.array(post_ok)).astype(int)     # y = 1 forgotten, 0 retained
    labels["says_counterfactual"] = [qa_eval.is_correct(p, cf_golds) for p in post]

    summary = {
        "update_id": update_id, "target_edge_id": int(target["edge_id"]),
        "relation": target["relation"], "subject": target["subject"],
        "true_object": true_answer, "counterfactual": target["cf_label"],
        "n_train": len(examples), "epochs": len(log["epoch_loss"]),
        "final_loss": log["epoch_loss"][-1], "edit_success": success,
        "control_acc_after": control_acc,
        "edit_learned": bool(success >= lc["success_threshold"]),
        "control_flag": bool(1.0 - control_acc > lc["control_drop_flag"]),
        "n_pairs": len(labels), "flip_rate": float(labels["forgotten"].mean()) if len(labels) else None,
        "minutes": round((time.time() - t0) / 60, 2),
    }
    labels.to_parquet(out_dir / "labels.parquet", index=False)
    save_json(summary, out_dir / "summary.json")
    save_json({"train_log": log, "heldout": list(zip(held, held_pred)),
               "control": list(zip(control["question"], c_pred, c_ok))}, out_dir / "train_log.json")
    if save_adapter:
        model.save_pretrained(CHECKPOINTS / update_id)
    print(f"[{update_id}] success={success:.2f} control={control_acc:.2f} "
          f"flip_rate={summary['flip_rate']}")
    del model
    try:
        import gc, torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass
    return summary


def collect_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge all finished updates -> (labels, summaries). Saves labels.parquet."""
    summaries, labels = [], []
    for d in sorted(UPDATES.glob("U*")):
        if (d / "summary.json").exists():
            summaries.append(json.loads((d / "summary.json").read_text()))
            labels.append(pd.read_parquet(d / "labels.parquet"))
    if not summaries:
        return pd.DataFrame(), pd.DataFrame()
    S = pd.DataFrame(summaries)
    L = pd.concat(labels, ignore_index=True).merge(
        S[["update_id", "edit_learned", "control_flag"]], on="update_id")
    L.to_parquet(DATA / "labels.parquet", index=False)
    S.to_csv(DATA / "update_summaries.csv", index=False)
    return L, S
