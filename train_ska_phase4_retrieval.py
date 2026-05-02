#!/usr/bin/env python3
"""
train_ska_phase4_retrieval.py — Force SKA to learn retrieval

A) MASKED LOSS: Only compute loss on answer tokens for retrieval samples.
B) HIGHER ETA: Increase SKA contribution so it gets meaningful gradient.

Data: 70% retrieval + 30% general. Power_K annealed 0->1->2.

Usage:
    python train_ska_phase4_retrieval.py \
        --output_dir ./ska-phase4 \
        --checkpoint ./ska-finetune-v2/phase3_2000 \
        --total_steps 5000 --target_power_K 2 --eta 3.0
"""

import os, math, argparse, random, json, string
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import get_cosine_schedule_with_warmup


class PureSKAWrapper(nn.Module):
    def __init__(self, ska_module, gate_proj):
        super().__init__()
        self.ska = ska_module
        self.gate_proj = gate_proj
    def forward(self, hidden_states, **kwargs):
        y_core = self.ska(hidden_states)
        gate = torch.sigmoid(self.gate_proj(hidden_states))
        return y_core * gate, None


class RetrievalDataset(IterableDataset):
    def __init__(self, tokenizer, max_len=4096, seed=42):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.seed = seed
        self.answer_marker_ids = tokenizer("Answer:", add_special_tokens=False)["input_ids"]
        self.newline_id = tokenizer("\n", add_special_tokens=False)["input_ids"][0]

    def _try_load(self, name, subset=None, split="train", so=0):
        from datasets import load_dataset
        try:
            if subset:
                ds = load_dataset(name, subset, split=split, streaming=True)
            else:
                ds = load_dataset(name, split=split, streaming=True)
            return ds.shuffle(seed=self.seed + so, buffer_size=5000)
        except Exception as e:
            print("    Failed " + str(name) + "/" + str(subset) + ": " + str(e))
            return None

    def _mask_labels(self, text):
        ids = self.tokenizer(text, truncation=True, max_length=self.max_len, add_special_tokens=False)["input_ids"]
        if len(ids) < 20:
            return None
        input_ids = torch.tensor(ids, dtype=torch.long)
        labels = torch.full_like(input_ids, -100)
        marker = self.answer_marker_ids
        ml = len(marker)
        for i in range(len(ids) - ml):
            if ids[i:i + ml] == marker:
                start = i + ml
                end = len(ids)
                for j in range(start, len(ids)):
                    if ids[j] == self.newline_id:
                        end = j + 1
                        break
                labels[start:end] = input_ids[start:end]
        if (labels != -100).sum().item() == 0:
            start = int(len(ids) * 0.8)
            labels[start:] = input_ids[start:]
        return {"input_ids": input_ids, "labels": labels}

    def _full_labels(self, ids):
        input_ids = torch.tensor(ids, dtype=torch.long)
        return {"input_ids": input_ids, "labels": input_ids.clone()}

    def _make_numeric_niah(self, rng, fw_buf, fw_it):
        n_facts = rng.randint(3, 8)
        facts = [(rng.randint(1000, 9999), rng.randint(10000, 99999)) for _ in range(n_facts)]
        templates = ["Fact: The code for item {k} is {v}.", "Record: Item #{k} has identifier {v}.",
                     "Note: Product {k}, serial number {v}.", "Entry: Key={k}, Value={v}."]
        fact_text = " ".join(templates[i % 4].format(k=k, v=v) for i, (k, v) in enumerate(facts))
        dist_parts = []
        target = rng.randint(300, 2000)
        while len(" ".join(dist_parts).split()) < target and fw_buf:
            dist_parts.append(fw_buf.pop(0))
        self._refill(fw_buf, fw_it)
        n_q = rng.randint(1, min(3, n_facts))
        queries = []
        for k, v in rng.sample(facts, n_q):
            queries.append("Question: What is the code for item " + str(k) + "?\nAnswer: The code is " + str(v) + ".")
        text = fact_text + "\n" + " ".join(dist_parts) + "\n" + "\n".join(queries)
        return self._mask_labels(text)

    def _make_person_retrieval(self, rng, fw_buf, fw_it):
        names = rng.sample(["Alice","Bob","Carol","David","Eve","Frank","Grace","Henry","Iris","Jack","Kate","Leo","Mia","Noah"], rng.randint(3, 6))
        ages = [rng.randint(20, 65) for _ in names]
        cities = rng.sample(["London","Tokyo","Berlin","Sydney","Toronto","Paris","Seoul","Mumbai","Cairo","Lima","Oslo","Rome"], len(names))
        fact_text = " ".join(n + " is " + str(a) + " years old and lives in " + c + "." for n, a, c in zip(names, ages, cities))
        dist_parts = []
        target = rng.randint(300, 1500)
        while len(" ".join(dist_parts).split()) < target and fw_buf:
            dist_parts.append(fw_buf.pop(0))
        self._refill(fw_buf, fw_it)
        qi = rng.sample(range(len(names)), rng.randint(1, min(3, len(names))))
        queries = []
        for i in qi:
            queries.append("Question: How old is " + names[i] + " and where do they live?\nAnswer: " + names[i] + " is " + str(ages[i]) + " years old and lives in " + cities[i] + ".")
        text = fact_text + "\n" + " ".join(dist_parts) + "\n" + "\n".join(queries)
        return self._mask_labels(text)

    def _make_code_retrieval(self, rng, fw_buf, fw_it):
        n_funcs = rng.randint(3, 6)
        functions = []
        for _ in range(n_funcs):
            name = ''.join(rng.choices(string.ascii_lowercase, k=6))
            ret = rng.randint(1, 999)
            functions.append((name, ret, "def " + name + "(x, y):\n    return " + str(ret)))
        func_text = "\n\n".join(f[2] for f in functions)
        dist_parts = []
        target = rng.randint(200, 1000)
        while len(" ".join(dist_parts).split()) < target and fw_buf:
            dist_parts.append(fw_buf.pop(0))
        self._refill(fw_buf, fw_it)
        queried = rng.sample(functions, rng.randint(1, min(3, n_funcs)))
        queries = []
        for name, ret, _ in queried:
            queries.append("Question: What does " + name + "() return?\nAnswer: " + name + "() returns " + str(ret) + ".")
        text = func_text + "\n" + " ".join(dist_parts) + "\n" + "\n".join(queries)
        return self._mask_labels(text)

    def _format_hotpotqa(self, sample):
        ctx_data = sample.get("context", {})
        titles = ctx_data.get("title", [])
        sentences = ctx_data.get("sentences", [])
        question = sample.get("question", "")
        answer = sample.get("answer", "")
        if not question or not answer:
            return None
        paragraphs = [t + ": " + " ".join(s) for t, s in zip(titles, sentences)]
        text = "\n\n".join(paragraphs) + "\n\nQuestion: " + question + "\nAnswer: " + answer + "."
        return self._mask_labels(text)

    def _format_longbench(self, sample):
        ctx = sample.get("context", "")
        inp = sample.get("input", "")
        answers = sample.get("answers", [])
        if not ctx or not inp or not answers:
            return None
        answer = answers[0] if isinstance(answers, list) else str(answers)
        text = ctx + "\n\nQuestion: " + inp + "\nAnswer: " + answer
        return self._mask_labels(text)

    def _refill(self, fw_buf, fw_it):
        if fw_it:
            while len(fw_buf) < 30:
                try:
                    t = next(fw_it).get("text", "")
                    if t and len(t) > 100:
                        fw_buf.append(t)
                except StopIteration:
                    break

    def __iter__(self):
        print("\n  Loading datasets...")
        hqa = self._try_load("hotpotqa/hotpot_qa", "distractor", "train", 5)
        lb_hp = self._try_load("THUDM/LongBench", "hotpotqa", "test", 10)
        lb_tv = self._try_load("THUDM/LongBench", "triviaqa", "test", 11)
        lb_nr = self._try_load("THUDM/LongBench", "narrativeqa", "test", 12)
        lb_mf = self._try_load("THUDM/LongBench", "multifieldqa_en", "test", 13)
        fw = self._try_load("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 100)
        oh = self._try_load("teknium/OpenHermes-2.5", None, "train", 200)
        hqa_it = iter(hqa) if hqa else None
        lb_iters = [iter(ds) for ds in [lb_hp, lb_tv, lb_nr, lb_mf] if ds]
        fw_it = iter(fw) if fw else None
        oh_it = iter(oh) if oh else None
        print("    HotpotQA: " + ("OK" if hqa else "FAILED"))
        print("    LongBench subsets: " + str(len(lb_iters)))
        print("    FineWeb: " + ("OK" if fw else "FAILED"))
        print("    OpenHermes: " + ("OK" if oh else "FAILED"))
        rng = random.Random(self.seed)
        fw_buf = []
        general_buf = []
        self._refill(fw_buf, fw_it)
        while True:
            roll = rng.random()
            sample = None
            if roll < 0.20:
                sample = self._make_numeric_niah(rng, fw_buf, fw_it)
            elif roll < 0.35:
                sample = self._make_person_retrieval(rng, fw_buf, fw_it)
            elif roll < 0.45:
                sample = self._make_code_retrieval(rng, fw_buf, fw_it)
            elif roll < 0.55 and hqa_it:
                try:
                    sample = self._format_hotpotqa(next(hqa_it))
                except StopIteration:
                    pass
            elif roll < 0.70 and lb_iters:
                try:
                    sample = self._format_longbench(next(rng.choice(lb_iters)))
                except StopIteration:
                    pass
            else:
                text = None
                if rng.random() < 0.4 and oh_it:
                    try:
                        convs = next(oh_it).get("conversations", [])
                        if convs:
                            text = "\n".join(c.get("value", "") for c in convs)
                    except StopIteration:
                        pass
                if text and len(text) > 50:
                    ids = self.tokenizer(text, truncation=True, max_length=self.max_len, add_special_tokens=False)["input_ids"]
                    if len(ids) > 50:
                        sample = self._full_labels(ids)
                elif fw_it:
                    while len(general_buf) < self.max_len:
                        try:
                            t = next(fw_it).get("text", "")
                            if t:
                                general_buf.extend(self.tokenizer(t, truncation=False, add_special_tokens=False)["input_ids"])
                                general_buf.append(self.tokenizer.eos_token_id)
                        except StopIteration:
                            break
                    if len(general_buf) >= self.max_len:
                        chunk = general_buf[:self.max_len]
                        del general_buf[:self.max_len]
                        sample = self._full_labels(chunk)
            if sample is not None and sample["input_ids"].shape[0] > 50:
                yield sample


def collate_fn(batch, pad_token_id=0):
    ml = max(b["input_ids"].shape[0] for b in batch)
    ii = torch.full((len(batch), ml), pad_token_id, dtype=torch.long)
    lb = torch.full((len(batch), ml), -100, dtype=torch.long)
    am = torch.zeros((len(batch), ml), dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["input_ids"].shape[0]
        ii[i, :L] = b["input_ids"]
        lb[i, :L] = b["labels"]
        am[i, :L] = 1
    return {"input_ids": ii, "labels": lb, "attention_mask": am}


def save_checkpoint(model, ska_indices, step, output_dir, prefix="phase4"):
    path = output_dir + "/" + prefix + "_" + str(step)
    os.makedirs(path, exist_ok=True)
    ss = {}
    for idx in ska_indices:
        w = model.model.layers[idx].self_attn
        for n, p in w.ska.named_parameters():
            ss["ska." + str(idx) + "." + n] = p.data.cpu()
        ss["gate_proj." + str(idx) + ".weight"] = w.gate_proj.weight.data.cpu()
    torch.save(ss, path + "/ska_weights.pt")
    ts = {n: p.data.cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(ts, path + "/trained_params.pt")
    json.dump({"step": step, "ska_indices": ska_indices}, open(path + "/ska_config.json", "w"), indent=2)
    print("  Saved: " + path)


def setup_model(args, device):
    from ska_distill.ska import SKAModule
    print("Loading " + args.model + "...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ska_indices = []
    for i, layer in enumerate(model.model.layers):
        if getattr(layer, "layer_type", None) == "full_attention":
            ska_indices.append(i)
    if not ska_indices:
        ska_indices = [3, 7, 11, 15, 19, 23, 27, 31]
    for idx in ska_indices:
        layer = model.model.layers[idx]
        orig = layer.self_attn
        ska = SKAModule(d_model=4096, n_heads=16, rank=args.ska_rank, head_dim=256,
                        chunk_size=args.ska_chunk_size, power_K=0, scale=args.eta
                        ).to(device).to(torch.bfloat16)
        qw = orig.q_proj.weight.data
        half = qw.shape[0] // 2
        gp = nn.Linear(4096, half, bias=False)
        gp.weight.data.copy_(qw[half:].clone())
        gp = gp.to(device=device, dtype=torch.bfloat16)
        layer.self_attn = PureSKAWrapper(ska, gp)
    for p in model.parameters():
        p.requires_grad_(False)
    for idx in ska_indices:
        w = model.model.layers[idx].self_attn
        for p in w.ska.parameters():
            p.requires_grad_(True)
        w.gate_proj.weight.requires_grad_(True)
    for idx in ska_indices:
        for n, p in model.model.layers[idx].named_parameters():
            if "norm" in n.lower():
                p.requires_grad_(True)
    for name, p in model.named_parameters():
        if any(x in name.lower() for x in ["delta", "conv", "recurrence"]):
            p.requires_grad_(True)
    model.gradient_checkpointing_enable()
    if args.checkpoint:
        sp = args.checkpoint + "/ska_weights.pt"
        if os.path.exists(sp):
            state = torch.load(sp, map_location="cpu")
            for idx in ska_indices:
                w = model.model.layers[idx].self_attn
                for n, p in w.ska.named_parameters():
                    k = "ska." + str(idx) + "." + n
                    if k in state:
                        p.data.copy_(state[k].to(device).to(p.dtype))
                gk = "gate_proj." + str(idx) + ".weight"
                if gk in state:
                    w.gate_proj.weight.data.copy_(state[gk].to(device).to(w.gate_proj.weight.dtype))
            if args.eta != 1.5:
                for idx in ska_indices:
                    model.model.layers[idx].self_attn.ska.eta.data.fill_(args.eta)
                print("  Set eta=" + str(args.eta))
            print("  Loaded SKA weights")
        tp = args.checkpoint + "/trained_params.pt"
        if os.path.exists(tp):
            tps = torch.load(tp, map_location="cpu")
            model.load_state_dict(tps, strict=False)
            del tps
            print("  Loaded trained_params")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable: " + str(round(trainable / 1e6)) + "M params")
    return model, tokenizer, ska_indices


def build_param_groups(model, args, ska_indices):
    ska_params, gate_params, norm_params, dn_params = [], [], [], []
    ska_ids = set()
    for idx in ska_indices:
        w = model.model.layers[idx].self_attn
        for p in w.ska.parameters():
            if p.requires_grad:
                ska_params.append(p); ska_ids.add(id(p))
        if w.gate_proj.weight.requires_grad:
            gate_params.append(w.gate_proj.weight); ska_ids.add(id(w.gate_proj.weight))
    for n, p in model.named_parameters():
        if not p.requires_grad or id(p) in ska_ids:
            continue
        if "norm" in n.lower():
            norm_params.append(p)
        elif any(x in n.lower() for x in ["delta", "conv", "recurrence"]):
            dn_params.append(p)
    groups = [g for g in [
        {"params": ska_params, "lr": args.ska_lr, "name": "SKA"},
        {"params": gate_params, "lr": args.ska_lr * 0.5, "name": "Gate"},
        {"params": norm_params, "lr": args.norm_lr, "name": "Norms"},
        {"params": dn_params, "lr": args.deltanet_lr, "name": "DeltaNet"},
    ] if g["params"]]
    for g in groups:
        print("  " + g["name"] + ": " + str(len(g["params"])) + " params")
    return groups


def train(model, loader, param_groups, args, device, ska_indices):
    tps = args.batch_size * args.grad_accum * args.max_seq_len
    print("\n" + "=" * 60)
    print("Phase 4: Retrieval (masked loss, eta=" + str(args.eta) + ")")
    print("  power_K: 0 -> 1 -> " + str(args.target_power_K))
    print("=" * 60)
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.total_steps)
    model.train()
    step = micro = ll = lc = 0
    bp = float("inf")
    current_K = 0
    n_masked = n_total = 0

    def get_K(s, total):
        if s < total * 0.4: return 0
        elif s < total * 0.7: return 1
        else: return min(args.target_power_K, 2)

    for batch in loader:
        ii = batch["input_ids"].to(device)
        lb = batch["labels"].to(device)
        am = batch["attention_mask"].to(device)
        n_total += lb.numel()
        n_masked += (lb == -100).sum().item()
        new_K = get_K(step, args.total_steps)
        if new_K != current_K:
            current_K = new_K
            for idx in ska_indices:
                model.model.layers[idx].self_attn.ska.power_K = current_K
            print("  >> power_K = " + str(current_K) + " at step " + str(step))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ii, labels=lb, attention_mask=am)
            loss = out.loss / args.grad_accum
        loss.backward()
        ll += out.loss.item(); lc += 1; micro += 1
        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(); step += 1
            if step % args.logging_steps == 0:
                al = ll / max(lc, 1)
                ppl = math.exp(min(al, 20))
                if ppl < bp: bp = ppl
                gv = 0.3 + 0.7 * torch.sigmoid(model.model.layers[ska_indices[0]].self_attn.ska.ssn_gamma).item()
                mp = n_masked / max(n_total, 1) * 100
                print("[P4] step " + str(step) + "/" + str(args.total_steps) +
                      " | loss " + "{:.4f}".format(al) + " ppl " + "{:.1f}".format(ppl) +
                      " (best " + "{:.1f}".format(bp) + ")" +
                      " | K=" + str(current_K) + " g=" + "{:.3f}".format(gv) +
                      " mask=" + "{:.0f}".format(mp) + "%" +
                      " | " + "{:.2f}".format(step * tps / 1e9) + "B")
                ll = lc = n_masked = n_total = 0
            if step > 0 and step % args.save_steps == 0:
                save_checkpoint(model, ska_indices, step, args.output_dir)
            if step >= args.total_steps: break
    save_checkpoint(model, ska_indices, step, args.output_dir, "phase4_final")
    print("\nDone: " + str(step) + " steps, best PPL " + "{:.1f}".format(bp))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--ska_rank", type=int, default=64)
    p.add_argument("--ska_chunk_size", type=int, default=16)
    p.add_argument("--target_power_K", type=int, default=2)
    p.add_argument("--eta", type=float, default=3.0)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--total_steps", type=int, default=5000)
    p.add_argument("--ska_lr", type=float, default=5e-5)
    p.add_argument("--norm_lr", type=float, default=1e-5)
    p.add_argument("--deltanet_lr", type=float, default=2e-5)
    p.add_argument("--grad_clip", type=float, default=0.5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_seq_len", type=int, default=4096)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--logging_steps", type=int, default=25)
    p.add_argument("--save_steps", type=int, default=1000)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, ska_indices = setup_model(args, device)
    print("\nParam groups:")
    pg = build_param_groups(model, args, ska_indices)
    ds = RetrievalDataset(tokenizer, args.max_seq_len, seed=42)
    loader = DataLoader(ds, batch_size=args.batch_size,
                        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id or 0), num_workers=0)
    train(model, loader, pg, args, device, ska_indices)

if __name__ == "__main__":
    main()
