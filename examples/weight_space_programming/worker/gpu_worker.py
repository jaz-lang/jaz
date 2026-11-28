"""One GPU subprocess per operation. Controller owns validation and receipts."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .._profile import PROTOCOL
from .._contracts import validate_request
from .grading import extract, is_correct
from .model_io import torch_model


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def practice_rows(path):
    rows = {}
    for file in Path(path).glob("*.jsonl"):
        if file.name.startswith("."):
            continue
        for line in file.open():
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def rendered_texts(request, tokenizer):
    if "texts" in request:
        return request["texts"]
    return [
        tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=request.get("enable_thinking", False),
        )
        for chat in request["chats"]
    ]


def summarize(rows):
    graded = [r for r in rows if r["correct"] is not None]
    sources = sorted({r["source"] for r in graded})
    return {
        "generations": len(rows),
        "graded": len(graded),
        "accuracy": float(np.mean([r["correct"] for r in graded])) if graded else None,
        "accuracy_by_source": {
            s: float(np.mean([r["correct"] for r in graded if r["source"] == s]))
            for s in sources
        },
        "mean_tokens": float(np.mean([r["tokens"] for r in rows])),
        "cut_share": float(np.mean([r["finish_reason"] == "length" for r in rows])),
        "failures": {
            "cut_at_max_tokens": sum(
                not r["correct"] and r["finish_reason"] == "length" for r in graded
            ),
            "no_answer_finished": sum(
                not r["correct"]
                and r["pred"] is None
                and r["finish_reason"] != "length"
                for r in graded
            ),
            "wrong_answer": sum(
                not r["correct"]
                and r["pred"] is not None
                and r["finish_reason"] != "length"
                for r in graded
            ),
        },
    }


def generate(args, request, tokenizer):
    from vllm import LLM, SamplingParams

    practice = practice_rows(args.practice)
    validate_request(request, set(practice))
    items = [practice[name] for name in request.get("problems", [])]
    items += [
        {"id": "custom_" + str(i), "source": "custom", "problem": p, "answer": None}
        for i, p in enumerate(request.get("prompts", []))
    ]
    prompts, params = [], []
    for row in items:
        user = row["problem"] + (
            PROTOCOL["answer_suffix"] if row["answer"] is not None else ""
        )
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
        # Upstream's seed hash function was not released. This stable, documented
        # per-item seed is shared by original and edited models in every pass.
        seed = (
            int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:4], "little")
            & 0x7FFFFFFF
        )
        params.append(
            SamplingParams(
                **{
                    **PROTOCOL["sampling"],
                    "max_tokens": request.get("max_tokens", 32768),
                },
                n=request.get("n", 1),
                seed=seed,
            )
        )
    max_prompt = max(
        len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts
    )
    context = max_prompt + request.get("max_tokens", 32768)
    if context > 262144:
        raise ValueError("Generation exceeds the fixed model context window")
    engine = LLM(
        model=str(args.model),
        dtype="bfloat16",
        trust_remote_code=False,
        max_model_len=context,
        gpu_memory_utilization=0.80,
        max_num_seqs=64,
        seed=0,
        enable_prefix_caching=False,
    )
    outputs = engine.generate(prompts, params, use_tqdm=False)
    if any(
        answer.finish_reason not in ("stop", "length")
        for output in outputs
        for answer in output.outputs
    ):
        raise RuntimeError(
            "An engine output ended abnormally; refusing to count partial generations"
        )
    rows = []
    for item, prompt, output in zip(items, prompts, outputs):
        for index, answer in enumerate(output.outputs):
            pred, boxes = extract(answer.text)
            rows.append(
                {
                    "id": item["id"],
                    "source": item["source"],
                    "sample": index,
                    "text": answer.text,
                    "pred": pred,
                    "boxes": boxes,
                    "correct": is_correct(pred, str(item["answer"]))
                    if item["answer"] is not None
                    else None,
                    "tokens": len(answer.token_ids),
                    "finish_reason": answer.finish_reason,
                    "prompt_token_ids": list(output.prompt_token_ids),
                    "token_ids": list(answer.token_ids),
                    "seed": params[items.index(item)].seed,
                }
            )
    with args.output.open("w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    dump(args.result, {"summary": summarize(rows)})


class Captures:
    def __init__(self, model, hidden, mlp, attention):
        self.values = {}
        self.handles = []

        def after(name, attention=False):
            def capture(module, inputs, output):
                value = (
                    output[1]
                    if attention
                    else (output[0] if isinstance(output, tuple) else output)
                )
                if value is None:
                    raise RuntimeError(
                        "The backend did not return requested attention probabilities"
                    )
                self.values[name] = value.detach().float().cpu().numpy()[0]

            return capture

        for layer in hidden:
            module = (
                model.model.embed_tokens
                if layer == 0
                else model.model.layers[layer - 1]
            )
            self.handles.append(
                module.register_forward_hook(after("hidden_" + str(layer)))
            )
        for layer in mlp:

            def before(module, inputs, layer=layer):
                self.values["mlp_" + str(layer)] = (
                    inputs[0].detach().float().cpu().numpy()[0]
                )

            self.handles.append(
                model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(
                    before
                )
            )
        for layer in attention:
            self.handles.append(
                model.model.layers[layer].self_attn.register_forward_hook(
                    after("attn_" + str(layer), True)
                )
            )

    def close(self):
        for handle in self.handles:
            handle.remove()


def teacher_forced(args, request, tokenizer):
    import torch

    texts = rendered_texts(request, tokenizer)
    token_ids = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    validate_request(request, set(), token_lengths=lambda _: list(map(len, token_ids)))
    outputs = request.get("return", {})
    hidden, mlp, attention = [
        outputs.get(k, []) for k in ("hidden_states", "mlp_act", "attn_layers")
    ]
    batch, longest = len(texts), max(map(len, token_ids))
    spec = {
        "input_ids": ((batch, longest), "int64"),
        "attention_mask": ((batch, longest), "bool"),
    }
    if outputs.get("token_logprobs"):
        spec["token_logprobs"] = ((batch, longest), "float32")
    k = outputs.get("topk", 0)
    if k:
        spec["topk_ids"] = ((batch, longest, k), "int64")
        spec["topk_logprobs"] = ((batch, longest, k), "float32")
    for layer in hidden:
        spec["hidden_" + str(layer)] = ((batch, longest, 1024), "float32")
    for layer in mlp:
        spec["mlp_" + str(layer)] = ((batch, longest, 3584), "float32")
    for layer in attention:
        spec["attn_" + str(layer)] = ((batch, 8, longest, longest), "float32")
    size = sum(
        np.prod(shape, dtype=np.int64) * np.dtype(dtype).itemsize + 256
        for shape, dtype in spec.values()
    )
    if size > PROTOCOL["teacher_forced_max_output_bytes"]:
        raise ValueError("Requested padded arrays exceed the 6 GiB output limit")
    args.output.mkdir(exist_ok=False)
    arrays = {
        name: np.lib.format.open_memmap(
            args.output / (name + ".npy"), mode="w+", dtype=dtype, shape=shape
        )
        for name, (shape, dtype) in spec.items()
    }
    for name, array in arrays.items():
        array[:] = np.nan if np.issubdtype(array.dtype, np.floating) else 0
    model = torch_model(args.model, bool(attention))
    captures = Captures(model, hidden, mlp, attention)
    with torch.inference_mode():
        for i, ids in enumerate(token_ids):
            length = len(ids)
            inputs = torch.tensor([ids], device="cuda")
            arrays["input_ids"][i, :length] = ids
            arrays["attention_mask"][i, :length] = True
            captures.values.clear()
            states = model.model(input_ids=inputs, use_cache=False).last_hidden_state
            for name, values in captures.values.items():
                if name.startswith("attn_"):
                    arrays[name][i, :, :length, :length] = values
                else:
                    arrays[name][i, :length] = values
            if k or outputs.get("token_logprobs"):
                for start in range(0, length, 128):
                    stop = min(length, start + 128)
                    logp = (
                        model.lm_head(states[:, start:stop]).float().log_softmax(-1)[0]
                    )
                    if k:
                        values, indices = logp.topk(k, dim=-1)
                        arrays["topk_ids"][i, start:stop] = indices.cpu().numpy()
                        arrays["topk_logprobs"][i, start:stop] = values.cpu().numpy()
                    if outputs.get("token_logprobs"):
                        end = min(stop, length - 1)
                        if end > start:
                            selected = (
                                logp[: end - start]
                                .gather(-1, inputs[0, start + 1 : end + 1, None])
                                .squeeze(-1)
                            )
                            arrays["token_logprobs"][i, start + 1 : end + 1] = (
                                selected.cpu().numpy()
                            )
            for array in arrays.values():
                array.flush()
    captures.close()
    meta = {
        "lengths": list(map(len, token_ids)),
        "files": {n: n + ".npy" for n in spec},
        "shapes": {n: list(s) for n, (s, d) in spec.items()},
        "bytes": int(size),
        "token_logprobs_alignment": "Position t contains log P(token[t] | tokens[:t]); first token is NaN.",
        "topk_alignment": "Position t predicts token t+1.",
        "hidden_states": "0=embeddings; l=raw residual after decoder layer l, before final RMSNorm.",
    }
    dump(args.output / "meta.json", meta)
    dump(args.result, {"meta": meta})


def generation_activations(args, request, tokenizer):
    import torch

    settings = request["activations"]
    hidden = settings.get("layers", [])
    mlp = list(range(24)) if settings.get("mlp") else []
    rows = [json.loads(line) for line in args.generations.open()]
    args.output.mkdir(exist_ok=False)
    model = torch_model(args.model)
    captures = Captures(model, hidden, mlp, [])
    index = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            prompt = row["prompt_token_ids"]
            answer = row["token_ids"][:8192]
            inputs = torch.tensor([prompt + answer], device="cuda")
            captures.values.clear()
            model.model(input_ids=inputs, use_cache=False)
            paths = {}
            for name, value in captures.values.items():
                for kind, vector in [
                    ("prompt_last", value[len(prompt) - 1]),
                    (
                        "answer_mean",
                        value[len(prompt) :].mean(0)
                        if answer
                        else np.full(value.shape[-1], np.nan),
                    ),
                ]:
                    file = f"{i:04}_{name}_{kind}.npy"
                    np.save(args.output / file, vector, allow_pickle=False)
                    paths[name + "_" + kind] = file
            index.append(
                {
                    "id": row["id"],
                    "sample": row["sample"],
                    "correct": row["correct"],
                    "answer_tokens": len(answer),
                    "files": paths,
                }
            )
    captures.close()
    dump(
        args.output / "index.json",
        {
            "samples": index,
            "capture_method": "Teacher-forced replay of exact sampled token IDs, BF16 transformers backend.",
        },
    )
    dump(args.result, {"samples": len(index)})


def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "practice", "request", "output", "result", "generations"):
        parser.add_argument("--" + name, type=Path, required=name != "generations")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    request = json.loads(args.request.read_text())
    if args.generations:
        generation_activations(args, request, tokenizer)
    elif request["type"] == "generate":
        generate(args, request, tokenizer)
    else:
        teacher_forced(args, request, tokenizer)


if __name__ == "__main__":
    main()
