# Trajectory extraction — summer method (greedy, per-layer metrics). v4 changes:
#   * no second BOS: the prompt comes from apply_chat_template, which already has one (report 5, 3.6)
#   * returns prompt_ids and the first-position logits (stage-2 extraction and PriDe/GKP need them)
#   * optional stop_text: stop once the decoded tail contains it (EchoPrompt closing quote)
@torch.inference_mode()
def extract_compact(tok, model, prompt_text, cfg, stop_ids, max_new_tokens=None, stop_text=None):
    assert cfg.get("inference_greedy", True), "inference must be greedy"
    device = model.device; L = model.config.num_hidden_layers
    n_max = max_new_tokens or cfg["max_new_tokens"]
    enc = tok(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
    attn = enc.attention_mask
    out = model(input_ids=enc.input_ids, attention_mask=attn, use_cache=True, output_hidden_states=True)
    prompt_hidden = (torch.stack([out.hidden_states[l][0, -1, :] for l in range(L + 1)], 0).to(torch.float16).cpu()
                     if cfg.get("save_prompt_hidden", False) else torch.empty(0))
    first_logits = out.logits[0, -1, :].float().cpu()
    past, logits = out.past_key_values, out.logits[:, -1, :]; del out
    accum, gen_ids = None, []
    for _ in range(n_max):
        nid = logits.argmax(-1); tid = int(nid)          # temperature 0
        if tid in stop_ids: break
        gen_ids.append(tid)
        attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype, device=device)], 1)
        out = model(input_ids=nid.view(1, 1), attention_mask=attn, past_key_values=past,
                    use_cache=True, output_hidden_states=True)
        past = out.past_key_values
        h = torch.stack([out.hidden_states[l][0, -1, :] for l in range(L + 1)], 0).float().unsqueeze(1)
        accum = h if accum is None else torch.cat([accum, h], 1)
        logits = out.logits[:, -1, :]; del out
        if stop_text is not None and len(gen_ids) > 2 and stop_text in tok.decode(gen_ids[-6:], skip_special_tokens=True):
            break
    T = len(gen_ids)
    if T == 0:
        hidden, metrics = torch.empty(0), torch.empty(0)
    else:
        rows = []
        for l in range(L + 1):
            M = accum[l]
            if M.shape[0] > cfg["max_metric_tokens"]:
                M = M[torch.randperm(M.shape[0], device=M.device)[:cfg["max_metric_tokens"]]]
            rows.append([compute_matrix_entropy(M), calculate_effective_rank(M),
                         calculate_anisotropy(M), calculate_intrinsic_dimension(M)])
        metrics = torch.tensor(rows, dtype=torch.float32)
        if cfg["hidden_pooling"] == "mean":   hidden = accum.mean(1).to(torch.float16).cpu()
        elif cfg["hidden_pooling"] == "last": hidden = accum[:, -1, :].to(torch.float16).cpu()
        else:                                  hidden = accum.permute(1, 0, 2).to(torch.float16).cpu()
    text = tok.decode(gen_ids, skip_special_tokens=True)
    prompt_ids = enc.input_ids[0].tolist()
    del past, logits, enc
    if accum is not None: del accum
    if device.type == "cuda": torch.cuda.empty_cache()
    return {"generated_text": text, "gen_len": T, "gen_ids": gen_ids, "hidden": hidden, "metrics": metrics,
            "prompt_hidden": prompt_hidden, "prompt_ids": prompt_ids,
            "first_logits": first_logits, "hit_cap": T >= n_max}
