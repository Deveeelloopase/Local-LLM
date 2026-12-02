"""Write a tiny random-weight llama GGUF for tests.

Usage: python make_tiny_model.py OUT.gguf [n_layers]
"""
import sys

import gguf
import numpy as np
out = sys.argv[1]
toks, scores, types = [], [], []
def add(t, ty, s=0.0):
    toks.append(t); types.append(ty); scores.append(s)
add("<unk>", 2); add("<s>", 3); add("</s>", 3)
for b in range(256): add(f"<0x{b:02X}>", 6)
for c in "▁abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?'\"-:;()#*\n":
    add(c, 1, -1.0)
add("<|im_start|>", 3); add("<|im_end|>", 3)
add("<think>", 4); add("</think>", 3)      # one user-defined, one control token
V, E, H, FF = len(toks), 64, 4, 128
L = int(sys.argv[2]) if len(sys.argv) > 2 else 2
w = gguf.GGUFWriter(out, "llama")
w.add_context_length(8192); w.add_embedding_length(E); w.add_block_count(L)
w.add_feed_forward_length(FF); w.add_head_count(H); w.add_head_count_kv(H)
w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(E // H)
w.add_tokenizer_model("llama"); w.add_token_list(toks)
w.add_token_scores(scores); w.add_token_types(types)
w.add_bos_token_id(1); w.add_eos_token_id(toks.index("<|im_end|>")); w.add_unk_token_id(0)
w.add_add_bos_token(False)
w.add_chat_template("{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
rng = np.random.default_rng(0)
def t(name, shape):
    w.add_tensor(name, rng.normal(0, 0.05, shape).astype(np.float32))
t("token_embd.weight", (V, E)); t("output_norm.weight", (E,)); t("output.weight", (V, E))
for i in range(L):
    p = f"blk.{i}."
    for n in ("attn_norm", "ffn_norm"): w.add_tensor(p+n+".weight", np.ones(E, np.float32))
    for n in ("attn_q", "attn_k", "attn_v", "attn_output"): t(p+n+".weight", (E, E))
    t(p+"ffn_gate.weight", (FF, E)); t(p+"ffn_up.weight", (FF, E)); t(p+"ffn_down.weight", (E, FF))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("vocab", V)
