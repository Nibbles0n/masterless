import json, os, shutil, sys, glob, torch
src = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*"))[0]
dst = sys.argv[1]
os.makedirs(dst, exist_ok=True)
c = json.load(open(f"{src}/config.json"))
t = c["text_config"]
t.update(hidden_size=128, intermediate_size=256, num_hidden_layers=4, head_dim=32, num_attention_heads=4,
         num_key_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32, linear_num_key_heads=4,
         linear_num_value_heads=4, mtp_num_hidden_layers=0, layer_types=["linear_attention"] * 3 + ["full_attention"])
v = c["vision_config"]
v.update(depth=1, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=128)
json.dump(c, open(f"{dst}/config.json", "w"))
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    shutil.copy(f"{src}/{f}", dst)
from transformers import AutoConfig, AutoModelForCausalLM
torch.manual_seed(0)
cfg = AutoConfig.from_pretrained(dst)
m = AutoModelForCausalLM.from_config(cfg)
m.save_pretrained(dst)
print(sum(p.numel() for p in m.parameters()), [n for n, _ in m.named_parameters()][:30])
