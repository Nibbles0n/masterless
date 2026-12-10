"""A GPTQ-like start file for the tiny model: q = the matrix rounded to nearest in the final format; corrected = the
original matrix plus noise of 0.3 of a block scale (so some leftovers exceed half a gap and get trimmed)."""
import sys, torch
sys.path.insert(0, "/home/ubuntu/masterless")
import s2h_rl as S
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32)
g = torch.Generator().manual_seed(7)
q, c = {}, {}
for n, p in m.named_parameters():
    if S.is_decoder_matrix(n, p):
        w = p.detach()
        x, s, _ = S.quant_f8(w)
        q[n] = (x * s).view_as(w)
        c[n] = w + 0.3 * (torch.randn(w.shape, generator=g).view_as(x) * s).view_as(w)
torch.save({"q": q, "corrected": c}, sys.argv[2])
print(len(q), "matrices")
