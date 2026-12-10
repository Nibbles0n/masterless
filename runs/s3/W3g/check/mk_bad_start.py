"""Wave 3g CPU check: a corrupted copy of a start file. One value of the first MLP down-projection's q is moved off the 4-bit grid
by 0.3 of its block's scale (corrected unchanged). The trainer must count it (start_values_moved > 0) and the start's
hash must differ from the original's.   python mk_bad_start.py GOOD.pt BAD.pt"""
import sys
sys.path.insert(0, "/home/ubuntu/masterless")
import torch  # noqa: E402
import s3f_gptq_start as B  # noqa: E402

sd = torch.load(sys.argv[1], map_location="cpu")
n = next(k for k in sorted(sd["q"]) if ".mlp.down_proj" in k)
q = sd["q"][n].clone()
flat = q.view(-1)
blk = flat[:16].abs().max() / 6
flat[0] += 0.3 * blk
sd["q"][n] = q
torch.save(sd, sys.argv[2])
print(dict(matrix=n, moved_by=float(0.3 * blk), good_sha=B.start_hash(torch.load(sys.argv[1], map_location="cpu")),
           bad_sha=B.start_hash(sd)))
