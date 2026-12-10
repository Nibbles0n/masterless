# W3k (STAGE2_PLAN.md, W3k): do real 4-bit kernels run our 4-bit Qwen3.5-4B? One Colab G4 (RTX PRO 6000, Blackwell).
# s3_fp4gen_test.py prep (quantize, three checkpoints, the trainer's log-probabilities), then one vLLM process per mode:
# bf16, w4a16, w4a4. Runs in /content/ml. Results packed to /content/W3K.tar.gz after every stage (no checkpoints).
set -u
cd /content/ml
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
T0=$(date +%s)
OUT=/content/ml/runs/s3/W3k
mkdir -p $OUT
pack() { tar czf /content/W3K.tar.gz -C /content/ml/runs/s3 W3k; }
log() { echo "$(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s $*" | tee -a $OUT/job_events.txt; }

nvidia-smi > $OUT/nvidia_smi.txt 2>&1
log "pip start"
pip install -q vllm==0.32.0 transformers==5.19.0 torch==2.13.0 flash-linear-attention==0.6.0 fla-core==0.6.0 pyarrow \
    huggingface_hub > $OUT/pip.log 2>&1 || { log "pip failed"; tail -30 $OUT/pip.log; pack; exit 2; }
log "pip done"
conv_ok() {  # the Gated DeltaNet's conv1d needs a matching cuDNN (as w2d_common.sh)
    python - <<'PY'
import torch, torch.nn.functional as F
x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16)
w = torch.randn(64, 1, 4, device="cuda", dtype=torch.bfloat16)
F.conv1d(x, w, groups=64, padding=3); torch.cuda.synchronize()
import vllm, transformers
print("env ok: torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__, "transformers",
      transformers.__version__, "capability", torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
PY
}
if ! conv_ok >> $OUT/env.txt 2>&1; then
    req=$(python -c "import importlib.metadata as m; print([r.split(';')[0].strip() for r in m.requires('torch') if r.startswith('nvidia-cudnn')][0])")
    log "conv1d failed; reinstalling $req"
    pip uninstall -y -q nvidia-cudnn-cu12
    pip install -q --force-reinstall --no-deps "$req"
    conv_ok >> $OUT/env.txt 2>&1 || { log "env check failed"; cat $OUT/env.txt; pack; exit 2; }
fi
cat $OUT/env.txt
pip freeze > $OUT/pip_freeze.txt

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 5 > $OUT/gpu_samples.csv &
SAMP=$!

log "prep start"
timeout 1800 python s3_fp4gen_test.py prep --dir /content/fp4t --out $OUT > $OUT/prep.log 2>&1
ex=$?
log "prep exit $ex: $(tail -1 $OUT/prep.log | cut -c1-300)"
pack
if [ $ex != 0 ]; then kill $SAMP; exit 3; fi
df -h /content > $OUT/disk.txt 2>&1

fails=0
for MODE in bf16 w4a16 w4a4; do
    log "gen $MODE start"
    echo "$(date +%s) start $MODE" >> $OUT/marks.txt
    timeout 1500 python s3_fp4gen_test.py gen --mode $MODE --dir /content/fp4t --out $OUT > $OUT/gen_$MODE.log 2>&1
    ex=$?
    echo "$(date +%s) end $MODE $ex" >> $OUT/marks.txt
    [ $ex != 0 ] && fails=$((fails + 1))
    log "gen $MODE exit $ex: $(tail -1 $OUT/gen_$MODE.log | cut -c1-300)"
    grep -iE "kernel|marlin|cutlass|flashinfer|b12x|nvfp4|fp4|Model loading took|weight_scale|reload" $OUT/gen_$MODE.log \
        | grep -v "^\s*$" | head -60 > $OUT/kernels_$MODE.txt
    pack
done
kill $SAMP 2>/dev/null
pack
log "ALL DONE ($fails modes failed)"
exit 0
