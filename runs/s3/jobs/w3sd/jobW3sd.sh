# Wave 3 readiness check (not a result): the machine's own self-destroy (tools/vast_mcp.py, selfdestroy.py) is fired
# on purpose 20 s into the job, as it would be at a deadline. Pass: the instance disappears from Vast's list by itself.
echo "$(date -u +%FT%TZ) job start on $(nvidia-smi --query-gpu=name --format=csv,noheader)"
sleep 20
python3 /content/ml/.vastjob/selfdestroy.py readiness_check
echo "selfdestroy exit $?"
sleep 900
