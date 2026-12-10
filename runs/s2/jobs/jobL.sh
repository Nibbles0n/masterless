# Wave 1 list job: runs the lines of /content/ml/LIST one after another. Each line: OUTDIR NAME ARGS... (OUTDIR under
# /content/ml/runs/s2). A line whose first word is GATE runs the code gate instead. Packs runs/s2 into /content/JOB.tar.gz.
source /content/ml/common.sh
JOB=${1:?job name}
while read -r out name args; do
    [ -z "$out" ] && continue
    if [ "$out" = GATE ]; then gate /content/ml/runs/s2/W1a/gate || echo "GATE FAILED"; continue; fi
    run "/content/ml/runs/s2/$out" "$name" $args
done < /content/ml/LIST
tar czf /content/$JOB.tar.gz -C /content/ml/runs s2
echo ALL DONE
