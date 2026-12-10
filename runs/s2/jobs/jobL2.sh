# Wave 1 two-lane job: runs /content/ml/LIST1 and /content/ml/LIST2 at the same time on one GPU (see jobL.sh).
source /content/ml/common.sh
JOB=${1:?job name}
lane() {
    while read -r out name args; do
        [ -z "$out" ] && continue
        if [ "$out" = GATE ]; then gate /content/ml/runs/s2/W1a/gate || echo "GATE FAILED"; continue; fi
        run "/content/ml/runs/s2/$out" "$name" $args
    done < "$1"
    tar czf /content/$JOB.tar.gz -C /content/ml/runs s2
}
lane /content/ml/LIST1 &
lane /content/ml/LIST2 &
wait
tar czf /content/$JOB.tar.gz -C /content/ml/runs s2
echo ALL DONE
