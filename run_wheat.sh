#!/usr/bin/env bash
# Drive the wheat-head RF-DETR pipeline on a Google Colab GPU via the `colab` CLI.
#
#   ./run_wheat.sh start  [extra main.py args]   # new GPU VM, upload code + Kaggle token, prep data, train in background
#   ./run_wheat.sh status                         # tail the remote training log
#   ./run_wheat.sh fetch                          # download outputs (weights, plots, submission.csv) to ./outputs_colab/
#   ./run_wheat.sh stop                           # release the VM (stops compute-unit usage)
#
# Env: SESSION (default wheat), GPU (default T4), KAGGLE_TOKEN (default ../access_token = kaggle.json)
set -euo pipefail
cd "$(dirname "$0")"

SESSION="${SESSION:-wheat}"
GPU="${GPU:-T4}"
KAGGLE_TOKEN="${KAGGLE_TOKEN:-../access_token}"
REMOTE=/content/RF-DETR-Finetune

rsh() { colab ssh -s "$SESSION" -- "$1" </dev/null; }
rpy() { colab exec -s "$SESSION"; }   # python code on stdin

case "${1:-}" in
start)
  shift
  EXTRA="$*"
  colab usage
  colab new -s "$SESSION" --gpu "$GPU"

  tar czf /tmp/rfdetr_code.tgz --exclude=.git --exclude=outputs --exclude=outputs_colab \
      --exclude='*.ipynb' --exclude=__pycache__ --exclude='*.pth' .
  colab upload -s "$SESSION" /tmp/rfdetr_code.tgz /content/rfdetr_code.tgz
  rm -f /tmp/rfdetr_code.tgz
  echo 'import os; os.makedirs("/root/.kaggle", exist_ok=True)' | rpy
  colab upload -s "$SESSION" "$KAGGLE_TOKEN" /root/.kaggle/kaggle.json
  rsh "chmod 600 /root/.kaggle/kaggle.json && mkdir -p $REMOTE && tar xzf /content/rfdetr_code.tgz -C $REMOTE && nvidia-smi --query-gpu=name,memory.total --format=csv"

  echo "[run_wheat] installing requirements ..."
  rsh "cd $REMOTE && pip install -q -r requirements.txt kagglehub 2>&1 | tail -3"

  echo "[run_wheat] downloading + converting competition data ..."
  rsh "cd $REMOTE && python wheat_prep.py"

  echo "[run_wheat] launching training in background ..."
  # </dev/null + full redirection so the background job doesn't hold the ssh
  # channel open (otherwise `start` blocks and `status` gets HTTP 429).
  rsh "cd $REMOTE && rm -f /content/DONE /content/FAILED && setsid nohup bash -c 'python main.py --dataset-dir /content/wheat_yolo $EXTRA && python count_submission.py && touch /content/DONE || touch /content/FAILED' > /content/train.log 2>&1 < /dev/null & disown; echo launched"
  echo "[run_wheat] started. Check with: ./run_wheat.sh status"
  ;;
status)
  # Via the kernel, not ssh: works even while another ssh client is connected.
  printf '%s\n' '%%bash' \
    'ls /content/DONE /content/FAILED 2>/dev/null' \
    'tail -c 3000 /content/train.log | tr "\r" "\n" | grep -v "^\s*$" | tail -15' \
    'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader' | rpy
  ;;
fetch)
  rsh "cd $REMOTE && tar czf /content/outputs.tgz --exclude='rfdetr_raw/*.pth' --exclude='inference_image' outputs /content/train.log"
  colab download -s "$SESSION" /content/outputs.tgz ./outputs_colab.tgz
  mkdir -p outputs_colab && tar xzf outputs_colab.tgz -C outputs_colab && rm outputs_colab.tgz
  find outputs_colab -name submission.csv
  ;;
stop)
  colab stop -s "$SESSION"
  colab usage
  ;;
*)
  sed -n 2,9p "$0"; exit 1;;
esac
