#!/bin/bash
# Probe the OpenCode Go limit every 20 minutes; when DeepSeek answers again, run the pending DeepSeek jobs.
# Only deepseek-v4.1-flash is used. Exits after 5 failed probes so the session gets a heartbeat.
S=/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b
PY=/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python
cd $S
for i in 1 2 3 4 5; do
  out=$(cd llm_cwd && timeout 180 opencode run -m opencode-go/deepseek-v4.1-flash "Reply with the single word OK and nothing else." 2>&1)
  if echo "$out" | grep -q "limit is used up"; then
    echo "$(date +%T) probe $i: limit still used up"
  elif echo "$out" | grep -q "OK"; then
    echo "$(date +%T) probe $i: DeepSeek is answering again; resuming jobs"
    $PY -u -I task_phone.py label 8 >> tasks/phone/label.log 2>&1 &
    $PY -u -I task_music.py label 6 >> tasks/music/label.log 2>&1 &
    $PY -u -I task_diar.py label 8 >> tasks/diar/label.log 2>&1 &
    wait
    $PY -u esc_task.py label 16 >> esc/label.log 2>&1
    $PY -u enc_axis.py label 16 >> enc_axis/label.log 2>&1
    echo "$(date +%T) RESUME_PASS_DONE"
    exit 0
  else
    echo "$(date +%T) probe $i: unexpected reply: $(echo "$out" | tail -2 | cut -c1-200)"
  fi
  [ $i -lt 5 ] && sleep 1200
done
echo "PROBES_DONE"
