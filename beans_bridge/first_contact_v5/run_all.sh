for m in mistral_7b gemma2_9b llama31_8b qwen25_7b; do python run_tests.py $m > run_$m.log 2>&1; echo $m EXIT $?; grep "done\|DONE" run_$m.log | tail -1; df -h . | tail -1; done; ls -la per_trial_*
