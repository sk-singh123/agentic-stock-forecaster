# Runs the evals that need a real LLM, against Ollama on this PC. From the repository root:
#   powershell -ExecutionPolicy Bypass -File evals\run_llm_evals.ps1
# Needs: Ollama running with the model pulled (ollama pull qwen3:4b), the bundled snapshot in data\snapshots\.
$ErrorActionPreference = "Stop"
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "qwen3:4b"
$env:DEMO_MODE = "true"
$env:EMBEDDING_PROVIDER = "hash"
$env:LLM_CALL_LOG = "evals/results/llm_calls.jsonl"
$python = if ($env:PYTHON) { $env:PYTHON } else { "python" }

& $python evals/rag_eval.py                 # groundedness, refusals, wrong numbers on the 32-question gold set
& $python evals/sentiment_prelabel.py       # 150 headlines pre-labelled; then fill my_label in the CSV
& $python evals/agent_eval.py --snapshot real   # 20 fault scenarios + chat tool selection with the LLM router
Write-Host "Done. Results are in evals\results\. Fill my_label in sentiment_labels.csv, then run: $python evals\sentiment_agreement.py"
