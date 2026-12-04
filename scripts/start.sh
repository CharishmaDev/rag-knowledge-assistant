#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
api_pid=
cleanup() {
    trap - EXIT INT TERM
    if [[ -n "${api_pid}" ]]; then kill "${api_pid}" 2>/dev/null || true; fi
    if [[ -n "${ui_pid:-}" ]]; then kill "${ui_pid}" 2>/dev/null || true; fi
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

api_host="${API_HOST:-127.0.0.1}"
api_port="${API_PORT:-8010}"
ui_port="${STREAMLIT_SERVER_PORT:-8501}"
export BACKEND_URL="${BACKEND_URL:-http://127.0.0.1:${api_port}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
python_bin="${APP_PYTHON:-.venv/bin/python}"
max_upload="$("${python_bin}" -c 'from backend.config import Settings; print(Settings().max_upload_mb)')"

"${python_bin}" -m uvicorn backend.main:app --host "${api_host}" --port "${api_port}" &
api_pid=$!
"${python_bin}" -m streamlit run frontend/app.py --server.address 0.0.0.0 --server.port "${ui_port}" \
    --server.maxUploadSize "${max_upload}" &
ui_pid=$!
wait -n "${api_pid}" "${ui_pid}"
