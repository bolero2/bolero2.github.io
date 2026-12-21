#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  sync)
    case "$(git remote get-url origin)" in
      https://github.com/bolero2/bolero2.github.io|https://github.com/bolero2/bolero2.github.io.git|git@github.com:bolero2/bolero2.github.io.git) ;;
      *) echo "origin이 bolero2/bolero2.github.io인지 확인하세요." >&2; exit 1 ;;
    esac
    git fetch origin refs/heads/master:refs/remotes/origin/master
    git status --short --branch
    if [[ "$(git branch --show-current)" != master || -n "$(git status --porcelain)" ]]; then
      echo "fetch 완료. 작업 중인 파일 또는 현재 브랜치를 보존했습니다." >&2
      exit 2
    fi
    git merge --ff-only origin/master
    git status --short --branch
    ;;
  check|preview)
    if [[ "$1" == preview ]]; then set -- --preview; else set --; fi
    uv run build.py "$@"
    uv run check.py "$@"
    git diff --check
    git diff --cached --check
    git status --short
    ;;
  *) echo "사용법: bash scripts/blog.sh {sync|preview|check}" >&2; exit 64 ;;
esac
