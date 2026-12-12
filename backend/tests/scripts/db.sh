#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

if ! docker info >/dev/null 2>&1; then
    if [[ "$(uname -s)" == "Darwin" ]]; then
        echo "Starting Docker Desktop..."
        open -a Docker

        for ((attempt = 0; attempt < 60; attempt++)); do
            if docker info >/dev/null 2>&1; then
                break
            fi

            sleep 2
        done
    fi
fi

if ! docker info >/dev/null 2>&1; then
    echo "Docker daemon is unavailable." >&2
    exit 1
fi

supabase start