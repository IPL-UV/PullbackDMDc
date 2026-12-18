#!/usr/bin/env bash
# Submit the synthetic experiments (the unit tests were removed on the synthetic branch).
#   ./submit_synthetic.sh
# --skip-tests is still accepted and ignored, so old invocations keep working.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

exp_job=$(sbatch "$SCRIPT_DIR/synthetic_experiments.sbatch" | awk '{print $4}')

echo "Submitted jobs:"
echo "  experiments: $exp_job"
