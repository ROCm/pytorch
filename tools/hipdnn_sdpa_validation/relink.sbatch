#!/usr/bin/env bash
#SBATCH --job-name=pt-hipdnn-sdpa-relink
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=01:00:00
# Move an existing build to another commit and rebuild only torch_hip (about 12 minutes
# instead of an hour). Valid only when the commits in between change sources that hipify
# leaves alone and that only torch_hip compiles, such as
# aten/src/ATen/native/transformers/hip/flash_attn/hipdnn/: hipify is not re-run, so its
# gitignored output (hip/sdp_utils.cpp, hip/attention_backward.hip, ...) would keep the
# old code, and only libtorch_hip.so is reinstalled. The job refuses any other built
# change; run build.sbatch on a fresh clone for those. The installed library is swapped
# in with a rename, so running processes keep the one they mapped.
#   sbatch [options] relink.sbatch <commit>     (fetched from the clone's origin)
set -euo pipefail
WORK=${WORK:-$HOME/pt-hipdnn-sdpa-validation}
source "$WORK/pytorch/tools/hipdnn_sdpa_validation/env.sh"
REF=${1:?usage: relink.sbatch <commit>}
source "$VENV/bin/activate"
DEVEL="$(rocm-sdk path --root)"
git -C "$PT" fetch -q origin
git -C "$PT" cat-file -e "$REF:tools/hipdnn_sdpa_validation/env.sh" \
  || { echo "$REF does not carry tools/hipdnn_sdpa_validation; test.sbatch needs it"; exit 1; }
# Everything else in the tree is built (or hipified) by a full build only. Python tests
# run from the editable checkout, and these paths are not compiled.
BUILT=$(git -C "$PT" diff --name-only HEAD "$REF" -- . \
  ':!aten/src/ATen/native/transformers/hip/flash_attn/hipdnn/' \
  ':!tools/hipdnn_sdpa_validation/' ':!test/' ':!*.md')
if [ -n "$BUILT" ]; then
  echo "relink.sbatch cannot move to $REF: these changes need hipify or targets other than"
  echo "torch_hip, so run build.sbatch on a fresh clone:"
  echo "$BUILT"
  exit 1
fi
git -C "$PT" checkout -q --detach "$REF"
git -C "$PT" log -1 --format='%h %s'
export ROCM_PATH="$DEVEL" ROCM_HOME="$DEVEL" PATH="$(rocm-sdk path --bin):$PATH"
cd "$PT"
cmake --build build --target torch_hip 2>&1 | tail -4
LIB=$(find build/install -name libtorch_hip.so -path '*torch/lib/*' | head -1)
cp build/lib/libtorch_hip.so "$LIB.new" && mv -f "$LIB.new" "$LIB"
echo "installed libtorch_hip.so at $(git rev-parse --short=11 HEAD)"
