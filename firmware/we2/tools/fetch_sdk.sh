#!/usr/bin/env bash
# Fetch the Himax WE2 SDK (Seeed_Grove_Vision_AI_Module_V2, MIT) at the commit DashPal is built and tested against.
# If the clone already exists, only check that it is at that commit (read-only). Usage: firmware/we2/tools/fetch_sdk.sh
set -euo pipefail

PIN=d3265e20d75fe20faccbf185d24454ad08b2fda8
URL=https://github.com/HimaxWiseEyePlus/Seeed_Grove_Vision_AI_Module_V2.git
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK="$HERE/../third_party/Seeed_Grove_Vision_AI_Module_V2"

if [ -d "$SDK/.git" ]; then
  have="$(git -C "$SDK" rev-parse HEAD)"
  if [ "$have" != "$PIN" ]; then
    echo "SDK at $SDK is at $have, expected $PIN." >&2
    echo "Check out the pinned commit yourself (git -C \"$SDK\" checkout $PIN) after saving any work there." >&2
    exit 1
  fi
  echo "SDK present at the pinned commit $PIN"
  exit 0
fi

mkdir -p "$(dirname "$SDK")"
git clone "$URL" "$SDK"
git -C "$SDK" checkout --detach "$PIN"
echo "SDK cloned at $PIN"
