#!/usr/bin/env bash
set -euo pipefail

HOST="root@YOUR_VPS_IP"
REMOTE_NIX="/root/.nix-profile/bin"

nix build .#llung-relay
STORE_PATH=$(readlink -f ./result)

nix copy --no-check-sigs \
  --to "ssh://${HOST}?remote-program=${REMOTE_NIX}/nix-store" \
  "$STORE_PATH"

ssh "$HOST" "
  ${REMOTE_NIX}/nix profile remove '.*' --profile /nix/var/nix/profiles/llung-relay 2>/dev/null || true
  ${REMOTE_NIX}/nix profile install '$STORE_PATH' --profile /nix/var/nix/profiles/llung-relay
  systemctl restart llung-relay
"
