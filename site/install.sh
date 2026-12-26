#!/bin/sh
# Installs Water for the current user, or updates it:
#
#   curl -fsSL https://water.ohrats.party/install.sh | sh
#
# Everything goes into ~/.water, and the command into ~/.local/bin/water. No sudo.
# `water update` runs it again. To remove Water: rm -rf ~/.water ~/.local/bin/water
set -eu

main() {
  home="${WATER_HOME:-$HOME/.water}"
  bin="${WATER_BIN:-$HOME/.local/bin}"
  source="${WATER_SOURCE:-https://github.com/OhRats-Technologies/water.git}"

  case "$(uname -s) $(uname -m)" in
    "Linux x86_64")
      command -v nvidia-smi >/dev/null || fail "Water needs an NVIDIA GPU, and nvidia-smi was not found. Install the NVIDIA driver first." ;;
    "Darwin arm64")
      xcode-select -p >/dev/null 2>&1 || fail "Water compiles its kernels on your Mac. Run 'xcode-select --install' first." ;;
    *)
      fail "Water runs on Linux with an NVIDIA GPU and on Macs with Apple silicon, not on $(uname -s) $(uname -m)." ;;
  esac
  for tool in git curl; do
    command -v "$tool" >/dev/null || fail "Install $tool first."
  done

  mkdir -p "$home" "$bin"
  uv=$(command -v uv || true)
  if [ -z "$uv" ]; then
    say "Getting uv, which installs Python and the libraries"
    curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$home/uv" sh >/dev/null
    uv="$home/uv/uv"
  fi

  if [ -d "$home/source/.git" ]; then
    say "Updating Water"
    [ -z "$(git -C "$home/source" status --porcelain --untracked-files=no)" ] ||
      fail "Files in $home/source were changed, and an update would undo that. Restore them, or delete the folder and install again."
    git -C "$home/source" fetch --quiet --depth 1 origin HEAD
    git -C "$home/source" reset --quiet --hard FETCH_HEAD
    say "Checking the libraries"
  else
    say "Downloading Water"
    git clone --quiet --depth 1 "$source" "$home/source"
    say "Installing the libraries. The first time this takes a while: several GB on Linux"
  fi

  [ -x "$home/python/bin/python" ] || "$uv" venv --quiet --python 3.12 "$home/python"
  "$uv" pip install --quiet --python "$home/python/bin/python" --editable "$home/source"
  ln -sf "$home/python/bin/water" "$bin/water"

  [ "${1:-}" != --update ] || return 0
  say "Done. Try:"
  case ":$PATH:" in
    *":$bin:"*) ;;
    *) say "  export PATH=\"$bin:\$PATH\"    # also add this line to your shell's profile" ;;
  esac
  say "  water models"
}

say() { printf '%s\n' "$*"; }
fail() { printf 'water: %s\n' "$*" >&2; exit 1; }

main "$@"  # last, so that a download cut short runs nothing
