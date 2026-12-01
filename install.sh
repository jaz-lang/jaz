#!/bin/sh
# Install the `jaz` console: Linux and macOS.
#
#   curl -LsSf https://raw.githubusercontent.com/jaz-lang/jaz/main/install.sh | sh
#
# What it does:
#   1. installs uv (https://docs.astral.sh/uv/) if it is not already on the machine;
#   2. runs `uv tool install jaz-lang --python 3.14`. uv downloads a standalone CPython 3.14
#      if none is present, and gives jaz its own isolated environment. The system Python
#      is never touched;
#   3. puts the `jaz` command in a local bin directory (~/.local/bin by default) and adds
#      that directory to PATH in your shell profile, so `jaz` works in any new terminal
#      with no virtualenv to activate.
#
# Options (environment variables):
#   JAZ_VERSION=0.2.0b2      install this release instead of the latest
#   JAZ_EXTRAS=copilot       install extras, comma-separated (e.g. "copilot,tracing")
#   JAZ_SPEC=<requirement>   install this requirement verbatim, e.g. a local checkout or
#                            "jaz-lang @ git+https://github.com/jaz-lang/jaz.git@v0.2.0b2"
#   JAZ_PYTHON=3.14          the Python version to run jaz on; the console needs 3.14 or newer
#   JAZ_INSTALL_DIR=<dir>    where the `jaz` command goes (default: ~/.local/bin)
#   JAZ_NO_MODIFY_PATH=1     do not edit shell profiles to put `jaz` on PATH
#
# Re-running the script upgrades an existing install.

set -eu

say() { printf 'jaz-install: %s\n' "$1"; }
err() { printf 'jaz-install: error: %s\n' "$1" >&2; exit 1; }

PYTHON_VERSION="${JAZ_PYTHON:-3.14}"
# The console evaluates prompts as t-strings (PEP 750), so it refuses to start below 3.14.
# Reject an older JAZ_PYTHON before installing anything. A version this cannot parse is left to
# uv, and the check after the install still enforces the minimum.
PY_MM="$(printf '%s\n' "$PYTHON_VERSION" | sed -n 's/^[^0-9]*\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1 \2/p')"
if [ -n "$PY_MM" ]; then
    set -- $PY_MM
    if [ "$1" -lt 3 ] || { [ "$1" -eq 3 ] && [ "$2" -lt 14 ]; }; then
        err "the jaz console needs Python 3.14 or newer, but JAZ_PYTHON is $PYTHON_VERSION"
    fi
fi
# uv places tool executables in UV_TOOL_BIN_DIR; pin it so `jaz` lands in a known local bin.
INSTALL_DIR="${JAZ_INSTALL_DIR:-${XDG_BIN_HOME:-$HOME/.local/bin}}"
mkdir -p "$INSTALL_DIR"
export UV_TOOL_BIN_DIR="$INSTALL_DIR"

# --- 1. uv ------------------------------------------------------------------------------
find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return 0
    fi
    # Where uv's installer puts it, whether or not this shell's PATH has caught up yet.
    # UV_INSTALL_DIR comes first: uv's installer honours it, so a bootstrap run with it set
    # (and kept off PATH) puts uv there.
    for candidate in \
        "${UV_INSTALL_DIR:+$UV_INSTALL_DIR/uv}" \
        "${UV_INSTALL_DIR:+$UV_INSTALL_DIR/bin/uv}" \
        "${XDG_BIN_HOME:+$XDG_BIN_HOME/uv}" \
        "$HOME/.local/bin/uv" \
        "${CARGO_HOME:-$HOME/.cargo}/bin/uv"; do
        if [ -n "$candidate" ] && [ -x "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

if UV="$(find_uv)"; then
    say "using uv at $UV"
else
    say "uv not found; installing it from https://astral.sh/uv"
    if [ -n "${JAZ_NO_MODIFY_PATH:-}" ]; then
        export UV_NO_MODIFY_PATH=1
    fi
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        err "neither curl nor wget is available to download uv"
    fi
    UV="$(find_uv)" || err "uv was installed but cannot be found; open a new shell and re-run"
fi

# --- 2. jaz -----------------------------------------------------------------------------
if [ -n "${JAZ_SPEC:-}" ]; then
    SPEC="$JAZ_SPEC"
else
    SPEC="jaz-lang"
    if [ -n "${JAZ_EXTRAS:-}" ]; then
        SPEC="${SPEC}[${JAZ_EXTRAS}]"
    fi
    if [ -n "${JAZ_VERSION:-}" ]; then
        SPEC="${SPEC}==${JAZ_VERSION#v}"
    fi
fi

say "installing $SPEC on Python $PYTHON_VERSION"
# uv's output is shown as it runs and kept, to see which executables this install provided.
LOG="$(mktemp)"
STATUS="$(mktemp)"
trap 'rm -f "$LOG" "$STATUS"' EXIT
{ "$UV" tool install --upgrade --python "$PYTHON_VERSION" "$SPEC" 2>&1; echo $? >"$STATUS"; } | tee "$LOG"
[ "$(cat "$STATUS")" = 0 ] || err "uv tool install failed"
# Another tool can already provide `jaz` (an earlier install), so the check is on what uv says
# *this* install provided: `Installed <n> executable(s): <a>, <b>, ...`, printed on a reinstall too.
grep -Eq '^Installed [0-9]+ executables?: (.*, )?jaz(,|$)' "$LOG" \
    || err "$SPEC was installed but does not provide a \`jaz\` command"

# Success also means a `jaz` that can start: a JAZ_PYTHON uv resolves below 3.14 gives a
# console that refuses to run. `uv tool list --show-paths` prints each tool as
# `<name> v<version> (<dir>)` followed by its executables as `- <exe> (<path>)`.
TOOL_LINE="$("$UV" tool list --show-paths 2>/dev/null | awk '
    /^- jaz \(/ { print tool; found = 1; exit }
    /^[^-]/ { tool = $0 }
    END { if (!found) exit 1 }')" \
    || err "uv does not list the tool that provides \`jaz\`"
TOOL_NAME="${TOOL_LINE%% *}"
TOOL_DIR="${TOOL_LINE##*(}"
TOOL_DIR="${TOOL_DIR%)}"
[ -x "$INSTALL_DIR/jaz" ] \
    || err "\`jaz\` was installed by $TOOL_NAME, but not in $INSTALL_DIR (is UV_TOOL_BIN_DIR set elsewhere?)"
if ! "$TOOL_DIR/bin/python" -c 'import sys; sys.exit(sys.version_info < (3, 14))'; then
    TOOL_PY="$("$TOOL_DIR/bin/python" -c 'import platform; print(platform.python_version())' 2>/dev/null || echo unknown)"
    "$UV" tool uninstall "$TOOL_NAME" >/dev/null 2>&1 || true
    err "jaz was installed on Python $TOOL_PY, but the console needs 3.14 or newer; it has been uninstalled"
fi
"$INSTALL_DIR/jaz" --help >/dev/null || err "the installed \`jaz\` does not start; run $INSTALL_DIR/jaz --help to see why"

# --- 3. PATH ----------------------------------------------------------------------------
BIN_DIR="$INSTALL_DIR"
if [ -z "${JAZ_NO_MODIFY_PATH:-}" ]; then
    "$UV" tool update-shell || say "could not update your shell profile; add $BIN_DIR to PATH yourself"
fi

say "done: jaz is installed at $BIN_DIR/jaz"
case ":$PATH:" in
    *":$BIN_DIR:"*) say "run: jaz" ;;
    *) say "open a new terminal (or run: export PATH=\"$BIN_DIR:\$PATH\"), then run: jaz" ;;
esac
say "set a provider key first, e.g. export OPENAI_API_KEY=sk-..."
say "upgrade later with: uv tool upgrade jaz-lang    uninstall with: uv tool uninstall jaz-lang"
