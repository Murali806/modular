mkdir -p "$HOME/bin"

cat > "$HOME/bin/qgenie-codex" <<'EOF'
#!/usr/bin/env bash

CODEX_TMP="$HOME/.codex-tmp"
mkdir -p "$CODEX_TMP"
chmod 700 "$CODEX_TMP"

export TMPDIR="$CODEX_TMP"
export TMP="$CODEX_TMP"
export TEMP="$CODEX_TMP"
export SQLITE_TMPDIR="$CODEX_TMP"

exec /local/mnt/workspace/MyTools/QgenieCLI/qgenie codex "$@"
EOF

chmod +x "$HOME/bin/qgenie-codex"
