#!/bin/zsh
set -eu
cd -- "$0:h"
umask 077
mkdir -p .aether
if [[ ! -x .venv/bin/colab ]]; then
  export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
fi
print "Aether     /     Connect Google Colab"
print "This only checks your balance. It does not reserve a GPU."
print
terminal_state=$(stty -g)
trap 'stty "$terminal_state"' EXIT
stty -echo
if .venv/bin/colab usage 2> >(while IFS= read -r line || [[ -n "$line" ]]; do
    case "$line" in
        "To authorize colab-cli,"*|"After approving,"*|"Enter the authorization code:"*) ;;
        "  https://accounts.google.com/o/oauth2/auth?"*)
            if printf '%s' "$line[3,-1]" | /usr/bin/pbcopy; then
                print -u2 "A fresh Google link has been copied."
                print -u2 "In your Pro Chrome window press Command-L, Command-V, then Return."
            else
                print -u2 "Copy this full link into your Pro Chrome window."
                print -u2 -r -- "$line[3,-1]"
            fi
            print -u2 "Check the account and approve Google Colab if the permissions look right."
            print -u2 "Copy Google's code. Paste it here and press Return."
            print -u2 "Your paste stays hidden. Do not share this code."
            print -u2 -n "Authorization code > "
            ;;
        *) print -u2 -r -- "$line" ;;
    esac
done); then
  date -u +%FT%TZ > .aether/connected
  print "\nConnected. You can close this window now."
else
  print "\nConnection failed. Reopen Connect Colab.command to retry with a fresh code."
  exit 1
fi
