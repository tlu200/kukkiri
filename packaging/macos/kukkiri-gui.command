#!/bin/zsh
# Double-click in Finder to run the GUI in a Terminal window, with its output in view.
exec "${0:A:h:h:h}/.venv/bin/kukkiri-gui" "$@"
