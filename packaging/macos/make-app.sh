#!/bin/zsh
# Builds a double-click launcher for this checkout's GUI: ~/Applications/Kukkiri.app (or the path given).
# The app holds absolute paths into this checkout and links the venv's Python library: rebuilding .venv in place
# with the same Python needs nothing, but run this again after moving the checkout or changing the venv's Python
# (another minor version, or another install). The GUI's output goes to ~/Library/Logs/kukkiri-gui.log.
set -euo pipefail

repo=${0:A:h:h:h}
app=${1:-$HOME/Applications/Kukkiri.app}
python=$repo/.venv/bin/python
[[ -x $repo/.venv/bin/kukkiri-gui ]] || { print -u2 "error: $repo/.venv/bin/kukkiri-gui is missing; install the venv first (see CLAUDE.md)"; exit 1; }
"$python" -I -c "import PySide6.QtSvg" 2>/dev/null || {
    print -u2 "error: the venv has no PySide6, which the GUI needs; install the gui extra first:"
    print -u2 "  uv pip install --python .venv/bin/python \"PySide6>=6.8\" \"nvidia-ml-py>=12\" \"psutil>=5\""
    exit 1
}

tmp=$(mktemp -d)
trap 'rm -rf $tmp' EXIT
rm -rf $app
mkdir -p $app/Contents/MacOS $app/Contents/Resources

iconset=$tmp/kukkiri.iconset
"$python" -I - "$repo/packaging/icon" "$iconset" "$repo/kukkiri/icon.png" <<'EOF'
import re
import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

# QtSvg (SVG Tiny) has no nested <svg> and no clipPath, which the icon uses for its unmosaicked half: draw the
# outer document, then the nested one clipped by hand. Anything else falls back to the 256 px kukkiri/icon.png.
NESTED = re.compile(r'<svg viewBox="0 0 512 512" x="0" y="0" width="512" height="512">(.*?)</svg>', re.S)
CLIP = re.compile(r'<clipPath id="(\w+)"><rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"/></clipPath>')


def layers(path: Path):
    text = path.read_text()
    m = NESTED.search(text)
    if not m:
        r = QSvgRenderer(str(path))
        if not r.isValid():
            raise ValueError(f"{path}: cannot render it")
        return [(r, None)]
    inner, clip = m.group(1), CLIP.search(m.group(1))
    if not clip:
        raise ValueError(f"{path}: unexpected nested svg")
    inner = inner.replace(clip.group(0), "").replace(f' clip-path="url(#{clip.group(1)})"', "")
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">{}</svg>'.format
    parts = [(QSvgRenderer(QByteArray((text[:m.start()] + text[m.end():]).encode())), None),
             (QSvgRenderer(QByteArray(svg(inner).encode())), [float(v) / 512 for v in clip.groups()[1:]])]
    if not all(r.isValid() for r, _ in parts):
        raise ValueError(f"{path}: cannot render it")
    return parts


def draw(px: int, parts) -> QImage:
    img = QImage(px, px, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pad = px * 100 / 1024
    box = QRectF(pad, pad, px - 2 * pad, px - 2 * pad)
    for renderer, clip in parts:
        p.setClipping(clip is not None)
        if clip:
            x, y, w, h = clip
            p.setClipRect(QRectF(box.x() + x * box.width(), box.y() + y * box.height(), w * box.width(), h * box.height()))
        renderer.render(p, box)
    p.end()
    return img


src, out, png = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True)
app = QGuiApplication(["make-app", "-platform", "offscreen"])
try:
    big, small = layers(src / "kukkiri.svg"), layers(src / "kukkiri-small.svg")
    make = lambda px: draw(px, small if px <= 32 else big)
except (OSError, ValueError) as e:
    print(f"warning: {e}; using {png}", file=sys.stderr)
    base = QImage(str(png))
    make = lambda px: base.scaled(px, px, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
for pt in (16, 32, 128, 256, 512):
    for scale in (1, 2):
        make(pt * scale).save(str(out / f"icon_{pt}x{pt}{'@2x' if scale == 2 else ''}.png"))
EOF
iconutil -c icns -o $app/Contents/Resources/kukkiri.icns $iconset

# A small embedding launcher, so the running GUI is this bundle to macOS (its name in the menu bar, one Dock icon).
# Run through python/kukkiri-gui, a framework Python re-execs into its own Python.app and shows up as "Python".
cat >$tmp/launcher.c <<'EOF'
#include <Python.h>

int main(int argc, char **argv) {
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    char **args = calloc(argc + 2, sizeof(char *));
    args[0] = VENV_PYTHON;
    args[1] = GUI_SCRIPT;
    for (int i = 1; i < argc; i++)
        args[i + 1] = argv[i];
    PyStatus status = PyConfig_SetBytesString(&config, &config.executable, VENV_PYTHON);
    if (!PyStatus_Exception(status))
        status = PyConfig_SetBytesString(&config, &config.program_name, VENV_PYTHON);
    if (!PyStatus_Exception(status))
        status = PyConfig_SetBytesArgv(&config, argc + 1, args);
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status))
        Py_ExitStatusException(status);
    return Py_RunMain();
}
EOF
py=( ${(f)"$("$python" -I -c 'import os, sysconfig as s
v = lambda k: s.get_config_var(k) or ""
libs = [os.path.join(v("LIBDIR"), v("LDLIBRARY")), os.path.join(v("PYTHONFRAMEWORKPREFIX"), v("LDLIBRARY"))]
print(v("INCLUDEPY"), v("LIBDIR"), next((p for p in libs if os.path.isfile(p)), "-"), sep="\n")')"} )
launcher=
if [[ ${py[3]} != - ]] && xcrun clang -O2 -o $app/Contents/MacOS/kukkiri-gui $tmp/launcher.c -I${py[1]} ${py[3]} \
        -Wl,-rpath,${py[2]} -DVENV_PYTHON="\"$repo/.venv/bin/python\"" -DGUI_SCRIPT="\"$repo/.venv/bin/kukkiri-gui\""; then
    launcher='${0:A:h}/kukkiri-gui'
else
    print -u2 "warning: could not build the embedding launcher; the app shows up as Python while it runs"
fi

cat >$app/Contents/Info.plist <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Kukkiri</string>
    <key>CFBundleDisplayName</key><string>Kukkiri</string>
    <key>CFBundleIdentifier</key><string>local.kukkiri.gui</string>
    <key>CFBundleExecutable</key><string>kukkiri</string>
    <key>CFBundleIconFile</key><string>kukkiri</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>LSApplicationCategoryType</key><string>public.app-category.video</string>
    <key>LSMinimumSystemVersion</key><string>13.0</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF

cat >$app/Contents/MacOS/kukkiri <<EOF
#!/bin/zsh
gui=${(q)repo}/.venv/bin/kukkiri-gui
log=\$HOME/Library/Logs/kukkiri-gui.log
mkdir -p \${log:h}
[[ -f \$log && \$(stat -f %z \$log) -gt 10000000 ]] && mv -f \$log \$log.old
if [[ ! -x \$gui ]]; then
    osascript -e "display alert \"Kukkiri\" message \"\$gui is missing. Rebuild the venv, or run packaging/macos/make-app.sh again if the checkout moved.\"" >/dev/null
    exit 1
fi
# kiyo-ltx windows can take several minutes on slower Apple chips; the default stall limit is 900 s.
export KUKKIRI_STALL_S=\${KUKKIRI_STALL_S:-3600}
print -- "--- \$(date '+%Y-%m-%d %H:%M:%S') Kukkiri.app start" >>\$log
launcher=$launcher
[[ -n \$launcher && -x \$launcher ]] && exec \$launcher "\$@" >>\$log 2>&1
exec \$gui "\$@" >>\$log 2>&1
EOF
chmod +x $app/Contents/MacOS/kukkiri

/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f $app
print "built $app (runs $repo/.venv/bin/kukkiri-gui, log in ~/Library/Logs/kukkiri-gui.log)"
