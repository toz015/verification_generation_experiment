set -e
cd "$(dirname "$0")"
T=${DECKTOOLS:?set DECKTOOLS to a dir with node_modules/pptxgenjs and venv/ (python-pptx)}
SK="/Users/wanghd/Library/Application Support/Claude/local-agent-mode-sessions/skills-plugin/2784a202-891f-4a36-8fc3-cc77f6abec77/bcafe2b9-c578-4e7c-9f87-e22cea087e98/skills/pptx"
OUTN="统一离线实验_结果图.pptx"
PPTX_SKILL="$SK" NODE_PATH=$T/node_modules node build.js $PWD/base.pptx
$T/venv/bin/python post.py base.pptx "$OUTN"
$T/venv/bin/python notes.py "$OUTN"
rm -f base.pptx
$T/venv/bin/python "$SK/scripts/office/validate.py" "$OUTN"
rm -rf render && mkdir render
osascript <<OSA
tell application "Keynote"
  set d to open (POSIX file "$PWD/$OUTN")
  delay 5
  export d to (POSIX file "$PWD/render") as slide images with properties {image format:PNG}
  close d saving no
end tell
OSA
echo rendered $(ls render | wc -l)
