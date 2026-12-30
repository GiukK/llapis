#!/usr/bin/env bash
# Builds the folder `page`: the page of llama.cpp at a fixed commit, plus page.patch. Run it in Git
# Bash, with git and Node 22. It downloads about 1 GB of packages and takes a few minutes.
#
# To change the page:
#   1. run this once, and edit the sources in build-ui/tools/ui (`npx vite build` to try them)
#   2. in build-ui: git add -A tools/ui && git diff --cached --binary > ../ui/page.patch
#   3. run this again
set -e
commit=050ee92d04c2e1f639025786dea701c70e7d4204
here=$(cd "$(dirname "$0")" && pwd)
work="$here/../build-ui"
[ -d "$work/.git" ] ||
    git clone -q --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp "$work"
cd "$work"
git config core.autocrlf false
git sparse-checkout set tools/ui
git checkout -q -f $commit
git reset -q --hard
git clean -fdxq -e node_modules tools/ui   # ignored files too, from an earlier build
git apply "$here/page.patch"

cd tools/ui
npm ci --no-audit --no-fund
rm -rf dist maps
npx vite build
# the source maps tell which packages are in the page, for the list of licences
LLAMA_UI_OUT_DIR=maps npx vite build --sourcemap
node scripts/licences.js maps dist/LICENSES.txt
rm -rf maps
rm -rf "$here/../page" dist/loading.html
cp -r dist "$here/../page"
