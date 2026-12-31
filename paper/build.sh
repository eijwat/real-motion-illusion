#!/bin/sh
# Build the Word and PDF versions of the manuscript (needs pandoc and LibreOffice).
cd "$(dirname "$0")" || exit 1
pandoc manuscript.md -o manuscript.docx
soffice --headless --convert-to pdf manuscript.docx >/dev/null
