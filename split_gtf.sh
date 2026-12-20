#!/bin/bash
set -euo pipefail
d=${AUTOSOME_CACHE:-$HOME/.cache/ics691g_autosomes}
mkdir -p "$d"
gtf=data/raw/gencode.v50.primary_assembly.annotation.gtf.gz
echo "89bbad69a8c89fee5fadec0a2f14a098752d27a4ef7f24e4de9bac681e1b18f4  $gtf" | sha256sum -c -
gzip -dc "$gtf" | (cd "$d"; LC_ALL=C awk -F '\t' '$3=="exon" && $1 ~ /^chr([1-9]|1[0-9]|2[012])$/ {print > ($1 ".gtf")}')
