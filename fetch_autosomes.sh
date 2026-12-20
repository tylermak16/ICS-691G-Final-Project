#!/bin/bash
set -eu
mkdir -p data/raw
cd data/raw
base=https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes
export base
curl -fsSL --retry 3 "$base/md5sum.txt" | grep -E '  chr([1-9]|1[0-9]|2[012])\.fa\.gz$' > autosomes.md5
test "$(wc -l < autosomes.md5)" = 22
seq 1 22 | xargs -P 4 -n1 bash -c 'file=chr$1.fa.gz; if ! grep "  $file$" autosomes.md5 | md5sum -c --status 2>/dev/null; then curl -fsSL --retry 4 "$base/$file" -o "$file.part" && mv "$file.part" "$file"; fi' _
md5sum -c autosomes.md5
curl -fsSL --retry 3 https://storage.googleapis.com/basenji_barnyard2/sequences_human.bed -o caduceus_sequences_human.bed
