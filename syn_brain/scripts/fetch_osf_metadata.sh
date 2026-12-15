#!/bin/bash
# Re-fetch the OSF WSGZP zip parts ONLY to extract the small metadata files the first
# download discarded: electrodes.tsv / coordsystem.json (contact coordinates, needed for
# the subcortical-contact scout) + participants.tsv. Resumable (curl -C -), every part
# size-verified against the OSF listing before extraction -- the first download's bug was
# an unverified loop that printed DONE on a truncated part.
set -u
cd "$(dirname "$0")/../data/osf_ccep"
declare -A want=(
  [ccepcoreg-bids.z01]="4294967296 https://osf.io/download/7h5pj/"
  [ccepcoreg-bids.z02]="4294967296 https://osf.io/download/cktnz/"
  [ccepcoreg-bids.z03]="4294967296 https://osf.io/download/9g7kw/"
  [ccepcoreg-bids.z04]="4294967296 https://osf.io/download/d4g9j/"
  [ccepcoreg-bids.z05]="4294967296 https://osf.io/download/ghtb2/"
  [ccepcoreg-bids.zip]="2698060289 https://osf.io/download/agw23/"
)
mkdir -p zips && cd zips
for f in "${!want[@]}"; do
  size=${want[$f]%% *}; url=${want[$f]##* }
  for attempt in 1 2 3 4 5; do
    have=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [ "$have" = "$size" ] && break
    echo "[$f] attempt $attempt: have $have / $size"
    curl -L -C - -o "$f" --retry 5 --retry-delay 20 -m 14400 "$url"
  done
  have=$(stat -c%s "$f" 2>/dev/null || echo 0)
  if [ "$have" != "$size" ]; then echo "FAILED: $f $have != $size"; exit 1; fi
  echo "[$f] VERIFIED $have bytes"
done
echo "all parts verified; extracting metadata files only"
cd ..
# 7z reads WinZip multipart archives when pointed at the .zip with .z01.. present
7z x -y -ozips_meta zips/ccepcoreg-bids.zip "*electrodes.tsv" "*coordsystem.json" \
   "*participants.tsv" -r
echo "EXTRACTION DONE"
find zips_meta -type f | head -20
find zips_meta -name "*electrodes.tsv" | wc -l
