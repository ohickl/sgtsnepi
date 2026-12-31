#!/bin/bash
# Start files (-i): valid ones are read, damaged ones end the program with an error.
# Usage: test_start_file.sh <demo_stochastic_matrix>
demo=$(realpath "$1"); dir=$(mktemp -d); trap 'rm -rf "$dir"' EXIT; cd "$dir" || exit 1
{ printf '%%%%MatrixMarket matrix coordinate real general\n6 6 30\n'
  for j in 1 2 3 4 5 6; do for i in 1 2 3 4 5 6; do [ $i = $j ] || echo "$i $j 0.2"; done; done; } > g.mtx
seq 1 6 | awk '{print $1/1e4, -$1/2e4}' > ok.txt
bad=0
try() {   # name, expected exit code
  "$demo" -d 2 -m 5 -e 2 -i t.txt g.mtx > /dev/null 2>&1; rc=$?
  if [ $rc = "$2" ]; then echo "PASS $1"; else echo "FAIL!!! $1: exit code $rc, expected $2"; bad=1; fi
}
cp ok.txt t.txt; try "valid" 0
{ cat ok.txt; printf '   \n\n'; } > t.txt; try "blank lines" 0
sed 's/$/ \r/' ok.txt > t.txt; try "trailing spaces and CRLF" 0
for x in 1e9999 1e + - . xxx nan inf 0.5; do sed "3s/\$/ $x/" ok.txt > t.txt; try "row ends with $x" 1; done
sed '3s/.*/0.003-0.002/' ok.txt > t.txt; try "no separator" 1
head -5 ok.txt > t.txt; try "row missing" 1
{ cat ok.txt; echo "0 0"; } > t.txt; try "row too many" 1
sed '3s/ .*//' ok.txt > t.txt; try "column missing" 1
rm t.txt; try "file missing" 1
exit $bad
