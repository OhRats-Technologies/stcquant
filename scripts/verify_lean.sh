#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.elan/bin:$PATH"
cd "$(dirname "$0")/.."

echo "=== 1. Building STCQuant Lean 4 Library ==="
lake build STCQuant

echo "=== 2. Auditing Zero sorrys ==="
if grep -rnE '(^|[^a-zA-Z0-9_`])sorry([^a-zA-Z0-9_`]|$)' STCQuant/ | grep -vE '^\s*(--|/-|\*)'; then
  echo "ERROR: Found sorry in Lean proof!"
  exit 1
fi
echo "OK: Zero proof sorrys."

echo "=== 3. Auditing Axioms Across ALL Theorems ==="
TMP_AUDIT="$(mktemp /tmp/opq_axiom_audit_XXXX.lean)"
trap 'rm -f "$TMP_AUDIT"' EXIT
{
  echo "import STCQuant"
  for f in STCQuant/*.lean; do
    mod="STCQuant.$(basename "$f" .lean)"
    grep -oE "^theorem [A-Za-z0-9_']+" "$f" | awk -v m="$mod" '{print "#print axioms " m "." $2}'
  done
} > "$TMP_AUDIT"

OUT="$(lake env lean "$TMP_AUDIT" 2>&1)"
COUNT="$(echo "$OUT" | grep -c "depends on axioms:" || true)"
BAD="$(echo "$OUT" | grep "depends on axioms:" | grep -vE '^.*depends on axioms: \[(propext|Classical\.choice|Quot\.sound)(, (propext|Classical\.choice|Quot\.sound))*\]$' || true)"
# Also check multiline axiom outputs by normalizing newlines before checking
NORM="$(echo "$OUT" | tr '\n' ' ' | sed 's/depends on axioms:/\ndepends on axioms:/g' | grep "^depends on axioms:")"
BAD_NORM="$(echo "$NORM" | grep -vE '\[ *(propext|Classical\.choice|Quot\.sound)(, *(propext|Classical\.choice|Quot\.sound))* *\]' || true)"
echo "Verified $COUNT theorems."
if [ -n "$BAD_NORM" ]; then
  echo "ERROR: Non-standard axiom detected:"
  echo "$BAD_NORM"
  exit 1
fi
echo "OK: All $COUNT theorems depend ONLY on standard Lean axioms [propext, Classical.choice, Quot.sound]."
