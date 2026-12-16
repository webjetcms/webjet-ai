#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--agent" ) ]]; then
    echo "Usage: $0 [--agent]" >&2
    exit 2
fi

cd "$(dirname "$0")/.."
repo_root=$(pwd -P)
if ! command -v codeql >/dev/null; then
    echo "Install the CodeQL CLI bundle and add codeql to PATH. See docs/sk/developer/backend/security.md." >&2
    exit 1
fi
if ! command -v python3 >/dev/null; then
    echo "Python 3 is required to generate the HTML report." >&2
    exit 1
fi

work_dir=$(mktemp -d "${TMPDIR:-/tmp}/webjet-codeql.XXXXXX")
trap 'rm -rf "$work_dir"' EXIT
mkdir "$work_dir/source" "$work_dir/reports"

# Scan the current working files, including new sources, without indexing local builds or previous reports.
git ls-files --cached --others --exclude-standard -z |
    while IFS= read -r -d '' file; do
        if [[ -f "$file" && ! -L "$file" ]]; then
            printf '%s\0' "$file"
        fi
    done | tar -cf - --null -T - | tar -xf - -C "$work_dir/source"

languages=(java javascript)
reports=()
for lang in "${languages[@]}"; do
    database="$work_dir/$lang-db"
    create_status=0
    codeql database create "$database" --language="$lang" --build-mode=none --threads=4 \
        --source-root="$work_dir/source" 2>"$work_dir/create.log" || create_status=$?
    # CodeQL returns 32 when the extractor found no source code for this language.
    if [[ $create_status -eq 32 ]]; then
        echo "Skipping $lang: CodeQL found no source code." >&2
        continue
    fi
    cat "$work_dir/create.log" >&2
    if [[ $create_status -ne 0 ]]; then
        exit "$create_status"
    fi

    suite="$lang-code-scanning.qls"
    if [[ "$lang" == "java" ]]; then
        suite="java-security-and-quality.qls"
    fi
    codeql database analyze "$database" "codeql/$lang-queries:codeql-suites/$suite" \
        "codeql/$lang-queries:AlertSuppression.ql" --threads=4 \
        --format=sarifv2.1.0 --output="$work_dir/reports/$lang.sarif"
    reports+=("$work_dir/reports/$lang.sarif")
done

if [[ ${#reports[@]} -eq 0 ]]; then
    echo "CodeQL found no source code for any configured language." >&2
    exit 1
fi

python3 ant/codeql-report.py --source-root "$work_dir/source" "${reports[@]}" \
    > "$work_dir/reports/report.html"
# Publish the HTML last so the previous report stays readable during the scan.
report_dir="$repo_root/build/codeql"
mkdir -p "$report_dir"
for lang in "${languages[@]}"; do
    if [[ -f "$work_dir/reports/$lang.sarif" ]]; then
        mv -f "$work_dir/reports/$lang.sarif" "$report_dir/"
    else
        # Do not let a previous scan supply findings for a skipped language.
        rm -f "$report_dir/$lang.sarif"
    fi
done
mv -f "$work_dir/reports/report.html" "$report_dir/"
echo "CodeQL report: $report_dir/report.html"
if [[ $# -eq 0 ]]; then
    open "$report_dir/report.html" || echo "Open the report at the path above." >&2
fi
