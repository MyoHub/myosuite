# Sourced by local_review.sh. Prints the review's verdict: exactly one line
# 'VERDICT: pass|fail|unverified', and it must be the last nonempty line.
# Anything else (missing, malformed, trailing text, several verdicts) is "unverified".
parse_verdict() {
  awk '
    /^[[:space:]]*VERDICT:/ { n++ }
    /[^[:space:]]/ { last = $0 }  # NF would count a lone CR as a field
    END {
      if (n == 1 && match(last, /^[[:space:]]*VERDICT: (pass|fail|unverified)[[:space:]]*$/)) {
        sub(/^[[:space:]]*VERDICT: /, "", last); sub(/[[:space:]]*$/, "", last); print last
      } else print "unverified"
    }' "$1"
}
