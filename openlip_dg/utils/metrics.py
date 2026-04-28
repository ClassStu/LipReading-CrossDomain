from __future__ import annotations


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    rows, cols = len(ref) + 1, len(hyp) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[-1][-1]


def character_error_rate(references: list[str], hypotheses: list[str]) -> float:
    total_distance = 0
    total_chars = 0
    for ref, hyp in zip(references, hypotheses):
        ref_chars = list(ref.replace(" ", ""))
        hyp_chars = list(hyp.replace(" ", ""))
        total_distance += edit_distance(ref_chars, hyp_chars)
        total_chars += len(ref_chars)
    return total_distance / max(total_chars, 1)
