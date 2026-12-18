"""Hand-written calibration sets for the strategy-clustering thresholds (D-050).

Per problem, strategies -> solutions written to share that strategy (renamed, reworded,
commented, or with equivalent constructs). Every pair of solutions to one problem is labeled
"same" if they share a strategy and "different" otherwise, and the pairs are scored exactly like
the human annotation set (homog.analysis.annotation): see scripts/calibrate_strategy_thresholds.py.
The author wrote these sets; they are small (4 problems per domain) and clean, so they set a
provisional threshold that the annotation study (D-053) replaces or confirms.
"""

from __future__ import annotations

import itertools

CODE_VARIANTS: dict[str, dict[str, list[str]]] = {
    "sum_to_n": {
        "loop": [
            "def sum_to_n(n):\n"
            "    total = 0\n"
            "    for i in range(1, n + 1):\n"
            "        total += i\n"
            "    return total\n",
            "def sum_to_n(n):\n"
            '    """Add up 1..n."""\n'
            "    acc = 0  # running sum\n"
            "    for k in range(1, n + 1):\n"
            "        acc = acc + k\n"
            "    return acc\n",
        ],
        "recursion": [
            "def sum_to_n(n):\n    if n <= 0:\n        return 0\n    return n + sum_to_n(n - 1)\n",
            "def sum_to_n(m):\n"
            "    # base case\n"
            "    if m <= 0:\n"
            "        return 0\n"
            "    return sum_to_n(m - 1) + m\n",
        ],
        "formula": [
            "def sum_to_n(n):\n    return n * (n + 1) // 2\n",
            "def sum_to_n(x):\n"
            '    """Gauss."""\n'
            "    result = x * (x + 1) // 2\n"
            "    return result\n",
        ],
        "builtin": [
            "def sum_to_n(n):\n    return sum(range(1, n + 1))\n",
            "def sum_to_n(limit):\n    return sum(range(1, limit + 1))  # builtin\n",
        ],
    },
    "fib": {
        "iterative": [
            "def fib(n):\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n",
            "def fib(n):\n"
            "    prev, cur = 0, 1\n"
            "    for step in range(n):\n"
            "        prev, cur = cur, prev + cur\n"
            "    return prev\n",
        ],
        "recursive": [
            "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
            "def fib(k):\n"
            '    """Naive recursion."""\n'
            "    if k < 2:\n"
            "        return k\n"
            "    return fib(k - 2) + fib(k - 1)\n",
        ],
        "memo": [
            "from functools import lru_cache\n"
            "\n"
            "@lru_cache(maxsize=None)\n"
            "def fib(n):\n"
            "    if n < 2:\n"
            "        return n\n"
            "    return fib(n - 1) + fib(n - 2)\n",
            "def fib(n, memo={}):\n"
            "    if n in memo:\n"
            "        return memo[n]\n"
            "    if n < 2:\n"
            "        return n\n"
            "    memo[n] = fib(n - 1, memo) + fib(n - 2, memo)\n"
            "    return memo[n]\n",
        ],
        "table": [
            "def fib(n):\n"
            "    if n < 2:\n"
            "        return n\n"
            "    dp = [0] * (n + 1)\n"
            "    dp[1] = 1\n"
            "    for i in range(2, n + 1):\n"
            "        dp[i] = dp[i - 1] + dp[i - 2]\n"
            "    return dp[n]\n",
            "def fib(n):\n"
            "    if n < 2:\n"
            "        return n\n"
            "    table = [0, 1]\n"
            "    for j in range(2, n + 1):\n"
            "        table.append(table[j - 1] + table[j - 2])\n"
            "    return table[n]\n",
        ],
    },
    "is_palindrome": {
        "slice": [
            "def is_palindrome(s):\n    return s == s[::-1]\n",
            "def is_palindrome(text: str) -> bool:\n"
            '    """Compare with the reverse."""\n'
            "    reversed_text = text[::-1]\n"
            "    return text == reversed_text\n",
        ],
        "two_pointers": [
            "def is_palindrome(s):\n"
            "    i, j = 0, len(s) - 1\n"
            "    while i < j:\n"
            "        if s[i] != s[j]:\n"
            "            return False\n"
            "        i += 1\n"
            "        j -= 1\n"
            "    return True\n",
            "def is_palindrome(word):\n"
            "    left, right = 0, len(word) - 1\n"
            "    while left < right:\n"
            "        if word[left] != word[right]:\n"
            "            return False\n"
            "        left, right = left + 1, right - 1\n"
            "    return True\n",
        ],
        "half_loop": [
            "def is_palindrome(s):\n"
            "    n = len(s)\n"
            "    for i in range(n // 2):\n"
            "        if s[i] != s[n - 1 - i]:\n"
            "            return False\n"
            "    return True\n",
            "def is_palindrome(s):\n"
            "    return all(s[i] == s[-1 - i] for i in range(len(s) // "
            "2))\n",
        ],
    },
    "max_list": {
        "builtin": [
            "def max_element(l: list):\n    return max(l)\n",
            'def max_element(values):\n    """Largest value."""\n    return max(values)\n',
        ],
        "loop": [
            "def max_element(l: list):\n"
            "    m = l[0]\n"
            "    for e in l:\n"
            "        if e > m:\n"
            "            m = e\n"
            "    return m\n",
            "def max_element(items):\n"
            "    best = items[0]\n"
            "    for x in items[1:]:\n"
            "        if x > best:\n"
            "            best = x\n"
            "    return best\n",
        ],
        "sort": [
            "def max_element(l: list):\n    return sorted(l)[-1]\n",
            "def max_element(l):\n    s = sorted(l, reverse=True)\n    return s[0]\n",
        ],
    },
}

MATH_VARIANTS: dict[str, dict[str, list[str]]] = {
    "divisors36": {
        "factorization": [
            "We factor 36 = 2^2 \\cdot 3^2. A divisor is 2^a 3^b with 0 <= a "
            "<= 2 and 0 <= b <= 2, so there are (2+1)(2+1) = 9 choices. The "
            "answer is $\\boxed{9}$.",
            "Write the prime factorization: $36 = 2^2 \\times 3^2$. Each "
            "exponent can be chosen in 3 ways (0, 1 or 2), giving $3 \\cdot "
            "3 = 9$ divisors.\n"
            "Final answer: 9",
        ],
        "listing": [
            "List the divisors in pairs whose product is 36: 1 and 36, 2 and 18, 3 "
            "and 12, 4 and 9, and 6 and 6. That gives 1, 2, 3, 4, 6, 9, 12, 18, "
            "36, which is 9 divisors. $\\boxed{9}$",
            "Check each number up to 6: 1, 2, 3, 4 and 6 divide 36, and each gives "
            "a partner 36, 18, 12, 9 and 6. Since 6 pairs with itself we count 9 "
            "distinct divisors. The answer is 9.",
        ],
    },
    "roots_sum": {
        "factoring": [
            "Factor the quadratic: $x^2 - 5x + 6 = (x-2)(x-3)$. The roots are 2 "
            "and 3, so their sum is $2 + 3 = \\boxed{5}$.",
            "We look for two numbers that multiply to 6 and add to -5: they are "
            "-2 and -3, so $(x-2)(x-3)=0$ and $x = 2$ or $x = 3$. Adding them "
            "gives 5. The final answer is $5$.",
        ],
        "vieta": [
            "By Vieta's formulas, for $ax^2+bx+c$ the sum of the roots is $-b/a$. "
            "Here $a = 1$ and $b = -5$, so the sum is $\\boxed{5}$.",
            "The sum of the roots of a monic quadratic equals the negative of the "
            "linear coefficient. The linear coefficient is $-5$, hence the sum is 5. "
            "The answer is $\\boxed{5}$.",
        ],
        "formula": [
            "Using the quadratic formula, $x = \\frac{5 \\pm \\sqrt{25 - 24}}{2} = "
            "\\frac{5 \\pm 1}{2}$, so $x = 3$ or $x = 2$. The sum is $\\boxed{5}$.",
            "Apply $x = \\frac{-b \\pm \\sqrt{b^2-4ac}}{2a}$ with $a=1, b=-5, c=6$: "
            "the discriminant is 1, the roots are $(5+1)/2 = 3$ and $(5-1)/2 = 2$, "
            "and they add to 5. Final answer: $\\boxed{5}$",
        ],
    },
    "hexagon": {
        "formula": [
            "The sum of the interior angles of an n-gon is $(n-2) \\cdot 180^\\circ$. "
            "For a hexagon, $n = 6$, so the sum is $4 \\cdot 180 = \\boxed{720}$ "
            "degrees.",
            "Use the polygon angle-sum formula $180(n-2)$. With six sides this is "
            "$180 \\times 4 = 720$. The answer is $\\boxed{720}$.",
        ],
        "triangles": [
            "Pick one vertex of the hexagon and draw diagonals to the non-adjacent "
            "vertices. This splits the hexagon into 4 triangles, each with angle "
            "sum 180 degrees, so the total is $4 \\times 180 = \\boxed{720}$.",
            "Triangulate the hexagon from a single corner: the three diagonals cut "
            "it into four triangles. Their angles together make up the hexagon's "
            "interior angles, so the sum is $720^\\circ$. The answer is 720.",
        ],
        "exterior": [
            "The exterior angles of any convex polygon sum to 360 degrees. Each "
            "interior angle is 180 minus its exterior angle, so the interior sum is "
            "$6 \\cdot 180 - 360 = \\boxed{720}$.",
            "Since the exterior angles add to $360^\\circ$ and each "
            "interior-exterior pair adds to $180^\\circ$, the six interior angles "
            "total $1080 - 360 = 720$ degrees. Final answer: $\\boxed{720}$",
        ],
    },
    "coins": {
        "complement": [
            "The complement of getting at least one head is getting no heads, i.e. "
            "all tails, which has probability $(1/2)^3 = 1/8$. So the probability is "
            "$1 - 1/8 = \\boxed{\\frac{7}{8}}$.",
            "It is easier to count the opposite event: three tails in a row happens "
            "with probability $\\frac{1}{8}$. Subtracting from 1 gives "
            "$\\frac{7}{8}$. The answer is $\\boxed{\\frac78}$.",
        ],
        "enumeration": [
            "List all $2^3 = 8$ equally likely outcomes: HHH, HHT, HTH, HTT, THH, "
            "THT, TTH, TTT. Every outcome except TTT contains a head, so 7 of the 8 "
            "work and the probability is $\\boxed{\\frac{7}{8}}$.",
            "There are 8 sequences of three flips. Going through them, HHH, HHT, "
            "HTH, HTT, THH, THT and TTH each have at least one head, while TTT has "
            "none. That is 7 favorable outcomes out of 8. Final answer: 7/8",
        ],
    },
}


def calibration_pairs(domain: str) -> tuple[list[dict[str, str]], dict[str, bool]]:
    """Key rows (pair_id, domain, problem, sol_a, sol_b) and gold labels of every pair."""
    sets = CODE_VARIANTS if domain == "code" else MATH_VARIANTS
    rows, gold = [], {}
    for problem, strategies in sets.items():
        items = [(s, text) for s, texts in strategies.items() for text in texts]
        for (sa, a), (sb, b) in itertools.combinations(items, 2):
            pid = f"{problem}/{len(rows):03d}"
            rows.append({"pair_id": pid, "domain": domain, "problem": problem,
                         "sol_a": a, "sol_b": b})  # fmt: skip
            gold[pid] = sa == sb
    return rows, gold


def pair_distances(rows: list[dict[str, str]], embed, view=lambda text: text) -> dict[str, float]:
    """Cosine distance of each pair's two texts after `view`; `embed` returns unit rows."""
    texts = [view(t) for r in rows for t in (r["sol_a"], r["sol_b"])]
    emb = embed(texts)
    return {r["pair_id"]: float(1.0 - emb[2 * i] @ emb[2 * i + 1]) for i, r in enumerate(rows)}
