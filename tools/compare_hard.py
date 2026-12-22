#!/usr/bin/env python3
"""Hard head-to-head quality stress test: 2.9bpw (TP=2) vs 1.55bpw (TP=1).

1. 10 AIME/Olympiad-level math problems (thinking ON, high effort)
2. 8 LeetCode-Hard executable Python coding problems (unit-tested with edge cases)
3. 2 ~100K-token multi-hop dependency reasoning tests
"""
import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request


def post_chat(url, model, payload, timeout=420):
    body = dict(payload)
    body["model"] = model
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.monotonic() - t0


def call_both(ref_url, cand_url, model, payload, timeout=420):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_ref = ex.submit(post_chat, ref_url, model, payload, timeout)
        f_cand = ex.submit(post_chat, cand_url, model, payload, timeout)
        return f_ref.result(), f_cand.result()


def extract_boxed(text):
    """Brace-balanced extraction of the last \\boxed{...}."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip().replace(",", "").replace(" ", "")
                depth -= 1
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return nums[-1] if nums else ""


# ---------------------------------------------------------------------------
# 1. Hard Math (10 AIME/Olympiad-caliber problems, Python-verified answers)
# ---------------------------------------------------------------------------
HARD_MATH = [
    ("M01_ordered_triples", "How many ordered triples (a, b, c) of positive integers satisfy a + b + c = 30 and a < b < c? Put your final integer in \\boxed{}.", "61"),
    ("M02_last3_3pow2026", "Find the last three digits of 3^2026 (i.e., 3^2026 mod 1000). Put your final integer in \\boxed{}.", "329"),
    ("M03_catalan_6", "How many lattice paths from (0, 0) to (6, 6) using only steps Right (+1,0) and Up (0,+1) never go strictly above the line y = x? Put your final integer in \\boxed{}.", "132"),
    ("M04_coprime_sum_500", "Find the sum of all integers n with 1 <= n <= 500 such that gcd(n, 30) = 1. Put your final integer in \\boxed{}.", "33668"),
    ("M05_derangements_7", "How many permutations of {1, 2, 3, 4, 5, 6, 7} have no fixed points (derangements)? Put your final integer in \\boxed{}.", "1854"),
    ("M06_order_2_mod_37", "Find the smallest positive integer n such that 2^n ≡ 1 (mod 37). Put your final integer in \\boxed{}.", "36"),
    ("M07_bounded_stars_bars", "How many integer solutions (x1, x2, x3, x4) satisfy x1 + x2 + x3 + x4 = 20 with 0 <= xi <= 7 for each i? Put your final integer in \\boxed{}.", "161"),
    ("M08_expected_HTH", "A fair coin is flipped repeatedly until the exact consecutive pattern HTH appears. What is the expected number of flips? Put your final integer in \\boxed{}.", "10"),
    ("M09_largest_pf_2pow20m1", "What is the largest prime factor of 2^20 - 1? Put your final integer in \\boxed{}.", "41"),
    ("M10_nonconsec_subsets_12", "How many subsets of {1, 2, ..., 12} (including the empty set) contain no two consecutive integers? Put your final integer in \\boxed{}.", "377"),
]


def run_hard_math(ref_url, cand_url, model):
    print("\n=== PART 1: AIME / Olympiad-Level Math (10 problems, thinking=high) ===")
    ref_ok = cand_ok = 0
    details = []
    for name, q, want in HARD_MATH:
        payload = {
            "messages": [{"role": "user", "content": q}],
            "temperature": 0,
            "max_tokens": 8192,
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": True},
        }
        (r_data, r_dt), (c_data, c_dt) = call_both(ref_url, cand_url, model, payload, timeout=420)
        r_ans = extract_boxed(r_data["choices"][0]["message"].get("content") or "")
        c_ans = extract_boxed(c_data["choices"][0]["message"].get("content") or "")
        rp = r_ans == want
        cp = c_ans == want
        r_tok = r_data["usage"]["completion_tokens"]
        c_tok = c_data["usage"]["completion_tokens"]
        ref_ok += int(rp)
        cand_ok += int(cp)
        details.append({"name": name, "want": want, "ref": r_ans, "cand": c_ans, "ref_ok": rp, "cand_ok": cp})
        tag = "BOTH PASS" if (rp and cp) else f"2.9={'PASS' if rp else 'FAIL('+r_ans+')'} | 1.55={'PASS' if cp else 'FAIL('+c_ans+')'} [want {want}]"
        print(f"  {name:24s}: {tag}  (tok: {r_tok} vs {c_tok})")
    print(f"  Hard Math score: 2.9bpw = {ref_ok}/{len(HARD_MATH)} | 1.55bpw = {cand_ok}/{len(HARD_MATH)}")
    return {"ref": ref_ok, "cand": cand_ok, "total": len(HARD_MATH), "details": details}


# ---------------------------------------------------------------------------
# 2. Hard Executable Python Coding (8 LeetCode-Hard problems)
# ---------------------------------------------------------------------------
HARD_CODE = [
    (
        "regex_match",
        "Write a Python function `is_match(s, p)` implementing regular expression matching with support for `.` (any single char) and `*` (zero or more of the preceding element), matching the entire string `s`. Return ONLY Python code.",
        """
assert is_match("aa", "a") is False
assert is_match("aa", "a*") is True
assert is_match("ab", ".*") is True
assert is_match("aab", "c*a*b") is True
assert is_match("mississippi", "mis*is*p*.") is False
assert is_match("mississippi", "mis*is*ip*.") is True
assert is_match("aaa", "ab*a*c*a") is True
assert is_match("", "c*c*") is True
""",
    ),
    (
        "min_window_substr",
        "Write a Python function `min_window(s, t)` returning the minimum window substring of `s` such that every character in `t` (including duplicates) is included in the window, or `\"\"` if none exists. Return ONLY Python code.",
        """
assert min_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_window("a", "a") == "a"
assert min_window("a", "aa") == ""
assert min_window("aaflslflsldkalskaaa", "aaa") == "aaa"
assert min_window("cabwefgewcwaefgcf", "cae") == "cwae"
""",
    ),
    (
        "burst_balloons",
        "Write a Python function `max_coins(nums)` solving the Burst Balloons problem: bursting balloon `i` gives `nums[i-1]*nums[i]*nums[i+1]` coins (with virtual 1s at boundaries). Return the maximum coins obtainable. Return ONLY Python code.",
        """
assert max_coins([3,1,5,8]) == 167
assert max_coins([1,5]) == 10
assert max_coins([7]) == 7
assert max_coins([9,76,64,21,97,60]) == 1086136
""",
    ),
    (
        "maximal_rectangle",
        "Write a Python function `maximal_rectangle(matrix)` where `matrix` is a 2D list of `'0'` and `'1'` strings. Return the area of the largest rectangle containing only `'1'`s. Return ONLY Python code.",
        """
assert maximal_rectangle([]) == 0
assert maximal_rectangle([["0"]]) == 0
assert maximal_rectangle([["1"]]) == 1
assert maximal_rectangle([
  ["1","0","1","0","0"],
  ["1","0","1","1","1"],
  ["1","1","1","1","1"],
  ["1","0","0","1","0"]
]) == 6
assert maximal_rectangle([["1","1"],["1","1"]]) == 4
""",
    ),
    (
        "alien_dictionary",
        "Write a Python function `alien_order(words)` given a list of words sorted lexicographically by an alien language's alphabet. Return a string of unique letters in valid alien alphabetical order, or `\"\"` if no valid order exists (including invalid prefix like `['abc', 'ab']` or cycles). Return ONLY Python code.",
        """
o1 = alien_order(["wrt","wrf","er","ett","rftt"])
assert o1 == "wertf", f"got {o1}"
assert alien_order(["z","x"]) == "zx"
assert alien_order(["z","x","z"]) == ""
assert alien_order(["abc","ab"]) == ""
o2 = alien_order(["z","z"])
assert o2 == "z"
""",
    ),
    (
        "basic_calc_3",
        "Write a Python function `calculate(s)` evaluating a mathematical expression string `s` containing non-negative integers, `+`, `-`, `*`, `/`, `(`, `)`, spaces, and unary `-` (e.g. `-(2+3)` or `-3+5`). Integer division truncates toward zero. Return an int. Return ONLY Python code.",
        """
assert calculate("1+1") == 2
assert calculate("6-4/2") == 4
assert calculate("2*(5+5*2)/3+(6/2+8)") == 21
assert calculate("(2+6*3+5-(3*14/7+2)*5)+3") == -12
assert calculate("-7/2") == -3
assert calculate("-(2+3)*4") == -20
assert calculate("10 - (2 - (3 - 4))") == 7
""",
    ),
    (
        "word_ladder_len",
        "Write a Python function `ladder_length(begin_word, end_word, word_list)` returning the number of words in the shortest transformation sequence from `begin_word` to `end_word` changing one letter at a time using words in `word_list`, or 0 if impossible. Return ONLY Python code.",
        """
assert ladder_length("hit", "cog", ["hot","dot","dog","lot","log","cog"]) == 5
assert ladder_length("hit", "cog", ["hot","dot","dog","lot","log"]) == 0
assert ladder_length("a", "c", ["a","b","c"]) == 2
assert ladder_length("hot", "dog", ["hot","dog"]) == 0
""",
    ),
    (
        "count_smaller_after",
        "Write a Python function `count_smaller(nums)` returning a list `counts` where `counts[i]` is the number of smaller elements to the right of `nums[i]`. Must handle 5,000 elements quickly (O(n log n)). Return ONLY Python code.",
        """
assert count_smaller([5,2,6,1]) == [2,1,1,0]
assert count_smaller([-1]) == [0]
assert count_smaller([-1,-1]) == [0,0]
arr = list(range(5000, 0, -1))
res = count_smaller(arr)
assert res[0] == 4999 and res[-1] == 0 and res[2500] == 2499
""",
    ),
]


def extract_python(text):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    return m[-1] if m else text


def run_code_test(code_text, test_code):
    src = extract_python(code_text) + "\n\n" + test_code
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
        f.write(src)
        f.flush()
        try:
            proc = subprocess.run([sys.executable, f.name], capture_output=True, text=True, timeout=10)
            return proc.returncode == 0, (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "")
        except subprocess.TimeoutExpired:
            return False, "timeout"


def run_hard_code(ref_url, cand_url, model):
    print("\n=== PART 2: Hard Executable Python Coding (8 LeetCode-Hard problems) ===")
    ref_ok = cand_ok = 0
    details = []
    for name, prompt, tests in HARD_CODE:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 8192,
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": True},
        }
        (r_data, _), (c_data, _) = call_both(ref_url, cand_url, model, payload, timeout=420)
        rp, rerr = run_code_test(r_data["choices"][0]["message"].get("content") or "", tests)
        cp, cerr = run_code_test(c_data["choices"][0]["message"].get("content") or "", tests)
        ref_ok += int(rp)
        cand_ok += int(cp)
        details.append({"name": name, "ref_ok": rp, "cand_ok": cp, "ref_err": rerr, "cand_err": cerr})
        print(f"  {name:22s}: 2.9={'PASS' if rp else 'FAIL('+rerr[:45]+')'} | 1.55={'PASS' if cp else 'FAIL('+cerr[:45]+')'}")
    print(f"  Hard Code score: 2.9bpw = {ref_ok}/{len(HARD_CODE)} | 1.55bpw = {cand_ok}/{len(HARD_CODE)}")
    return {"ref": ref_ok, "cand": cand_ok, "total": len(HARD_CODE), "details": details}


# ---------------------------------------------------------------------------
# 3. ~100K-Token Multi-Hop Dependency Reasoning (2 tests)
# ---------------------------------------------------------------------------
def build_multihop_doc(target_tokens, entries):
    filler = (
        "Routine telemetry packet archived from sector relay node; voltage nominal, "
        "thermal envelope within specification, checksum verified against baseline ledger. "
    )
    n_lines = max(50, target_tokens // 24)
    lines = [f"[ENTRY {i:05d}] {filler}" for i in range(n_lines)]
    fracs = [0.08, 0.27, 0.49, 0.71, 0.91]
    for frac, text in zip(fracs, entries):
        lines[int(n_lines * frac)] = f"[AUDIT UPDATE] {text}"
    return "\n".join(lines)


def run_hard_longctx(ref_url, cand_url, model):
    print("\n=== PART 3: ~100K-Token 5-Hop Dependency Reasoning (2 tests) ===")
    # Test 1: Base=400 -> +120 = 520 -> supersede: actually +160 instead of +120 => 560 -> split equally among 4 teams => 140 -> Team A transfers 25 to Team B => Team B has 165.
    # Test 2: Vault K starts at 1000 -> Deposit 350 (1350) -> Withdraw 275 (1075) -> Multiply by 2 via matching grant (2150) -> Fee of 150 deducted => 2000.
    tests = [
        (
            "multihop_budget_100k",
            70000,
            [
                "Initial funding pool for Division Orion is set to 400 credits.",
                "Amendment 1: Add 120 credits to Division Orion's funding pool.",
                "Amendment 2 (SUPERSEDES Amendment 1): Replace Amendment 1's addition with 160 credits instead of 120.",
                "Distribution rule: Divide Division Orion's final funding pool equally among 4 teams (Alpha, Beta, Gamma, Delta).",
                "Inter-team transfer: Team Alpha transfers 25 credits from its share to Team Beta.",
            ],
            "Following all audit updates in chronological order (respecting any superseding amendments), how many credits does Team Beta end up with? Put your final integer in \\boxed{}.",
            "165",
        ),
        (
            "multihop_vault_100k",
            70000,
            [
                "Step 1: Vault K opens with a balance of 1000 units.",
                "Step 2: Vault K receives a deposit of 350 units.",
                "Step 3: Vault K has a withdrawal of 275 units.",
                "Step 4: A matching grant doubles the entire current balance of Vault K.",
                "Step 5: A flat maintenance fee of 150 units is deducted from Vault K.",
            ],
            "Compute the final balance of Vault K after applying Steps 1 through 5 in order. Put your final integer in \\boxed{}.",
            "2000",
        ),
    ]
    ref_ok = cand_ok = 0
    details = []
    for name, target_tok, entries, question, want in tests:
        doc = build_multihop_doc(target_tok, entries)
        payload = {
            "messages": [{"role": "user", "content": f"{doc}\n\nQuestion: {question}"}],
            "temperature": 0,
            "max_tokens": 2048,
            "reasoning_effort": "medium",
            "chat_template_kwargs": {"enable_thinking": True},
        }
        (r_data, r_dt), (c_data, c_dt) = call_both(ref_url, cand_url, model, payload, timeout=420)
        r_ans = extract_boxed(r_data["choices"][0]["message"].get("content") or "")
        c_ans = extract_boxed(c_data["choices"][0]["message"].get("content") or "")
        ptok = r_data["usage"]["prompt_tokens"]
        rp = r_ans == want
        cp = c_ans == want
        ref_ok += int(rp)
        cand_ok += int(cp)
        details.append({"name": name, "prompt_tokens": ptok, "want": want, "ref": r_ans, "cand": c_ans, "ref_ok": rp, "cand_ok": cp})
        print(
            f"  {name} (~{ptok} tok): "
            f"2.9={'PASS' if rp else 'FAIL('+r_ans+')'} ({r_dt:.1f}s) | "
            f"1.55={'PASS' if cp else 'FAIL('+c_ans+')'} ({c_dt:.1f}s) [want {want}]"
        )
    return {"ref": ref_ok, "cand": cand_ok, "total": len(tests), "details": details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.environ.get("REF_URL", "http://127.0.0.1:8888"), help="Baseline endpoint URL (e.g. http://<baseline-host>:8888)")
    ap.add_argument("--cand", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--out", default="runs/hard-2.9-vs-1.55.json")
    args = ap.parse_args()

    print(f"Baseline (2.9bpw):  {args.ref}")
    print(f"Candidate (1.55bpw): {args.cand}")

    report = {
        "hard_math": run_hard_math(args.ref, args.cand, args.model),
        "hard_code": run_hard_code(args.ref, args.cand, args.model),
        "hard_longctx": run_hard_longctx(args.ref, args.cand, args.model),
    }

    m, c, l = report["hard_math"], report["hard_code"], report["hard_longctx"]
    tr = m["ref"] + c["ref"] + l["ref"]
    tc = m["cand"] + c["cand"] + l["cand"]
    tn = m["total"] + c["total"] + l["total"]
    print("\n" + "=" * 70)
    print("HARD BENCHMARK SUMMARY: 2.9bpw (TP=2) vs 1.55bpw (TP=1)")
    print("=" * 70)
    print(f"  AIME/Olympiad Math (10):     2.9={m['ref']}/{m['total']} | 1.55={m['cand']}/{m['total']}")
    print(f"  LeetCode-Hard Coding (8):    2.9={c['ref']}/{c['total']} | 1.55={c['cand']}/{c['total']}")
    print(f"  ~100K 5-Hop Reasoning (2):   2.9={l['ref']}/{l['total']} | 1.55={l['cand']}/{l['total']}")
    print(f"  OVERALL HARD SCORE:          2.9={tr}/{tn} ({tr/tn*100:.1f}%) | 1.55={tc}/{tn} ({tc/tn*100:.1f}%)")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved full JSON report to {args.out}")


if __name__ == "__main__":
    main()
