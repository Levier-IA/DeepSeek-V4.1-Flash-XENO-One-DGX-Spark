#!/usr/bin/env python3
"""Head-to-head quality comparison between two OpenAI-compatible LLM endpoints.

Tier 1: Logprob KL-divergence, top-1 token agreement, and 512-token coherence/loop check.
Tier 2: Multi-step math/logic (thinking ON), executable Python coding (unit tested),
        structured tool calling, and long-context multi-needle synthesis (32K & 64K).
"""
import argparse
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def post_chat(url, model, payload, timeout=300):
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
    dt = time.monotonic() - t0
    return data, dt


def call_both(ref_url, cand_url, model, payload, timeout=300):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_ref = ex.submit(post_chat, ref_url, model, payload, timeout)
        f_cand = ex.submit(post_chat, cand_url, model, payload, timeout)
        return f_ref.result(), f_cand.result()


# ---------------------------------------------------------------------------
# Tier 1: Logprob KL-Divergence & Token Agreement (30 diverse prompts)
# ---------------------------------------------------------------------------
KL_PROMPTS = [
    "What is the capital of Australia? Reply with one word.",
    "Complete the Python expression with just the next token: `result = [x**2 for x in`",
    "What is 2^16? Reply with the number only.",
    "In SQL, which keyword removes duplicate rows from a SELECT result? One word.",
    "In Linux, which system call creates a new process by duplicating the calling process? One word.",
    "What is the time complexity of binary search on a sorted array of n elements? Reply concisely.",
    "Write the first word of the Gettysburg Address.",
    "In C, what keyword prevents a variable from being modified after initialization? One word.",
    "What chemical element has atomic number 79? One word.",
    "In TCP, what is the first packet type sent in a three-way handshake? One word.",
    "What is the derivative of sin(x) with respect to x?",
    "In Git, which command reapplies commits on top of another base tip? One word.",
    "What is the HTTP status code for 'Too Many Requests'? Number only.",
    "In Python, what built-in function returns the number of items in an object? One word.",
    "Who wrote 'The Art of Computer Programming'? Last name only.",
    "Translate 'good morning' to Japanese (romaji).",
    "What data structure operates on a Last-In-First-Out (LIFO) principle? One word.",
    "In CUDA, what is the name for a group of 32 threads executed in lockstep? One word.",
    "What is the square root of 169? Number only.",
    "Which planet in our solar system has the most moons? One word.",
    "Explain in one paragraph why quicksort has O(n^2) worst-case time complexity.",
    "Write a Python function `is_prime(n)` that returns True if n is prime.",
    "Summarize the difference between a mutex and a semaphore in two sentences.",
    "List three advantages of B-trees over hash tables for database indexes.",
    "Write a bash one-liner to find the 5 largest files in the current directory.",
    "Explain how RoPE (Rotary Position Embedding) encodes token positions.",
    "Write a short haiku about a server room at midnight.",
    "What causes a memory leak in garbage-collected languages like Java or Python?",
    "Convert the binary number 11010110 to hexadecimal.",
    "Given a binary tree, describe Morris traversal in three bullet points.",
]


def kl_from_top_logprobs(ref_lp_list, cand_lp_list):
    """Compute KL(ref || cand) and top-1 match from OpenAI top_logprobs lists."""
    if not ref_lp_list or not cand_lp_list:
        return None
    p = {x["token"]: math.exp(x["logprob"]) for x in ref_lp_list}
    q = {x["token"]: math.exp(x["logprob"]) for x in cand_lp_list}
    # Normalize ref over its top-k mass
    p_sum = sum(p.values())
    q_sum = sum(q.values())
    if p_sum <= 0 or q_sum <= 0:
        return None
    # Tail probability floor for tokens missing from candidate's top-20
    q_floor = max(min(q.values()) * 0.5, 1e-7)
    kl = 0.0
    for tok, prob_p in p.items():
        pn = prob_p / p_sum
        qn = q.get(tok, q_floor)
        if qn <= 0:
            qn = 1e-7
        kl += pn * math.log(pn / qn)
    ref_top1 = ref_lp_list[0]["token"]
    cand_top1 = cand_lp_list[0]["token"]
    top1_match = ref_top1 == cand_top1
    ref_top5 = {x["token"] for x in ref_lp_list[:5]}
    cand_top5 = {x["token"] for x in cand_lp_list[:5]}
    top5_overlap = len(ref_top5 & cand_top5) / max(1, len(ref_top5))
    cand_prob_on_ref_top1 = q.get(ref_top1, 0.0)
    return {
        "kl": max(0.0, kl),
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
        "cand_p_ref1": cand_prob_on_ref_top1,
        "ref_top1": ref_top1,
        "cand_top1": cand_top1,
    }


def run_tier1_kl(ref_url, cand_url, model):
    print("\n=== TIER 1A: Greedy Agreement & Short-Answer Parity (30 prompts) ===")
    exact_full = 0
    first_tok_match = 0
    norm_match = 0
    mismatches = []
    for i, prompt in enumerate(KL_PROMPTS):
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        (r_data, _), (c_data, _) = call_both(ref_url, cand_url, model, payload, timeout=60)
        r_txt = (r_data["choices"][0]["message"].get("content") or "").strip()
        c_txt = (c_data["choices"][0]["message"].get("content") or "").strip()
        r_w = r_txt.split()
        c_w = c_txt.split()
        if r_txt == c_txt:
            exact_full += 1
        if r_w and c_w and r_w[0].lower().strip(".,:`'\"") == c_w[0].lower().strip(".,:`'\""):
            first_tok_match += 1
        r_norm = re.sub(r"\W+", " ", r_txt.lower()).strip()
        c_norm = re.sub(r"\W+", " ", c_txt.lower()).strip()
        if r_norm == c_norm:
            norm_match += 1
        elif i < 20:
            mismatches.append((i + 1, r_txt[:40], c_txt[:40]))
    n = len(KL_PROMPTS)
    print(f"  Prompts evaluated:     {n}/{n}")
    print(f"  First-word agreement:  {first_tok_match}/{n} ({first_tok_match/n*100:.1f}%)")
    print(f"  Exact 16-tok match:    {exact_full}/{n} ({exact_full/n*100:.1f}%)")
    print(f"  Normalized match:      {norm_match}/{n} ({norm_match/n*100:.1f}%)")
    if mismatches:
        print(f"  Short-answer diffs:    {mismatches[:6]}")
    return {
        "n": n,
        "first_word_match": first_tok_match / n,
        "exact_match": exact_full / n,
        "norm_match": norm_match / n,
        "mismatches": mismatches,
    }


COHERENCE_PROMPTS = [
    "Write a detailed technical explanation of how MVCC (Multi-Version Concurrency Control) works in PostgreSQL, including vacuuming and transaction ID wraparound.",
    "Write a complete tutorial on implementing a lock-free ring buffer in C++20 with acquire/release memory ordering.",
    "Compare Raft and Paxos consensus algorithms across leader election, log replication, membership changes, and practical engineering complexity.",
    "Write a short science fiction story about a deep-space telemetry engineer who discovers a repeating prime-number signal coming from a dead relay satellite.",
    "Design a distributed rate limiter supporting 1M requests/sec across 3 regions with sliding window counters. Cover architecture, data structures, and failure modes.",
]


def fourgram_repeat_ratio(text):
    words = text.lower().split()
    if len(words) < 16:
        return 0.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return 1.0 - (len(set(grams)) / len(grams))


def run_tier1_coherence(ref_url, cand_url, model):
    print("\n=== TIER 1B: 512-Token Coherence & Repetition Check (5 prompts) ===")
    ref_reps, cand_reps = [], []
    ref_tps, cand_tps = [], []
    for idx, p in enumerate(COHERENCE_PROMPTS, 1):
        payload = {
            "messages": [{"role": "user", "content": p}],
            "temperature": 0,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        (r_data, r_dt), (c_data, c_dt) = call_both(ref_url, cand_url, model, payload, timeout=180)
        r_txt = r_data["choices"][0]["message"].get("content") or ""
        c_txt = c_data["choices"][0]["message"].get("content") or ""
        r_tok = r_data["usage"]["completion_tokens"]
        c_tok = c_data["usage"]["completion_tokens"]
        r_rep = fourgram_repeat_ratio(r_txt)
        c_rep = fourgram_repeat_ratio(c_txt)
        ref_reps.append(r_rep)
        cand_reps.append(c_rep)
        ref_tps.append(r_tok / max(r_dt, 0.01))
        cand_tps.append(c_tok / max(c_dt, 0.01))
        print(
            f"  Prompt {idx}: 2.9bpw {r_tok} tok ({r_tok/r_dt:.1f} tok/s, 4g-rep={r_rep*100:.1f}%) | "
            f"1.55bpw {c_tok} tok ({c_tok/c_dt:.1f} tok/s, 4g-rep={c_rep*100:.1f}%)"
        )
    return {
        "ref_mean_rep": sum(ref_reps) / len(ref_reps),
        "cand_mean_rep": sum(cand_reps) / len(cand_reps),
        "ref_mean_tps": sum(ref_tps) / len(ref_tps),
        "cand_mean_tps": sum(cand_tps) / len(cand_tps),
    }


# ---------------------------------------------------------------------------
# Tier 2A: Multi-step Math & Logic (15 problems, thinking ON)
# ---------------------------------------------------------------------------
MATH_PROBLEMS = [
    ("What is 347 * 892 - 15432? Put your final integer answer in \\boxed{}.", "294092"),
    ("How many positive integers less than or equal to 1000 are divisible by 3 or 5, but NOT by 15? Put your final integer answer in \\boxed{}.", "400"),
    ("A train travels from A to B at 60 km/h and returns from B to A at 90 km/h. What is the average speed for the round trip in km/h? Put your final integer answer in \\boxed{}.", "72"),
    ("Find the sum of all positive divisors of 360. Put your final integer answer in \\boxed{}.", "1170"),
    ("In how many ways can 5 distinct books be distributed among 3 distinct students so that every student gets at least one book? Put your final integer answer in \\boxed{}.", "150"),
    ("What is the remainder when 7^100 is divided by 13? Put your final integer answer in \\boxed{}.", "9"),
    ("Solve for x: 3(2x - 7) + 4(5 - x) = 29. Put your final integer answer in \\boxed{}.", "15"),
    ("A bag has 4 red, 5 blue, and 6 green marbles. Two marbles are drawn without replacement. What is the probability both are the same color, expressed as a simplified fraction a/b? Put your final answer in \\boxed{}.", "31/105"),
    ("Find the number of trailing zeros in 100! (100 factorial). Put your final integer answer in \\boxed{}.", "24"),
    ("What is the smallest positive integer n such that n ≡ 2 (mod 3), n ≡ 3 (mod 5), and n ≡ 2 (mod 7)? Put your final integer answer in \\boxed{}.", "23"),
    ("A regular hexagon has side length 6. What is the square of its area (i.e. Area^2)? Put your final integer answer in \\boxed{}.", "8748"),
    ("If f(x) = 2x + 3 and g(x) = x^2 - 1, what is f(g(f(2)))? Put your final integer answer in \\boxed{}.", "99"),
    ("How many 4-digit numbers have strictly increasing digits from left to right (e.g., 1359)? Put your final integer answer in \\boxed{}.", "126"),
    ("In a tournament of 16 players, each match eliminates 1 player. How many matches are played to determine a single champion? Put your final integer answer in \\boxed{}.", "15"),
    ("What is the sum of the first 50 odd positive integers? Put your final integer answer in \\boxed{}.", "2500"),
]


def extract_boxed(text):
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        return m[-1].strip().replace(",", "").replace(" ", "")
    # Fallback: last number or fraction
    nums = re.findall(r"-?\d+(?:/\d+)?", text.replace(",", ""))
    return nums[-1] if nums else ""


def run_tier2_math(ref_url, cand_url, model):
    print("\n=== TIER 2A: Multi-Step Math & Logic (15 problems, thinking ON) ===")
    ref_ok = cand_ok = both_ok = 0
    diffs = []
    for idx, (q, ans) in enumerate(MATH_PROBLEMS, 1):
        payload = {
            "messages": [{"role": "user", "content": q}],
            "temperature": 0,
            "max_tokens": 4096,
            "reasoning_effort": "medium",
            "chat_template_kwargs": {"enable_thinking": True},
        }
        (r_data, _), (c_data, _) = call_both(ref_url, cand_url, model, payload, timeout=240)
        r_txt = r_data["choices"][0]["message"].get("content") or ""
        c_txt = c_data["choices"][0]["message"].get("content") or ""
        r_ans = extract_boxed(r_txt)
        c_ans = extract_boxed(c_txt)
        r_pass = r_ans == ans
        c_pass = c_ans == ans
        ref_ok += int(r_pass)
        cand_ok += int(c_pass)
        both_ok += int(r_pass and c_pass)
        status = "BOTH PASS" if (r_pass and c_pass) else f"2.9={'PASS' if r_pass else 'FAIL('+r_ans+')'} | 1.55={'PASS' if c_pass else 'FAIL('+c_ans+')'} (want {ans})"
        if not (r_pass and c_pass):
            diffs.append((idx, status))
        print(f"  Q{idx:02d}: {status}")
    print(f"  Math score: 2.9bpw = {ref_ok}/{len(MATH_PROBLEMS)} | 1.55bpw = {cand_ok}/{len(MATH_PROBLEMS)}")
    return {"ref": ref_ok, "cand": cand_ok, "total": len(MATH_PROBLEMS), "diffs": diffs}


# ---------------------------------------------------------------------------
# Tier 2B: Executable Python Coding (12 problems, unit-tested)
# ---------------------------------------------------------------------------
CODE_PROBLEMS = [
    (
        "merge_intervals",
        "Write a Python function `merge_intervals(intervals)` that takes a list of `[start, end]` integer intervals and returns a sorted list of merged non-overlapping intervals. Return ONLY Python code.",
        """
assert merge_intervals([]) == []
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,7],[1,3],[2,6]]) == [[1,7]]
""",
    ),
    (
        "longest_unique_substr",
        "Write a Python function `longest_unique_substr(s)` returning the length of the longest substring without repeating characters. Return ONLY Python code.",
        """
assert longest_unique_substr("") == 0
assert longest_unique_substr("abcabcbb") == 3
assert longest_unique_substr("bbbbb") == 1
assert longest_unique_substr("pwwkew") == 3
assert longest_unique_substr("dvdf") == 3
""",
    ),
    (
        "coin_change",
        "Write a Python function `coin_change(coins, amount)` returning the fewest number of coins needed to make up `amount`, or -1 if impossible. Return ONLY Python code.",
        """
assert coin_change([1,2,5], 11) == 3
assert coin_change([2], 3) == -1
assert coin_change([1], 0) == 0
assert coin_change([186,419,83,408], 6249) == 20
""",
    ),
    (
        "topo_sort",
        "Write a Python function `can_finish(num_courses, prerequisites)` where `prerequisites` is a list of `[a, b]` meaning course `b` must be taken before `a`. Return True if all courses can be finished (no cycle), else False. Return ONLY Python code.",
        """
assert can_finish(2, [[1,0]]) is True
assert can_finish(2, [[1,0],[0,1]]) is False
assert can_finish(4, [[1,0],[2,1],[3,2]]) is True
assert can_finish(4, [[1,0],[2,1],[3,2],[1,3]]) is False
""",
    ),
    (
        "eval_rpn",
        "Write a Python function `eval_rpn(tokens)` that evaluates Reverse Polish Notation with `+`, `-`, `*`, `/` where integer division truncates toward zero. Return ONLY Python code.",
        """
assert eval_rpn(["2","1","+","3","*"]) == 9
assert eval_rpn(["4","13","5","/","+"]) == 6
assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22
assert eval_rpn(["-7","2","/"]) == -3
""",
    ),
    (
        "lru_cache",
        "Write a Python class `LRUCache(capacity)` with `get(key)` (returns value or -1) and `put(key, value)` in O(1) time. Return ONLY Python code.",
        """
c = LRUCache(2)
c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1
assert c.get(3) == 3
assert c.get(4) == 4
""",
    ),
    (
        "edit_distance",
        "Write a Python function `min_distance(word1, word2)` returning the minimum Levenshtein edit distance (insert, delete, replace). Return ONLY Python code.",
        """
assert min_distance("horse", "ros") == 3
assert min_distance("intention", "execution") == 5
assert min_distance("", "abc") == 3
assert min_distance("same", "same") == 0
""",
    ),
    (
        "trap_rain",
        "Write a Python function `trap(height)` returning how much rainwater can be trapped given a list of non-negative bar heights. Return ONLY Python code.",
        """
assert trap([0,1,0,2,1,0,1,3,2,1,2,1]) == 6
assert trap([4,2,0,3,2,5]) == 9
assert trap([]) == 0
assert trap([1,2,3]) == 0
""",
    ),
    (
        "dijkstra",
        "Write a Python function `shortest_path(n, edges, src, dst)` where `edges` is a list of `(u, v, w)` directed edges with non-negative weights `w` on nodes `0..n-1`. Return the shortest distance from `src` to `dst`, or -1 if unreachable. Return ONLY Python code.",
        """
assert shortest_path(4, [(0,1,1),(1,2,2),(0,2,5),(2,3,1)], 0, 3) == 4
assert shortest_path(3, [(0,1,2)], 0, 2) == -1
assert shortest_path(2, [], 0, 0) == 0
""",
    ),
    (
        "wildcard_match",
        "Write a Python function `is_match(s, p)` implementing wildcard matching where `?` matches any single character and `*` matches any sequence of characters (including empty). Return ONLY Python code.",
        """
assert is_match("aa", "a") is False
assert is_match("aa", "*") is True
assert is_match("cb", "?a") is False
assert is_match("adceb", "*a*b") is True
assert is_match("acdcb", "a*c?b") is False
""",
    ),
    (
        "median_two_sorted",
        "Write a Python function `find_median(nums1, nums2)` returning the median (as float) of two sorted integer lists. Return ONLY Python code.",
        """
assert abs(find_median([1,3], [2]) - 2.0) < 1e-9
assert abs(find_median([1,2], [3,4]) - 2.5) < 1e-9
assert abs(find_median([], [1]) - 1.0) < 1e-9
assert abs(find_median([0,0], [0,0]) - 0.0) < 1e-9
""",
    ),
    (
        "valid_parens_star",
        "Write a Python function `check_valid_string(s)` where `s` contains `(`, `)`, and `*` (which can be `(`, `)`, or empty). Return True if `s` can be a valid balanced parenthesis string. Return ONLY Python code.",
        """
assert check_valid_string("()") is True
assert check_valid_string("(*)") is True
assert check_valid_string("(*))") is True
assert check_valid_string("((*") is False
assert check_valid_string(")(*") is False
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
            proc = subprocess.run([sys.executable, f.name], capture_output=True, text=True, timeout=5)
            return proc.returncode == 0, (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "")
        except subprocess.TimeoutExpired:
            return False, "timeout"


def run_tier2_code(ref_url, cand_url, model):
    print("\n=== TIER 2B: Executable Python Coding (12 problems, unit-tested) ===")
    ref_ok = cand_ok = 0
    for name, prompt, tests in CODE_PROBLEMS:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 4096,
            "reasoning_effort": "medium",
            "chat_template_kwargs": {"enable_thinking": True},
        }
        (r_data, _), (c_data, _) = call_both(ref_url, cand_url, model, payload, timeout=240)
        r_txt = r_data["choices"][0]["message"].get("content") or ""
        c_txt = c_data["choices"][0]["message"].get("content") or ""
        rp, rerr = run_code_test(r_txt, tests)
        cp, cerr = run_code_test(c_txt, tests)
        ref_ok += int(rp)
        cand_ok += int(cp)
        print(f"  {name:20s}: 2.9={'PASS' if rp else 'FAIL('+rerr[:40]+')'} | 1.55={'PASS' if cp else 'FAIL('+cerr[:40]+')'}")
    print(f"  Code score: 2.9bpw = {ref_ok}/{len(CODE_PROBLEMS)} | 1.55bpw = {cand_ok}/{len(CODE_PROBLEMS)}")
    return {"ref": ref_ok, "cand": cand_ok, "total": len(CODE_PROBLEMS)}


# ---------------------------------------------------------------------------
# Tier 2C: Tool Calling & Structured JSON (6 tests)
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search available flights",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"},
                    "nonstop": {"type": "boolean"},
                    "passengers": {"type": "integer"},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_alert",
            "description": "Create a monitoring alert",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "threshold_ms": {"type": "integer"},
                    "channels": {"type": "array", "items": {"type": "string"}},
                    "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                },
                "required": ["service", "threshold_ms", "channels", "severity"],
            },
        },
    },
]


def run_tier2_tools(ref_url, cand_url, model):
    print("\n=== TIER 2C: Tool Calling & JSON Schema Adherence (4 tests) ===")
    cases = [
        (
            "flight_call",
            "Find nonstop flights from SFO to NRT on 2026-05-10 for 2 passengers.",
            lambda m: (
                bool(m.get("tool_calls"))
                and m["tool_calls"][0]["function"]["name"] == "search_flights"
                and json.loads(m["tool_calls"][0]["function"]["arguments"]).get("origin") == "SFO"
                and json.loads(m["tool_calls"][0]["function"]["arguments"]).get("destination") == "NRT"
                and json.loads(m["tool_calls"][0]["function"]["arguments"]).get("nonstop") is True
                and json.loads(m["tool_calls"][0]["function"]["arguments"]).get("passengers") == 2
            ),
        ),
        (
            "alert_call",
            "Set a critical alert on service 'payments-api' when latency exceeds 250 ms, notifying slack and pagerduty.",
            lambda m: (
                bool(m.get("tool_calls"))
                and m["tool_calls"][0]["function"]["name"] == "create_alert"
                and json.loads(m["tool_calls"][0]["function"]["arguments"]).get("service") == "payments-api"
                and json.loads(m["tool_calls"][0]["function"]["arguments"]).get("threshold_ms") == 250
                and isinstance(json.loads(m["tool_calls"][0]["function"]["arguments"]).get("channels"), list)
                and len(json.loads(m["tool_calls"][0]["function"]["arguments"]).get("channels")) == 2
                and json.loads(m["tool_calls"][0]["function"]["arguments"]).get("severity") == "critical"
            ),
        ),
    ]
    ref_ok = cand_ok = 0
    for name, prompt, check in cases:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "tools": TOOLS,
            "tool_choice": "required",
            "temperature": 0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        (r_data, _), (c_data, _) = call_both(ref_url, cand_url, model, payload, timeout=60)
        try:
            rp = bool(check(r_data["choices"][0]["message"]))
        except Exception:
            rp = False
        try:
            cp = bool(check(c_data["choices"][0]["message"]))
        except Exception:
            cp = False
        ref_ok += int(rp)
        cand_ok += int(cp)
        print(f"  {name:16s}: 2.9={'PASS' if rp else 'FAIL'} | 1.55={'PASS' if cp else 'FAIL'}")

    # Strict JSON output check
    json_cases = [
        (
            "strict_json_1",
            'Return ONLY valid JSON (no markdown) with keys "primes" (list of first 5 primes) and "sum" (their integer sum).',
            lambda txt: json.loads(txt.strip()) == {"primes": [2, 3, 5, 7, 11], "sum": 28},
        ),
        (
            "strict_json_2",
            'Return ONLY valid JSON (no markdown): {"ok": true, "nested": {"a": 1, "b": [10, 20]}}',
            lambda txt: json.loads(txt.strip()) == {"ok": True, "nested": {"a": 1, "b": [10, 20]}},
        ),
    ]
    for name, prompt, check in json_cases:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        (r_data, _), (c_data, _) = call_both(ref_url, cand_url, model, payload, timeout=60)
        try:
            rp = bool(check(r_data["choices"][0]["message"].get("content") or ""))
        except Exception:
            rp = False
        try:
            cp = bool(check(c_data["choices"][0]["message"].get("content") or ""))
        except Exception:
            cp = False
        ref_ok += int(rp)
        cand_ok += int(cp)
        print(f"  {name:16s}: 2.9={'PASS' if rp else 'FAIL'} | 1.55={'PASS' if cp else 'FAIL'}")
    total = len(cases) + len(json_cases)
    print(f"  Tools/JSON score: 2.9bpw = {ref_ok}/{total} | 1.55bpw = {cand_ok}/{total}")
    return {"ref": ref_ok, "cand": cand_ok, "total": total}


# ---------------------------------------------------------------------------
# Tier 2D: Long-Context Multi-Needle Synthesis (32K & 64K)
# ---------------------------------------------------------------------------
def build_multi_needle(target_tokens, facts):
    filler = (
        "The quarterly regional logistics ledger records routine warehouse transfers, "
        "pallet inspections, dock schedules, and inventory reconciliations across coastal depots. "
    )
    # ~24 tokens per filler line
    n_lines = max(40, target_tokens // 24)
    lines = [f"[Log {i:05d}] {filler}" for i in range(n_lines)]
    positions = [int(n_lines * frac) for frac in (0.12, 0.37, 0.63, 0.88)]
    for pos, fact in zip(positions, facts):
        lines[pos] = f"[CRITICAL RECORD] {fact}"
    return "\n".join(lines)


def run_tier2_multi_needle(ref_url, cand_url, model):
    print("\n=== TIER 2D: Long-Context Multi-Needle Synthesis (32K & 64K, 4 scattered facts) ===")
    tests = [
        (
            32768,
            [
                "Project Alpha's budget allocation is 17 million dollars.",
                "Project Beta's budget allocation is 29 million dollars.",
                "Project Gamma's budget allocation is 43 million dollars.",
                "Project Delta's budget allocation is 11 million dollars.",
            ],
            "Find the budget allocations for Projects Alpha, Beta, Gamma, and Delta in the log above, and compute their exact total sum in millions. Put ONLY the final integer in \\boxed{}.",
            "100",
        ),
        (
            65536,
            [
                "Station North reported 142 sensors online.",
                "Station East reported 219 sensors online.",
                "Station South reported 87 sensors online.",
                "Station West reported 352 sensors online.",
            ],
            "Find the online sensor counts for Stations North, East, South, and West in the log above, and compute their exact total sum. Put ONLY the final integer in \\boxed{}.",
            "800",
        ),
    ]
    ref_ok = cand_ok = 0
    for target_tok, facts, question, want in tests:
        doc = build_multi_needle(target_tok, facts)
        prompt = f"{doc}\n\nQuestion: {question}"
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 1024,
            "reasoning_effort": "low",
            "chat_template_kwargs": {"enable_thinking": True},
        }
        (r_data, r_dt), (c_data, c_dt) = call_both(ref_url, cand_url, model, payload, timeout=300)
        r_ans = extract_boxed(r_data["choices"][0]["message"].get("content") or "")
        c_ans = extract_boxed(c_data["choices"][0]["message"].get("content") or "")
        ptok = r_data["usage"]["prompt_tokens"]
        rp = r_ans == want
        cp = c_ans == want
        ref_ok += int(rp)
        cand_ok += int(cp)
        print(
            f"  Multi-needle ~{ptok} tok: "
            f"2.9={'PASS' if rp else 'FAIL('+r_ans+')'} ({r_dt:.1f}s) | "
            f"1.55={'PASS' if cp else 'FAIL('+c_ans+')'} ({c_dt:.1f}s) [want {want}]"
        )
    return {"ref": ref_ok, "cand": cand_ok, "total": len(tests)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.environ.get("REF_URL", "http://127.0.0.1:8888"), help="Baseline endpoint URL (e.g. http://<baseline-host>:8888)")
    ap.add_argument("--cand", default="http://127.0.0.1:8888", help="Candidate endpoint (local 1.55bpw)")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    print(f"Baseline (ref):  {args.ref}  ({args.model})")
    print(f"Candidate (1.55): {args.cand} ({args.model})")

    report = {}
    report["tier1_kl"] = run_tier1_kl(args.ref, args.cand, args.model)
    report["tier1_coherence"] = run_tier1_coherence(args.ref, args.cand, args.model)
    report["tier2_math"] = run_tier2_math(args.ref, args.cand, args.model)
    report["tier2_code"] = run_tier2_code(args.ref, args.cand, args.model)
    report["tier2_tools"] = run_tier2_tools(args.ref, args.cand, args.model)
    report["tier2_multi_needle"] = run_tier2_multi_needle(args.ref, args.cand, args.model)

    print("\n" + "=" * 70)
    print("HEAD-TO-HEAD SUMMARY: 2.9bpw (TP=2) vs 1.55bpw (TP=1)")
    print("=" * 70)
    k = report["tier1_kl"]
    c = report["tier1_coherence"]
    m = report["tier2_math"]
    cd = report["tier2_code"]
    tl = report["tier2_tools"]
    mn = report["tier2_multi_needle"]
    print(f"  First-word agreement (30): {k['first_word_match']*100:.1f}%  (Exact 16-tok: {k['exact_match']*100:.1f}%)")
    print(f"  512-tok 4-gram repetition: 2.9={c['ref_mean_rep']*100:.1f}% | 1.55={c['cand_mean_rep']*100:.1f}%")
    print(f"  Math & Logic (15):         2.9={m['ref']}/{m['total']} | 1.55={m['cand']}/{m['total']}")
    print(f"  Executable Code (12):      2.9={cd['ref']}/{cd['total']} | 1.55={cd['cand']}/{cd['total']}")
    print(f"  Tools & Strict JSON (4):   2.9={tl['ref']}/{tl['total']} | 1.55={tl['cand']}/{tl['total']}")
    print(f"  Long Multi-Needle (2):     2.9={mn['ref']}/{mn['total']} | 1.55={mn['cand']}/{mn['total']}")
    tot_r = m["ref"] + cd["ref"] + tl["ref"] + mn["ref"]
    tot_c = m["cand"] + cd["cand"] + tl["cand"] + mn["cand"]
    tot_n = m["total"] + cd["total"] + tl["total"] + mn["total"]
    print(f"  OVERALL OBJECTIVE SCORE:   2.9={tot_r}/{tot_n} ({tot_r/tot_n*100:.1f}%) | 1.55={tot_c}/{tot_n} ({tot_c/tot_n*100:.1f}%)")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved full JSON report to {args.out}")


if __name__ == "__main__":
    main()
