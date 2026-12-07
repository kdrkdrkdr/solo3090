"""수락률이 작업 탓인지 엔진 탓인지 가리기 위한 영어 프롬프트 (직접 쓴 산수 문장제 + 설명·코드 과제) → bench/out/english_prompts.pt.
공개된 같은 모델의 MTP 수락률 (영어 GSM8K 류) 과 견주는 용도."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from solo3090.config import MAX_MODEL_LEN, MODEL_DIR  # noqa: E402
from solo3090.server import clamp_max_tokens, render_prompt  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

MATH = [
    "A bakery sells muffins for $3 each and cookies for $2 each. On Monday it sold 47 muffins and 65 cookies. On Tuesday it sold 12 fewer muffins but twice as many cookies. How much money did the bakery make over the two days?",
    "Tom reads 35 pages of a book every weekday and 60 pages on each weekend day. The book has 1,240 pages. If he starts on a Monday, on which day of the week does he finish the book, and how many pages does he read on that last day?",
    "A water tank holds 2,400 liters. A pipe fills it at 45 liters per minute while a leak drains 9 liters per minute. If the tank starts one quarter full, how many minutes until it is full?",
    "Sara has 3 times as many stickers as Ben. After Sara gives Ben 24 stickers, they have the same number. How many stickers did each have at the start?",
    "A train leaves a station at 9:15 traveling 80 km/h. A second train leaves the same station at 10:00 on the same track traveling 110 km/h. At what time does the second train catch up with the first?",
    "A farmer has 156 apples and 204 oranges. He wants to pack them into identical baskets with no fruit left over, each basket holding the same number of apples and the same number of oranges. What is the largest number of baskets he can make, and what does each basket contain?",
    "A shop marks a jacket up by 40% over its cost, then offers a 25% discount on the marked price. If the final price is $126, what was the cost, and what percent profit does the shop make?",
    "Three friends split a restaurant bill. Anna pays 40% of the bill, Brian pays $18 less than Anna, and Chloe pays the remaining $33. What was the total bill?",
    "A rectangular garden is 14 meters longer than it is wide. Its perimeter is 92 meters. A path 1 meter wide runs around the outside of the garden. What is the area of the path?",
    "A printer prints 28 pages per minute. A second printer prints 36 pages per minute but needs a 3-minute warm-up. If both start at the same time on a job of 1,200 pages shared between them, how long does the job take?",
    "Liam saves $15 in the first week and each week saves $4 more than the week before. How many weeks does it take him to save at least $600 in total?",
    "A recipe needs 2.5 cups of flour for 12 pancakes. How many cups are needed for 54 pancakes, and if a bag holds 18 cups, how many full batches of 54 pancakes can be made from 3 bags?",
    "A car uses 6.4 liters of fuel per 100 km in the city and 4.8 liters per 100 km on the highway. On a 380 km trip, 95 km are in the city. Fuel costs $1.75 per liter. What does the trip cost?",
    "In a class of 36 students, 5/9 play football, 1/3 play basketball, and 4 students play both. How many students play neither sport?",
    "A cyclist rides uphill for 18 km at 12 km/h and returns downhill by the same road at 27 km/h. What is the average speed for the whole trip?",
    "A store sells pens in packs of 8 for $5.60 and packs of 20 for $12.50. A school needs exactly 196 pens. What is the cheapest way to buy at least 196 pens, and what does it cost?",
]
OTHER = [
    "Explain step by step how binary search works on a sorted array, and why its running time is logarithmic.",
    "Write a Python function that returns the n-th Fibonacci number using iteration, and explain each line.",
    "Explain the difference between a process and a thread in an operating system, with a short example of when to use each.",
    "Describe how photosynthesis works, starting from sunlight reaching a leaf and ending with glucose.",
    "Write a Python function that checks whether a string is a palindrome, ignoring spaces and punctuation, and explain how it works.",
    "Explain what a hash table is, how collisions are handled, and what the average cost of a lookup is.",
    "Summarize the causes of the seasons on Earth in clear steps for a ten-year-old.",
    "Explain how public-key encryption lets two people communicate securely without sharing a secret key in advance.",
    "Write a SQL query that returns the top 5 customers by total order value from tables customers(id, name) and orders(id, customer_id, amount), and explain it.",
    "Explain the difference between TCP and UDP and give two applications suited to each.",
    "Explain why the sky is blue during the day and red at sunset.",
    "Write a Python function that merges two sorted lists into one sorted list without using sort(), and explain the algorithm.",
    "Explain what compound interest is and work through an example with $1,000 at 5% per year for 3 years.",
    "Describe the water cycle step by step, naming each stage.",
    "Explain what recursion is in programming, using factorial as an example, and mention one risk of using it.",
    "Explain how vaccines train the immune system, in simple terms.",
]
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
reqs = []
for q in MATH:
    body = {"max_tokens": 400, "messages": [{"role": "user", "content": q + " Solve the problem step by step and give the final answer."}],
            "chat_template_kwargs": {"enable_thinking": False}}
    ids = render_prompt(tok, body)
    reqs.append({"prompt_ids": ids, "max_tokens": clamp_max_tokens(400, len(ids), MAX_MODEL_LEN), "kind": "math"})
for q in OTHER:
    body = {"max_tokens": 400, "messages": [{"role": "user", "content": q}], "chat_template_kwargs": {"enable_thinking": False}}
    ids = render_prompt(tok, body)
    reqs.append({"prompt_ids": ids, "max_tokens": clamp_max_tokens(400, len(ids), MAX_MODEL_LEN), "kind": "other"})
out = os.path.join(ROOT, "bench/out/english_prompts.pt")
torch.save(reqs, out)
print(f"requests {len(reqs)}  prompt tokens {sum(len(r['prompt_ids']) for r in reqs)} -> {out}")
