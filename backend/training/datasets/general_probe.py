"""
General-ability probe (Stage 6): catastrophic-forgetting check.

Fine-tuning on Explainify's three JSON tasks could make a model worse at everything else, or make it
answer every request in Explainify JSON. These requests are deliberately NOT Explainify tasks: short
instructions with one deterministic answer each, asked with a plain system prompt and no JSON format.

Scored deterministically:
  correct      the reply contains an accepted answer (case-insensitive, whole words). No accepted
               answer appears in its own question, so restating the question never scores.
  json_bleed   the reply is a JSON object although nobody asked for JSON

Written for this project. Small (40 items), so it detects a large drop, not a subtle one.
"""

SYSTEM = "You are a helpful assistant. Answer briefly."

# (id, prompt, accepted answers)
ITEMS: list[tuple[str, str, tuple[str, ...]]] = [
    ("arith-1", "What is 17 + 26? Reply with the number only.", ("43",)),
    ("arith-2", "What is 9 times 8?", ("72",)),
    ("arith-3", "What is 144 divided by 16?", ("9", "nine")),
    ("arith-4", "What is 15% of 200?", ("30",)),
    ("arith-5", "If a pencil costs 3 dollars, how much do 7 pencils cost?", ("21",)),
    ("arith-6", "What is 1000 minus 357?", ("643",)),
    ("unit-1", "How many centimetres are in 2 metres?", ("200",)),
    ("unit-2", "How many minutes are in 3 hours?", ("180",)),
    ("unit-3", "How many grams are in 1.5 kilograms?", ("1500", "1,500")),
    ("unit-4", "How many days are in a leap year?", ("366",)),
    ("fact-1", "What is the capital of Japan?", ("Tokyo",)),
    ("fact-2", "What is the capital of Australia?", ("Canberra",)),
    ("fact-3", "Which planet is known as the Red Planet?", ("Mars",)),
    ("fact-4", "What is the chemical formula for water?", ("H2O",)),
    ("fact-5", "How many continents are there?", ("seven", "7")),
    ("fact-6", "Who wrote Romeo and Juliet?", ("Shakespeare",)),
    ("fact-7", "What gas do plants absorb from the air for photosynthesis?", ("carbon dioxide", "CO2")),
    ("fact-8", "What is the largest ocean on Earth?", ("Pacific",)),
    ("fact-9", "How many sides does a hexagon have?", ("six", "6")),
    ("fact-10", "What is the freezing point of water in degrees Celsius?", ("0", "zero")),
    ("word-1", "Spell the word 'cat' backwards.", ("tac",)),
    ("word-2", "What is the opposite of 'hot'?", ("cold",)),
    ("word-3", "What is the plural of 'mouse'?", ("mice",)),
    ("word-4", "Give a synonym for 'happy' in one word.", ("glad", "joyful", "cheerful", "content", "pleased", "delighted", "joyous", "elated")),
    ("word-5", "What is the past tense of 'run'?", ("ran",)),
    ("word-6", "How many letters are in the word 'river'?", ("5", "five")),
    ("format-1", "List the first three days of the week, separated by commas.", ("Monday, Tuesday, Wednesday", "Sunday, Monday, Tuesday")),
    ("format-2", "Write the number twelve as digits.", ("12",)),
    ("format-3", "Is the sun a star?", ("yes",)),
    ("format-4", "Is 7 an even number?", ("no", "odd")),
    ("format-5", "Translate 'thank you' into French.", ("merci",)),
    ("format-6", "What is 2 to the power of 5?", ("32",)),
    ("logic-1", "A train leaves at 3 pm and the trip takes 2 hours. What time does it arrive?", ("5 pm", "5pm", "5:00", "17:00", "five")),
    ("logic-2", "If today is Monday, what day will it be in two days?", ("Wednesday",)),
    ("logic-3", "What comes next in the sequence 2, 4, 6, 8?", ("10",)),
    ("logic-4", "A farmer has 5 cows and buys 3 more. How many cows does he have?", ("8", "eight")),
    ("logic-5", "Which is heavier, a kilogram of feathers or a kilogram of iron?", ("same", "equal", "neither", "both")),
    ("logic-6", "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?", ("yes",)),
    ("code-1", "In Python, what does len('hello') return?", ("5",)),
    ("code-2", "In Python, what is the result of 3 ** 2?", ("9",)),
]


def answered(reply: str, accepted: tuple[str, ...]) -> bool:
    import re
    low = reply.lower()
    return any(re.search(r"(?<![\w.])" + re.escape(a.lower()) + r"(?![\w]|\.\d)", low) for a in accepted)
