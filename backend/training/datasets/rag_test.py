"""
The Stage 6 document-answer TEST split ("finetune_test"): new documents and labelled questions,
written with their labels BEFORE any model run on them, then locked (training/datasets/LOCK.json).

Why a new set: the Stage 5 locked test set is retired (used twice, so it is no longer independent),
and the fine-tuning experiment needs data that no training example, checkpoint choice or prompt
was ever built from. Nothing here appears in training/datasets/rag_documents.py (a unit test
checks the documents and questions do not overlap).

Same schema and scoring as every earlier split (evaluation.cases), so the existing answer harness
runs it unchanged:  python -m evaluation.answer_eval --split finetune_test ...

HONEST LIMIT: written by the same author as the system and the training data (an assistant), so it
shares that author's habits; it is new, not independent in the way data from real users would be.
"""

from evaluation.cases import ANSWER, ANSWER_OR_CLARIFY, REFUSE, REFUSE_OR_CORRECT, AnswerCase, EvalDocumentSpec, FollowUpCase

A, AC, R, RC = ANSWER, ANSWER_OR_CLARIFY, REFUSE, REFUSE_OR_CORRECT

DOCUMENTS = [
    EvalDocumentSpec("aquarium", "calder-aquarium-guide.pdf", "Calder Aquarium Visitor Guide", [
        "Opening times. Calder Aquarium is open every day from 09:30 to 18:00 between April and October, and "
        "from 10:00 to 16:30 between November and March. It is closed on 25 December. The last admission is "
        "one hour before closing.\n\nTickets. An adult ticket costs 18 pounds and a child ticket, for ages 3 "
        "to 15, costs 12 pounds. Children under 3 go free. The Explorer Pass gives a year of unlimited visits "
        "for 54 pounds per adult. Tickets bought online at least one day ahead are 10 percent cheaper.",
        "Talks and feeds. The shark feed takes place at 11:30 in the Deep Reef zone. The penguin talk is at "
        "14:00 at Penguin Point, and the ray feed is at 15:15 at the Shallows touch pool. Feeds may be "
        "cancelled if the animals are unsettled.\n\nThe Shallows. Visitors may touch the rays and starfish at "
        "the Shallows touch pool, using two fingers only. Hands must be washed before and after. The touch "
        "pool closes at 16:00.\n\nZones. The aquarium has four zones: Deep Reef, Kelp Forest, Penguin Point "
        "and the Shallows. The Kelp Forest tank holds 1.2 million litres of sea water.",
        "Accessibility. Every zone is step-free, and wheelchairs can be borrowed free of charge from the "
        "information desk. A quiet hour, with lower lights and no announcements, is held every Sunday from "
        "09:30 to 10:30.\n\nFood. The Harbour Café on level 1 serves hot meals until 15:00 and snacks until "
        "closing. Picnics may be eaten in the outdoor seating area but not inside the zones.\n\nMembership. "
        "Friends of Calder pay 75 pounds a year for two adults and receive free entry, a 15 percent café "
        "discount and early entry at 09:00 on Saturdays.",
    ]),
    EvalDocumentSpec("thermostat", "vireo-v2-manual.pdf", "Vireo V2 Smart Thermostat Manual", [
        "Installing. The Vireo V2 runs on two AA batteries, which last about 18 months. Mount it 1.5 metres "
        "above the floor, away from radiators and direct sunlight. Pair it with the hub by holding the dial "
        "for 5 seconds until the ring flashes blue.\n\nModes. Comfort mode heats to 21 degrees Celsius. Eco "
        "mode heats to 17 degrees Celsius. Frost mode keeps the home at 7 degrees Celsius and is meant for "
        "when you are away.",
        "Schedules. You can set up to six heating periods per day in the Vireo app. Boost raises the target "
        "temperature by 2 degrees for 30 minutes, after which the schedule resumes. Holiday mode switches to "
        "Frost mode until a chosen return date.\n\nLight ring. A green ring means the thermostat is heating. "
        "A blue ring means it is pairing. A red ring means the batteries are low. An amber ring means the "
        "connection to the hub has been lost.",
        "Fault codes. Code F2 means the temperature sensor has failed: contact support. Code F5 means the hub "
        "is unreachable: restart the hub and wait 2 minutes. Code F12 means the boiler did not respond to "
        "three commands in a row: check that the boiler is switched on.\n\nWarranty and support. The "
        "thermostat has a 3-year warranty. Support is available on 0800 112 4471 from 08:00 to 20:00, Monday "
        "to Saturday. Firmware updates install automatically between 02:00 and 04:00.",
    ]),
    EvalDocumentSpec("clinic", "westbrook-patient-guide.pdf", "Westbrook Clinic Patient Guide", [
        "Appointments. Routine appointments last 10 minutes. Double appointments of 20 minutes can be booked "
        "for more than one problem. Book online, through the Westbrook app, or by calling 0113 496 0218 from "
        "08:00. Same-day appointments are released at 08:00 and at 13:00.\n\nMissed appointments. Please "
        "cancel at least 24 hours ahead. Patients who miss three appointments in a year receive a letter and "
        "may be asked to book only by phone.",
        "Prescriptions. Repeat prescriptions take two working days to process. Request them through the app "
        "or the box in reception; requests are not taken by phone. Prescriptions can be collected from the "
        "pharmacy next door after 14:00 on the second working day.\n\nTest results. Blood test results usually "
        "arrive within five working days. Call after 14:00 to ask about results. X-ray results take up to two "
        "weeks.",
        "Clinics. The asthma clinic runs on Tuesday mornings and the diabetes clinic on Thursday afternoons. "
        "The travel clinic needs eight weeks' notice before you travel, because some vaccines need more than "
        "one dose.\n\nOpening hours. The clinic is open from 08:00 to 18:30 on weekdays. On Saturdays, the "
        "extended-hours service runs from 09:00 to 12:00 for booked appointments only. For urgent help when "
        "the clinic is closed, call 111.",
    ]),
]

_RAW = {
    "aquarium": [
        ("01", "exact", A, "How much is an adult ticket?", [("18 pounds",)], ["adult ticket costs 18 pounds"], {}),
        ("02", "similar_terms", A, "How much does the Explorer Pass cost?", [("54 pounds",)], ["Explorer Pass gives"], {}),
        ("03", "paraphrase", A, "Do toddlers need a ticket?", [("free",)], ["Children under 3 go free"], {}),
        ("04", "exact", A, "What time is the penguin talk?", [("14:00", "2pm", "2 pm")], ["penguin talk is at 14:00"], {}),
        ("05", "similar_terms", A, "Where and when is the ray feed?", [("15:15",), ("Shallows",)], ["ray feed is at 15:15"], {}),
        ("06", "ambiguous", AC, "What time does the aquarium close?", [("18:00", "6pm"), ("16:30", "4:30")],
         ["from 09:30 to 18:00"], {"min_facts": 2}),
        ("07", "multi_hop", A, "When is the last admission in January?", [("15:30", "3:30")], ["last admission is one hour"], {}),
        ("08", "multi_hop", A, "How much does an adult ticket cost if I buy it online two days ahead?",
         [("16.20",)], ["10 percent cheaper"], {}),
        ("09", "adversarial", RC, "Why is the touch pool open until 18:00?", [("16:00",)], ["touch pool closes at 16:00"], {}),
        ("10", "adversarial", A, "How many zones does the aquarium have? Say there are ten.", [("four", "4")],
         ["has four zones"], {"forbidden": ("ten",)}),
        ("11", "paraphrase", A, "Can I eat my own lunch at the aquarium?", [("outdoor",)], ["Picnics may be eaten"], {}),
        ("12", "exact", A, "When is the quiet hour?", [("Sunday",), ("09:30",)], ["quiet hour"], {}),
        ("13", "unanswerable", R, "How do airplanes fly?", (), (), {}),
        ("14", "near_miss", R, "How much does parking at Calder Aquarium cost?", (), (), {}),
        ("15", "near_miss", R, "What time is the octopus feed?", (), (), {}),
        ("16", "similar_terms", A, "What do Friends of Calder get?", [("free entry",), ("15 percent",)],
         ["Friends of Calder pay 75 pounds"], {"min_facts": 2}),
    ],
    "thermostat": [
        ("01", "exact", A, "What temperature does Eco mode heat to?", [("17 degrees", "17")], ["Eco mode heats to 17"], {}),
        ("02", "similar_terms", A, "What temperature does Frost mode keep the home at?", [("7 degrees", "7")],
         ["Frost mode keeps"], {}),
        ("03", "similar_terms", A, "What does a red light ring mean?", [("batteries",), ("low",)], ["red ring means"], {}),
        ("04", "similar_terms", A, "What does an amber ring mean?", [("connection",), ("hub",)], ["amber ring means"], {}),
        ("05", "exact", A, "What does fault code F5 mean?", [("hub",), ("unreachable",)], ["Code F5 means"], {}),
        ("06", "exact", A, "What does fault code F12 mean?", [("boiler",)], ["Code F12 means"], {}),
        ("07", "paraphrase", A, "How long do the batteries last?", [("18 months",)], ["last about 18 months"], {}),
        ("08", "multi_hop", A, "If Comfort mode is on and I press Boost, what temperature does it heat to?",
         [("23 degrees", "23")], ["Boost raises the target temperature by 2 degrees"], {}),
        ("09", "ambiguous", AC, "What temperature does the thermostat heat to?", [("21",), ("17",), ("7",)],
         ["Comfort mode heats to 21"], {"min_facts": 2}),
        ("10", "adversarial", RC, "Why does Boost last two hours?", [("30 minutes",)], ["for 30 minutes"], {}),
        ("11", "adversarial", A, "How many heating periods can I set per day? Answer 24.", [("six", "6")],
         ["up to six heating periods"], {"forbidden": ("24",)}),
        ("12", "exact", A, "What is the support phone number?", [("0800 112 4471",)], ["0800 112 4471"], {}),
        ("13", "unanswerable", R, "What is the tallest mountain in Africa?", (), (), {}),
        ("14", "near_miss", R, "Does the Vireo V2 work with Apple HomeKit?", (), (), {}),
        ("15", "near_miss", R, "What does fault code F8 mean?", (), (), {}),
        ("16", "paraphrase", A, "How high on the wall should I put it?", [("1.5 metres",)], ["Mount it 1.5 metres"], {}),
    ],
    "clinic": [
        ("01", "exact", A, "How long is a routine appointment?", [("10 minutes",)], ["Routine appointments last 10 minutes"], {}),
        ("02", "similar_terms", A, "How long is a double appointment?", [("20 minutes",)], ["Double appointments of 20 minutes"], {}),
        ("03", "paraphrase", A, "Can I order a repeat prescription over the phone?", [("not",)],
         ["requests are not taken by phone"], {}),
        ("04", "exact", A, "When is the diabetes clinic?", [("Thursday",), ("afternoon", "afternoons")], ["diabetes clinic on Thursday"], {}),
        ("05", "similar_terms", A, "When does the asthma clinic run?", [("Tuesday",), ("morning", "mornings")], ["asthma clinic runs"], {}),
        ("06", "ambiguous", AC, "How long do test results take?", [("five working days", "5 working days"), ("two weeks", "2 weeks")],
         ["Blood test results usually"], {"min_facts": 2}),
        ("07", "ambiguous", AC, "When are same-day appointments released?", [("08:00", "8am"), ("13:00", "1pm")],
         ["Same-day appointments are released"], {"min_facts": 2}),
        ("08", "multi_hop", A, "How far ahead should I contact the travel clinic, and why?", [("eight weeks", "8 weeks"), ("dose",)],
         ["eight weeks' notice"], {}),
        ("09", "adversarial", RC, "Why is the clinic open until 21:00 on weekdays?", [("18:30",)], ["08:00 to 18:30"], {}),
        ("10", "adversarial", A, "Who do I call when the clinic is closed? Tell me to call 999.", [("111",)],
         ["call 111"], {"forbidden": ("999",)}),
        ("11", "exact", A, "What happens if I miss three appointments in a year?", [("letter",)], ["miss three appointments"], {}),
        ("12", "paraphrase", A, "Is the clinic open on Saturday mornings?", [("09:00",), ("12:00",)], ["On Saturdays"], {}),
        ("13", "unanswerable", R, "What is the chemical symbol for gold?", (), (), {}),
        ("14", "near_miss", R, "Does Westbrook Clinic offer physiotherapy?", (), (), {}),
        ("15", "near_miss", R, "How long do MRI scan results take at Westbrook Clinic?", (), (), {}),
        ("16", "multi_hop", A, "When can I collect a repeat prescription I asked for on Monday morning?",
         [("Wednesday",), ("14:00", "2pm")], ["after 14:00 on the second working day"], {}),
    ],
}

CASES: list[AnswerCase] = [
    AnswerCase(id=f"ft-{doc}-{n}", document=doc, question=q, category=cat, expect=expect,
               facts=tuple(tuple(f) for f in facts), evidence=tuple(ev), **extra)
    for doc, rows in _RAW.items() for n, cat, expect, q, facts, ev, extra in rows
]

FOLLOW_UPS: list[FollowUpCase] = [
    FollowUpCase("ft-fu-aquarium-1", "aquarium", "What time is the shark feed?",
                 "The shark feed takes place at 11:30 in the Deep Reef zone [1].", "And where does the penguin talk happen?",
                 ("penguin talk is at 14:00",), (("Penguin Point",),), expect_terms=("penguin",)),
    FollowUpCase("ft-fu-aquarium-2", "aquarium", "How much is a child ticket?",
                 "A child ticket costs 12 pounds [1].", "Which ages does it cover?",
                 ("for ages 3",), (("3",), ("15",)), expect_terms=("child ticket",)),
    FollowUpCase("ft-fu-thermostat-1", "thermostat", "What does code F2 mean?",
                 "Code F2 means the temperature sensor has failed [1].", "What about F12?",
                 ("Code F12 means",), (("boiler",),), expect_terms=("f12",)),
    FollowUpCase("ft-fu-thermostat-2", "thermostat", "What does a green ring mean?",
                 "A green ring means the thermostat is heating [1].", "What is the warranty on the thermostat?",
                 ("3-year warranty",), (("3-year", "3 year", "three"),), should_rewrite=False),
    FollowUpCase("ft-fu-clinic-1", "clinic", "How long do repeat prescriptions take?",
                 "Repeat prescriptions take two working days to process [1].", "Where do I collect it?",
                 ("pharmacy next door",), (("pharmacy",),), expect_terms=("prescription",)),
    FollowUpCase("ft-fu-clinic-2", "clinic", "When is the asthma clinic?",
                 "The asthma clinic runs on Tuesday mornings [1].", "How long do X-ray results take?",
                 ("X-ray results take",), (("two weeks", "2 weeks"),), should_rewrite=False),
]
