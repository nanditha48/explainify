"""
The synthetic sample text the concept pages' recorded examples run on (Part 2, Milestone 6).

"Harbourline Bike Share" is invented for teaching: no real company, person or uploaded document.
It is written to show the differences the concepts teach: an error code only keyword search finds,
a paraphrase only meaning search finds, facts with numbers the verifier can check, and questions
the handbook can't answer.
"""

TITLE = "Harbourline Bike Share: rider handbook (synthetic sample)"

# (id, page, text). Ids are stable: the concept pages refer to passages by them.
PASSAGES: list[tuple[str, int, str]] = [
    ("P1", 1,
     "To unlock a bike, scan the QR code on the handlebar with the Harbourline app, or tap your rider card "
     "on the dock reader. The dock light turns green and the lock opens within five seconds. If the light "
     "stays red, the bike is reserved or out of service."),
    ("P2", 1,
     "A day pass costs 6 pounds and includes unlimited rides of up to 45 minutes each for 24 hours. Longer "
     "rides cost 1 pound for every extra 15 minutes. Monthly members pay 18 pounds a month."),
    ("P3", 2,
     "Error E-271 means the dock could not read the bike's tag. Lift the front wheel, push the bike firmly "
     "back into the dock and wait for three beeps. If E-271 appears twice, choose another dock."),
    ("P4", 2,
     "When a bike will not release from its dock, check the app for a hold on your account first. Holds are "
     "placed when a previous ride was not ended properly. Ending the ride in the app removes the hold."),
    ("P5", 3,
     "Bikes may travel on the Harbour Ferry outside the morning peak, from 10:00 to 16:00 on weekdays and all "
     "day at weekends. Fold the basket and hold the bike by the frame while boarding."),
    ("P6", 3,
     "After a crash, move to a safe place and check yourself for injuries before the bike. Report the crash "
     "in the app within 24 hours so the bike can be inspected. Riders are never charged for reporting damage."),
    ("P7", 4,
     "Electric bikes have a range of about 40 kilometres on a full battery. The battery level is shown on the "
     "handlebar display, and docks charge the battery while the bike is parked."),
    ("P8", 4,
     "Children under 14 may not hire a bike. Riders aged 14 to 17 need a guardian to accept the terms in the "
     "app. Helmets are recommended for every rider but are not required by the scheme."),
]

# Questions for the retrieval, reranking and RAG examples. "kind" says what each shows.
QUERIES: list[tuple[str, str, str]] = [
    ("q-code", "What does E-271 mean?", "An exact code: keyword search finds it."),
    ("q-paraphrase", "My bike is stuck and won't come out of the dock", "Different words, same meaning: meaning search finds it."),
    ("q-price", "How much is a one-day ticket?", "A paraphrase with numbers in the answer."),
    ("q-ferry", "Can I bring a bike on the boat?", "No shared words with the answer passage."),
    ("q-crash", "What should I do if I fall off?", "Meaning, not wording."),
]

# Sentences for the embeddings example: pairs that look alike but mean different things, and
# pairs that mean the same thing in different words.
SENTENCES: list[str] = [
    "The bike will not come out of the dock.",
    "I can't release my bicycle from the station.",
    "The dock is stuck and won't let go of the bike.",
    "A day pass costs six pounds.",
    "How much does a ticket for one day cost?",
    "We sat on the river bank and watched the boats.",
    "The bank approved my loan this morning.",
    "Electric bikes can travel about forty kilometres.",
    "The battery lasts for a long ride.",
    "My cat sleeps on the windowsill all afternoon.",
]
