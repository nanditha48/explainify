"""
LOCKED labelled claims on the test documents (Phase 5, Stage 5): verifier precision and recall at
the CALIBRATED thresholds (entailment 0.88, contradiction 0.97), which are not changed here. Same
format as evaluation/verification_set.py (anchor phrase → the real chunk; label by a person):

    entailment     the passage states it
    neutral        the passage doesn't say it
    contradiction  the passage says otherwise (swapped numbers, codes, negations)
"""

from evaluation.verification_set import CONTRADICTION, ENTAILMENT, NEUTRAL, LabelledClaim

E, N, C = ENTAILMENT, NEUTRAL, CONTRADICTION

_TRANSIT = [
    ("A single adult fare within one zone", "An adult single fare within one zone costs 2.40 pounds.", E),
    ("Peak fares apply", "Peak fares apply on weekday mornings from 06:30 to 09:30.", E),
    ("Peak fares apply", "During peak hours each single fare goes up by 0.60 pounds.", E),
    ("The Day Saver gives", "The Day Saver costs 7.50 pounds and covers Zones 1 and 2.", E),
    ("the Day Pass covers", "The Day Pass is valid for 24 hours from the first tap.", E),
    ("R-14 means", "Code R-14 means the claim was approved and credited to the Tapcard.", E),
    ("R-44 means", "R-44 means the claim arrived after the 28-day limit.", E),
    ("Bicycles travel free", "Bikes can go on ferries for free.", E),
    ("Night buses, numbered", "Night buses charge a flat fare of 4.00 pounds.", E),
    ("Penalty fares.", "The penalty fare drops to 30 pounds if you pay within 21 days.", E),
    ("Lost cards.", "A registered card that is reported lost is blocked within one hour.", E),
    ("The Day Saver gives", "The Day Saver can be bought in the Harbourline app.", N),
    ("Night buses, numbered", "Night buses run every 30 minutes.", N),
    ("Delay compensation.", "Compensation is paid within five working days.", N),
    ("Accessibility.", "Guide dogs travel free on all services.", N),
    ("Tapcard. The Tapcard", "The Tapcard can also be used to pay for parking.", N),
    ("R-41 means", "R-41 means the claim was approved.", C),
    ("The Day Saver gives", "The Day Saver covers all three zones.", C),
    ("Weekly Flex. The Weekly Flex", "The Weekly Flex costs 23 pounds.", C),
    ("extended to Millbrook Park", "The T2 was extended to Millbrook Park on 3 March 2024.", C),
    ("Bus delays are not compensated", "Late buses are eligible for delay compensation.", C),
]

_PARK = [
    ("The North Ridge Trail is a 14 km loop", "The North Ridge Trail is a 14 km loop that climbs 820 metres.", E),
    ("The North Rim Trail is a 5 km path", "The first 2 km of the North Rim Trail are wheelchair-accessible.", E),
    ("Visiting the Falcon Gorge zone", "Falcon Gorge day-use permits are limited to 150 people a day.", E),
    ("Pinecrest Campground has 22 pitches", "Pinecrest Campground has no showers.", E),
    ("100 metres from bears", "Visitors must keep at least 100 metres away from bears.", E),
    ("electric motors of up to 2 kW", "Electric motors of up to 2 kW are allowed on Heron Lake.", E),
    ("Red means the", "During a Red alert the park roads are closed.", E),
    ("Water and safety.", "Stream water has to be boiled for one minute or filtered before you drink it.", E),
    ("Entry fees.", "Walkers and cyclists can enter the park for free.", E),
    ("The North Ridge Trail is a 14 km loop", "The North Ridge Trail is closed in winter.", N),
    ("Alder Gate Campground has 64 pitches", "Alder Gate Campground has a shop.", N),
    ("Fishing. Fishing at Heron Lake", "Heron Lake is stocked with salmon.", N),
    ("Welcome. Kestrel Valley", "The visitor centre has a café.", N),
    ("Visiting the Falcon Gorge zone", "Falcon Gorge is home to nesting peregrine falcons.", N),
    ("The North Rim Trail is a 5 km path", "The North Rim Trail is rated strenuous.", C),
    ("Pinecrest Campground has 22 pitches", "Pinecrest Campground is open all year.", C),
    ("25 metres from elk", "You must keep at least 100 metres from elk.", C),
    ("daily limit of 3 perch", "Anglers may keep up to 5 perch a day.", C),
    ("Drones. Flying a drone", "Drones may be flown anywhere in the park without a permit.", C),
]

CLAIMS: list[LabelledClaim] = [LabelledClaim("transit", (a,), c, label) for a, c, label in _TRANSIT] + [
    LabelledClaim("park", (a,), c, label) for a, c, label in _PARK]
