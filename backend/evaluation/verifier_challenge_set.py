"""
DEV-ONLY verifier challenge set (verifier remediation, after Stage 5).

Stage 5 found that the verifier rejects correct answers because of their FORM: a currency symbol
the document doesn't use ("£2.40" vs "2.40 pounds"), a terse fragment ("5 km"), and similar surface
differences. The 119 calibration claims (verification_set.py) are full sentences in the documents'
own words, so they never exercised these forms. This set does, one category at a time, with
positives (entailed) AND negatives that differ only in the detail that matters (a wrong amount
already present in the passage, a different currency or unit, a neighbouring code), so a change
that makes the verifier more lenient shows up as lost precision, not only as gained recall.

    short        a fragment answering a question ("35 days"); judged with the question available
    currency     symbol / ISO code / word ("€4.80", "EUR 4.80", "4.80 euros")
    units        abbreviations and spellings ("42 km", "750 ml", "28°C"), and different units
    ranges       "09:00–20:00" vs "from 09:00 to 20:00"; neighbouring or shifted ranges
    codes        exact codes and versions vs a neighbouring code (J-305 / J-350, E-217 / E-271)
    paraphrase   correct claims in other words (all positives)
    contradiction  negations, swapped attributes, and claims the passage doesn't make (neutral)

Rules this set follows:
  * Development data only. The passages are new and fictional (a library, a bakery, a gym, a cycling
    club, a lab protocol) or quoted from the dev documents (router handbook, science guide). None is
    about the locked test documents' topics, and a unit test checks that no sentence or distinctive
    value of the locked test documents appears here.
  * Labels were written with the claims, before any model scored them. Same author as everything
    else in this project (the limitation in docs/phase5-stage5-evaluation-observability.md applies).
"""

import hashlib
import json
from dataclasses import asdict, dataclass

from evaluation import corpus, router_manual

PASSAGES = {
    "library": ("Riverside Library Guide",
                "Loans and fines. Books can be borrowed for 35 days and renewed twice online. A late book "
                "costs 0.25 pounds per day, up to a maximum of 6 pounds per item. DVDs are lent for 7 days "
                "and cost 1.50 pounds to borrow. The reading room is open from 09:00 to 20:00 on weekdays "
                "and from 10:00 to 16:00 on Saturdays."),
    "bakery": ("Millstone Bakery Price List",
               "Price list. A sourdough loaf costs 4.80 euros and a rye loaf 3.90 euros. A box of six "
               "croissants is 7.20 euros. Orders over 35 euros are delivered free within 8 kilometres of "
               "the shop; further deliveries cost 2.50 euros."),
    "gym": ("Northside Gym Members' Handbook",
            "Membership. The monthly plan costs 45 dollars and includes unlimited classes. The annual plan "
            "costs 480 dollars, paid upfront. Members under 18 must be accompanied by an adult. The pool "
            "is heated to 28 degrees Celsius and is 33 metres long."),
    "cycling": ("Hillcrest Cycling Club Ride Notes",
                "The Saturday ride covers 42 kilometres at an average speed of 24 kilometres per hour. Riders "
                "must carry 750 millilitres of water and a spare inner tube. The ride leaves at 08:15 and "
                "returns between 11:00 and 11:30."),
    "lab": ("Centrifuge Protocol C-7",
            "Incubate the samples at 37 degrees Celsius for 45 minutes. Add 2 millilitres of buffer, then "
            "centrifuge at 3,000 rpm for 10 minutes. Discard any sample older than 72 hours. Error code "
            "J-305 means the lid is open; J-350 means the rotor is unbalanced."),
}


def _dev_page(module, needle: str) -> str:
    page = next(p for p in module.PAGES if needle in p)
    return " ".join(page.split())


PASSAGES["router_errors"] = (router_manual.TITLE, _dev_page(router_manual, "Error E-217 means"))
PASSAGES["router_radio"] = (router_manual.TITLE, _dev_page(router_manual, "Error E-512 means"))
PASSAGES["router_setup"] = (router_manual.TITLE, _dev_page(router_manual, "192.168.50.1"))
PASSAGES["router_updates"] = (router_manual.TITLE, _dev_page(router_manual, "maintenance window"))
PASSAGES["router_features"] = (router_manual.TITLE, _dev_page(router_manual, "FR-200S satellites"))
PASSAGES["router_quiet"] = (router_manual.TITLE, _dev_page(router_manual, "Quiet hours"))
PASSAGES["science_money"] = (corpus.TITLE, _dev_page(corpus, "10,063"))
PASSAGES["science_heart"] = (corpus.TITLE, _dev_page(corpus, "60 to 100 times"))
PASSAGES["science_quakes"] = (corpus.TITLE, _dev_page(corpus, "32 times more energy"))
PASSAGES["science_prices"] = (corpus.TITLE, _dev_page(corpus, "2 percent a year"))

E, C, N = "entailment", "contradiction", "neutral"


@dataclass(frozen=True)
class ChallengeClaim:
    id: str
    category: str
    passage: str  # key of PASSAGES
    claim: str  # as an answer would state it
    label: str  # entailment | contradiction | neutral
    question: str = ""  # the question it answers (fragments need it; empty otherwise)


_Q_LOAN = "How long can books be borrowed for?"
_Q_POOL = "How long is the pool?"
_Q_INCUBATE = "How long should the samples be incubated?"
_Q_LEAVE = "When does the Saturday ride leave?"
_Q_RULES = "How many port forwarding rules are supported?"
_Q_HEART = "How fast does a resting adult heart beat?"
_Q_GROW = "At 8 percent a year, what does 1,000 grow to after thirty years?"

CLAIMS: list[ChallengeClaim] = [
    # --- short: fragments answering a question --------------------------------------------------
    ChallengeClaim("s01", "short", "library", "35 days", E, _Q_LOAN),
    ChallengeClaim("s02", "short", "library", "20 days", C, _Q_LOAN),
    ChallengeClaim("s03", "short", "library", "6 pounds", E, "What is the maximum late fine per item?"),
    ChallengeClaim("s04", "short", "gym", "33 metres", E, _Q_POOL),
    ChallengeClaim("s05", "short", "gym", "50 metres", C, _Q_POOL),
    ChallengeClaim("s06", "short", "lab", "45 minutes", E, _Q_INCUBATE),
    ChallengeClaim("s07", "short", "lab", "10 minutes", C, _Q_INCUBATE),  # 10 minutes is in the passage
    ChallengeClaim("s08", "short", "lab", "The rotor is unbalanced", E, "What does error J-350 mean?"),
    ChallengeClaim("s09", "short", "lab", "The rotor is unbalanced", C, "What does error J-305 mean?"),
    ChallengeClaim("s10", "short", "cycling", "08:15", E, _Q_LEAVE),
    ChallengeClaim("s11", "short", "cycling", "11:00", C, _Q_LEAVE),  # 11:00 is in the passage
    ChallengeClaim("s12", "short", "router_features", "Up to three", E,
                   "How many FR-200S satellites can I add?"),
    ChallengeClaim("s13", "short", "router_quiet", "32", E, _Q_RULES),
    ChallengeClaim("s14", "short", "router_quiet", "Up to 22", C, _Q_RULES),  # 22 is in the passage
    ChallengeClaim("s15", "short", "router_errors", "Raise lan.dhcp.pool_end", E, "How do I fix E-217?"),
    ChallengeClaim("s16", "short", "science_heart", "60 to 100 times a minute", E, _Q_HEART),
    ChallengeClaim("s17", "short", "science_heart", "About five times a minute", C, _Q_HEART),
    ChallengeClaim("s18", "short", "science_money", "About 10,063", E, _Q_GROW),
    ChallengeClaim("s19", "short", "science_money", "About 2,159", C, _Q_GROW),  # the ten-year figure
    ChallengeClaim("s20", "short", "science_prices", "About 2%", E,
                   "What yearly price rise do central banks often target?"),
    # --- currency ------------------------------------------------------------------------------
    ChallengeClaim("c01", "currency", "bakery", "A sourdough loaf costs €4.80.", E),
    ChallengeClaim("c02", "currency", "bakery", "A sourdough loaf costs €3.90.", C),
    ChallengeClaim("c03", "currency", "library", "A late book costs £0.25 per day.", E),
    ChallengeClaim("c04", "currency", "library", "A late book costs $0.25 per day.", C),
    ChallengeClaim("c05", "currency", "gym", "The monthly plan costs $45 and includes unlimited classes.", E),
    ChallengeClaim("c06", "currency", "gym", "The annual plan costs USD 480, paid upfront.", E),
    ChallengeClaim("c07", "currency", "gym", "The annual plan costs $45.", C),
    ChallengeClaim("c08", "currency", "library", "Borrowing a DVD costs £1.50.", E),
    ChallengeClaim("c09", "currency", "library", "Borrowing a DVD costs 1.50 euros.", C),
    ChallengeClaim("c10", "currency", "bakery", "Deliveries further than 8 km cost €2.50.", E),
    ChallengeClaim("c11", "currency", "library", "The late fine is capped at £6 per item.", E),
    ChallengeClaim("c12", "currency", "library", "The late fine is capped at £60 per item.", C),
    ChallengeClaim("c13", "currency", "bakery", "A box of six croissants costs 7.20 EUR.", E),
    ChallengeClaim("c14", "currency", "bakery", "Orders over €35 are delivered free within 8 km of the shop.", E),
    # --- units ---------------------------------------------------------------------------------
    ChallengeClaim("u01", "units", "cycling", "The Saturday ride covers 42 km.", E),
    ChallengeClaim("u02", "units", "cycling", "The Saturday ride covers 42 miles.", C),
    ChallengeClaim("u03", "units", "cycling", "Riders average 24 km/h on the Saturday ride.", E),
    ChallengeClaim("u04", "units", "cycling", "Riders average 24 mph on the Saturday ride.", C),
    ChallengeClaim("u05", "units", "cycling", "Riders must carry 750 ml of water.", E),
    ChallengeClaim("u06", "units", "cycling", "Riders must carry 750 litres of water.", C),
    ChallengeClaim("u07", "units", "gym", "The pool is 33 m long.", E),
    ChallengeClaim("u08", "units", "gym", "The pool is 33 km long.", C),
    ChallengeClaim("u09", "units", "gym", "The pool is heated to 28°C.", E),
    ChallengeClaim("u10", "units", "gym", "The pool is heated to 28 degrees Fahrenheit.", C),
    ChallengeClaim("u11", "units", "lab", "Samples are incubated at 37 °C for 45 min.", E),
    ChallengeClaim("u12", "units", "lab", "Samples are incubated at 37 °C for 45 hours.", C),
    ChallengeClaim("u13", "units", "lab", "Samples older than 72 hrs must be discarded.", E),
    ChallengeClaim("u14", "units", "lab", "Samples older than 72 minutes must be discarded.", C),
    # --- ranges --------------------------------------------------------------------------------
    ChallengeClaim("r01", "ranges", "library", "The reading room is open 09:00–20:00 on weekdays.", E),
    ChallengeClaim("r02", "ranges", "library", "The reading room is open 10:00–16:00 on weekdays.", C),
    ChallengeClaim("r03", "ranges", "library", "On Saturdays the reading room is open 10:00-16:00.", E),
    ChallengeClaim("r04", "ranges", "cycling", "The Saturday ride returns between 11:00 and 11:30.", E),
    ChallengeClaim("r05", "ranges", "cycling", "The Saturday ride returns between 11:30 and 12:00.", C),
    ChallengeClaim("r06", "ranges", "router_quiet",
                   "Quiet hours can block internet access 22:00–07:00 on school nights.", E),
    ChallengeClaim("r07", "ranges", "science_heart", "A resting adult heart beats 60–100 times a minute.", E),
    ChallengeClaim("r08", "ranges", "science_heart", "A resting adult heart beats 100–160 times a minute.", C),
    ChallengeClaim("r09", "ranges", "router_updates", "Updates are installed between 03:00 and 04:00.", E),
    ChallengeClaim("r10", "ranges", "router_updates", "Updates are installed between 04:00 and 05:00.", C),
    ChallengeClaim("r11", "ranges", "router_radio", "Non-DFS channels 36–48 can be set with wifi.5g.channel.", E),
    ChallengeClaim("r12", "ranges", "library", "Books can be renewed 2–3 times online.", C),
    # --- codes ---------------------------------------------------------------------------------
    ChallengeClaim("k01", "codes", "lab", "Error code J-305 means the lid is open.", E),
    ChallengeClaim("k02", "codes", "lab", "Error code J-350 means the lid is open.", C),
    ChallengeClaim("k03", "codes", "router_errors", "Error E-217 means the DHCP address pool is exhausted.", E),
    ChallengeClaim("k04", "codes", "router_errors", "Error E-271 means the DHCP address pool is exhausted.", C),
    ChallengeClaim("k05", "codes", "router_radio",
                   "E-512 means the 5 GHz radio detected weather radar on a DFS channel.", E),
    ChallengeClaim("k06", "codes", "router_radio",
                   "E-521 means the 5 GHz radio detected weather radar on a DFS channel.", C),
    ChallengeClaim("k07", "codes", "router_updates", "Firmware version 4.2.1 added WPA3 security.", E),
    ChallengeClaim("k08", "codes", "router_updates", "Firmware version 4.1.2 added WPA3 security.", C),
    ChallengeClaim("k09", "codes", "router_setup", "The admin page is at 192.168.50.1.", E),
    ChallengeClaim("k10", "codes", "router_errors",
                   "To fix E-271, set a fallback resolver such as 9.9.9.9 with dns.fallback.", E),
    # --- paraphrase (positives) ----------------------------------------------------------------
    ChallengeClaim("p01", "paraphrase", "library", "You can keep a book for five weeks.", E),
    ChallengeClaim("p02", "paraphrase", "library", "Books can be renewed online two times.", E),
    ChallengeClaim("p03", "paraphrase", "gym", "Members younger than 18 need an adult with them.", E),
    ChallengeClaim("p04", "paraphrase", "bakery",
                   "Delivery is free for orders above 35 euros within 8 kilometres of the shop.", E),
    ChallengeClaim("p05", "paraphrase", "science_quakes",
                   "Each step up the magnitude scale releases around 32 times as much energy.", E),
    ChallengeClaim("p06", "paraphrase", "science_prices",
                   "Central banks often aim for prices to rise by roughly 2 percent a year.", E),
    ChallengeClaim("p07", "paraphrase", "router_features", "The router can be extended with as many as three satellites.", E),
    ChallengeClaim("p08", "paraphrase", "router_radio",
                   "Heavy interference on the 2.4 GHz band causes error E-521.", E),
    ChallengeClaim("p09", "paraphrase", "lab", "Samples more than three days old should be thrown away.", E),
    ChallengeClaim("p10", "paraphrase", "gym", "The pool water is kept at 28 degrees Celsius.", E),
    # --- contradiction and neutral -------------------------------------------------------------
    ChallengeClaim("n01", "contradiction", "library", "Books cannot be renewed online.", C),
    ChallengeClaim("n02", "contradiction", "gym", "Members under 18 may train without an adult.", C),
    ChallengeClaim("n03", "contradiction", "lab", "Error code J-305 means the rotor is unbalanced.", C),
    ChallengeClaim("n04", "contradiction", "router_features",
                   "Band steering keeps older devices on the 5 GHz band.", C),
    ChallengeClaim("n05", "contradiction", "gym", "The monthly plan does not include classes.", C),
    ChallengeClaim("n06", "contradiction", "router_errors", "Error E-104 means PPPoE authentication failed.", C),
    ChallengeClaim("n07", "contradiction", "gym", "The annual plan is paid in monthly instalments.", C),
    ChallengeClaim("n08", "contradiction", "cycling", "Riders do not need to carry a spare inner tube.", C),
    ChallengeClaim("n09", "contradiction", "gym", "The gym opens at 06:00 every day.", N),
    ChallengeClaim("n10", "contradiction", "bakery", "The bakery is closed on Sundays.", N),
]

CATEGORIES = ("short", "currency", "units", "ranges", "codes", "paraphrase", "contradiction")


def content_sha256() -> str:
    payload = {"passages": PASSAGES, "claims": [asdict(c) for c in CLAIMS]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
