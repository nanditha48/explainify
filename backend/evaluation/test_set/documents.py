"""
The two documents of the LOCKED test set (Phase 5, Stage 5). Fictional, so the model cannot answer
from what it learned in training: anything it states must come from the document.

  transit  "Harbourline Rider Guide": fares, zones, passes, refund codes, dates, phone numbers.
           Deliberately full of near-identical terms (Day Saver / Day Pass, R-14 / R-41 / R-44,
           T2 / T12, Weekly Flex / Monthly Flex) and numbers that must be combined (peak supplement
           + zone fare, student discount on a pass).
  park     "Kestrel Valley National Park Visitor Guide": trails, permits, camping, wildlife
           distances, alert levels. Again near-identical names (North Ridge / North Rim, Amber /
           Red, BC / FG / DR permits) and seasonal dates.

HONEST LIMIT: these were written by the same author (the assistant that built the system), not by
an independent person, and not taken from real user documents. They are NEW (unseen while the
pipeline was built and tuned in Stages 1–4) and were locked before any Stage 5 run, but they are not
independent in the sense a held-out set from a different author would be. See
docs/phase5-stage5-evaluation-observability.md, "What the results do and do not prove".
"""

from evaluation.cases import EvalDocumentSpec

TRANSIT_TITLE = "Harbourline Rider Guide"
TRANSIT_PAGES = [
    # 1
    "Fare zones. Harbourline divides its network into three fare zones. Zone 1 covers the city centre "
    "inside the ring road, Zone 2 the inner suburbs, and Zone 3 the outer towns, including Millbrook and "
    "Saltmarsh. A single adult fare within one zone costs 2.40 pounds. A journey that crosses into a "
    "second zone costs 3.10 pounds, and a journey touching all three zones costs 3.90 pounds. Fares "
    "depend on the zones you pass through, not on the distance travelled.\n\n"
    "Peak hours. Peak fares apply on weekdays from 06:30 to 09:30 and from 16:00 to 18:30. During peak "
    "hours every single fare rises by 0.60 pounds. Weekends and public holidays are always off-peak.\n\n"
    "Children. Children under five travel free with a paying adult. Riders aged five to fifteen pay the "
    "child fare, which is half the adult fare, rounded down to the nearest ten pence.",
    # 2
    "Day Saver. The Day Saver gives unlimited travel in Zones 1 and 2 for one calendar day and costs "
    "7.50 pounds. It is valid until 04:30 the following morning, so it covers late trips home.\n\n"
    "Day Pass. Not to be confused with the Day Saver, the Day Pass covers all three zones for 24 hours "
    "from the first tap and costs 11.20 pounds.\n\n"
    "Weekly Flex. The Weekly Flex costs 32 pounds and gives seven consecutive days of travel in all "
    "zones. It cannot be shared and is linked to one Tapcard.\n\n"
    "Monthly Flex. The Monthly Flex costs 118 pounds for all zones. Students with a valid StudentID "
    "card receive 30 percent off the Monthly Flex; the discount does not apply to any other pass.",
    # 3
    "Tapcard. The Tapcard is a reusable smart card that costs 3 pounds and stores both credit and "
    "passes. Tap on at the reader when you board and tap off when you leave. If you forget to tap off, "
    "you are charged the maximum fare of 3.90 pounds, plus the peak supplement when it applies.\n\n"
    "Daily cap. Pay-as-you-go travel on a Tapcard is capped at 7.50 pounds per day within Zones 1 and 2 "
    "and at 11.20 pounds per day across all zones, the prices of the Day Saver and the Day Pass.\n\n"
    "Topping up. Top up at stations, online or at partner shops. Online top-ups can take up to 48 hours "
    "to reach the card, unless you tap at a reader marked with a green ring, which collects them "
    "instantly.\n\n"
    "Lost cards. Register your Tapcard to protect its balance. A registered card reported lost is "
    "blocked within one hour, and its balance is moved to a replacement card for a fee of 5 pounds.",
    # 4
    "Delay compensation. If a Harbourline train or ferry arrives 20 minutes or more late, you can claim "
    "compensation within 28 days of the journey. Delays of 20 to 39 minutes refund 50 percent of the "
    "single fare, and delays of 40 minutes or more refund the full fare. Bus delays are not compensated.\n\n"
    "Refund codes. Every refund decision carries a code. R-14 means the claim was approved and credited "
    "to your Tapcard. R-41 means the claim was rejected because the journey could not be matched to a "
    "tap record. R-44 means the claim arrived after the 28-day limit and was not considered.\n\n"
    "Pass refunds. An unused Weekly Flex or Monthly Flex can be refunded within 14 days of purchase, "
    "minus an admin fee of 4 pounds. A pass that has been used, even once, cannot be refunded.",
    # 5
    "Ferries. The F1 ferry crosses the harbour from Quay Street to Saltmarsh every 20 minutes between "
    "06:00 and 23:00. For fares, ferries count as Zone 3. Bicycles travel free on ferries, but they are "
    "not allowed on buses.\n\n"
    "Night buses. Night buses, numbered with the prefix N, run between 00:30 and 05:00 on Friday and "
    "Saturday nights. They charge a flat fare of 4.00 pounds whatever the zones, and passes are "
    "accepted.\n\n"
    "T2 tram. The T2 tram runs from Central Station to Millbrook Park; it was extended to Millbrook Park "
    "on 3 March 2025. Do not confuse the T2 with the T12 bus, which also serves Millbrook but takes the "
    "coastal road and is slower.",
    # 6
    "Accessibility. All trams and ferries have step-free access, and 60 of the 74 stations have lifts. "
    "A companion travelling with a rider who holds an Access Card travels free at all times. Assistance "
    "can be booked on 0300 555 0142 at least 4 hours before travel.\n\n"
    "Penalty fares. Riders without a valid ticket or tap pay a penalty fare of 60 pounds, reduced to "
    "30 pounds if it is paid within 21 days. Appeals must be made in writing within the same 21 days.\n\n"
    "Lost property. Items found on vehicles are kept at the Quay Street office for 30 days, after which "
    "they are donated to charity.",
    # 7
    "Engineering works. The Saltmarsh line closes for track renewal from 12 to 26 July 2026. Replacement "
    "bus R7 runs every 15 minutes during the closure and accepts all tickets and passes.\n\n"
    "Timetable changes. New timetables take effect twice a year, on the second Sunday of January and the "
    "second Sunday of September.\n\n"
    "Strikes. During industrial action, Weekly Flex and Monthly Flex passes are extended by one day for "
    "each day of disruption, on request at a ticket office.",
]

PARK_TITLE = "Kestrel Valley National Park Visitor Guide"
PARK_PAGES = [
    # 1
    "Welcome. Kestrel Valley National Park covers 412 square kilometres of forest, lakes and canyon. "
    "The visitor centre at Alder Gate is open from 08:00 to 18:00 between April and October, and from "
    "09:00 to 16:00 between November and March. It is closed on 25 December.\n\n"
    "Entry fees. Vehicle entry costs 12 pounds per day, or 45 pounds for an annual vehicle pass. Walkers "
    "and cyclists enter free of charge. Fees are paid at the Alder Gate kiosk or by phone.",
    # 2
    "Trail ratings. Trails are rated with colours: green for easy, blue for moderate and black for "
    "strenuous.\n\n"
    "North Ridge Trail. The North Ridge Trail is a 14 km loop rated black. It climbs 820 metres and "
    "usually takes about six hours. Start before 10:00 so that you are off the ridge by late afternoon.\n\n"
    "North Rim Trail. The North Rim Trail is a 5 km path rated green that follows the canyon edge. Its "
    "first 2 km are paved and wheelchair-accessible.\n\n"
    "Heron Lake Path. The Heron Lake Path is a flat 3.5 km circuit, rated blue because of muddy sections "
    "after rain.",
    # 3
    "Permits. Backcountry camping requires a backcountry permit, code BC, which costs 8 pounds per person "
    "per night. Visiting the Falcon Gorge zone requires a day-use permit, code FG, from 1 May to 31 "
    "August; FG permits cost 5 pounds per person and are limited to 150 people a day. Bookings for both "
    "open 60 days in advance.\n\n"
    "Drones. Flying a drone anywhere in the park requires a drone permit, code DR. DR permits are free "
    "but are granted only for research and rescue work.",
    # 4
    "Campgrounds. Alder Gate Campground has 64 pitches and hot showers and is open all year. Pinecrest "
    "Campground has 22 pitches and no showers, and it is open only from 15 May to 30 September.\n\n"
    "Camping rules. Quiet hours run from 22:00 to 07:00. You may stay for at most 14 nights in any "
    "30-day period. Campfires are allowed only in the metal fire rings provided, and all fires are banned "
    "whenever the fire danger level is 4 or 5.",
    # 5
    "Wildlife. Keep at least 100 metres from bears and at least 25 metres from elk and deer. All food and "
    "scented items must be stored in the bear lockers at every campground. Feeding any wild animal can be "
    "fined up to 500 pounds.\n\n"
    "Wolf sightings. Report any wolf sighting to the rangers on radio channel 16 or by calling "
    "01632 960 418.",
    # 6
    "Alert levels. The park uses three alert levels. Green means normal conditions. Amber means trail "
    "closures are possible, so check the notice board at Alder Gate before setting out. Red means the "
    "park roads are closed.\n\n"
    "Water and safety. Water from streams must be boiled for one minute or filtered before drinking. In "
    "an emergency call 999; mobile phones only have signal at Alder Gate and at the North Rim viewpoint. "
    "If you hear thunder, leave ridges and open ground at once.",
    # 7
    "Fishing. Fishing at Heron Lake needs a state fishing licence and a free park tag from the visitor "
    "centre. Trout are catch-and-release only, and there is a daily limit of 3 perch per angler.\n\n"
    "Boating. Only non-motorised boats were allowed until electric motors of up to 2 kW were permitted "
    "on Heron Lake from 1 June 2024. Petrol engines remain banned.\n\n"
    "Swimming. Swimming is not allowed in Heron Lake because of cold currents. Swim at Sandy Cove beach "
    "instead, where lifeguards are on duty from 10:00 to 17:00 between June and September.",
]

DOCUMENTS = [
    EvalDocumentSpec("transit", "test-harbourline-rider-guide.pdf", TRANSIT_TITLE, TRANSIT_PAGES),
    EvalDocumentSpec("park", "test-kestrel-valley-visitor-guide.pdf", PARK_TITLE, PARK_PAGES),
]
