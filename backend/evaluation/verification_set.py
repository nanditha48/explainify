"""
Labelled claims for calibrating the answer verifier (Phase 5, Stage 1).

Each item is (document, anchor phrase(s), claim, label):
  * anchor: a phrase that locates the passage(s) the claim cites. The calibration script finds the
    REAL chunk containing it (production chunking), so the verifier sees what it sees in the app;
  * label: what the passage actually does with the claim, judged by a person:
      entailment     the passage states it (paraphrase allowed)
      neutral        the passage doesn't say it (true-sounding outside knowledge, absence claims,
                     a question's subject swapped for the document's)
      contradiction  the passage says otherwise (swapped numbers, codes, negations)

Splits are fixed by a hash of the claim text, not chosen by hand:
  * dev        design decisions (premise windows, title prefix), error analysis
  * validation threshold calibration only
The FINAL test set is separate: questions written independently against documents the user
provides, locked before any tuning (docs/phase5-audit.md, decision D4). Nothing here is test data.

Honest limit: these claims were written by the same author as the verifier, in the style the LLM
tends to write. Real generated answers are evaluated separately (evaluation/answer_eval.py).
"""

import hashlib
from dataclasses import dataclass

ENTAILMENT, NEUTRAL, CONTRADICTION = "entailment", "neutral", "contradiction"
E, N, C = ENTAILMENT, NEUTRAL, CONTRADICTION


@dataclass(frozen=True)
class LabelledClaim:
    document: str  # "router" | "science"
    anchors: tuple[str, ...]
    claim: str
    label: str

    @property
    def split(self) -> str:
        return "dev" if int(hashlib.md5(self.claim.encode()).hexdigest(), 16) % 2 == 0 else "validation"


_ROUTER = [
    # --- entailment ---
    ("Error E-271 means", "Error E-271 means the upstream DNS server did not answer in time.", E),
    ("Error E-271 means", "With E-271, websites fail to load even though the connection is up.", E),
    ("Error E-271 means", "To fix E-271, set a fallback resolver with dns.fallback, for example 9.9.9.9.", E),
    ("Error E-217 means", "E-217 means the DHCP address pool is exhausted, so new devices cannot get an IP address.", E),
    ("Error E-217 means", "You can fix it by raising lan.dhcp.pool_end or shortening the lease time.", E),
    ("Factory reset.", "Hold the recessed RESET button on the back for twelve seconds with a paperclip.", E),
    ("Factory reset.", "A factory reset erases all Wi-Fi names, passwords and rules.", E),
    ("A short press", "Pressing the button for less than three seconds only restarts the router and keeps your settings.", E),
    ("Admin console.", "The admin console is at 192.168.50.1 and the default username is admin.", E),
    ("Admin console.", "The new password must be at least twelve characters long.", E),
    ("Firmware version 4.2.1", "Firmware 4.2.1 added WPA3 security.", E),
    ("Firmware version 4.2.1", "Updates are installed during the maintenance window between 03:00 and 04:00.", E),
    ("Power cuts.", "Settings are stored in flash memory, so they survive a power cut.", E),
    ("Eco mode dims", "Eco mode dims the front lights to ten percent and lowers Wi-Fi transmit power by thirty percent.", E),
    ("Error E-310", "E-310 is thermal throttling: the router slows down when its internal temperature passes 85 degrees Celsius.", E),
    ("Error E-310", "To fix E-310, move the router away from heaters and keep the vents uncovered.", E),
    ("Error E-512", "When weather radar is detected on a DFS channel, 5 GHz devices move to the 2.4 GHz band for thirty minutes.", E),
    ("set wifi.24g.channel", "To reduce 2.4 GHz interference, set wifi.24g.channel to 1, 6 or 11.", E),
    ("Guest network.", "With guest.isolation=on, guest devices cannot reach your own computers or printers.", E),
    ("Mesh satellites.", "You can add up to three FR-200S satellites.", E),
    ("Mesh satellites.", "Press the WPS-M button on the router and then on the satellite within two minutes.", E),
    ("Quiet hours block", "Quiet hours block internet access for chosen devices on a schedule.", E),
    ("Quiet hours block", "You can block your children's devices at night, for example from 22:00 to 07:00, with parental.quiet_hours.", E),
    ("Quality of service.", "The conferencing profile gives video calls priority over downloads.", E),
    ("nat.upnp=on", "UPnP is disabled by default and can be enabled with nat.upnp=on.", E),
    ("Getting started.", "The FR-200 has four gigabit LAN ports and one WAN port.", E),
    ("Error E-271 means", "The FR-200 shows E-271 when the DNS server does not answer in time.", E),
    ("Firmware version 4.2.1", "On the FR-200, firmware version 4.2.1 added WPA3.", E),
    ("Power cuts.", "Your configuration isn't lost if the electricity goes off.", E),
    ("Guest network.", "Visitors on the guest network only get internet access.", E),
    # --- neutral: not stated ---
    ("Error E-271 means", "Error E-271 usually appears after a firmware update.", N),
    ("Factory reset.", "A factory reset also updates the firmware to the latest version.", N),
    ("Factory reset.", "To reset your iPhone, hold the RESET button for twelve seconds.", N),
    ("Admin console.", "The admin console can also be reached through a mobile app.", N),
    ("Firmware version 4.2.1", "The FR-200 supports Wi-Fi 7 on the 6 GHz band.", N),
    ("Getting started.", "The FR-200 does not support Wi-Fi 7.", N),
    ("Mesh satellites.", "Each satellite costs about 80 dollars.", N),
    ("Guest network.", "The guest network has its own 5 GHz-only band.", N),
    ("Quality of service.", "Smart Queue requires a paid subscription.", N),
    ("Port forwarding.", "Port forwarding rules can be scheduled by time of day.", N),
    ("Eco mode dims", "Eco mode turns itself on automatically at night.", N),
    ("Power cuts.", "After a power cut the router asks you to log in again.", N),
    ("Quiet hours block", "Quiet hours also limit screen time on the children's phones.", N),
    ("Firmware version 4.2.1", "The monthly price of the internet subscription is 30 dollars.", N),
    ("Mesh satellites.", "Satellites can be paired using the mobile app instead of the WPS-M button.", N),
    ("Getting started.", "The router supports Bluetooth.", N),
    ("Admin console.", "You can reset the password by calling support.", N),
    # --- contradiction ---
    ("Error E-271 means", "Error E-271 means the DHCP address pool is exhausted.", C),
    ("Error E-217 means", "Error E-217 means the upstream DNS server did not answer in time.", C),
    ("Factory reset.", "Hold the RESET button for five seconds to reset the router.", C),
    ("Factory reset.", "A factory reset keeps your Wi-Fi names and passwords.", C),
    ("Admin console.", "The password must be at least eight characters.", C),
    ("Firmware version 4.2.1", "Firmware version 4.2.1 removed WPA3 security.", C),
    ("Firmware version 4.2.1", "Updates are installed between 01:00 and 02:00.", C),
    ("Power cuts.", "Settings are lost when the electricity goes off.", C),
    ("Eco mode dims", "Eco mode makes the front lights brighter.", C),
    ("Mesh satellites.", "You can add up to ten FR-200S satellites.", C),
    ("Guest network.", "Guest devices can see your computers and printers when isolation is on.", C),
    ("Port forwarding.", "UPnP is enabled by default.", C),
    ("Error E-310", "E-310 happens when the temperature drops below 85 degrees Celsius.", C),
    ("Getting started.", "The FR-200 has two WAN ports.", C),
    ("Quality of service.", "The conferencing profile gives downloads priority over video calls.", C),
    ("Error E-512", "Error E-512 means the 5 GHz radio has failed and must be replaced.", C),
    ("Error E-310", "The router shuts down completely when it overheats.", C),
    ("Error E-104", "Error E-104 means the monthly subscription has expired.", C),
    # --- two passages ---
    (("Error E-512", "Band steering."),
     "During E-512, 5 GHz devices move to 2.4 GHz, and band steering moves capable devices to 5 GHz.", E),
]

_SCIENCE = [
    # --- entailment ---
    ("chlorophyll absorbs light", "Chlorophyll absorbs mostly red and blue light, which is why leaves look green.", E),
    ("chlorophyll absorbs light", "Plants take in carbon dioxide through tiny pores called stomata.", E),
    ("produced this way", "Almost all the oxygen in Earth's atmosphere was produced by photosynthesis.", E),
    ("trains the immune system", "A vaccine trains the immune system to recognise a germ without causing the disease.", E),
    ("long-lived memory cells", "Memory cells let the body respond within days instead of weeks when the real pathogen arrives.", E),
    ("herd immunity", "When enough people are immune, outbreaks die out, which is called herd immunity.", E),
    ("interest on the interest", "With compound interest you earn interest on the interest as well.", E),
    ("rule of 72", "To estimate how long money takes to double, divide 72 by the interest rate.", E),
    ("rule of 72", "At 8 percent a year, 1,000 grows to about 2,159 after ten years.", E),
    ("not even light, can escape", "Nothing, not even light, can escape once it crosses the event horizon.", E),
    ("astronomers detect them", "Astronomers detect black holes by watching stars orbit an unseen object.", E),
    ("Sagittarius A*", "Sagittarius A* has about four million times the mass of the Sun.", E),
    ("the fault slips suddenly", "Earthquakes happen when stress exceeds the strength of the rock and the fault slips suddenly.", E),
    ("the fault slips suddenly", "Each whole-number step on a magnitude scale means about 32 times more energy.", E),
    ("Valves between the chambers", "Valves act like one-way doors so blood cannot flow backwards.", E),
    ("Valves between the chambers", "At rest an adult heart beats about 60 to 100 times a minute.", E),
    ("general rise in prices", "Inflation means each unit of money buys less than before.", E),
    ("general rise in prices", "Central banks often target about 2 percent inflation a year.", E),
    ("fall as precipitation", "Water vapour cools and condenses into droplets, forming clouds.", E),
    ("resistant survivors multiply", "Antibiotics do not work against viruses.", E),
    ("resistant survivors multiply", "Stopping a course of antibiotics early speeds up resistance.", E),
    ("backpropagation", "Backpropagation works out how much each weight contributed to the error.", E),
    ("backpropagation", "A network that memorises its training data but fails on new data is overfitting.", E),
    ("trapping heat near the surface", "Greenhouse gases such as carbon dioxide and methane trap heat near the surface.", E),
    ("people who sleep after studying", "People who sleep after studying remember more than people who stay awake.", E),
    ("people who sleep after studying", "Adults generally need seven to nine hours of sleep a night.", E),
    ("interest on the interest", "Your savings grow faster over time because each year's interest is added to the balance.", E),
    ("not even light, can escape", "Light that crosses a black hole's event horizon can never get out.", E),
    # --- neutral ---
    ("trains the immune system", "Vaccines were invented by Edward Jenner in 1796.", N),
    ("rule of 72", "Compound interest was discovered by Albert Einstein.", N),
    ("Sagittarius A*", "Sagittarius A* was first photographed in 2022.", N),
    ("resistant survivors multiply", "Antibiotics were discovered by Alexander Fleming.", N),
    ("Valves between the chambers", "Regular exercise strengthens the heart muscle.", N),
    ("general rise in prices", "Inflation in the UK was 11 percent in 2022.", N),
    ("people who sleep after studying", "Caffeine reduces the quality of deep sleep.", N),
    ("backpropagation", "Neural networks need a GPU to train.", N),
    ("chlorophyll absorbs light", "Photosynthesis is faster on cloudy days.", N),
    ("fall as precipitation", "Climate change makes rain heavier.", N),
    ("trapping heat near the surface", "Electric cars will stop climate change.", N),
    ("the fault slips suddenly", "Earthquakes can be predicted a week in advance.", N),
    # --- contradiction ---
    ("chlorophyll absorbs light", "Chlorophyll absorbs mostly green light.", C),
    ("trains the immune system", "A vaccine causes the disease in order to train the immune system.", C),
    ("rule of 72", "To estimate the doubling time, multiply 72 by the interest rate.", C),
    ("interest on the interest", "With compound interest you earn a fixed percentage of the original deposit each year.", C),
    ("not even light, can escape", "Light can escape from inside the event horizon.", C),
    ("Sagittarius A*", "Sagittarius A* has about four thousand times the mass of the Sun.", C),
    ("Valves between the chambers", "The heart has two chambers.", C),
    ("resistant survivors multiply", "Antibiotics work well against viruses.", C),
    ("people who sleep after studying", "People who stay awake after studying remember more than those who sleep.", C),
    ("general rise in prices", "Central banks fight inflation by lowering interest rates.", C),
    ("backpropagation", "The learning rate sets the number of layers in the network.", C),
    ("the fault slips suddenly", "Most earthquakes occur far from plate boundaries.", C),
    # --- two passages ---
    (("trains the immune system", "resistant survivors multiply"),
     "Vaccines train the immune system, while antibiotics kill bacteria but not viruses.", E),
]


def _items(document: str, rows) -> list[LabelledClaim]:
    return [
        LabelledClaim(document, anchors if isinstance(anchors, tuple) else (anchors,), claim, label)
        for anchors, claim, label in rows
    ]


CLAIMS: list[LabelledClaim] = _items("router", _ROUTER) + _items("science", _SCIENCE)
