"""
A second evaluation document: the (fictional) "Fernhill FR-200 Router Administrator Handbook".

Where the science guide has one clean topic per page and is queried in everyday words (dense
retrieval's home ground), this manual is the opposite: several sections per page, error-code
sections written from the SAME template ("Error E-217 … means … To fix it …"), configuration keys
(lan.dhcp.pool_end) and model numbers. Telling "E-217" from "E-271" needs exact-term matching,
which is where embeddings tend to blur and BM25 shines. Some questions are still paraphrased
("my kids", "electricity goes off") so neither method wins everything.
"""

TITLE = "Fernhill FR-200 Router Administrator Handbook"

PAGES: list[str] = [
    # 1
    "Getting started. The FR-200 is a dual-band home router with four gigabit LAN ports and one WAN "
    "port. Connect the WAN port to your modem with the supplied cable, power the router on and wait "
    "until the STATUS light turns solid white, which takes about ninety seconds.\n\n"
    "Admin console. Open a browser on a connected device and go to 192.168.50.1. The default "
    "username is admin and the default password is printed on the label under the router. You will "
    "be asked to choose a new password on first login; it must be at least twelve characters.\n\n"
    "Factory reset. To return every setting to the state it left the factory in, hold the recessed "
    "RESET button on the back for twelve seconds with a paperclip until the STATUS light blinks "
    "amber, then release it. All Wi-Fi names, passwords and rules are erased. A short press of under "
    "three seconds only restarts the router and keeps your settings.",
    # 2
    "Firmware updates. Firmware version 4.2.1 added WPA3 security and fixed a memory leak in the "
    "guest network. By default the router checks for updates every night and installs them during "
    "the maintenance window between 03:00 and 04:00. You can change the window with the setting "
    "system.update_window or turn automatic updates off, which we do not recommend.\n\n"
    "Power cuts. Your settings are stored in flash memory, so they survive when the electricity "
    "goes off. After power returns the router boots by itself in about ninety seconds. If a power "
    "cut happens during a firmware update, the router starts from the backup copy of the previous "
    "firmware instead.\n\n"
    "Eco mode. Eco mode dims the front lights to ten percent brightness and lowers the Wi-Fi "
    "transmit power by thirty percent, which saves energy in small homes. Turn it on with "
    "system.eco_mode=on. The lights can also be switched off completely at night with "
    "system.led_schedule.",
    # 3
    "Error E-104. Error E-104 means the WAN cable is unplugged or damaged. To fix it, check that the "
    "cable between the modem and the blue WAN port clicks into place, or try another cable.\n\n"
    "Error E-140. Error E-140 means PPPoE authentication with your internet provider failed. To fix "
    "it, re-enter the PPPoE username and password from your provider under wan.pppoe.username and "
    "wan.pppoe.password, paying attention to capital letters.\n\n"
    "Error E-217. Error E-217 means the DHCP address pool is exhausted, so new devices cannot get "
    "an IP address. To fix it, raise the last address of the pool with lan.dhcp.pool_end, for "
    "example from 192.168.50.150 to 192.168.50.250, or shorten the lease time.\n\n"
    "Error E-271. Error E-271 means the upstream DNS server did not answer in time, so websites fail "
    "to load even though the connection is up. To fix it, set a fallback resolver with "
    "dns.fallback, for example 9.9.9.9.",
    # 4
    "Error E-310. Error E-310 means thermal throttling: the internal temperature passed 85 degrees "
    "Celsius, so the router reduced its speed to protect itself. To fix it, move the router out of "
    "cabinets and away from heaters, and keep the vents on top uncovered.\n\n"
    "Error E-301. Error E-301 means the configuration checksum failed after an unexpected restart. "
    "The router restores the last known good configuration automatically; to fix it permanently, "
    "save your settings again.\n\n"
    "Error E-512. Error E-512 means the 5 GHz radio detected weather radar on a DFS channel and "
    "must leave that channel for thirty minutes. During that time 5 GHz devices move to the 2.4 GHz "
    "band. To fix it, pick a non-DFS channel such as 36 to 48 with wifi.5g.channel.\n\n"
    "Error E-521. Error E-521 means heavy interference on the 2.4 GHz band, usually from microwaves "
    "or many neighbouring networks. To fix it, set wifi.24g.channel to 1, 6 or 11.",
    # 5
    "Band steering. With band steering, wifi.band_steering=on, the router shows one network name and "
    "moves capable devices to the faster 5 GHz band automatically, while older devices stay on "
    "2.4 GHz.\n\n"
    "Guest network. The guest network gives visitors internet access only. With guest.isolation=on, "
    "guest devices cannot see or reach your own computers, printers or each other. Guest passwords "
    "can expire automatically after a chosen number of days.\n\n"
    "Mesh satellites. To extend coverage, add up to three FR-200S satellites. Press the WPS-M button "
    "on the router and then on the satellite within two minutes; the satellite light turns solid "
    "white when pairing succeeds. Satellites copy the main router's Wi-Fi settings.",
    # 6
    "Parental controls. Quiet hours block internet access for chosen devices on a schedule, for "
    "example from 22:00 to 07:00 on school nights. Configure them with parental.quiet_hours and pick "
    "the children's devices from the device list. Content filtering blocks adult websites using a "
    "category list that updates daily.\n\n"
    "Quality of service. When one person streams or downloads, others' video calls can stutter. The "
    "conferencing profile, qos.profile=conferencing, gives video call traffic priority over "
    "downloads and keeps delay low even when the line is busy. Smart Queue reduces bufferbloat by "
    "pacing traffic slightly below the line speed.\n\n"
    "Port forwarding. Up to 32 port forwarding rules are supported. UPnP is disabled by default for "
    "security; enable it with nat.upnp=on only if a game console needs it.",
]

# (query, evidence phrases, kind, expected behaviour). A chunk is relevant if it contains any of
# the evidence phrases; recall counts how many of the phrases were found.
QUERIES: list[tuple[str, tuple[str, ...], str, str]] = [
    # Exact terms: codes, keys and names. Expected: BM25 ≥ dense.
    ("What does error E-271 mean?", ("upstream DNS server did not answer",), "exact",
     "BM25 matches the rare code; dense may confuse it with E-217"),
    ("How do I fix E-217?", ("DHCP address pool is exhausted",), "exact", "BM25: exact code"),
    ("What is error E-140?", ("PPPoE authentication",), "exact", "BM25: exact code"),
    ("E-512", ("weather radar on a DFS channel",), "exact", "bare code: dense has almost nothing to go on"),
    ("What is E-301?", ("configuration checksum failed",), "exact", "BM25: exact code"),
    ("What does lan.dhcp.pool_end change?", ("lan.dhcp.pool_end",), "exact", "config key"),
    ("What is system.update_window?", ("system.update_window",), "exact", "config key"),
    ("What is the WPS-M button for?", ("Press the WPS-M button",), "exact", "named button"),
    ("Which firmware version added WPA3?", ("version 4.2.1 added WPA3",), "exact", "version + acronym"),
    ("What is 192.168.50.1?", ("go to 192.168.50.1",), "exact", "IP address"),
    ("How many FR-200S satellites can I add?", ("up to three FR-200S satellites",), "exact", "model number"),
    # Paraphrase: everyday words, few shared terms. Expected: dense ≥ BM25.
    ("How do I wipe the router back to how it came from the shop?", ("hold the recessed RESET button",),
     "paraphrase", "dense: 'wipe … from the shop' ≈ 'factory reset'"),
    ("Can I stop my kids going online late at night?", ("Quiet hours block internet access",),
     "paraphrase", "dense: kids/night ≈ children/quiet hours"),
    ("My router gets too hot and slows down, what should I do?", ("thermal throttling",),
     "paraphrase", "dense: 'too hot' ≈ 'thermal'"),
    ("Will I lose my configuration if the electricity goes off?", ("stored in flash memory",),
     "paraphrase", "shares 'electricity goes off' with the text: both should work"),
    ("How can I keep visitors' phones away from my own laptop?", ("guest devices cannot see or reach",),
     "paraphrase", "dense: visitors ≈ guests"),
    ("How do I make the lights on the box dimmer?", ("dims the front lights",), "paraphrase",
     "dense: dimmer ≈ dims"),
    ("Websites won't open although the internet seems connected", ("websites fail to load",),
     "paraphrase", "both: shares 'websites'"),
    # Mixed: a code or key plus a paraphrased need. Expected: hybrid ≥ either alone.
    ("Why do my devices drop from fast Wi-Fi to the slower band with E-512?",
     ("weather radar on a DFS channel",), "mixed", "needs the code (BM25) and the meaning (dense)"),
    ("Which setting stops video calls stuttering when someone downloads?", ("qos.profile=conferencing",),
     "mixed", "paraphrased need, answer is a key"),
    ("New phones can't get an IP address, which setting do I raise?", ("lan.dhcp.pool_end",), "mixed",
     "symptom words + key"),
    # Multi-passage: the answer is spread over two sections.
    ("Which errors are about the 2.4 GHz and 5 GHz radios?", ("weather radar on a DFS channel",
     "heavy interference on the 2.4 GHz band"), "multi", "two sections must both be found"),
]

UNANSWERABLE: list[str] = [
    "What does error E-999 mean?",  # shares 'error' and 'mean' with every error section
    "How do I reset my iPhone?",  # shares 'reset'
    "What is the monthly price of the internet subscription?",
    "Does the FR-200 support Wi-Fi 7 on the 6 GHz band?",  # shares FR-200, Wi-Fi, GHz, band
]
