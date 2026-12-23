"""
A small, hand-written evaluation set for retrieval.

* PAGES: a 12-page "Learner's Guide to Everyday Science", one topic per page.
* QUESTIONS: each with the page(s) that answer it. The questions deliberately AVOID the
  documents' key terms ("sunshine into food" for photosynthesis, "collapsed star" for black hole),
  which is exactly where keyword matching struggles and semantic search should not.
* UNANSWERABLE: questions the document can't answer, to test "not enough information".

`build_pdf` turns PAGES into a real PDF with PyMuPDF, so tests and evaluation exercise the same
extraction → chunking → embedding pipeline as an uploaded file.
"""

from pathlib import Path

import pymupdf

TITLE = "A Learner's Guide to Everyday Science"

PAGES: list[str] = [
    # 1
    "Photosynthesis. Green plants, algae and some bacteria make their own food through "
    "photosynthesis. Inside the chloroplasts of leaf cells, the pigment chlorophyll absorbs light, "
    "mostly red and blue wavelengths, which is why leaves look green. The plant takes in carbon "
    "dioxide from the air through tiny pores called stomata and draws water up from the soil through "
    "its roots. Using the absorbed light energy, it splits water molecules and combines hydrogen with "
    "carbon dioxide to build glucose, a sugar that stores chemical energy. Oxygen is released as a "
    "by-product, and almost all the oxygen in Earth's atmosphere was produced this way. The glucose "
    "fuels the plant's growth or is stored as starch for later.",
    # 2
    "Vaccines and the immune system. A vaccine trains the immune system to recognise a germ without "
    "causing the disease. It contains a harmless piece or copy of the pathogen, such as an inactivated "
    "virus, a protein from its surface, or mRNA instructions that let our cells briefly make that "
    "protein. The immune system reacts as if it were a real infection: B cells produce antibodies "
    "that fit the foreign protein, and T cells learn to destroy infected cells. Crucially, some of "
    "these cells become long-lived memory cells. If the real pathogen arrives later, the memory cells "
    "respond within days instead of weeks, usually stopping the infection before serious illness "
    "develops. When enough people are immune, outbreaks die out, which protects those who cannot be "
    "vaccinated; this is called herd immunity.",
    # 3
    "Compound interest. Interest is the price paid for using money. With simple interest you earn a "
    "fixed percentage of the original deposit each year. With compound interest, each year's interest "
    "is added to the balance, so the following year you earn interest on the interest as well. The "
    "formula is A = P(1 + r)^t, where P is the principal, r the yearly rate and t the number of years. "
    "At 8 percent a year, 1,000 becomes about 2,159 after ten years and about 10,063 after thirty. "
    "Because growth accelerates over time, starting to save early matters more than the size of each "
    "deposit. The rule of 72 gives a quick estimate: divide 72 by the rate to find how many years it "
    "takes for money to double.",
    # 4
    "Black holes. A black hole forms when a very massive star runs out of fuel and its core collapses "
    "under its own gravity, squeezing enormous mass into a tiny region. Gravity there is so strong that "
    "nothing, not even light, can escape once it crosses the boundary called the event horizon. Because "
    "no light leaves, black holes are invisible; astronomers detect them by watching stars orbit an "
    "unseen object, by the X-rays emitted from hot gas spiralling inwards, and by gravitational waves "
    "produced when two black holes merge. Near a black hole, time runs slower relative to distant "
    "observers. The supermassive black hole at the centre of our galaxy, Sagittarius A*, has about four "
    "million times the mass of the Sun.",
    # 5
    "Plate tectonics and earthquakes. Earth's outer shell is broken into large rigid slabs called "
    "tectonic plates that drift a few centimetres a year on the hot, slowly flowing mantle beneath. "
    "Where plates meet, they pull apart, collide or grind past one another. Friction locks their edges "
    "together while stress builds up over decades or centuries. When the stress finally exceeds the "
    "strength of the rock, the fault slips suddenly and releases the stored energy as seismic waves, "
    "which we feel as an earthquake. Most earthquakes and volcanoes therefore occur along plate "
    "boundaries, such as the Pacific Ring of Fire. Magnitude scales are logarithmic: each whole number "
    "step means about 32 times more energy released.",
    # 6
    "The heart and circulation. The heart is a muscular pump about the size of a fist with four "
    "chambers. The right side receives oxygen-poor blood from the body and sends it to the lungs, where "
    "it picks up oxygen and releases carbon dioxide. The left side receives the oxygen-rich blood from "
    "the lungs and pushes it out through the aorta to every tissue. Valves between the chambers act "
    "like one-way doors so blood cannot flow backwards; their closing makes the familiar lub-dub sound. "
    "Each beat is triggered by an electrical signal from a natural pacemaker called the sinoatrial node. "
    "At rest an adult heart beats about 60 to 100 times a minute and moves roughly five litres of blood.",
    # 7
    "Inflation. Inflation is the general rise in prices across an economy over time, which means each "
    "unit of money buys less than before. It is usually measured with a consumer price index that tracks "
    "the cost of a typical basket of goods and services. Inflation can be pulled up by demand, when "
    "people and businesses want to buy more than the economy can produce, or pushed up by costs, for "
    "example when energy or wages become more expensive. Central banks try to keep it low and stable, "
    "often targeting about 2 percent a year, mainly by raising interest rates to cool spending or "
    "lowering them to encourage it. Very high inflation erodes savings and makes planning difficult.",
    # 8
    "The water cycle. Water constantly moves between the oceans, the air and the land. Heat from the "
    "Sun evaporates water from seas, lakes and soil, and plants release more through their leaves in a "
    "process called transpiration. The water vapour rises, cools and condenses around tiny particles of "
    "dust into droplets, forming clouds. When the droplets merge and grow heavy enough, they fall as "
    "precipitation: rain, snow, sleet or hail. On land the water soaks into the ground as groundwater, "
    "runs off into rivers, or is stored for a long time in glaciers and ice caps, and eventually it "
    "returns to the sea, where the cycle begins again.",
    # 9
    "Antibiotic resistance. Antibiotics kill bacteria or stop them multiplying, but they do not work "
    "against viruses. In any large population of bacteria, a few may carry random mutations that let "
    "them survive a drug. When an antibiotic is used, the susceptible bacteria die and these resistant "
    "survivors multiply, so over time the drug stops working: this is natural selection happening fast. "
    "Bacteria can also share resistance genes with one another. Overuse, for example taking antibiotics "
    "for a cold, or stopping a course early, speeds the process up. Resistant infections are harder "
    "and more expensive to treat, which is why doctors prescribe antibiotics carefully.",
    # 10
    "How neural networks learn. A neural network is made of layers of simple units connected by "
    "adjustable weights. During training it is shown many examples with known answers. For each "
    "example it makes a prediction, and a loss function measures how wrong that prediction is. The "
    "algorithm called backpropagation then works out how much each weight contributed to the error, "
    "and gradient descent nudges every weight slightly in the direction that reduces the loss. The size "
    "of each nudge is set by the learning rate. Repeating this over millions of examples gradually "
    "shapes the weights so the network's predictions improve. A network that memorises its training "
    "examples but fails on new data is said to be overfitting.",
    # 11
    "The greenhouse effect and climate change. Sunlight passes through the atmosphere and warms the "
    "Earth's surface, which then radiates heat back towards space as infrared radiation. Greenhouse "
    "gases such as carbon dioxide, methane and water vapour absorb some of that infrared radiation and "
    "re-emit it in all directions, trapping heat near the surface. This natural greenhouse effect keeps "
    "the planet habitable. Since the industrial revolution, burning coal, oil and gas and clearing "
    "forests have raised carbon dioxide levels by about half, strengthening the effect. The result is "
    "global warming: rising average temperatures, melting ice, higher sea levels and more frequent "
    "extreme heat.",
    # 12
    "Sleep and memory. Sleep is not just rest; it is when the brain consolidates what was learned "
    "during the day. During deep slow-wave sleep, the hippocampus replays recent experiences and helps "
    "transfer them to the cortex for long-term storage. REM sleep, when most vivid dreaming happens, "
    "appears to help with integrating new information and with emotional memories. Studies show that "
    "people who sleep after studying recall more than people who stay awake for the same time, and "
    "that sleep deprivation impairs attention and the ability to form new memories. Adults generally "
    "need seven to nine hours a night.",
]

# (question, relevant 1-based page numbers)
QUESTIONS: list[tuple[str, set[int]]] = [
    ("How do plants turn sunshine into something they can eat?", {1}),
    ("Where does the air we breathe originally come from?", {1}),
    ("How does an injection prepare my body for an illness I've never had?", {2}),
    ("Why do my savings grow faster the longer I leave them alone?", {3}),
    ("How long until my money doubles?", {3}),
    ("What happens to light that gets too close to a collapsed star?", {4}),
    ("How can scientists find something that gives off no light?", {4}),
    ("Why does the ground suddenly shake in some regions?", {5}),
    ("What organ keeps the blood moving and how does it stop it flowing the wrong way?", {6}),
    ("Why does my weekly shopping cost more every year?", {7}),
    ("Where does rain come from?", {8}),
    ("Why do some germs survive the medicine meant to kill them?", {9}),
    ("How does a computer model get better by correcting its errors?", {10}),
    ("Why is our planet heating up?", {11}),
    ("Does a good night's rest help me remember what I studied?", {12}),
    ("How do our bodies defend us against bacteria and viruses?", {2, 9}),
    ("Which processes involve water moving through plants?", {1, 8}),
]

UNANSWERABLE: list[str] = [
    "Who won the 2018 football World Cup?",
    "What is the capital city of Australia?",
    "How do I bake sourdough bread?",
]


def build_pdf(path: Path, pages: list[str] = PAGES, title: str = TITLE) -> Path:
    """Write `pages` as a real, text-based PDF (one string per page)."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()  # A4-ish default
        page.insert_textbox(pymupdf.Rect(56, 56, 540, 790), text, fontsize=11, fontname="helv")
    doc.set_metadata({"title": title})
    doc.save(path)
    doc.close()
    return path
