"""
Topics for the explanation and quiz examples (Phase 5, Stage 6).

Authored for this project: no topic list was copied from a dataset. Every topic is written the way a
learner might type it (a noun phrase, a question, an instruction, lower case, a typo-free fragment),
so the model does not only see one template.

Three DISJOINT pools, split by TOPIC (not by example), so a test topic was never seen in training in
any style:

  TRAIN       teacher outputs are training targets
  VALIDATION  teacher outputs are used for validation loss and checkpoint selection only
  TEST        never used for training or for any choice; only inputs, never teacher targets

`AMBIGUOUS` topics have more than one common meaning. Each lists keyword groups, one per sense: a
response "acknowledges the ambiguity" when it mentions words from at least two groups (deterministic,
see training/validators.py). Explainify's rule 4 says: explain the most common meaning.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Topic:
    text: str
    domain: str
    senses: tuple[tuple[str, ...], ...] = field(default_factory=tuple)  # only for ambiguous topics

    @property
    def ambiguous(self) -> bool:
        return bool(self.senses)


def _t(domain: str, *texts: str) -> list[Topic]:
    return [Topic(t, domain) for t in texts]


TRAIN: list[Topic] = [
    *_t("science", "photosynthesis", "Why is the sky blue?", "how do magnets work", "Entropy",
        "the water cycle", "what causes rainbows", "Newton's third law", "how does static electricity happen",
        "chemical bonds", "sound waves", "why ice floats on water", "half-life in radioactive decay"),
    *_t("biology_health", "how vaccines work", "the immune system", "DNA replication", "what is a gene",
        "Explain how muscles grow after exercise", "antibiotic resistance", "the circadian rhythm",
        "how do our kidneys filter blood", "evolution by natural selection", "what does insulin do"),
    *_t("technology", "how the internet works", "Blockchain", "what is machine learning",
        "public key encryption", "how GPS finds your location", "What is an API?", "cloud computing",
        "how does a search engine rank pages", "compression algorithms", "what is a database index",
        "how touchscreens detect your finger", "recursion in programming", "the difference between RAM and storage",
        "how do noise-cancelling headphones work"),
    *_t("maths", "prime numbers", "what is a derivative", "probability", "the Pythagorean theorem",
        "exponential growth", "Explain standard deviation", "what are logarithms", "the Monty Hall problem",
        "binary numbers"),
    *_t("economics_finance", "inflation", "compound interest", "supply and demand", "how do credit scores work",
        "What is a stock market index?", "opportunity cost", "how central banks set interest rates",
        "the tragedy of the commons", "diversification in investing"),
    *_t("history_society", "the French Revolution", "why did the Roman Empire fall", "the printing press",
        "the Industrial Revolution", "how democracy began in ancient Athens", "the Cold War",
        "the Silk Road", "the Renaissance", "the Magna Carta", "how the United Nations works"),
    *_t("earth_space", "plate tectonics", "black holes", "how hurricanes form", "the seasons on Earth",
        "What is a light-year?", "the greenhouse effect", "how volcanoes erupt", "the phases of the moon",
        "why do stars twinkle"),
    *_t("arts_culture", "impressionism in painting", "how a symphony orchestra is organised",
        "what makes a haiku", "perspective drawing", "the hero's journey in storytelling",
        "how film editing creates suspense"),
    *_t("everyday", "how a refrigerator keeps food cold", "how microwaves heat food", "why bread rises",
        "how do airplanes stay in the air", "how soap removes dirt", "how a bicycle's gears work",
        "why onions make you cry", "how elevators work"),
    *_t("thinking_learning", "confirmation bias", "the scientific method", "spaced repetition",
        "what is a placebo effect", "critical thinking", "correlation vs causation"),
    Topic("Python", "ambiguous", (("programming", "code", "language", "software"), ("snake", "reptile", "constrictor"))),
    Topic("Mercury", "ambiguous", (("planet", "sun", "orbit", "solar system"), ("metal", "element", "liquid", "thermometer"))),
    Topic("Java", "ambiguous", (("programming", "code", "language", "software"), ("island", "indonesia"), ("coffee",))),
    Topic("what is a bank", "ambiguous", (("money", "deposit", "loan", "account"), ("river", "riverbank", "shore"))),
    Topic("crane", "ambiguous", (("bird", "wings", "feathers"), ("machine", "lift", "construction", "heavy"))),
    Topic("jaguar", "ambiguous", (("cat", "animal", "predator", "rainforest"), ("car", "vehicle", "brand"))),
    Topic("mouse", "ambiguous", (("rodent", "animal", "tail"), ("computer", "cursor", "click", "pointer"))),
    Topic("explain pitch", "ambiguous", (("sound", "frequency", "note", "high", "low"), ("field", "sport", "football", "cricket"), ("sales", "idea", "investor"))),
]

VALIDATION: list[Topic] = [
    *_t("science", "how lenses focus light", "friction", "osmosis"),
    *_t("biology_health", "how the heart pumps blood", "what are enzymes"),
    *_t("technology", "how Wi-Fi works", "what is open-source software", "two-factor authentication"),
    *_t("maths", "fractions", "what is a vector"),
    *_t("economics_finance", "what is a budget deficit", "how insurance works"),
    *_t("history_society", "the invention of the telephone", "the Berlin Wall"),
    *_t("earth_space", "how earthquakes are measured", "comets"),
    *_t("everyday", "how a thermostat works"),
    Topic("bat", "ambiguous", (("animal", "mammal", "wings", "fly", "echolocation"), ("cricket", "baseball", "sport", "hit"))),
    Topic("seal", "ambiguous", (("animal", "marine", "mammal", "ocean"), ("stamp", "wax", "close", "airtight", "official"))),
    Topic("what is a chip", "ambiguous", (("computer", "silicon", "processor", "microchip", "electronic"), ("potato", "food", "snack", "fried"))),
]

TEST: list[Topic] = [
    *_t("science", "how does a telescope work", "states of matter", "what is nuclear fusion"),
    *_t("biology_health", "how do we taste food", "what causes allergies", "the human digestive system"),
    *_t("technology", "how does a QR code store information", "what is a computer virus",
        "how do electric cars work"),
    *_t("maths", "what is an algorithm", "Explain percentages"),
    *_t("economics_finance", "what are taxes for", "how does a mortgage work"),
    *_t("history_society", "the first moon landing", "how the Olympic Games started"),
    *_t("earth_space", "why the ocean is salty", "what is a solar eclipse"),
    *_t("everyday", "how a lock and key work"),
    Topic("Apple", "ambiguous", (("fruit", "tree", "eat", "orchard"), ("company", "iphone", "computer", "technology"))),
    Topic("bass", "ambiguous", (("fish", "lake", "water"), ("music", "sound", "guitar", "low", "instrument"))),
    Topic("what is a cell", "ambiguous", (("biology", "organism", "living", "nucleus"), ("battery", "prison", "phone", "spreadsheet"))),
    Topic("Amazon", "ambiguous", (("river", "rainforest", "south america", "forest"), ("company", "shopping", "online", "retailer"))),
    Topic("spring", "ambiguous", (("season", "flowers", "winter", "summer"), ("coil", "metal", "elastic", "bounce"), ("water", "source", "ground"))),
    Topic("explain a virus", "ambiguous", (("infect", "cell", "disease", "illness", "biolog"), ("computer", "software", "malware", "program"))),
]
