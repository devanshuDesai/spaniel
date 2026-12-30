"""Questions with a short text as the answer, on pictures of the two picture memories of `evals.search.check_search`.

The facts come from the known events of `evals.search.questions` and `evals.search.questions_new`, which were complete before a model made a text. The author wrote the questions and the
accepted words before the first run of this test, and nobody else checked them.

An entry: (source, second in the file, question, accepted answers). An accepted answer is a string of words that must all be in the text. A word also matches as the start
of a longer word ("penguin" and "penguins").
"""
TEXTS = [
    ("c01", 10, "Which device does the person use?", ["laptop", "computer", "notebook"]),
    ("c02", 16, "Which animals are visible?", ["penguin"]),
    ("c08", 10, "What does the text on the paper say?", ["help wanted"]),
    ("c09", 4, "What does the person carry on the back?", ["backpack", "rucksack", "bag"]),
    ("c10", 12, "Which natural feature is visible?", ["waterfall"]),
    ("c14", 4, "What is the path made of?", ["wood"]),
    ("c19", 8, "What is on the board behind the persons?", ["note", "post it", "paper"]),
    ("c21", 14, "Which structure is on the river?", ["dam"]),
    ("c25", 6, "What does the person hold?", ["book"]),
    ("c26", 6, "What does the woman wear?", ["denim", "jean", "jacket"]),
    ("c27", 8, "Which animals are visible?", ["bird", "gull", "pigeon"]),
    ("c31", 12, "Which instrument does the person use?", ["microscope"]),
    ("c31", 12, "Which color are the gloves of the person?", ["purple", "violet", "blue"]),
    ("c33", 6, "Which color is the flower?", ["yellow"]),
    ("c34", 6, "Which animal is visible?", ["turtle"]),
    ("c35", 2, "What does the person wear on the head?", ["virtual", "vr", "headset"]),
    ("c37", 10, "Which kind of animal is on the tree?", ["woodpecker", "bird"]),
    ("c39", 2, "What does the person do?", ["surf"]),
    ("c40", 30, "Which animals are visible?", ["dolphin"]),
    ("c43", 4, "Which animals are in the box?", ["crab"]),
    ("c44", 6, "Which kind of building is visible?", ["lighthouse"]),
    ("c45", 6, "Which insect is on the flower?", ["butterfly"]),
    ("c47", 6, "What does the person hold?", ["fishing", "rod"]),
    ("c07", 2, "Which vehicles are in the harbor?", ["ship", "boat", "cruise", "ferr"]),
    ("busstop", 56, "What does the person next to the bus hold?", ["camera"]),
    ("busstop", 72, "Which color is the car behind the bus stop?", ["silver", "gray", "grey"]),
    ("busstop", 58, "Which color is the bag of the person?", ["red"]),
    ("square1", 100, "Which color is the coat of the person who walks?", ["purple", "violet"]),
    ("square2", 100, "Which color is the hat of the person at the plant bed?", ["white"]),
    ("test_video", 1302, "Which kind of vehicle is on the road?", ["truck", "pickup"]),
    ("test_video", 1302, "Which color is the truck?", ["white"]),
    ("test_video", 578, "Where is the person?", ["stair", "step"]),
    ("test_video", 770, "Which color is the hood of the person?", ["blue"]),
    ("highway", 40, "Which vehicle has two wheels?", ["motorcycle", "motorbike"]),
    ("cooking", 84, "What does the person cut?", ["dough", "pastry"]),
    ("cooking", 64, "Which fruit is visible?", ["pineapple"]),
    ("street", 20, "What does the sign on the shop say?", ["closed"]),
    ("ball", 16, "What does the picture show?", ["ball", "circle", "sphere"]),
    ("mixer", 12, "What is in the glass bowl?", ["flour"]),
    ("mixer", 46, "Which kitchen machine is visible?", ["food processor", "processor", "blender"]),
    ("dots", 26, "Which color are the circles?", ["red"]),
    ("thumbs", 6, "Which sign does the person make with the hands?", ["thumb"]),
    ("countdown", 2, "Which color is the balloon?", ["blue"]),
    ("countdown", 2, "What burns?", ["fire", "wood", "log"]),
]

# The second part of late questions of `evals.search.questions_new` in the live run: the question, and the accepted answers. The text is about each event, so the text of a wrong
# event counts as wrong too.
THEN = {
    "Does the text on a paper say HELP WANTED?": ("What does the text on the paper say?", ["help wanted"]),
    "Does a person read a book next to a fire?": ("What does the person hold?", ["book"]),
    "Do birds sit on a pier or a wall next to the sea?": ("Which animals are visible?", ["bird", "gull", "seagull", "pigeon"]),
    "Does a person with purple gloves use a microscope?": ("Which color are the gloves of the person?", ["purple", "violet", "blue"]),
    "Is there a single large yellow flower with a dark background?": ("Which color is the flower?", ["yellow"]),
    "Are there yellow crabs in a box?": ("Which animals are in the box?", ["crab"]),
    "Does a person hold a fishing rod?": ("What does the person hold?", ["fishing", "rod"]),
    "Does a person carry a red bag next to a bus?": ("Which color is the bag of the person?", ["red"]),
}


def accepted(text, answers):
    words = "".join(x if x.isalnum() else " " for x in (text or "").lower()).split()
    return any(all(any(w.startswith(x) for w in words) for x in a.split()) for a in answers)
