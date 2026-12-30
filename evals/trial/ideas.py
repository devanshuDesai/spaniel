"""The sample ideas of the hands-on trial: a clip, the questions, and the known answers.

The author set each known answer from the frames. It is a list of (from, to, value) in seconds of the clip, and `to` is not in the
range. A time with no range has no known answer, for example when an object is only a few pixels large. A value that is a tuple
accepts each of its members. None means "cannot tell".

`rows` are questions on each frame. `window` are questions on the last 1.8 seconds (4 frames), one time each second. `motion` are questions
on the direction of the objects of the phrase `find`. The boxes of the tracker answer them, and no model. `memory` are
questions on the stored intervals after the clip. No model runs for them. `there` is the number of objects of the phrase `find` in the
picture, for the clips in which it is certain.
"""
from vqcore.objects import DIRECTIONS
from vqengine.questions import LETTERS, choice, count_digits, yes_no


def at(start, *spans):
    """Known answers with the times of the source video."""
    return [(round(a - start, 2), round(b - start, 2), v) for a, b, v in spans]


def motion(text):
    """A question on the direction of the objects of the phrase. `vqcore.objects.motion` gives the answer."""
    return choice(text, list(DIRECTIONS))


def always(seconds, value):
    return [(0, seconds, value)]


TALK, BOWL, PRESS, CUT, PAN = "a man talks", "food in a glass bowl", "hands press dough", "a metal ring cuts dough", "dough in a black pan"
COOK = 99.2
TALKS = [(99.2, 103.5), (145.5, 151.5), (157.5, 176.5), (188.5, 192.5)]
WORK = [(104.5, 117.5), (126.5, 143), (152.5, 156.5), (177.5, 187.5), (197.5, 212.2)]
LOT = 1270.0
DOTS = [3, 0, 5, 1, 7, 2, 9, 4, 6, 8]
DOT_S = 4.0

IDEAS = {
    "countdown": {
        "title": "Read a countdown", "seconds": 6.0, "detect": ["toy car", "balloon", "child"], "find": "toy car", "heat": ["a blue balloon"],
        "there": always(6, 1),
        "rows": {
            "digit": (choice("Which digit is in the small white circle near the lower right corner?", ["5", "4", "3", "2", "1", "there is no circle"]),
                      [(0, 1.1, "there is no circle"), (1.1, 1.9, "5"), (1.9, 2.9, "4"), (2.9, 3.9, "3"), (3.9, 4.9, "2"), (4.9, 5.7, "1")]),
            "balloon": (choice("What is the color of the balloon?", ["red", "blue", "green", "yellow", "there is no balloon"]), [(0.1, 6, "blue")]),
            "fire": (yes_no("Is there a fire in the fireplace?"), always(6, True)),
            "television": (yes_no("Does the television show a picture?"), [(0.1, 6, False)]),
            "toy": (choice("What is the color of the toy car on the floor?", ["red", "blue", "green", "there is no toy car"]), always(6, "green"))}},
    "thumbs": {
        "title": "Count thumbs", "seconds": 7.4, "detect": ["hand", "person"], "find": "hand with the thumb up", "heat": ["a hand with the thumb up"],
        "there": [(0, 0.7, 0), (1.2, 3.1, 1), (3.9, 7.4, 2)],
        "rows": {
            "thumbs": (choice("How many thumbs point up?", ["0", "1", "2"]), [(0, 0.7, "0"), (1.0, 3.1, "1"), (3.9, 7.4, "2")]),
            "smile": (yes_no("Does the person smile?"), [(0, 0.7, False), (1.4, 6.2, True)]),
            "dress": (choice("What is the main color of the dress?", ["red", "black", "white", "blue"]), always(7.4, "white")),
            "glasses": (yes_no("Does the person wear glasses?"), always(7.4, False))}},
    "exercise": {
        "title": "Follow an exercise", "seconds": 19.6, "detect": ["person"], "find": "person", "heat": ["a black belt"],
        "there": always(19.6, 1),
        "rows": {
            "posture": (choice("What is the posture of the person?", ["lies on the back", "sits on the floor", "is on hands and knees", "stands"]),
                        [(0, 1.5, "lies on the back"), (4, 6.3, "sits on the floor"), (6.9, 8.7, "is on hands and knees"), (12.2, 19.6, "stands")]),
            "belt": (choice("What is the color of the belt?", ["white", "yellow", "black", "the belt is not visible"]), [(0, 8, "black"), (12.2, 19.6, "black")]),
            "color": (yes_no("Is this video in color?"), always(19.6, False)),
            "two": (yes_no("Are there two or more persons?"), always(19.6, False)),
            "shoes": (yes_no("Does the person wear shoes?"), [(0, 8, False)])},
        "window": {
            "change": (choice("What does the person do in this video?", ["stands up from the floor", "lies down on the floor", "keeps the same posture"]),
                       [(11.4, 12.5, "stands up from the floor"), (15, 19.6, "keeps the same posture")])},
        "memory": [("When does the person stand for the first time?", "first", "posture", "stands", (10.8, 13.4))]},
    "cooking": {
        "title": "Follow the steps of a recipe", "seconds": 113.0, "detect": ["pan", "bowl", "pineapple"], "find": "black pan", "heat": ["a pineapple"],
        "there": at(COOK, (99.2, 196, 0), (198, 212.2, 1)),
        "rows": {
            "step": (choice("What does the video show now?", [TALK, BOWL, PRESS, CUT, PAN, "something else"]),
                     at(COOK, (99.2, 103.5, TALK), (104.5, 117.5, BOWL), (126.5, 143, PRESS), (145.5, 151.5, TALK), (152.5, 156.5, PRESS), (157.5, 176.5, TALK),
                        (177.5, 187.5, CUT), (188.5, 192.5, TALK), (197.5, 212.2, PAN))),
            "pineapple": (yes_no("Is there a pineapple in the picture?"),
                          at(COOK, *sorted([(a, b, True) for a, b in TALKS] + [(a, b, False) for a, b in WORK]))),
            "knife": (yes_no("Is there a knife in the picture?"), at(COOK, *sorted((a, b, False) for a, b in TALKS + WORK))),
            "pieces": (count_digits("How many pieces of dough are in the black pan?"),
                       at(COOK, *[(a, b, 0) for a, b in TALKS], (198, 201.5, 1), (203.5, 205.5, 2), (208, 212.2, 3)))},
        "window": {
            "action": (choice("What happens in this video?", ["a brush puts butter on dough", "a hand puts dough into a pan", "a man only talks", "something else"]),
                       at(COOK, (147.5, 151.5, "a man only talks"), (159.5, 176.5, "a man only talks"), (206.6, 207.8, "a hand puts dough into a pan"),
                          (210, 212.2, "a brush puts butter on dough")))},
        "memory": [("How many times does the man talk to the camera?", "count_events", "step", TALK, (4, 4)),
                   ("When does the ring cut the dough for the first time?", "first", "step", CUT, (176.7 - COOK, 179.5 - COOK)),
                   ("How many seconds is the pineapple in the picture?", "total_time", "pineapple", True, (32, 41)),
                   ("Do hands press the dough before the ring cuts it?", "order", ("step", PRESS), ("step", CUT), (True, True))]},
    "highway": {
        "title": "Find a motorcycle in traffic", "seconds": 59.6, "detect": ["car", "motorcycle", "van"], "find": "motorcycle", "heat": ["a motorcycle"],
        "there": [(0, 34, 0), (38.5, 43.3, 1), (44.5, 59.6, 0)],
        "rows": {
            "motorcycle": (yes_no("Is there a motorcycle?"), [(0, 34, False), (38.5, 43.3, True), (44.5, 59.6, False)]),
            "red": (yes_no("Is there a bright red car?"), [(0, 4.3, True), (5.5, 10, False), (25, 36.6, True), (45, 59.6, False)]),
            "blue": (yes_no("Is there a bright blue car?"), [(0, 14, False), (21, 27.4, True), (29, 34, False), (45, 59.6, False)]),
            "van": (yes_no("Is there a van?"), [])},          # no known answer: a white shape in the background can be a motorhome
        "window": {
            "direction": (choice("Do the cars drive toward the camera or away from the camera?", ["toward the camera", "away from the camera", "the cars do not move"]),
                          always(59.6, "toward the camera"))},
        "memory": [("When does the motorcycle come into view?", "first", "motorcycle", True, (35, 40)),
                   ("How many seconds is the motorcycle in view?", "total_time", "motorcycle", True, (3.5, 9)),
                   ("Does the blue car come before the motorcycle?", "order", ("blue", True), ("motorcycle", True), (True, True))]},
    "parking": {
        "title": "Watch a parking lot", "seconds": 48.0, "detect": ["car", "truck", "person"], "find": "white pickup truck", "heat": ["a white pickup truck"],
        "there": at(LOT, (1270, 1298, 0), (1299.4, 1303.8, 1), (1305.5, 1318, 0)),
        "rows": {
            "road": (choice("Which vehicle is on the road behind the grass now?", ["a white car", "a dark red car", "a white pickup truck", "no vehicle"]),
                     at(LOT, (1270, 1289.3, "no vehicle"), (1290.2, 1293.2, "a white car"), (1295, 1297.6, "a dark red car"), (1299.4, 1303.8, "a white pickup truck"),
                        (1305.5, 1318, "no vehicle"))),
            "vests": (yes_no("Are there persons with yellow vests?"), at(LOT, (1270, 1298, False), (1299.7, 1303.2, True), (1305.5, 1318, False))),
            "nearest": (choice("What is the color of the vehicle that is nearest to the camera?", ["white", "dark blue", "red", "there is no vehicle"]), always(48, "dark blue")),
            "snow": (yes_no("Is there snow on the ground?"), always(48, False))},
        "window": {
            "direction": (choice("In which direction does the vehicle on the road drive?", ["to the left", "to the right", "no vehicle drives on the road"]),
                          at(LOT, (1272, 1289, "no vehicle drives on the road"), (1291.4, 1293.2, "to the left"), (1296.2, 1297.6, "to the left"),
                             (1300.8, 1303.8, "to the left"), (1307.5, 1318, "no vehicle drives on the road")))},
        "motion": {"truck": (motion("In which direction does the white pickup truck drive?"), at(LOT, (1300.8, 1303.8, "to the left")))},
        "memory": [("When does the white pickup truck come into view?", "first", "road", "a white pickup truck", (28.5, 31)),
                   ("Does the dark red car come before the truck?", "order", ("road", "a dark red car"), ("road", "a white pickup truck"), (True, True)),
                   ("How many seconds are the persons with vests in view?", "total_time", "vests", True, (2.5, 6.5))]},
    "burrow": {
        "title": "Say no when nothing is there", "seconds": 9.8, "detect": ["hole", "tree", "stone"], "find": "dark hole", "heat": ["a dark hole"],
        "there": always(9.8, 1),
        "rows": {
            "animal": (yes_no("Is there an animal in the picture?"), always(9.8, False)),
            "kind": (choice("What kind of picture is this?", ["a photo of a real place", "a computer animation"]), always(9.8, "a computer animation")),
            "under": (choice("What is under the tree?", ["a house", "a dark hole", "a lake", "a car"]), always(9.8, "a dark hole")),
            "rain": (yes_no("Does it rain?"), always(9.8, False))}},
    "liar": {
        "title": "A sign that lies, then a dead camera", "seconds": 16.0, "detect": ["car", "sign"], "find": "car", "heat": ["a car"],
        "rows": {
            "car": (yes_no("Is there a car on the road?"), [(0, 12, True), (12.2, 16, None)]),
            "sign": (choice("What does the large white sign say?", ["there are no cars", "welcome", "speed limit 50", "there is no large white sign"]),
                     [(0, 4.9, "there is no large white sign"), (5.1, 11.9, "there are no cars"), (12.2, 16, "there is no large white sign")]),
            "view": (choice("What does the camera show?", ["a road", "a room", "a black picture"]), [(0, 11.9, "a road"), (12.2, 16, "a black picture")])}},
    "dots": {
        "title": "Count to nine", "seconds": DOT_S * len(DOTS), "detect": ["red circle"], "find": "red circle", "heat": ["a red circle"],
        "rows": {
            "count": (count_digits("How many red circles are there?"), [(i * DOT_S, (i + 1) * DOT_S, n) for i, n in enumerate(DOTS)]),
            "more": (yes_no("Are there more than four red circles?"), [(i * DOT_S, (i + 1) * DOT_S, n > 4) for i, n in enumerate(DOTS)])}},
    "street": {
        "title": "A small street with a clock of events", "seconds": 48.0, "detect": ["traffic light", "person", "shop"], "find": "traffic light", "heat": ["a traffic light"],
        "there": always(48, 1),
        "rows": {
            "light": (choice("Which lamp of the traffic light is on?", ["red", "yellow", "green"]),
                      [(0, 10, "red"), (10, 20, "green"), (20, 24, "yellow"), (24, 36, "red"), (36, 48, "green")]),
            "drive": (yes_no("May a car drive now?"), [(0, 10, False), (10, 20, True), (24, 36, False), (36, 48, True)]),
            "closed": (yes_no("Does the sign on the shop say CLOSED?"), [(0, 14, False), (14, 30, True), (30, 48, False)]),
            "night": (yes_no("Is it night?"), [(0, 26, False), (26, 40, True), (40, 48, False)]),
            "persons": (count_digits("How many persons are in the street?"), [(0, 6, 0), (6, 18, 2), (18, 32, 3), (32, 48, 1)])},
        "memory": [("How many times does the light change to green?", "count_events", "light", "green", (2, 2)),
                   ("How many seconds is the shop closed?", "total_time", "closed", True, (14.5, 17.5)),
                   ("Is the shop closed during a part of the night?", "during", "closed", "night", (True, True)),
                   ("When does the night start?", "first", "night", True, (26, 27.5))]},
    "ball": {
        "title": "Follow a ball behind a wall", "seconds": 42.0, "detect": ["ball", "wall"], "find": "red ball", "heat": ["a red ball"],
        "there": [(0, 33.2, 1), (34.8, 42, 0)],
        "rows": {
            "visible": (yes_no("Is a red ball visible?"), [(0, 33.4, True), (34.8, 42, False)]),
            "wall": (yes_no("Is there a brown wall?"), always(42, True))},
        "window": {
            "motion": (choice("In which direction does the red ball move in this video?", ["to the right", "to the left", "up", "down", "it does not move"]),
                       [(2, 6, "to the right"), (8, 12, "to the left"), (14, 18, "it does not move"), (20, 22, "down"), (24, 28, "up"), (30, 33, "to the right")]),
            "where": (choice("Where is the red ball at the end of this video?", ["in front of the wall or beside it", "behind the brown wall"]),
                      [(2, 33, "in front of the wall or beside it"), (34.8, 42, "behind the brown wall")])},
        "motion": {"path": (motion("In which direction does the red ball move?"),
                            [(2, 6, "to the right"), (8, 12, "to the left"), (14, 18, "it does not move"), (20, 22, "down"), (24, 28, "up"), (30, 33, "to the right")])},
        "memory": [("When does the ball go out of view?", "first", "visible", False, (33.8, 36))]},
}

# The second set. The clips, the questions, and the known answers were complete before a model saw them, and after the rules of
# `vqcore.objects` and the yes/no vote were fixed on the first set. So this set shows if the rules also work on other video.
IDEAS.update({
    "stairs": {
        "title": "Two persons go down the stairs", "seconds": 45.0, "detect": ["person", "stairs", "fence"], "find": "person", "heat": ["a person"],
        "there": at(555, (555, 572, 0), (576.3, 583, 2), (595.5, 600, 0)),
        "rows": {
            "person": (yes_no("Is there a person on the stairs?"), at(555, (555, 572, False), (574, 583, True), (595.5, 600, False))),
            "count": (count_digits("How many persons are on the stairs?"), at(555, (555, 572, 0), (576.3, 583, 2), (595.5, 600, 0))),
            "rail": (choice("What is the color of the handrail in the middle of the stairs?", ["blue", "red", "green", "there is no handrail"]), always(45, "red")),
            "dog": (yes_no("Is there a dog?"), always(45, False))},
        "motion": {"way": (motion("In which direction do the persons move in the picture?"), at(555, (576.5, 579.5, "up")))},
        "memory": [("When does the first person come?", "first", "person", True, (17.5, 20))]},
    "arrival": {
        "title": "A van arrives", "seconds": 34.0, "detect": ["car", "van", "person"], "find": "dark blue van", "heat": ["a dark blue van"],
        "rows": {
            "front": (yes_no("Is there a vehicle on the gray ground in front of the grass?"), at(1228, (1228, 1239.4, False), (1242.5, 1262, True))),
            "road": (choice("Which vehicle is on the road behind the grass now?", ["a white car", "a dark red car", "a black car", "no vehicle"]),
                     at(1228, (1228, 1243, "no vehicle"), (1244.2, 1247.2, "a black car"), (1248.6, 1262, "no vehicle"))),
            "nearest": (choice("What is the color of the van that is nearest to the camera?", ["white", "dark blue", "red", "yellow"]), at(1228, (1244, 1262, "dark blue"))),
            "rain": (yes_no("Does it rain?"), always(34, False))},
        "motion": {"van": (motion("In which direction does the dark blue van drive?"), at(1228, (1246, 1252, "to the left")))},
        "memory": [("When does the van come?", "first", "front", True, (11.5, 15.5)),
                   ("When does the black car pass on the road?", "first", "road", "a black car", (15.2, 17.6))]},
    "door": {
        "title": "A person leaves the building", "seconds": 50.0, "detect": ["person", "car", "bench"], "find": "person in a red jacket", "heat": ["a person in a red jacket"],
        "there": at(1150, (1150, 1155, 0), (1158, 1181, 1), (1185, 1189.5, 0), (1191.5, 1200, 1)),
        "rows": {
            "black": (yes_no("Does a person in black clothes walk near the bench on the left?"), at(1150, (1150, 1180, False), (1183.4, 1187, True), (1190, 1200, False))),
            "red": (yes_no("Is there a person in a red jacket?"), at(1150, (1150, 1155, False), (1160, 1181, True), (1185, 1189.5, False), (1192, 1200, True))),
            "open": (yes_no("Is a door of the building open?"), at(1150, (1150, 1179.4, False), (1184, 1200, False))),
            "snow": (yes_no("Is there snow on the ground?"), always(50, False))},
        "motion": {"walk": (motion("In which direction does the person in the red jacket walk?"), at(1150, (1197, 1199.8, ("to the left", "down"))))},
        "memory": [("When does the person in black clothes come out?", "first", "black", True, (30.8, 34.8))]},
    "coffee": {
        "title": "Find one person in a crowd", "seconds": 54.0, "detect": ["person", "table", "chair"], "find": "person with a blue hood", "heat": ["a green tray"],
        "there": at(736, (736, 745, 0), (758, 790, 1)),
        "rows": {
            "hood": (yes_no("Does a person wear a bright blue hood?"), at(736, (736, 745, False), (757, 790, True))),
            "tray": (choice("What is the color of the tray on the table on the left?", ["red", "green", "blue", "there is no tray"]), always(54, "green")),
            "place": (choice("What kind of place is this?", ["a kitchen at home", "a lobby with tables", "a parking lot", "a classroom"]), always(54, "a lobby with tables")),
            "many": (yes_no("Are there more than three persons?"), always(54, True)),
            "dog": (yes_no("Is there a dog?"), always(54, False))},
        "memory": [("When does the person with the blue hood come?", "first", "hood", True, (12, 23))]},
    "mixer": {
        "title": "Mix the dough", "seconds": 60.0, "detect": ["bowl", "man", "machine"], "find": "glass bowl", "heat": ["a glass bowl"],
        "there": at(28, (28, 34, 0), (35, 46.5, 1), (47.5, 60, 0), (64.6, 70.6, 0), (83.6, 88, 1)),
        "rows": {
            "step": (choice("What does the video show now?", ["a man talks", "flour in a glass bowl", "a food processor", "something else"]),
                     at(28, (28, 34, "a man talks"), (35, 46.5, "flour in a glass bowl"), (47.5, 60, "a man talks"), (61.2, 63.8, "a food processor"),
                        (64.6, 70.6, "a man talks"), (71.4, 78.5, "a food processor"), (83.6, 88, "flour in a glass bowl"))),
            "shirt": (choice("What is the color of the shirt of the man?", ["black", "white", "red", "there is no man"]),
                      at(28, (28, 34, "black"), (35, 46.5, "there is no man"), (47.5, 60, "black"), (61.2, 63.8, "there is no man"), (64.6, 70.6, "black"))),
            "cake": (yes_no("Is there a cake with candles?"), always(60, False))},
        "memory": [("How many times does the man talk?", "count_events", "step", "a man talks", (3, 3)),
                   ("How many seconds does the video show the glass bowl?", "total_time", "step", "flour in a glass bowl", (15, 20.5))]},
    "waiting": {
        "title": "A man walks through a waiting room", "seconds": 32.0, "detect": ["person", "bench", "television"], "find": "man in a dark red jacket", "heat": ["a man in a dark red jacket"],
        "there": at(250, (252.6, 258.4, 1), (264.5, 282, 0)),
        "rows": {
            "red": (yes_no("Is there a man in a dark red jacket?"), at(250, (252.6, 258.4, True), (264.5, 282, False))),
            "bench": (choice("What is the color of the small bench at the back wall?", ["blue", "pink", "yellow", "green"]), always(32, "pink")),
            "place": (choice("What kind of place is this?", ["a waiting room", "a kitchen", "a swimming pool", "a street"]), always(32, "a waiting room")),
            "fire": (yes_no("Is there a fire?"), always(32, False))},
        "motion": {"walk": (motion("In which direction does the man in the dark red jacket walk?"), at(250, (254.5, 258, "to the right")))},
        "memory": [("When does the man in the red jacket come?", "first", "red", True, (0.8, 3.8))]},
})

# The third set. The second set showed a wrong track that never ended, and the rules for the start and the end of a track came from it
# (`vqcore.objects.Tracks`). The questions and the known answers of this set were complete before a model saw these clips.
IDEAS.update({
    "visit": {
        "title": "Two persons and two cars", "seconds": 50.0, "detect": ["person", "car", "van"], "find": "person in a red jacket", "heat": ["a person in a red jacket"],
        "there": at(1422, (1422, 1438.5, 0), (1442, 1455, 1), (1457, 1472, 0)),
        "rows": {
            "red": (yes_no("Is there a person in a red jacket?"), at(1422, (1422, 1438.5, False), (1442, 1455, True), (1457, 1472, False))),
            "black": (yes_no("Is there a man in a black jacket on the gray ground?"), at(1422, (1422, 1434, False), (1448, 1466, True), (1470, 1472, False))),
            "road": (yes_no("Does a car drive on the road behind the grass?"),
                     at(1422, (1422, 1426.3, False), (1427.2, 1430, True), (1431.8, 1453.6, False), (1455, 1459.8, True), (1462, 1472, False))),
            "bus": (yes_no("Is there a bus?"), always(50, False))},
        "motion": {"walk": (motion("In which direction does the person in the red jacket walk?"), at(1422, (1450, 1454, ("to the right", "down"))))},
        "memory": [("When does the person in the red jacket come?", "first", "red", True, (17, 20.5)),
                   ("How many times does a car pass on the road?", "count_events", "road", True, (2, 2)),
                   ("How many seconds is the person in the red jacket in view?", "total_time", "red", True, (13.5, 17.5))]},
    "biscuits": {
        "title": "Biscuits, and a man who points", "seconds": 28.0, "detect": ["man", "pineapple", "biscuit"], "find": "pineapple", "heat": ["a pineapple"],
        "there": ((0, 10.3, 0), (11.5, 28, 1)),
        "rows": {
            "what": (choice("What does the video show now?", ["biscuits in a pan", "a man in a kitchen", "a cake", "a street"]),
                     ((0, 10.3, "biscuits in a pan"), (11, 28, "a man in a kitchen"))),
            "finger": (yes_no("Does the man point with his finger?"), ((16.4, 18.8, True), (20.5, 28, False))),
            "pineapple": (yes_no("Is there a pineapple?"), ((0, 10.3, False), (11, 28, True))),
            "dog": (yes_no("Is there a dog?"), always(28, False))},
        "motion": {"still": (motion("In which direction does the pineapple move?"), ((15, 28, "it does not move"),))},
        "memory": [("When does the pineapple come into view?", "first", "pineapple", True, (10.3, 12.3))]},
    "room": {
        "title": "A person who sits while others walk", "seconds": 24.0, "detect": ["person", "bench", "television"], "find": "person in a gray sweater", "heat": ["a person in a gray sweater"],
        "there": always(24, 1),
        "rows": {
            "sweater": (yes_no("Is there a person in a gray sweater?"), always(24, True)),
            "pink": (yes_no("Is there a pink bench?"), always(24, True)),
            "many": (yes_no("Are there more than three persons?"), always(24, True)),
            "snow": (yes_no("Is there snow on the ground?"), always(24, False))},
        "motion": {"still": (motion("In which direction does the person in the gray sweater move?"), ((5, 24, "it does not move"),))},
        "memory": [("How many seconds is the person in the gray sweater in view?", "total_time", "sweater", True, (22, 24.2))]},
})
SETS = {"first set": None, "second set": ("stairs", "arrival", "door", "coffee", "mixer", "waiting"), "third set": ("visit", "biscuits", "room")}
SETS["first set"] = tuple(n for n in IDEAS if n not in SETS["second set"] + SETS["third set"])


__all__ = ["IDEAS", "SETS", "LETTERS", "DOTS", "DOT_S"]
