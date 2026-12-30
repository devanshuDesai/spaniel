"""Late questions with known answers, for the search over the picture memory.

The haystack is the long test video (`test_video`, 25 minutes, five cameras of the MEVA data set) and the 12 clips of the hands-on trial that
do not come from it. The times are seconds in the file. They come from the known answers of the trial (`evals.trial.ideas`), and they were complete
before the search ran for the first time.

A true question names an event with the times in which it is clearly visible. The same thing can also be visible at other times that nobody
labeled, so a hit outside the known times needs a look at the picture. A control asks for a thing that is not in the videos.
"""
SOURCES = ("test_video", "highway", "cooking", "street", "ball", "mixer", "biscuits", "burrow", "liar", "dots", "exercise", "thumbs", "countdown")

# (the phrase for the index, the question for the decision model, [(source, from, to), ...])
TRUE = [
    ("a white pickup truck on a road", "Is there a white pickup truck on the road?", [("test_video", 1299.4, 1303.8)]),
    ("persons with yellow vests on a truck", "Are there persons with yellow vests?", [("test_video", 1299.7, 1303.2)]),
    ("a dark red car on a road", "Is there a dark red car on the road behind the grass?", [("test_video", 1295.0, 1297.6)]),
    ("a black car on a road", "Is there a black car on the road behind the grass?", [("test_video", 1244.2, 1247.2)]),
    ("a person on the stairs", "Is there a person on the stairs?", [("test_video", 574.0, 583.0)]),
    ("a person with a bright blue hood", "Does a person wear a bright blue hood?", [("test_video", 757.0, 790.0)]),
    ("a man in a dark red jacket in a waiting room", "Is there a man in a dark red jacket?", [("test_video", 252.6, 258.4)]),
    ("a person in black clothes next to a bench outside", "Does a person in black clothes walk near a bench outside?", [("test_video", 1183.4, 1187.0)]),
    ("a motorcycle", "Is there a motorcycle?", [("highway", 38.5, 43.3)]),
    ("a bright blue car", "Is there a bright blue car on a highway?", [("highway", 21.0, 27.4)]),
    ("a metal ring cuts dough", "Does a metal ring cut dough?", [("cooking", 78.3, 88.3)]),
    ("a pineapple", "Is there a pineapple?", [("cooking", 0.0, 4.3), ("cooking", 46.3, 52.3), ("cooking", 58.3, 77.3), ("cooking", 89.3, 93.3), ("biscuits", 11.0, 28.0)]),
    ("a shop with a closed sign", "Does a sign on a shop say CLOSED?", [("street", 14.0, 30.0)]),
    ("a street at night", "Does the picture show a street at night?", [("street", 26.0, 40.0)]),
    ("a red ball", "Is there a red ball?", [("ball", 0.0, 33.4)]),
    ("a food processor", "Is there a food processor?", [("mixer", 33.2, 35.8), ("mixer", 43.4, 50.5)]),
    ("flour in a glass bowl", "Is there flour in a glass bowl?", [("mixer", 7.0, 18.5), ("mixer", 55.6, 60.0)]),
    ("a man points with his finger", "Does a man point with his finger?", [("biscuits", 16.4, 18.8)]),
    ("a dark hole under a tree", "Is there a dark hole under a tree?", [("burrow", 0.0, 9.8)]),
    ("a white sign next to a road", "Does a large white sign say that there are no cars?", [("liar", 5.1, 11.9)]),
    ("nine red circles", "Are there exactly nine red circles?", [("dots", 24.0, 28.0)]),
    ("a person with a black belt lies on the floor", "Does a person with a belt lie on the back?", [("exercise", 0.0, 1.5)]),
    ("a person with two thumbs up", "Does a person hold two thumbs up?", [("thumbs", 3.9, 7.4)]),
    ("a blue balloon", "Is there a blue balloon?", [("countdown", 0.1, 6.0)]),
    ("a fire in a fireplace", "Is there a fire in a fireplace?", [("countdown", 0.0, 6.0)]),
]

FALSE = [
    ("a dog", "Is there a dog?"), ("a cat", "Is there a cat?"), ("a horse", "Is there a horse?"), ("a bicycle", "Does a person ride a bicycle?"),
    ("snow on the ground", "Is there snow on the ground?"), ("a cake with candles", "Is there a cake with candles?"), ("an airplane", "Is there an airplane?"),
    ("a swimming pool", "Is there a swimming pool?"), ("a boat on water", "Is there a boat on water?"), ("a train", "Is there a train?"),
    ("a police car", "Is there a police car?"), ("a person with an umbrella", "Does a person hold an umbrella?"), ("a wheelchair", "Is there a wheelchair?"),
    ("an elephant", "Is there an elephant?"), ("a child on a swing", "Is there a child on a swing?"), ("a helicopter", "Is there a helicopter?"),
    ("a yellow school bus", "Is there a yellow school bus?"), ("a person on a ladder", "Is there a person on a ladder?"),
    ("a burning car", "Is there a car that burns?"), ("a person with a guitar", "Does a person play a guitar?"),
    ("a pink car", "Is there a pink car?"), ("a person in a wedding dress", "Is there a person in a wedding dress?"),
    ("a soccer game", "Does the picture show a soccer game?"), ("a truck with a ladder", "Is there a fire truck?"), ("a mountain with snow", "Is there a mountain with snow?"),
]
