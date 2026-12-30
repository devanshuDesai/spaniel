"""A second set of late questions, for a test of rules that we selected with the first set (`evals.search.questions`).

No video of this set is in the first set. `get_new_videos.sh` gets them:
  - 48 clips from the data set `minh132/pexels-videos`, selected at random (seed 27) from the files of 2 to 22 MB on the first list page.
  - `square1`, `square2`, and `busstop`: two fixed cameras of MEVA (CC BY 4.0), 5 minutes for each file.

The questions, the times, and the controls were complete before a model answered one of them. The author looked at one picture each 10
seconds, and at one each 2 seconds of the busy parts. Nobody else checked them. The times are seconds in the file.
Some questions join an object with a place or with another object, because the first set showed that these are difficult.
"""
SOURCES = ("square1", "busstop", *(f"c{i:02d}" for i in range(1, 25)), "square2", *(f"c{i:02d}" for i in range(25, 49)))

# (the phrase for the index, the question for the decision model, [(source, from, to), ...])
TRUE = [
    ("a person types on a laptop", "Does a person type on a laptop?", [("c01", 0, 20.1)]),
    ("penguins", "Are there penguins?", [("c02", 0, 30.6)]),
    ("the paper of a typewriter says HELP WANTED", "Does the text on a paper say HELP WANTED?", [("c08", 7.0, 12.9)]),
    ("a person with a backpack at the edge of the water", "Does a person with a backpack walk next to water?", [("c09", 0, 6.4)]),
    ("a waterfall", "Is there a waterfall?", [("c10", 0, 22.0), ("c13", 0, 15.4)]),
    ("a path of wood through grass", "Is there a wooden path through grass?", [("c14", 0, 9.6)]),
    ("a board with sticky notes behind persons at a table", "Do persons sit at a table in front of a board with sticky notes?", [("c19", 0, 18.8)]),
    ("a dam on a river", "Is there a dam?", [("c21", 0, 29.2)]),
    ("a person reads a book next to a fire", "Does a person read a book next to a fire?", [("c25", 0, 12.8)]),
    ("a woman in a denim jacket walks between hedges", "Does a woman in a denim jacket walk between hedges?", [("c26", 0, 11.5)]),
    ("birds on a pier at the sea", "Do birds sit on a pier or a wall next to the sea?", [("c27", 0, 17.7)]),
    ("a scientist looks into a microscope", "Does a person with purple gloves use a microscope?", [("c31", 0, 24.2)]),
    ("a large yellow flower", "Is there a single large yellow flower with a dark background?", [("c33", 0, 10.4)]),
    ("a sea turtle", "Is there a turtle?", [("c34", 0, 10.5)]),
    ("a person with a virtual reality headset", "Does a person wear a virtual reality headset?", [("c35", 0, 6.0)]),
    ("a woodpecker on a tree", "Is there a woodpecker on a tree?", [("c37", 0, 21.6)]),
    ("a surfer on a wave", "Does a person stand on a surfboard on a wave?", [("c39", 0, 3.8)]),
    ("dolphins under water", "Are there dolphins under water?", [("c40", 0, 58.1)]),
    ("a person hugs an old woman at a table in a garden", "Does a person hug an old woman at a table outside?", [("c41", 0, 8.5)]),
    ("crabs in a box", "Are there yellow crabs in a box?", [("c43", 0, 8.1)]),
    ("a lighthouse", "Is there a lighthouse?", [("c44", 0, 11.5)]),
    ("a butterfly on a flower", "Is there a butterfly on a flower?", [("c45", 0, 10.4)]),
    ("a fishing rod", "Does a person hold a fishing rod?", [("c47", 0, 11.2)]),
    ("large ships in a harbor", "Are there large passenger ships in a harbor?", [("c07", 0, 3.5)]),
    ("a person films with a camera at a bus stop", "Does a person hold a video camera next to a bus?", [("busstop", 48.0, 61.0)]),
    ("a silver car behind a bus stop", "Does a silver car drive on the road next to a bus?", [("busstop", 69.0, 73.5)]),
    ("a person in a purple coat at a bus stop", "Does a person in a purple coat stand at a bus stop?", [("busstop", 19.5, 57.0)]),
    ("a person carries a red bag at a bus stop", "Does a person carry a red bag next to a bus?", [("busstop", 55.0, 60.5)]),
    ("a person in a purple coat walks on a square", "Does a person in a purple coat walk on a square in front of a building?", [("square1", 95.5, 107.5)]),
    ("a person with a white hat stands at a plant bed", "Does a person with a white hat stand at the wall of a plant bed?", [("square2", 27.0, 162.0)]),
]

# These things are not in the videos. The last eight are near to things that are there.
FALSE = [
    ("a dog", "Is there a dog?"),
    ("a cat", "Is there a cat?"),
    ("an elephant", "Is there an elephant?"),
    ("a cow", "Is there a cow?"),
    ("a person on a bicycle", "Does a person ride a bicycle?"),
    ("an airplane", "Is there an airplane?"),
    ("a train", "Is there a train?"),
    ("a police car", "Is there a police car?"),
    ("a person with a guitar", "Does a person play a guitar?"),
    ("a person cooks in a kitchen", "Does a person cook food in a kitchen?"),
    ("a person sleeps in a bed", "Does a person sleep in a bed?"),
    ("a snowman", "Is there a snowman?"),
    ("a hot air balloon", "Is there a hot air balloon?"),
    ("a robot", "Is there a robot?"),
    ("a game of chess", "Do persons play chess?"),
    ("a person with an umbrella", "Does a person hold an umbrella?"),
    ("a baby in a stroller", "Is there a baby in a stroller?"),
    ("a birthday cake", "Is there a birthday cake?"),
    ("a person with a crown", "Does a person wear a crown?"),
    ("a fire truck", "Is there a fire truck?"),
    ("a yellow bus", "Is there a yellow bus?"),
    ("a person in a wheelchair at a bus stop", "Does a person in a wheelchair wait at a bus stop?"),
    ("a person on the roof of a bus", "Is there a person on the roof of a bus?"),
    ("a shark", "Is there a shark?"),
    ("a person rides a dolphin", "Does a person ride on a dolphin?"),
    ("the paper of a typewriter says FOR SALE", "Does the text on a paper say FOR SALE?"),
    ("a person with a fishing rod next to a fire", "Does a person hold a fishing rod next to a fire?"),
    ("a person in a purple coat with a dog", "Does a person in a purple coat walk with a dog?"),
]
