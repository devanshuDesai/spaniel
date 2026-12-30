"""Rules for the objects of a phrase and for their motion. No model.

Two models look for the object of a phrase, and each one does the part that it does well:
  - The decision model says if the object is in the picture ("presence"). It is weak on the question if a given box holds the object:
    in the hands-on trial it also said yes for other boxes when the object was somewhere in the picture.
  - The detector says where the object is. The phrase is one of its classes. Its score alone does not say if the object is there.

`Tracks` says when the tracker starts to follow an object and when it stops. One weak detection is not enough for a start, because the
tracker then follows a wrong object until the end.

The direction of motion comes from the boxes of the tracker. The decision model saw 4 frames of the last 1.8 seconds, and it gave the wrong
direction for about half of the windows of a moving ball.
"""
SURE = 0.5                             # the score of a box that is accepted
WEAK = 0.3                             # with presence "yes" and no box above SURE, the best box from here on is accepted
START = 2                              # detection frames in sequence that an object needs if one of the two models is not sure
END = 5                                # detection frames in sequence with no box on a track. Then the track ends
COVER = 0.3                            # a box belongs to a track from this overlap (IoU) on
MOVE = 0.02                            # a move of the center: this share of the frame width or more,
MOVE_OF_BOX = 0.1                      # and also this share of the shorter side of the box, because the edge of a large mask is not steady
DIRECTIONS = ("to the left", "to the right", "up", "down", "it does not move")


def accept(scores, present, sure=SURE, weak=WEAK):
    """Which boxes of a phrase are its object. `scores`: the detector scores of the boxes with the phrase as their class.
    `present`: the vote of the decision model on the same frame, True, False, or None for no vote."""
    if present is False:
        return [False] * len(scores)
    take = [s >= sure for s in scores]
    if present and scores and not any(take) and max(scores) >= weak:
        take[scores.index(max(scores))] = True
    return take


def iou(a, b):
    """The overlap of two boxes (x1, y1, x2, y2)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


class Tracks:
    """The start and the end of the tracks of a phrase. It sees each detection frame one time, in sequence."""

    def __init__(self):
        self.new, self.alone = 0, {}

    def see(self, boxes, scores, take, present, tracks):
        """`boxes` and `scores`: the detections of the phrase. `take`: the result of `accept`. `present`: the vote of the decision model.
        `tracks` maps the name of each track to its box on the same frame.

        Returns the numbers of the boxes that start a track, the best one first, and the names of the tracks that end. A new object starts
        at once if both models are sure of it. If not, a new object must be there at `START` detection frames in sequence."""
        free = [i for i in sorted(range(len(boxes)), key=lambda i: -scores[i]) if take[i] and all(iou(boxes[i], b) <= COVER for b in tracks.values())]
        self.new = self.new + 1 if free else 0
        start = [i for i in free if self.new >= START or (present and scores[i] >= SURE)]
        near = lambda b: present is not False and any(iou(b, x) > COVER for x, s in zip(boxes, scores) if s >= WEAK)
        self.alone = {n: 0 if near(b) else self.alone.get(n, 0) + 1 for n, b in tracks.items()}
        return start, [n for n, v in self.alone.items() if v >= END]


def direction(first, last, frame_width=1920):
    """The direction of one object in the picture, from its boxes (x1, y1, x2, y2) in pixels at two times. One of DIRECTIONS."""
    dx, dy = ((last[i] + last[i + 2] - first[i] - first[i + 2]) / 2 for i in (0, 1))
    side = min(b[i + 2] - b[i] for b in (first, last) for i in (0, 1))
    if max(abs(dx), abs(dy)) < max(MOVE * frame_width, MOVE_OF_BOX * side):
        return "it does not move"
    if abs(dx) >= abs(dy):
        return "to the right" if dx > 0 else "to the left"
    return "down" if dy > 0 else "up"


def motion(first, last, frame_width=1920):
    """The direction of all objects of a phrase. `first` and `last` map the name of a track to its box at two times.

    The objects that move must agree. None: no object has a box at both times, or two objects move in different directions."""
    each = {direction(first[n], last[n], frame_width) for n in first if n in last}
    moving = each - {"it does not move"}
    if len(moving) > 1 or not each:
        return None
    return next(iter(moving or each))
