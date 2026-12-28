"""
Phase 2: matches a live face embedding against a class's enrolled students.
Used by the test tools. The live session uses people.py.

For each probe embedding, this scores it against every enrolled reference
vector, keeps the best score per student, then only accepts the top student if
their score clears MIN_SCORE *and* beats the runner-up by MIN_MARGIN --
otherwise the face is reported as unrecognized rather than guessed.

Unrecognized doesn't mean new: identify() decides that, and only after several
looks at the same face. Counting every unmatched look as a new person made a
class of 40 come out as 70.

The scores were measured on 113 people from DAiSEE (webcam faces about 60 px
wide). Same person: 0.87 typically, under 0.45 in 0.2% of pairs. Different
people: 0.10 typically, over 0.45 in 0.01-0.04% of pairs.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from face_embedding import cosine_similarity

MIN_SCORE  = 0.45   # top candidate must at least clear this to be considered
MIN_MARGIN = 0.05   # ...and beat the second-best candidate by at least this much
NEW_PERSON_SCORE = 0.35   # someone new must score below this against everyone known
NEW_PERSON_LOOKS = 3      # ...after this many looks in a row
LOOKALIKE_LOOKS  = 8      # someone new who looks a bit like a known person (up to MIN_SCORE) needs this many
SAME_PERSON_SCORE = 0.60  # saved faces this alike are one person saved twice


def middle_embedding(embeddings):
    """One embedding that stands for several of the same face."""
    middle = np.mean(embeddings, axis=0)
    return middle / (np.linalg.norm(middle) + 1e-8)


@dataclass
class Match:
    student_id: str
    name: str
    score: float
    margin: float


class FaceRecognizer:
    def __init__(self, enrolled, pending=None):
        """`enrolled` is the API response from
        GET /students/class/:classGroup/face-embeddings:
        [{id, name, embeddings: [[float, ...], ...]}, ...]

        `pending` is the equivalent for not-yet-named auto-enrolled faces
        (GET /pending-faces/class/:classGroup/embeddings) -- matched against
        on equal footing with real students, so a face already auto-enrolled
        earlier this class gets recognized as "itself" instead of spawning a
        duplicate pending identity every time it's seen.
        """
        self._gallery = {}   # id -> {"name", "embeddings", "kind"}
        for e in enrolled:
            if e.get("embeddings"):
                self._gallery[e["id"]] = {"name": e["name"], "embeddings": e["embeddings"], "kind": "student"}
        for e in (pending or []):
            if e.get("embeddings"):
                # The same person saved twice would be counted twice, so keep one (the named one if any).
                known = self._saved_twice(e["embeddings"])
                if known:
                    self._gallery[known]["embeddings"] = self._gallery[known]["embeddings"] + list(e["embeddings"])
                else:
                    self._gallery[e["id"]] = {"name": e["name"], "embeddings": e["embeddings"], "kind": "pending"}

    def _saved_twice(self, embeddings):
        """Who in the gallery an unnamed face clearly is, or None."""
        middle = middle_embedding(embeddings)
        scores = [(cosine_similarity(middle, middle_embedding(e["embeddings"])), i)
                  for i, e in self._gallery.items()]
        score, known = max(scores, default=(0.0, None))
        return known if score >= SAME_PERSON_SCORE else None

    def is_empty(self):
        return len(self._gallery) == 0

    def add_candidate(self, candidate_id, name, embeddings, kind="pending"):
        """Registers a newly auto-enrolled face so later frames in the same
        session can match against it immediately, without re-fetching the
        whole gallery from the backend."""
        self._gallery[candidate_id] = {"name": name, "embeddings": list(embeddings), "kind": kind}

    def update_candidate_embeddings(self, candidate_id, embeddings):
        """Keeps the in-memory gallery in sync after a growth PATCH."""
        if candidate_id in self._gallery:
            self._gallery[candidate_id]["embeddings"] = list(embeddings)

    def append_embedding(self, candidate_id, embedding):
        """Appends one more embedding locally, mirroring a successful growth
        PATCH on the backend without needing a full gallery re-fetch."""
        if candidate_id in self._gallery:
            self._gallery[candidate_id]["embeddings"].append(embedding)

    def kind_of(self, candidate_id):
        entry = self._gallery.get(candidate_id)
        return entry["kind"] if entry else None

    def identify(self, track, embedding, taken=()):
        """Decides who a tracked face is. Returns one of:
            ("known", Match)        someone in the gallery
            ("new", [embeddings])   nobody known, after several looks that agree
            ("unsure", None)        can't tell yet, look again later
        `taken` holds the ids of the other people in the same picture: nobody
        can be in two places at once."""
        match = self.recognize(embedding)
        if match:
            track.unknown_looks = []
            return ("unsure", None) if match.student_id in taken else ("known", match)
        if self.best_score(embedding) >= MIN_SCORE:     # could be either of two people
            track.unknown_looks = []
            return "unsure", None
        if track.unknown_looks and cosine_similarity(middle_embedding(track.unknown_looks), embedding) < MIN_SCORE:
            track.unknown_looks = []        # a different face, or a bad look: start again
        track.unknown_looks.append(embedding)
        score = self.best_score(middle_embedding(track.unknown_looks))
        needed = NEW_PERSON_LOOKS if score < NEW_PERSON_SCORE else LOOKALIKE_LOOKS
        if len(track.unknown_looks) < needed or score >= MIN_SCORE:
            track.unknown_looks = track.unknown_looks[-LOOKALIKE_LOOKS:]
            return "unsure", None
        looks, track.unknown_looks = track.unknown_looks, []
        return "new", looks

    def best_score(self, embedding):
        """How much a face looks like the most similar person known."""
        return max((cosine_similarity(embedding, ref) for e in self._gallery.values() for ref in e["embeddings"]),
                   default=0.0)

    def recognize(self, probe_embedding) -> Optional[Match]:
        """Returns the best Match if confident, else None (unrecognized)."""
        scored = []
        for candidate_id, entry in self._gallery.items():
            best_for_candidate = max(
                cosine_similarity(probe_embedding, ref) for ref in entry["embeddings"]
            )
            scored.append((best_for_candidate, candidate_id, entry))

        if not scored:
            return None

        scored.sort(key=lambda t: t[0], reverse=True)
        top_score, top_id, top_entry = scored[0]
        runner_up_score = scored[1][0] if len(scored) > 1 else 0.0
        margin = top_score - runner_up_score

        if top_score < MIN_SCORE or margin < MIN_MARGIN:
            return None

        return Match(
            student_id=top_id,
            name=top_entry["name"],
            score=top_score,
            margin=margin,
        )
