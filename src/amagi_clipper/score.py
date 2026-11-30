"""Pick self-contained, quotable clips from a word-timestamped transcript.

No model is involved: every score is a sum of plain heuristics, and every point a
clip earns or loses is listed in its `reasons`, so you can see why it ranked where it did.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SENTENCE_END = re.compile(r"[.!?\u061F\u06D4]['\")\]]*$")
# A gap this long ends a sentence even when Whisper left out the punctuation.
PAUSE_BREAK = 1.2

# Openers that only make sense after something the viewer didn't hear.
DANGLING = {
    "and", "but", "so", "because", "or", "which", "also", "then", "yeah", "yes", "no",
    "um", "uh", "well", "like", "okay", "ok", "right", "anyway", "plus", "though", "although",
    "cause", "'cause", "exactly", "mhm", "hmm",
}
# Pronouns pointing back at something said before the clip starts.
BACKREF = {"it", "that", "this", "they", "he", "she", "those", "these", "them", "him", "her", "there"}
FILLERS = {"um", "uh", "erm", "er", "hmm", "mhm", "ah"}
HOOK_PHRASES = [
    "here's", "here is", "the truth", "the secret", "the problem", "the biggest", "the real",
    "the one thing", "the number one", "most people", "nobody", "no one", "everyone", "never",
    "stop", "don't", "if you", "you need", "you should", "the reason", "the mistake",
    "i learned", "what i learned", "the best", "the worst", "the key", "the hardest",
    "the moment", "imagine", "what if", "why", "how to", "how do", "the first", "let me tell you",
    "i was wrong", "unpopular opinion", "the dirty secret", "nobody tells you",
]
NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "hundred", "thousand", "million", "billion", "percent", "half", "double",
}
# Show furniture: fine in the episode, dead weight in a clip.
INTRO_PHRASES = ["welcome back", "welcome to", "today we're talking", "today we are talking", "in this episode"]
OUTRO_PHRASES = ["thanks for listening", "thanks for watching", "see you next time", "that's it for",
                 "that's all for", "subscribe", "until next time"]
WORD_RE = re.compile(r"[a-z0-9'\u0621-\u064A\u0660-\u0669]+")


@dataclass
class Sentence:
    start: float
    end: float
    words: list[dict]

    @property
    def text(self) -> str:
        return " ".join(w["word"] for w in self.words).strip()

    @property
    def tokens(self) -> list[str]:
        return WORD_RE.findall(self.text.lower())


@dataclass
class Clip:
    start: float
    end: float
    sentences: list[Sentence]
    score: float = 0.0
    parts: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    prev_end: float | None = None
    next_start: float | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def words(self) -> list[dict]:
        return [w for s in self.sentences for w in s.words]

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)

    @property
    def hook(self) -> str:
        return self.sentences[0].text


def build_sentences(words: list[dict], pause_break: float = PAUSE_BREAK) -> list[Sentence]:
    """Group words into sentences at terminal punctuation or at a long pause."""
    sentences: list[Sentence] = []
    cur: list[dict] = []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        ends = bool(SENTENCE_END.search(w["word"]))
        gap = (nxt["start"] - w["end"]) if nxt else 0.0
        if nxt is None or ends or gap >= pause_break:
            sentences.append(Sentence(cur[0]["start"], cur[-1]["end"], cur))
            cur = []
    return sentences


def candidates(sentences: list[Sentence], min_len: float, max_len: float) -> list[Clip]:
    """Every run of whole consecutive sentences lasting between min_len and max_len seconds."""
    out = []
    for i in range(len(sentences)):
        for j in range(i, len(sentences)):
            dur = sentences[j].end - sentences[i].start
            if dur > max_len:
                break
            if dur >= min_len:
                out.append(Clip(sentences[i].start, sentences[j].end, sentences[i:j + 1]))
    return out


def _first_token(s: Sentence) -> str:
    toks = s.tokens
    return toks[0] if toks else ""


def score_hook(first: Sentence) -> tuple[float, list[str]]:
    text = first.text.lower()
    toks = first.tokens
    pts, why = 0.0, []
    if not toks:
        return 0.0, ["hook: empty first sentence"]
    if toks[0] in DANGLING:
        return 0.0, [f"hook: opens on '{toks[0]}', a weak first word"]
    intro = next((p for p in INTRO_PHRASES if p in text), None)
    if intro:
        return 0.0, [f"hook: '{intro}' is show intro, not a hook"]
    if first.text.rstrip().endswith("?"):
        pts += 0.35
        why.append("hook: opens with a question (+)")
    phrase = next((p for p in HOOK_PHRASES if re.search(r"(^|\W)" + re.escape(p) + r"(\W|$)", text)), None)
    if phrase:
        pts += 0.35
        why.append(f"hook: '{phrase}' framing (+)")
    if any(t.isdigit() or t in NUMBER_WORDS for t in toks):
        pts += 0.15
        why.append("hook: has a number (+)")
    if "you" in toks or "your" in toks:
        pts += 0.15
        why.append("hook: talks to 'you' (+)")
    n = len(toks)
    if 4 <= n <= 16:
        pts += 0.2
        why.append(f"hook: short first sentence, {n} words (+)")
    elif n > 25:
        pts -= 0.2
        why.append(f"hook: long first sentence, {n} words (-)")
    return max(0.0, min(1.0, pts)), why


def score_standalone(clip: Clip) -> tuple[float, list[str]]:
    first, last = clip.sentences[0], clip.sentences[-1]
    tok = _first_token(first)
    pts, why = 0.0, []
    if tok in DANGLING:
        why.append(f"standalone: starts mid-thought ('{tok}') (-)")
    else:
        pts += 0.4
    if tok in BACKREF:
        why.append(f"standalone: opens on '{tok}', which points back to earlier talk (-)")
    else:
        pts += 0.3
    if SENTENCE_END.search(last.words[-1]["word"]):
        pts += 0.3
    else:
        why.append("standalone: last sentence has no closing punctuation (-)")
    if pts >= 1.0:
        why.append("standalone: clean start and finished last sentence (+)")
    return pts, why


def score_ending(clip: Clip) -> tuple[float, list[str]]:
    """A clip should end where the idea lands, not on a reply, an open question or the sign-off."""
    last = clip.sentences[-1]
    text = clip.text.lower()
    pts, why = 1.0, []
    if len(clip.sentences) > 1 and last.text.rstrip().endswith("?"):
        pts -= 0.6
        why.append("ending: stops on an open question (-)")
    if len(clip.sentences) > 1 and len(last.tokens) <= 3:
        pts -= 0.5
        why.append(f"ending: trails off on a short reply, '{last.text}' (-)")
    outro = next((p for p in OUTRO_PHRASES if p in text), None)
    if outro:
        pts -= 0.6
        why.append(f"ending: runs into the sign-off ('{outro}') (-)")
    if pts >= 1.0:
        why.append("ending: lands on a full statement (+)")
    return max(0.0, pts), why


def score_boundaries(clip: Clip, prev_end: float | None, next_start: float | None) -> tuple[float, list[str]]:
    pts, why = 0.0, []
    before = clip.start - prev_end if prev_end is not None else 99.0
    after = next_start - clip.end if next_start is not None else 99.0
    if before >= 0.5:
        pts += 0.5
    else:
        why.append(f"cut: only {before:.1f}s of pause before the start (-)")
    if after >= 0.5:
        pts += 0.5
    else:
        why.append(f"cut: only {after:.1f}s of pause after the end (-)")
    return pts, why


def score_length(dur: float, min_len: float, max_len: float) -> tuple[float, list[str]]:
    span = max(max_len - min_len, 1e-6)
    lo, hi = min_len + 0.1 * span, min_len + 0.6 * span
    if lo <= dur <= hi:
        return 1.0, [f"length: {dur:.0f}s sits in the {lo:.0f}-{hi:.0f}s sweet spot (+)"]
    edge = (lo - dur) / (lo - min_len) if dur < lo else (dur - hi) / (max_len - hi)
    return round(1.0 - 0.6 * max(0.0, min(1.0, edge)), 3), [f"length: {dur:.0f}s, outside the {lo:.0f}-{hi:.0f}s sweet spot"]


def score_delivery(clip: Clip) -> tuple[float, list[str]]:
    words = clip.words
    toks = [t for s in clip.sentences for t in s.tokens]
    pts, why = 1.0, []
    fillers = sum(1 for t in toks if t in FILLERS)
    ratio = fillers / max(len(toks), 1)
    if ratio > 0.02:
        pts -= min(0.5, ratio * 10)
        why.append(f"delivery: {fillers} filler words (-)")
    wps = len(toks) / max(clip.duration, 1e-6)
    if not 1.8 <= wps <= 4.0:
        pts -= 0.25
        why.append(f"delivery: {wps:.1f} words/s is {'slow' if wps < 1.8 else 'rushed'} (-)")
    dead = max((b["start"] - a["end"] for a, b in zip(words, words[1:])), default=0.0)
    if dead > 2.5:
        pts -= 0.3
        why.append(f"delivery: {dead:.1f}s of dead air inside the clip (-)")
    return max(0.0, pts), why


WEIGHTS = {"hook": 30, "standalone": 20, "ending": 15, "length": 10, "boundaries": 10, "delivery": 15}


def score_clip(clip: Clip, prev_end: float | None, next_start: float | None, min_len: float, max_len: float) -> Clip:
    results = {
        "hook": score_hook(clip.sentences[0]),
        "standalone": score_standalone(clip),
        "ending": score_ending(clip),
        "length": score_length(clip.duration, min_len, max_len),
        "boundaries": score_boundaries(clip, prev_end, next_start),
        "delivery": score_delivery(clip),
    }
    clip.prev_end, clip.next_start = prev_end, next_start
    clip.parts = {k: round(v[0] * WEIGHTS[k], 1) for k, v in results.items()}
    clip.score = round(sum(clip.parts.values()), 1)
    clip.reasons = [r for _, (_, why) in results.items() for r in why]
    return clip


def rank(words: list[dict], n: int = 5, min_len: float = 20.0, max_len: float = 75.0) -> list[Clip]:
    """Score every candidate window and return the top n that don't overlap, best first."""
    if min_len <= 0 or max_len < min_len:
        raise ValueError("need 0 < min_len <= max_len")
    sentences = build_sentences(words)
    index = {id(s): i for i, s in enumerate(sentences)}
    scored = []
    for clip in candidates(sentences, min_len, max_len):
        i, j = index[id(clip.sentences[0])], index[id(clip.sentences[-1])]
        prev_end = sentences[i - 1].end if i > 0 else None
        next_start = sentences[j + 1].start if j + 1 < len(sentences) else None
        scored.append(score_clip(clip, prev_end, next_start, min_len, max_len))
    scored.sort(key=lambda c: (-c.score, c.start, c.duration))
    picked: list[Clip] = []
    for c in scored:
        if len(picked) >= n:
            break
        if all(c.end <= p.start or c.start >= p.end for p in picked):
            picked.append(c)
    return picked


def cut_points(clip: Clip, media_end: float | None = None, lead: float = 0.15, tail: float = 0.4) -> tuple[float, float]:
    """Pad the clip a little so the first and last words aren't clipped, without reaching into neighbours."""
    start = clip.start - lead
    if clip.prev_end is not None:
        start = max(start, (clip.prev_end + clip.start) / 2)
    end = clip.end + tail
    if clip.next_start is not None:
        end = min(end, (clip.end + clip.next_start) / 2)
    if media_end is not None:
        end = min(end, media_end)
    return round(max(0.0, start), 3), round(end, 3)
