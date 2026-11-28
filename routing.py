"""
Decide where a message goes: booking flow, menu search, FAQ search, or a canned reply.

One pure function, used by BOTH the app and the evaluation scripts, so what we
measure is exactly what runs.

Inputs
    prediction     the intent classifier's output (label, confidence, accepted)
    faq_score      cosine similarity of the best FAQ match for this message
    override_cosine
                   the "retrieval override": if the classifier says the message
                   is a dead end (complaint / small talk / out-of-scope / unsure)
                   but the FAQ search is at least this confident, trust the FAQ
                   search instead. None disables it.

Why an override at all?
The classifier only knows what its training examples taught it. A paraphrase it
has never seen ("where can I park my car") can look "out of scope", while the
FAQ search, which compares against the actual FAQ text, matches it strongly.
Two independent signals agreeing is a safer reason to answer than either alone.
"""

from dataclasses import dataclass

# Override threshold: cosine similarity the FAQ search must reach to overrule a
# "dead end" verdict from the classifier. None = the override is OFF.
#
# History: it was ON at 0.525 while the classifier was weaker (reports/routing_experiment.md).
# After the classifier was retrained with more FAQ phrasings and hard negatives, the override
# added nothing measurable on a clean holdout (misroute 0.16 with and without it). After the
# Hinglish aliases raised FAQ scores, the old 0.525 value roughly TRIPLED dev hijacks (0.05 ->
# 0.14) and the dev sweep found no setting that helps (reports/alias_experiment.md, section 5).
# So it is off. The mechanism stays (decide_route, tests) in case a better signal appears.
FAQ_OVERRIDE_COSINE = None

ROUTE_OF_LABEL = {
    "booking": "reservation",
    "menu": "menu",
    "faq": "faq",
    "complaint": "complaint",
    "smalltalk": "smalltalk",
    "out_of_scope": "out_of_scope",
}

# routes that answer with a fixed reply and never use retrieval
DEAD_END_ROUTES = {"complaint", "smalltalk", "out_of_scope", "clarify"}


@dataclass(frozen=True)
class RouteDecision:
    route: str    # reservation | menu | faq | complaint | smalltalk | out_of_scope | clarify
    label: str    # what the classifier said ("unsure" when below its threshold)
    reason: str   # "classifier" | "unsure" | "faq-override"


def decide_route(prediction, faq_score=None, override_cosine=None):
    if not prediction.accepted:
        route, label, reason = "clarify", "unsure", "unsure"
    else:
        route = ROUTE_OF_LABEL[prediction.label]
        label, reason = prediction.label, "classifier"

    if (
        route in DEAD_END_ROUTES
        and override_cosine is not None
        and faq_score is not None
        and faq_score >= override_cosine
    ):
        return RouteDecision("faq", label, "faq-override")
    return RouteDecision(route, label, reason)
