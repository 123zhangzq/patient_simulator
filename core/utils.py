"""Helper functions for the other modules. A function that has no better home goes here, in a section of its own.

Sections:
  Closing review after the therapist's [END_SESSION]   close_decision(), used by core/runner.py
"""
from __future__ import annotations

import re
import unicodedata


# =====================================================================================================================================
# Closing review after the therapist's [END_SESSION]
#
# Whether a session ends after the therapist's [END_SESSION], judged from the patient's reply. No model is called.
# The therapist's [END_SESSION] says that its own part is done. The patient still answers that closing turn, and the reply may hold a
# question, a worry or something new that needs an answer. From the first [END_SESSION] on, close_decision() looks at each reply of
# the patient: while a reply still needs an answer, the session goes on for up to a set number of follow-up rounds, counted from the
# round of the first [END_SESSION] and within the instance's round limit. Before the first [END_SESSION] only the round limit ends a
# session.
#
# patient_signal() and its patterns are those of close_policy.py in the collaborator's TYB Phase B workbench 2.5
# (materials/from_Pengxiang/end_session/, 15 December 2026), copied unchanged; some patterns also hold Chinese words. close_decision()
# makes the workbench's decisions from the first [END_SESSION] on. What the workbench does before it (a patient who ends the session
# without the therapist's [END_SESSION]) and its fixed-length mode are left out.
# =====================================================================================================================================

# The follow-up rounds a session may have after the therapist's first [END_SESSION] (run_dialogue.py --close-followups).
DEFAULT_CLOSE_FOLLOWUPS = 3
MAX_CLOSE_FOLLOWUPS = 40
# What a reply of the patient may hold that still needs an answer.
_OPEN_SIGNALS = {"question", "concern", "new_detail"}


def check_close_followups(value=DEFAULT_CLOSE_FOLLOWUPS):
    """The number of follow-up rounds, checked."""
    if type(value) is not int or not 0 <= value <= MAX_CLOSE_FOLLOWUPS:
        raise ValueError(f"The follow-up rounds after the therapist closes must be a whole number from 0 to {MAX_CLOSE_FOLLOWUPS}.")
    return value


def _norm(s):
    return unicodedata.normalize("NFKC", s).casefold().replace("’", "'").replace("‘", "'").strip()


def _plain(s):
    return " ".join(re.findall(r"[\w']+", s)).strip("'")


# TYB conversations are in English. Match the whole reply for social closings.
# A question, correction or reservation after a polite preface takes priority.
_THANKS = r"(?:(?:thank you|thanks)(?: so much| very much| a lot| again)?(?: for (?:your help|the help|your time|today|listening|that|explaining(?: that)?|everything))?)"
_BYE = r"(?:good ?bye|bye|see you(?: again| later| next (?:time|week|session)| soon| then| tomorrow)?|take care|good night|再见|下次见)"
_ACK = r"(?:ok(?:ay)?|all ?right|yes|yeah|right|sure|fine|that's (?:fine|right|it|all|enough)|i see|i understand|i will|sounds good|that sounds good|i'll (?:try|do) (?:that|it)|no|好的|好|嗯)"
_SOCIAL = re.compile(rf"(?:(?:{_THANKS}|{_BYE}|{_ACK}|谢谢您?|非常感谢|doctor|dear|you too|you re welcome|you're welcome|then|for now|for today|and) )+")
_FAREWELL = re.compile(rf"(?:^| ){_BYE}(?: |$)")
_FINAL_BYE = re.compile(rf"(?:^|[,!.。！、，]\s*){_BYE}(?: for now)?[.!,。！]*$")
_STOP = re.compile(
    r"(?:^|[,.!?;。！？、，]\s*| (?:but|and) )\s*(?:please |sorry |really )?"
    r"(?:i (?:really )?(?:want|need|would like) to (?:stop|end (?:this|the) (?:call|session)|go now|leave now|rest now|take a break)"
    r"|i'd (?:like to|rather) (?:stop|finish|leave it (?:here|there))"
    r"|i (?:don't|do not) want to (?:continue|talk (?:any ?more|any longer))"
    r"|i(?:'m| am) too tired to (?:talk|continue|carry on|go on)"
    r"|(?:can|could|shall) we (?:please )?(?:stop|finish|end (?:the|this) (?:session|call)|take a break)"
    r"|let['’]s (?:stop|leave it (?:here|there)|finish)"
    r"|i (?:have|need) to go|i've got to go|please stop|that's (?:enough|all) for (?:today|now))"
    r"(?= *(?:$|[.?!,;]|(?:talking|here|now|there|today|for today|for now|please|for a (?:bit|while|moment)|this (?:call|session))\b))"
    r"|(?:^|[。！？，,!.])(?:我想结束今天的对话|今天就到这里|我想停一下|我不想再聊了|我先走了|先不聊了)"
)
_REHEARSAL = re.compile(
    r"\b(?:what (?:would|could|will|do) you (?:say|tell)|how (?:would|could|will|do) you (?:say|tell|ask|let|signal)"
    r"|(?:repeat|say|practise|practice|rehearse) (?:that|this|after me|the words|saying|asking|goodbye|thank you)"
    r"|pretend|role.play|in your own words|what words (?:could|would|will) you use|how would you (?:end|finish|close) (?:the|a) call)\b|你会怎么说|请复述"
)
_CONCERN = re.compile(
    r"\b(?:one (?:more|last) (?:thing|question|point)|before (?:we|you|i) (?:go|finish|end|leave)"
    r"|wait|hold on|actually|except|what if|need (?:(?:some|your|more) )?help|i (?:still )?(?:need to|want to|wanted to) (?:ask|tell|add)"
    r"|(?:can|may|could) i (?:ask|add|tell)|(?:just |suddenly )?remembered (?:one|something|that)"
    r"|(?:i'm|i am|i feel|i get|i'm still|i still feel) (?:a (?:bit|little) |still |really )?(?:worried|concerned|afraid|confused|unsure|not sure|scared|lost)"
    r"|(?:can't|cannot|couldn't|don't|didn't|won't|wouldn't|wasn't|isn't|not|no longer) "
    r"(?:really |quite |fully |be able to )?(?:remember|follow|understand|hear|know|manage|agree|sure|possible|right|work|ready|available|safe|clear|true|do (?:it|that))"
    r"|(?:might|may|could|will|i'll) (?:still )?forget|(?:worries|bothers|confuses|troubles) me"
    r"|(?:not|isn't) what i (?:said|meant)|(?:but|however|though) (?:i|we|my|there|what|that|it|she|he|the)\b"
    r"|(?:can|could|would|will) you (?:please )?(?:help|repeat|explain|tell|remind|say)"
    r"|(?:have|got) (?:another|a|one|some) (?:small |quick |last )?(?:question|problem|concern|doubt|worry)s?"
    r"|(?:didn't|don't) (?:get it|get that|think (?:that|it) will work|think i can)"
    r"|(?:don't|won't|can't|cannot) (?:have help|be there|be home|make it)|(?:is|will be) (?:away|unavailable)"
    r"|i (?:may |might )?have (?:something|one more)|another thing|still (?:unclear|confused|worried)"
    r"|i (?:can't|cannot|forgot|disagree|need help)|i (?:don't|do not) want to stop|i still need"
    r"|(?:no|sorry) (?:that|it) (?:isn't|wasn't)|that won't work)\b"
    r"|(?:^|[.,!]\s*)(?:no[, ]+not |not (?:on )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))"
    r"|还有|但是|可是|不过|没听|不明白|担心|不记得|记不住|怎么办"
)
# Compare with what has actually been discussed, including the therapist's recap.
_FILLER = set(("the and for with this that what was who were are you your she her him they their "
               "have has had did does will i'll i'm can could would should just then there now "
               "when like very too also more help helps thank thanks okay right yes good about "
               "really all try again next time much going think well some myself that's it's "
               "out yet fully around those remember appreciate").split())
_COMMIT = re.compile(r"^(?:yes|okay|ok|right|all right|sure|that sounds|sounds good)\b.*\b(?:i'll|i will|we'll|we will)\b")


def _terms(s):
    return {w for w in _plain(s).split() if len(w) >= 3 and w not in _FILLER}


def patient_signal(history, closing):
    """Classify a complete pair, never the model control tokens or a future turn."""
    p, t = _norm(history[-1]["content"]), _norm(history[-2]["content"])
    plain = _plain(p)
    social = _SOCIAL.fullmatch(plain + " ")
    if _REHEARSAL.search(t) and (social or _STOP.search(p)):
        return "rehearsal"
    if _STOP.search(p):
        return "stop"
    if "?" in p:
        return "question"
    if re.fullmatch(r"(?:actually )?i(?:'m| am) (?:fine|good|all right) (?:thanks|thank you)", plain):
        return "thanks"
    if social:
        if _FAREWELL.search(plain):
            return "goodbye"
        if "that's all" in plain or "that's enough" in plain:
            return "stop"
        if re.search(r"\bthank(?:s| you)\b|谢谢|感谢", plain):
            return "thanks"
        return "acknowledgment"
    if _CONCERN.search(p) or (closing and re.search(r"\b(?:just|only) one (?:thing|question)\b", p)):
        return "concern"
    if _FINAL_BYE.search(p):
        return "goodbye"
    if closing:
        # New content can also be a narrative, without a question mark.
        seen = set()
        for item in history[:-1]:
            seen.update(_terms(_norm(item["content"])))
        fresh = _terms(p) - seen
        # Agreement may paraphrase or flesh out a plan just discussed.
        # An actual objection or question has already been handled above.
        if _COMMIT.search(plain) and len(fresh) <= 4:
            return "settled"
        if len(fresh) >= 3:
            return "new_detail"
    return "settled"


def close_decision(history, requested, number, target, allowance, since=None):
    """Whether the session ends with round `number`, decided once the patient has answered: (stop reason or None, review or None).

    history is the spoken conversation up to the patient's reply, one {"speaker", "content"} per turn without control lines.
    requested says whether the therapist's turn in this round ended with [END_SESSION]. since is the round of the first one, taken
    from the review of an earlier round (None before it). target is the round limit and allowance the number of follow-up rounds.

    The stop reasons:
      therapist_close  the therapist closed and the patient's reply needs no answer
      patient_close    after a reply that needed an answer, the patient takes leave, asks to stop, thanks or briefly agrees
      followup_limit   the follow-up rounds are used up and the reply still needs an answer
      round_limit      the round limit is reached and the reply still needs an answer, or the therapist never closed
    From the first [END_SESSION] on, each round also gets a review {"since", "limit", "signal", "decision"}: limit is the allowance,
    signal what patient_signal() found in the reply, and decision "accept" for therapist_close, the stop reason for the others, or,
    when the session goes on, "extend" (the therapist closed again) or "followup" (it did not). With an allowance of 0 the session
    ends after the reply to [END_SESSION], whatever the reply, and there is no review.
    """
    cap = "round_limit" if number >= target else None
    if not allowance:
        return ("therapist_close" if requested else cap), None
    if requested and since is None:
        since = number
    if since is None:
        return cap, None
    signal = patient_signal(history, True)
    therapist = _norm(history[-2]["content"])
    if requested and signal not in _OPEN_SIGNALS:
        reason, decision = "therapist_close", "accept"
    elif signal in ("goodbye", "stop", "thanks") or (signal == "acknowledgment" and "?" not in therapist):
        reason = decision = "patient_close"
    elif cap:
        reason = decision = cap
    elif number - since >= allowance:
        reason = decision = "followup_limit"
    else:
        reason, decision = None, ("extend" if requested else "followup")
    return reason, dict(since=since, limit=allowance, signal=signal, decision=decision)
