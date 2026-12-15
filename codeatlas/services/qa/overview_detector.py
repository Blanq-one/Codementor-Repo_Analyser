"""Decide, without a model call, whether a question is about the repository as a whole.

An overview question ("what does this project do?", "how is it organised?", "what does it depend
on?", "which modules should I read first?") has no function to be matched to. A code question
("summarise what Signer.sign does") does, and must keep today's context. The two can share words,
so this module does not look for keywords. It normalises the question and then asks that **the whole
question** match one of a short list of templates whose subject slot accepts only words that name the
repository ("this project", "the codebase", "it", ...), never an identifier.

**It errs towards "no".** Missing an overview question costs that question the brief; calling a code
question an overview question replaces part of its context. So:

* any character that marks code (a backtick, brackets, `_`, `/`, `=`, `#`, `:` or a dot inside a word,
  as in `Signer.sign` or `app.py`) means "no" before any template is tried;
* a question longer than `MAX_CHARS` characters or `MAX_WORDS` words means "no";
* a word the templates do not expect anywhere means "no", because the match is on the whole question.

**Normalising**: lower case; curly quotes straightened; `?`, `!`, `,`, `;`, a final `.`, and quotes
dropped; hyphens become spaces ("high-level"); a leading "please", "can you", "could you", "would you",
"will you", "hey", "so", "ok" (any of them, in any order) and a trailing "please", "for me" or "to me"
removed; "what's" becomes "what is".

**Pronouns**: "it" is accepted as the repository (except in "what is it?"). In a conversation with earlier turns, a question
with "it" is first rewritten into a standalone one by `followup.needs_rewrite` / `rewrite_question`;
a caller should run this detector on the rewritten question so that "what does it do?" about
`Signer` does not count.
"""

from __future__ import annotations

import re

MAX_CHARS = 120
MAX_WORDS = 16

# Characters or shapes that only appear when a question names code.
_CODE_MARK = re.compile(r"[`()\[\]{}<>_/\\=#:@$|*]|\w\.\w")

_LEADING = re.compile(r"^(?:(?:please|can you|could you|would you|will you|hey|so|ok|okay)\s+)+")
_TRAILING = re.compile(r"(?:\s+(?:please|for me|to me))+$")

# ---- the slots ---------------------------------------------------------------------------------

# "app" and "application" are left out on purpose: in a web framework "the app" is an object in the code.
_NOUN = r"(?:project|codebase|code base|repo|repository|library|package)"
_NAMED = rf"(?:(?:this|the) {_NOUN}|this code)"
_SUBJ = rf"(?:{_NAMED}|it)"
# "the code" names the whole repository only when the question is about how it is laid out; "what does
# the code do?" in a conversation is as likely to mean the snippet just shown.
_SUBJ_ORG = rf"(?:{_SUBJ}|the code)"
_OF_SUBJ = rf"(?: (?:of|in|for) {_SUBJ})?"
_ORG = r"(?:organi[sz]ed|structured|laid out|architected|arranged)"
_FILES = r"(?:files|modules|parts|components|classes|source files|pieces)"
_IMPORTANT = r"(?:important|main|key|core|central|essential)"
_DEPS = r"(?:dependencies|libraries|frameworks|packages|third party (?:libraries|packages|dependencies))"
_DEPS_PAIR = rf"{_DEPS}(?: (?:and|or) {_DEPS})?"
_A = r"(?:an? )?"
_HIGH = r"(?:(?:high level|overall|quick|short|brief|general) )?"
_SHOW = r"(?:show me|give me|tell me|explain|describe|walk me through|what is|whats)"
_STRUCTURE = r"(?:(?:folder |directory |file |code |project )?(?:architecture|structure|layout|organi[sz]ation)|design)"

_TEMPLATES = [
    # summary
    rf"summari[sz]e (?:what )?{_SUBJ}(?: does| is| is for| is about)?",
    rf"summari[sz]e {_SUBJ}",
    rf"what (?:does|do) {_SUBJ} do",
    rf"how (?:does|do) {_SUBJ} work",
    rf"what is {_NAMED}(?: for| about| used for)?",  # not "what is it?"
    rf"what is the (?:purpose|point|goal) of {_SUBJ}",
    rf"(?:give me |show me )?{_A}{_HIGH}(?:overview|summary|description|explanation) of {_SUBJ}",
    rf"(?:give me |show me )?{_A}{_HIGH}(?:overview|summary)",
    rf"(?:explain|describe|tell me|tell me about) (?:what )?{_SUBJ}(?: does| is| is about)?",
    rf"(?:tell me |explain )?what {_SUBJ} (?:does|is for|is about)",
    # architecture / organisation
    rf"{_SHOW} the {_HIGH}{_STRUCTURE}(?: overview)?{_OF_SUBJ}",
    rf"{_HIGH}{_STRUCTURE} overview{_OF_SUBJ}",
    rf"{_SHOW} the {_NOUN} {_STRUCTURE}",
    rf"how is {_SUBJ_ORG} {_ORG}",
    rf"(?:tell me |explain )?how {_SUBJ_ORG} is {_ORG}",
    rf"what does the {_STRUCTURE}{_OF_SUBJ} look like",
    rf"how (?:does|do) {_SUBJ_ORG} fit together",
    # important files / where to start
    rf"(?:what|which) are the (?:most )?{_IMPORTANT} {_FILES}{_OF_SUBJ}",
    rf"(?:what|which) {_FILES} are (?:the )?(?:most )?{_IMPORTANT}{_OF_SUBJ}",
    rf"(?:list|show me) the (?:most )?{_IMPORTANT} {_FILES}{_OF_SUBJ}",
    rf"(?:what|which) {_FILES} matter (?:the )?most{_OF_SUBJ}",
    rf"(?:which|what) {_FILES} (?:should|do) i (?:read|look at|start with|study)(?: first)?",
    rf"(?:which|what) {_FILES} should i (?:read|look at|study) (?:to understand|to learn) {_SUBJ}",
    r"what should i (?:read|look at) first",
    rf"where (?:should|do) i (?:start|begin)(?: reading| reading the code)?{_OF_SUBJ}",
    rf"where is the (?:best )?(?:place|file) to start(?: reading)?{_OF_SUBJ}",
    # dependencies
    rf"what (?:does|do) {_SUBJ} depend on",
    rf"what are (?:the|its|{_SUBJ} s) {_DEPS_PAIR}{_OF_SUBJ}",
    rf"(?:what|which) (?:external )?{_DEPS_PAIR} (?:are|is) (?:used|required|needed){_OF_SUBJ}",
    rf"(?:what|which) {_DEPS_PAIR} (?:does|do) {_SUBJ} (?:use|need|require|depend on|rely on)",
    rf"(?:list|show me) (?:the|its|all the) {_DEPS_PAIR}{_OF_SUBJ}",
    rf"what is the (?:tech|technology) stack{_OF_SUBJ}",
    rf"what (?:tech|technology) stack (?:does|do) {_SUBJ} use",
]
_PATTERN = re.compile("|".join(f"(?:{t})" for t in _TEMPLATES))


def normalise(question: str) -> str | None:
    """The question in the form the templates expect, or None if it names code or is too long."""
    if not isinstance(question, str):
        return None
    text = question.strip()
    if not text or len(text) > MAX_CHARS:
        return None
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    if _CODE_MARK.search(text):
        return None
    text = text.lower()
    text = re.sub(r"\bwhat's\b", "what is", text)
    text = re.sub(r"[?!,;\"]", " ", text)
    text = re.sub(r"\.+\s*$", " ", text)
    if "." in text:  # a dot left in the middle is a second sentence or a name; neither is a starter
        return None
    text = text.replace("'", " ").replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = _LEADING.sub("", text)
    text = _TRAILING.sub("", text).strip()
    if not text or len(text.split()) > MAX_WORDS:
        return None
    return text


def is_overview_question(question: str) -> bool:
    """True only if the whole question, normalised, is one of the overview templates."""
    text = normalise(question)
    return bool(text) and _PATTERN.fullmatch(text) is not None
