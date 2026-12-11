"""A tiny fictional world for CPU-only smoke tests: corpus, 2-hop questions and a scripted "model".

Lets the whole pipeline (retrieval, data generation, filtering, SFT/RL data, evaluation,
bad-case analysis) run end to end without a GPU or the 21M-passage Wikipedia dump. All
entities are fictional, so no model can know the answers in advance.

ToyPolicy is a noisy rule-based policy that stands in for an LLM. It knows the correct
search plan but, with configurable probability, answers wrongly, omits <memory>, or
repeats a search, which gives the downstream filters and bad-case classifier something
to separate.
"""

from __future__ import annotations

import random
import re
from typing import Any

from memsearch import prompts

_PEOPLE = ["Alia Venn", "Borin Hask", "Celia Dromo", "Davin Orlu", "Esme Tarrow", "Fenn Quill",
           "Greta Moss", "Hale Jorvik", "Isla Penhal", "Joran Vex", "Kira Sundal", "Lorn Abbet"]
_TOWNS = ["Mirefall", "Oskar Bay", "Pellridge", "Quenby", "Rostwick", "Saltmere",
          "Thornwell", "Umberly", "Varnstead", "Wexcombe", "Yarrowby", "Zelmont"]
_RIVERS = ["Aldine", "Brask", "Corwen", "Dellow", "Esk Varra", "Fenmoor",
           "Glint", "Harrowmere", "Ilsen", "Jadewater", "Kelp Run", "Lowen"]
_COMPANIES = ["Northgate Looms", "Brightkiln Glass", "Ashdown Rail", "Copperleaf Press", "Dunmarsh Salt",
              "Eastfold Optics", "Farrow Clockworks", "Gullwing Kites", "Hearthstone Mills", "Ironbark Tools",
              "Junoquay Shipping", "Kestrel Maps"]
_PROFS = ["chemist", "architect", "botanist", "composer"]
_REGIONS = [("Valmere", "Stonehaven", "Mara Ellin"), ("Dorrowind", "Highcastle", "Tobin Raske"),
            ("Eskerland", "Port Luneth", "Ysolde Marr"), ("Kharvale", "Amberton", "Rufus Dane")]


def _build() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    passages, questions = [], []

    def add(title: str, text: str) -> None:
        passages.append({"id": f"toy-{len(passages)}", "title": title, "text": text})

    for j, (region, capital, gov) in enumerate(_REGIONS):
        add(region, f"{region} is a region. The capital of {region} is {capital}. The governor of {region} is {gov}.")
    for i, (person, town, river, company) in enumerate(zip(_PEOPLE, _TOWNS, _RIVERS, _COMPANIES)):
        region, capital, _gov = _REGIONS[i % len(_REGIONS)]
        year = 1890 + 7 * i
        add(person, f"{person} is a {_PROFS[i % 4]} who was born in the town of {town}. "
                    f"In {year}, {person} founded the company {company}.")
        add(town, f"{town} is a town located in the {region} region. The {river} river flows through {town}.")
        add(company, f"{company} is a company founded in {year}. Its founder was the {_PROFS[i % 4]} {person}.")
        questions += [
            {"id": f"toy-region-{i}", "question": f"In which region is the birthplace of {person} located?",
             "golden_answers": [region], "plan": [f"{person} born", f"{town} town region"]},
            {"id": f"toy-river-{i}", "question": f"Which river flows through the town where {person} was born?",
             "golden_answers": [river, f"{river} river"], "plan": [f"{person} born", f"{town} river flows"]},
            {"id": f"toy-capital-{i}", "question": f"What is the capital of the region that contains the town of {town}?",
             "golden_answers": [capital], "plan": [f"{town} town region", f"capital of {region}"]},
            {"id": f"toy-founder-{i}", "question": f"In which town was the founder of {company} born?",
             "golden_answers": [town], "plan": [f"{company} founder", f"{person} born"]},
        ]
    for q in questions:
        q["source"] = "toy"
    return passages, questions


TOY_PASSAGES, TOY_QUESTIONS = _build()
_BY_QUESTION = {q["question"]: q for q in TOY_QUESTIONS}
_NUM_Q = re.compile(r"^(\d+)\. (.+)$", re.MULTILINE)
_COUNTER = re.compile(r"Step counter: (\d+)")


class ToyPolicy:
    """Noisy oracle. Callable: messages -> assistant text."""

    def __init__(self, seed: int = 0, p_wrong: float = 0.0, p_malformed: float = 0.0, p_repeat: float = 0.0):
        self.rng = random.Random(seed)
        self.p_wrong, self.p_malformed, self.p_repeat = p_wrong, p_malformed, p_repeat

    def __call__(self, messages: list[dict[str, Any]]) -> str:
        """Returns the assistant text for the next step given the conversation so far."""
        user = messages[1]["content"]
        task_part = user.split("\n\n---\n")[0]
        questions = [m.group(2).strip() for m in _NUM_Q.finditer(task_part)]
        plan = [(qi, query) for qi, q in enumerate(questions) for query in _BY_QUESTION[q]["plan"]]

        if len(messages) > 2:  # full mode: count my own previous turns
            n = sum(1 for m in messages if m["role"] == "assistant")
            last_obs = messages[-1]["content"]
        else:  # memory mode: the only state is what I wrote into <memory>
            m = _COUNTER.search(user.split("\n\n---\n")[1]) if "\n\n---\n" in user else None
            n = int(m.group(1)) if m else 0
            last_obs = user
        final_step = "FINAL step" in last_obs

        done_q = {qi for qi in range(len(questions)) if all(i < n for i, (pq, _) in enumerate(plan) if pq == qi)}
        notes = "; ".join(f"Q{qi + 1} = {_BY_QUESTION[questions[qi]]['golden_answers'][0]}" for qi in sorted(done_q))
        memory = f"Step counter: {n + 1}. Found so far: {notes or 'nothing yet'}."

        if n >= len(plan) or final_step:
            answers = []
            for qi, q in enumerate(questions):
                gold = _BY_QUESTION[q]["golden_answers"][0]
                if qi not in done_q or self.rng.random() < self.p_wrong:
                    gold = self.rng.choice(_TOWNS + _RIVERS)  # confident but wrong
                answers.append(gold)
            return prompts.canonical_assistant_text(memory, "answer", None, answers)

        query = plan[n][1]
        if n > 0 and self.rng.random() < self.p_repeat:
            query = plan[n - 1][1]
        text = prompts.canonical_assistant_text(memory, "search", query, None)
        if self.rng.random() < self.p_malformed:
            text = text.split("</memory>\n", 1)[1]  # forgot the memory block
        return text


def toy_pool() -> list[dict[str, Any]]:
    """Toy questions in the unified pool schema used by memsearch.data.*"""
    return [{"id": q["id"], "question": q["question"], "golden_answers": q["golden_answers"], "source": "toy",
             "meta": {}} for q in TOY_QUESTIONS]
