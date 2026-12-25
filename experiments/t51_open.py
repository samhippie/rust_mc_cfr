"""Topic 51, amendment 24: in which games of topics 45 and 46 does the public card show both players everything? A lookup without runs

    python experiments/t51_open.py          -> results/t51b-open.csv; prints the table that t51_after.py puts into results/t51b-tables.md

Games: the 30 the two topics trained on (12 of topic 45's part 1, 18 of its part 2; topic 46 used the same 18). `open` asks, after the public card and before any inference from the
betting: does a player's own card with the public one leave a single rank the rival can hold, for both players? Always, for some deals, or never. `one_knows`: the share of deals where
at least one of the two knows. Counted twice:

    rules   every deal of the deck the rules describe (first line of the game's views), a deal's chance beside it
    tree    every decision point of the last round in the game's tree: which ranks the rival has at the histories of its infoset

Games with one betting round have no public card. For them the same question is asked of the private cards alone.
"""
import itertools
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import t51_games as S

import pandas as pd
import t29_views

N = lambda k, s: int(re.search(rf"\b{k}: (\d+)", s)[1])


def by_rules(rules):
    ranks, suits, rounds, again = N("ranks", rules), N("suits", rules), N("rounds", rules), "independent: true" in rules
    deck, rival, share, one = range(ranks * suits), {}, 0, 0
    hands = [d for d in itertools.product(deck, repeat=rounds + 1) if again or len(set(d)) == len(d)]
    for d in hands:
        a, b, *public = (c // suits for c in d)
        rival.setdefault((a, *public), set()).add(b)
    for d in hands:
        a, b, *public = (c // suits for c in d)
        first, second = len(rival[a, *public]) == 1, len(rival[b, *public]) == 1
        share, one = share + (first and second), one + (first or second)
    return share / len(hands), one / len(hands), max(map(len, rival.values()))


def by_tree(rows, suits, rounds):
    """Share of the last round's infosets where the rival's rank is certain"""
    rival = {}
    for _, infoset, player, _, state in rows:
        if N("round", state) == rounds - 1:
            cards = [int(c) // suits for c in re.search(r"cards: Some\(\((\d+), (\d+)\)\)", state).groups()]
            rival.setdefault(int(infoset), set()).add(cards[1 - int(player)])
    return sum(len(x) == 1 for x in rival.values()) / len(rival), max(map(len, rival.values()))


def look():
    g = pd.read_csv(S.RESULTS / "t45-games.csv").set_index("game")
    g = g[g.dropped.isna()]
    two = {int(x.rsplit("_", 1)[1]) for x in pd.read_csv(S.RESULTS / "t45-part2.csv.gz").game}
    holes = {int(a[1]): float(a[6].strip("* ")) for a in (x.split("| ") for x in (S.RESULTS / "t46-stage1-tables.md").read_text(encoding="utf-8").split("### By seed")[0].splitlines()) if a[-1].startswith("**counts**")}
    assert sorted(holes) == [25286, 39293, 45055, 85726]
    out = []
    for name, x in g.iterrows():
        seed = int(name.split("=")[1])
        if x.group not in ("low", "ordinary") and seed not in two:
            continue
        lines = subprocess.run([t29_views.VIEWS, name], check=True, capture_output=True, text=True, creationflags=S.IDLE).stdout.splitlines()
        rules, rows = lines[0], [y.split("\t") for y in lines[1:]]
        suits, rounds = N("suits", rules), N("rounds", rules)
        (share, one, most), (seen, widest) = by_rules(rules), by_tree(rows, suits, rounds)
        word = "always" if share == 1 else "never" if share == 0 else "sometimes"
        assert (share == 1) == (seen == 1) and (one == 0) == (seen == 0) and most == widest, (name, share, seen, most, widest)
        out.append(dict(game=seed, group=x.group if x.group in ("low", "ordinary") else "part 2", ranks=N("ranks", rules), suits=suits, public_cards=rounds - 1, replacement="independent: true" in rules, raises=N("cap", rules),
                        table="table: Some" in rules, open=word, open_deals=round(share, 4), one_knows=round(one, 4), certain_infosets=round(seen, 4), ranks_left=most, infosets=int(x.infosets), exact=x.exact, exact_place=int(x["rank"]), hole_factor=holes.get(seed)))
    t = pd.DataFrame(out).sort_values("exact_place")
    assert len(t) == 30
    t.to_csv(S.RESULTS / "t51b-open.csv", index=False)
    return t


def text():
    """For the tables file"""
    import t51_report
    t, rows = look(), []
    for x in t.itertuples():
        deck = f"{x.ranks} ranks, {x.suits} suit{'s' if x.suits > 1 else ''}{', with replacement' if x.replacement else ''}"
        what = {"always": "**always**", "sometimes": "sometimes", "never": "never"}[x.open] + (f" (one of the two knows in {100 * x.one_knows:.0f}% of deals)" if x.open == "never" and x.one_knows else "") + ("" if x.public_cards else " (no public card)")
        rows.append([x.game, x.group, deck, x.public_cards, x.raises, what, x.infosets, f"{x.exact:.1e}", "" if pd.isna(x.hole_factor) else f"{x.hole_factor:.2f}"])
    return ["## Lookup: does the public card show both players everything? (amendment 24)", "", "The 30 games topics 45 and 46 trained on, from the lowest exact level up. Counted from the rules, deal by deal, and again from every last-round infoset of the trees: both agree.", ""] + t51_report.grid(
        ["Game", "Group in topic 45", "Deck", "Public cards", "Raises", "Both know everything after the public card", "Infosets", "Exact level", "Hole factor, topic 46"], rows)


def main():
    t = look()
    print(t.drop(columns=["ranks_left"]).to_string(index=False))
    print(t.groupby(["group", "public_cards", "open"]).size().to_string())


if __name__ == "__main__":
    main()
