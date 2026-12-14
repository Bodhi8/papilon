#   Copyright 2024 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""A typed knowledge graph of a brand's marketing: what drives what, and what is known.

A marketing mix model rests on assumptions that usually live in someone's head:
which channels feed which, what else moves sales, which of those drivers the
data can see. :class:`MarketingGraph` writes them down as a small ontology and
then puts them to work:

* it compiles into model settings (controls, carryover candidates, lift-test
  priors) for :class:`papilon.MMM`;
* it audits the setup, naming every channel whose estimate depends on a driver
  that was declared but has no data behind it;
* it exports the same structure for ``pycausalsim.futures.worlds_from_graph``,
  which simulates brands with that structure and a known answer key;
* it describes itself in plain text and JSON-LD, so a language model answering
  questions about the brand reads declared relations instead of guessing them.

Node types: ``Outcome``, ``Channel``, ``Driver`` (seasonality, price, launches,
competitor moves), ``Group`` and ``Experiment``. Relations: ``drives``
(driver or channel -> outcome), ``sets_spend`` (driver -> channel: the brand
spends more when this driver is high), ``mediates`` (channel -> channel or
mediator: part of the first channel's effect arrives through the second),
``belongs_to`` and ``measured_by``. A driver with both ``sets_spend`` and
``drives`` edges is a confounder of that channel. A mediator (a driver of kind
``mediator``, such as branded search volume) can be both: a mediator for the
channels that raise it and a confounder for the channels whose spend follows it.

A graph makes assumptions explicit and checkable. It does not make them true.
"""

from __future__ import annotations

import json
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["MarketingGraph"]

NAMESPACE = "https://vector1.ai/ns/marketing#"
RELATIONS = ("drives", "sets_spend", "mediates", "belongs_to", "measured_by")
_STAGES = ("upper", "mid", "lower")


class MarketingGraph:
    """Declared structure of a brand's marketing. See the module docstring."""

    def __init__(self, outcome: str = "sales") -> None:
        self.g = nx.MultiDiGraph()
        self.outcome = outcome
        self.g.add_node(outcome, type="Outcome")

    # ------------------------------------------------------------- building
    def channel(self, name: str, stage: str = "lower", group: str | None = None,
                column: str | None = None) -> "MarketingGraph":
        """A paid channel. ``stage`` is its place in the funnel: upper, mid or lower."""
        if stage not in _STAGES:
            raise ValueError(f"stage must be one of {_STAGES}")
        self.g.add_node(name, type="Channel", stage=stage, column=column or name)
        self._edge(name, "drives", self.outcome)
        if group:
            self.g.add_node(group, type="Group")
            self._edge(name, "belongs_to", group)
        return self

    def driver(self, name: str, affects: list[str], column: str | None = None,
               modeled: bool = False, kind: str = "driver") -> "MarketingGraph":
        """A non-media driver and what it affects (channels and/or the outcome).

        ``column`` is the data column that measures it. ``modeled=True`` marks a
        driver the model handles without a column (yearly seasonality and trend).
        A driver with neither is unobserved.
        """
        self.g.add_node(name, type="Driver", column=column, modeled=bool(modeled), kind=kind)
        for a in affects:
            if a != self.outcome and self.g.nodes.get(a, {}).get("type") != "Channel":
                raise ValueError(f"{a!r} is not the outcome or a declared channel")
            self._edge(name, "drives" if a == self.outcome else "sets_spend", a)
        return self

    def event(self, name: str, affects: list[str], column: str | None = None) -> "MarketingGraph":
        """A dated event such as a launch or a competitor promotion (a driver of kind ``event``)."""
        return self.driver(name, affects, column=column, kind="event")

    def mediates(self, source: str, through: str) -> "MarketingGraph":
        """Part of ``source``'s effect arrives through ``through``: another channel (video
        lifting paid search) or a declared :meth:`mediator` (TV lifting branded search volume)."""
        self._need(source, "Channel")
        if not (self.g.nodes.get(through, {}).get("type") == "Channel" or self._is_mediator(through)):
            raise ValueError(f"{through!r} is not a declared channel or mediator")
        self._edge(source, "mediates", through)
        return self

    def mediator(self, name: str, sources: list[str], column: str | None = None,
                 confounds: list[str] | None = None) -> "MarketingGraph":
        """A variable that channels raise and that raises the outcome, such as branded search volume.

        ``sources`` are the channels that drive it (TV, online video); ``confounds``
        are channels whose spend follows it (paid search bidding on branded queries).
        ``column`` is the data column that measures it. In a single model the column
        becomes a control, which is right for the channels it confounds and removes
        the part of each source's effect that runs through it; :meth:`audit` says so,
        and :meth:`build_mediated_model` fits both paths.
        """
        self.driver(name, list(confounds or []) + [self.outcome], column=column, kind="mediator")
        for c in sources:
            self.mediates(c, name)
        return self

    def _is_mediator(self, name) -> bool:
        d = self.g.nodes.get(name, {})
        return d.get("type") == "Driver" and d.get("kind") == "mediator"

    def experiment(self, name: str, channel: str, roas: float, sd: float) -> "MarketingGraph":
        """A lift test or geo experiment: measured return on spend and its standard error."""
        self._need(channel, "Channel")
        self.g.add_node(name, type="Experiment", roas=float(roas), sd=float(sd))
        self._edge(channel, "measured_by", name)
        return self

    def propose(self, source: str, relation: str, target: str, by: str = "model", note: str = "") -> "MarketingGraph":
        """Add an edge as a proposal (for example from a language model). It is
        listed and described but ignored by :meth:`model_kwargs` and :meth:`audit`
        until :meth:`confirm` is called."""
        if relation not in RELATIONS:
            raise ValueError(f"relation must be one of {RELATIONS}")
        for n in (source, target):
            if n not in self.g:
                raise ValueError(f"unknown node {n!r}")
        self._edge(source, relation, target, status="proposed", by=by, note=note)
        return self

    def confirm(self, source: str, relation: str, target: str) -> "MarketingGraph":
        self.g.edges[source, target, relation]["status"] = "confirmed"
        return self

    def _edge(self, a, rel, b, status="confirmed", **attrs):
        self.g.add_edge(a, b, key=rel, relation=rel, status=status, **attrs)

    def _need(self, name, typ):
        if self.g.nodes.get(name, {}).get("type") != typ:
            raise ValueError(f"{name!r} is not a declared {typ.lower()}")

    # -------------------------------------------------------------- reading
    def _nodes(self, typ):
        return [n for n, d in self.g.nodes(data=True) if d.get("type") == typ]

    @property
    def channels(self) -> list[str]:
        return self._nodes("Channel")

    def _out(self, node, rel, confirmed=True):
        return [b for _, b, k, d in self.g.out_edges(node, keys=True, data=True)
                if k == rel and (d["status"] == "confirmed" or not confirmed)]

    def _in(self, node, rel, confirmed=True):
        return [a for a, _, k, d in self.g.in_edges(node, keys=True, data=True)
                if k == rel and (d["status"] == "confirmed" or not confirmed)]

    def confounders(self, channel: str) -> list[str]:
        """Drivers that both set this channel's spend and drive the outcome."""
        return [d for d in self._in(channel, "sets_spend") if self.outcome in self._out(d, "drives")]

    def edges(self) -> pd.DataFrame:
        """Every relation, one per row, with its status (confirmed or proposed)."""
        return pd.DataFrame([{"source": a, "relation": k, "target": b, "status": d["status"],
                              "by": d.get("by", ""), "note": d.get("note", "")}
                             for a, b, k, d in self.g.edges(keys=True, data=True)],
                            columns=["source", "relation", "target", "status", "by", "note"])

    def what_moves(self, node: str) -> pd.DataFrame:
        """Everything downstream of ``node`` and the chain of relations that connects it.

        The answer to "what else changes if this changes?", read from the declared
        relations (``belongs_to`` and ``measured_by`` are not causal and are skipped).
        """
        causal = nx.DiGraph()
        for a, b, k, d in self.g.edges(keys=True, data=True):
            if k in ("drives", "sets_spend", "mediates") and d["status"] == "confirmed":
                causal.add_edge(a, b, relation=k)
        rows = []
        if node in causal:
            for target in nx.descendants(causal, node):
                for path in nx.all_simple_paths(causal, node, target):
                    rows.append({"affected": target, "steps": len(path) - 1, "path": " -> ".join(
                        f"{path[i]} [{causal.edges[path[i], path[i + 1]]['relation']}]" for i in range(len(path) - 1)
                    ) + f" -> {target}"})
        return pd.DataFrame(rows, columns=["affected", "steps", "path"]).sort_values(["steps", "affected"],
                                                                                    ignore_index=True)

    # ------------------------------------------------------------ compiling
    def model_kwargs(self, df: pd.DataFrame | None = None) -> dict:
        """Settings for :class:`papilon.MMM` implied by the graph.

        Media are the channels; controls are the columns of every observed driver
        of the outcome; lift tests become ``roi_priors`` (several tests on one
        channel are pooled by inverse variance). With ``df``, missing columns
        raise instead of failing later.
        """
        media = [self.g.nodes[c]["column"] for c in self.channels]
        controls = []
        for d in self._nodes("Driver"):
            col = self.g.nodes[d]["column"]
            if col and self.outcome in self._out(d, "drives") and col not in controls:
                controls.append(col)
        priors = {}
        for c in self.channels:
            tests = [self.g.nodes[e] for e in self._out(c, "measured_by")]
            if tests:
                w = np.array([1 / t["sd"] ** 2 for t in tests])
                priors[self.g.nodes[c]["column"]] = (float(np.sum(w * [t["roas"] for t in tests]) / w.sum()),
                                                     float(np.sqrt(1 / w.sum())))
        if df is not None:
            missing = [c for c in media + controls + [self.outcome] if c not in df.columns]
            if missing:
                raise ValueError(f"columns declared in the graph but missing from the data: {missing}")
        return {"target": self.outcome, "media": media, "controls": controls, "roi_priors": priors}

    def carryover_candidates(self) -> dict[str, list[str]]:
        """Families for ``MMM.compare_carryover``: upper-funnel channels may peak after they run."""
        upper = [self.g.nodes[c]["column"] for c in self.channels if self.g.nodes[c]["stage"] == "upper"]
        out = {"all_geometric": []}
        if upper:
            out["upper_funnel_delayed"] = upper
        return out

    def build_model(self, df: pd.DataFrame, date_col: str, **kwargs):
        """A :class:`papilon.MMM` configured from the graph. ``kwargs`` override or add settings."""
        from .mmm import MMM
        kw = self.model_kwargs(df) | kwargs
        return MMM(df, date_col=date_col, **kw)

    def mediated_kwargs(self, df: pd.DataFrame | None = None) -> dict:
        """Settings for :class:`papilon.MediatedMMM` implied by the graph.

        Needs exactly one mediator with a data column and at least one channel that
        mediates through it. The mediator becomes the mediator model's target; the
        other observed drivers of the outcome stay controls of the outcome model.
        """
        meds = [d for d in self._nodes("Driver") if self._is_mediator(d) and self.g.nodes[d]["column"]]
        if len(meds) != 1:
            raise ValueError(f"mediated_kwargs needs exactly one mediator with a column; found {len(meds)}")
        med = meds[0]
        sources = [self.g.nodes[c]["column"] for c in self._in(med, "mediates")]
        if not sources:
            raise ValueError(f"no confirmed channel mediates through {med!r}")
        kw = self.model_kwargs(df)
        col = self.g.nodes[med]["column"]
        kw["controls"] = [c for c in kw["controls"] if c != col]
        return kw | {"mediator": col, "mediator_media": sources}

    def build_mediated_model(self, df: pd.DataFrame, date_col: str, **kwargs):
        """A :class:`papilon.MediatedMMM` configured from the graph. ``kwargs`` override or add settings."""
        from .mmm.mediated import MediatedMMM
        kw = self.mediated_kwargs(df) | kwargs
        return MediatedMMM(df, date_col=date_col, **kw)

    # -------------------------------------------------------------- auditing
    def audit(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """What the declared structure means for trusting each estimate.

        One row per finding, most serious first:

        ``unobserved_confounder``  a driver sets the channel's spend and drives the
            outcome, and there is no data for it. The channel's return is not
            identified from this data; the row says whether a lift test covers it.
        ``mediated``  part of a channel's effect arrives through another channel,
            so the model credits that part to the second channel.
        ``blocked_mediator``  part of a channel's effect arrives through a mediator
            that the single model holds fixed as a control, so that part is missing
            from the channel's estimate. :meth:`build_mediated_model` fits it.
        ``unmeasured_mediator``  part of a channel's effect arrives through a
            mediator with no data. The channel's estimate includes that part, but it
            cannot be separated or checked.
        ``missing_column``  a declared column is not in ``df``.
        ``weak_link``  (with ``df``) a declared, observed ``sets_spend`` or
            ``drives`` relation shows no linear association in the data.
        ``proposed``  an edge awaiting confirmation; it is not used.
        """
        rows = []
        add = lambda sev, issue, subject, detail: rows.append(
            {"severity": sev, "issue": issue, "subject": subject, "detail": detail})
        for c in self.channels:
            tested = bool(self._out(c, "measured_by"))
            for d in self.confounders(c):
                n = self.g.nodes[d]
                if not n["column"] and not n["modeled"]:
                    add("high" if not tested else "low", "unobserved_confounder", c,
                        f"{d} raises {c} spend and {self.outcome} together and has no data. "
                        + ("A lift test on this channel calibrates it." if tested else
                           f"{c}'s return is not identified from this data: run a lift test and add it "
                           f"with experiment(), or add a column for {d}."))
            for m in self._out(c, "mediates"):
                if self._is_mediator(m) and self.g.nodes[m]["column"]:
                    add("medium", "blocked_mediator", c,
                        f"part of {c}'s effect arrives through {m}, and {m} is a control in a single model, "
                        f"which holds it at its observed level: {c}'s estimate leaves out that part and is "
                        f"understated. Use build_mediated_model() for {c}'s total effect.")
                elif self._is_mediator(m):
                    add("info", "unmeasured_mediator", c,
                        f"part of {c}'s effect arrives through {m}, which has no data. {c}'s estimate includes "
                        f"that part but cannot separate it; add a column for {m} to measure both paths.")
                else:
                    add("medium", "mediated", c,
                        f"part of {c}'s effect arrives through {m}; the model credits that part to {m}, "
                        f"so {c} is understated and {m} overstated. Cutting {c} also lowers what {m} can earn.")
        for a, b, k, d in self.g.edges(keys=True, data=True):
            if d["status"] == "proposed":
                add("info", "proposed", f"{a} -> {b}", f"{k} proposed by {d.get('by') or 'unknown'}: "
                    f"{d.get('note') or 'no note'}. Not used until confirmed.")
        if df is not None:
            for n, d in self.g.nodes(data=True):
                col = d.get("column") if d.get("type") in ("Channel", "Driver") else None
                if col and col not in df.columns:
                    add("high", "missing_column", n, f"column {col!r} is not in the data")
            for dn in self._nodes("Driver"):
                col = self.g.nodes[dn]["column"]
                if not col or col not in df.columns:
                    continue
                for tgt in self._out(dn, "sets_spend") + self._out(dn, "drives"):
                    tcol = self.outcome if tgt == self.outcome else self.g.nodes[tgt]["column"]
                    if tcol not in df.columns or df[col].std() == 0 or df[tcol].std() == 0:
                        continue
                    r, p = stats.pearsonr(df[col].astype(float), df[tcol].astype(float))
                    if p > 0.10:
                        add("info", "weak_link", f"{dn} -> {tgt}",
                            f"declared, but the data shows no linear association (r = {r:+.2f}, p = {p:.2f}). "
                            "This is a screen: a real effect can hide behind other drivers.")
        order = {"high": 0, "medium": 1, "low": 2, "info": 3}
        out = pd.DataFrame(rows, columns=["severity", "issue", "subject", "detail"])
        return out.sort_values("severity", key=lambda s: s.map(order), kind="stable", ignore_index=True)

    # ------------------------------------------------------- identification
    def _causal_digraph(self) -> nx.DiGraph:
        G = nx.DiGraph()
        G.add_nodes_from(self.g.nodes)
        for a, b, k, d in self.g.edges(keys=True, data=True):
            if k in ("drives", "sets_spend", "mediates") and d["status"] == "confirmed":
                G.add_edge(a, b)
        return G

    def _observed(self, node) -> bool:
        d = self.g.nodes[node]
        return d.get("type") in ("Outcome", "Channel") or bool(d.get("column")) or bool(d.get("modeled"))

    def adjustment_set(self, channel: str, max_size: int = 5) -> dict:
        """What must be controlled for to read ``channel``'s total effect off the data.

        Applies the back-door criterion to the confirmed causal relations: a set of
        observed variables, none caused by the channel, that blocks every path from
        the channel to the outcome that starts with an arrow into the channel. Returns
        ``identified`` (whether such a set exists among observed variables), the
        smallest such ``set``, and the unobserved drivers that ``blocking`` the
        alternatives would have needed. Other channels count as observed.
        """
        self._need(channel, "Channel")
        G = self._causal_digraph()
        if self.outcome not in G or channel not in G:
            return {"identified": True, "set": [], "unobserved": []}
        desc = nx.descendants(G, channel)
        cands = [v for v in G.nodes if v not in desc and v not in (channel, self.outcome)
                 and self.g.nodes[v].get("type") in ("Channel", "Driver")]
        observed = [v for v in cands if self._observed(v)]
        H = G.copy()
        H.remove_edges_from(list(G.out_edges(channel)))
        sep = getattr(nx, "is_d_separator", None) or nx.d_separated
        for size in range(min(max_size, len(observed)) + 1):
            for S in combinations(observed, size):
                if sep(H, {channel}, {self.outcome}, set(S)):
                    return {"identified": True, "set": list(S), "unobserved": []}
        for size in range(min(max_size, len(cands)) + 1):
            for S in combinations(cands, size):
                if sep(H, {channel}, {self.outcome}, set(S)):
                    return {"identified": False, "set": [v for v in S if self._observed(v)],
                            "unobserved": [v for v in S if not self._observed(v)]}
        return {"identified": False, "set": [], "unobserved": []}

    def identification(self) -> pd.DataFrame:
        """One row per channel: is its effect identified from observed data, and controlling for what."""
        rows = []
        for c in self.channels:
            r = self.adjustment_set(c)
            tested = bool(self._out(c, "measured_by"))
            rows.append({"channel": c, "identified": r["identified"], "adjust_for": ", ".join(r["set"]) or "nothing",
                         "unobserved": ", ".join(r["unobserved"]), "lift_test": tested})
        return pd.DataFrame(rows)

    def check_against_data(self, df: pd.DataFrame, alpha: float = 0.01, max_cond: int = 3,
                           propose_new: bool = False) -> pd.DataFrame:
        """Compare the declared graph with what causal discovery finds in the data.

        Runs :func:`papilon.discovery.discover_structure` on the observed columns
        (trend and season removed, outcome in the last tier) and lists declared
        relations the data does not support and dependencies the data shows that
        nobody declared. Relations from channels to the outcome are left to the
        marketing mix model: linear tests miss carried-over, saturating effects, so
        their absence here is not evidence against them. With ``propose_new=True`` the
        undeclared dependencies are added as proposed edges.
        """
        from .discovery import discover_structure
        col_of = {n: (self.outcome if n == self.outcome else self.g.nodes[n].get("column"))
                  for n in self.g.nodes if self.g.nodes[n].get("type") in ("Outcome", "Channel", "Driver")}
        col_of = {n: c for n, c in col_of.items() if c and c in df.columns}
        node_of = {c: n for n, c in col_of.items()}
        found = discover_structure(df, list(col_of.values()), alpha=alpha, max_cond=max_cond,
                                   tiers={self.outcome: 1} | {c: 0 for c in col_of.values() if c != self.outcome})
        declared = {frozenset((col_of[a], col_of[b])) for a, b in self._causal_digraph().edges
                    if a in col_of and b in col_of
                    and not (b == self.outcome and self.g.nodes[a].get("type") == "Channel")}
        seen = {frozenset((a, b)) for a, b in found.edges}
        rows = []
        for e in sorted(declared - seen, key=sorted):
            a, b = sorted(e)
            rows.append({"finding": "declared_not_supported", "between": f"{node_of[a]} - {node_of[b]}",
                         "detail": "declared, but independent once other variables are accounted for "
                                   f"(separated by: {', '.join(found.graph['sepsets'].get((a, b), found.graph['sepsets'].get((b, a), []))) or 'nothing'})"})
        media_out = {frozenset((col_of[c], self.outcome)) for c in self.channels if c in col_of}
        for e in sorted(seen - declared - media_out, key=sorted):
            a, b = sorted(e)
            und = found.edges[a, b]["undirected"] if found.has_edge(a, b) else found.edges[b, a]["undirected"]
            src, dst = (a, b) if found.has_edge(a, b) and not und else (b, a) if not und else (a, b)
            rows.append({"finding": "undeclared_dependence", "between": f"{node_of[src]} {'-' if und else '->'} {node_of[dst]}",
                         "detail": f"dependent in the data (p = {found.edges[src, dst]['p_value']:.3g}) but not declared"})
            if propose_new and not und:
                rel = "drives" if node_of[dst] == self.outcome else (
                    "sets_spend" if self.g.nodes[node_of[src]].get("type") == "Driver" else "mediates")
                if self.g.nodes[node_of[dst]].get("type") in ("Channel", "Outcome"):
                    try:
                        self.propose(node_of[src], rel, node_of[dst], by="pc", note="found by causal discovery")
                    except ValueError:
                        pass
        return pd.DataFrame(rows, columns=["finding", "between", "detail"])

    # ------------------------------------------------------------ exporting
    def to_dict(self) -> dict:
        """Plain-data form, also the input to ``pycausalsim.futures.worlds_from_graph``."""
        return {"outcome": self.outcome,
                "nodes": [{"id": n, **d} for n, d in self.g.nodes(data=True)],
                "edges": [{"source": a, "target": b, **d} for a, b, _, d in self.g.edges(keys=True, data=True)]}

    @classmethod
    def from_dict(cls, data: dict) -> "MarketingGraph":
        out = cls(data["outcome"])
        for n in data["nodes"]:
            n = dict(n)
            out.g.add_node(n.pop("id"), **n)
        for e in data["edges"]:
            e = dict(e)
            a, b = e.pop("source"), e.pop("target")
            out.g.add_edge(a, b, key=e["relation"], **e)
        return out

    def to_jsonld(self) -> str:
        """JSON-LD using the Vector1 marketing vocabulary, for use beside a wider ontology."""
        ctx = {"@vocab": NAMESPACE, "id": "@id", "type": "@type"}
        items = []
        for n, d in self.g.nodes(data=True):
            item = {"id": f"_:{n}", "type": d["type"], "name": n}
            item |= {k: v for k, v in d.items() if k != "type" and v is not None}
            for _, b, k, ed in self.g.out_edges(n, keys=True, data=True):
                item.setdefault(k, []).append({"id": f"_:{b}", "status": ed["status"]})
            items.append(item)
        return json.dumps({"@context": ctx, "@graph": items}, indent=2)

    def describe(self) -> str:
        """The graph in plain sentences: grounding text for a person or a language model."""
        lines = [f"Outcome: {self.outcome}."]
        for c in self.channels:
            n = self.g.nodes[c]
            grp = self._out(c, "belongs_to")
            s = f"Channel {c}: {n['stage']}-funnel" + (f", in group {grp[0]}" if grp else "") + "."
            conf = self.confounders(c)
            if conf:
                s += " Confounded by " + ", ".join(
                    f"{d} ({'observed' if self.g.nodes[d]['column'] else 'modeled' if self.g.nodes[d]['modeled'] else 'UNOBSERVED'})"
                    for d in conf) + "."
            for m in self._out(c, "mediates"):
                s += f" Part of its effect arrives through {m}."
            for e in self._out(c, "measured_by"):
                t = self.g.nodes[e]
                s += f" Lift test {e}: ROAS {t['roas']:.2f} (se {t['sd']:.2f})."
            lines.append(s)
        for d in self._nodes("Driver"):
            n = self.g.nodes[d]
            state = f"column {n['column']}" if n["column"] else "modeled" if n["modeled"] else "no data"
            label = {"event": "Event", "mediator": "Mediator"}.get(n["kind"], "Driver")
            src = self._in(d, "mediates") if n["kind"] == "mediator" else []
            lines.append(f"{label} {d} ({state})" + (f", raised by {', '.join(src)}," if src else "")
                         + " affects " + ", ".join(self._out(d, "sets_spend") + self._out(d, "drives")) + ".")
        prop = self.edges().query("status == 'proposed'")
        for _, r in prop.iterrows():
            lines.append(f"PROPOSED, not confirmed: {r.source} {r.relation} {r.target}.")
        return "\n".join(lines)
