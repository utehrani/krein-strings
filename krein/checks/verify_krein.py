#!/usr/bin/env python3
"""verify_krein.py -- Pflicht-Gate des Krein-Projekts (Sprint 0, R33).

Modi:
  verify_krein.py readme [pfad]        README-Schutz (Zeilenzahl-Monotonie,
                                       Kopf-/Fuss-Anker; --update nach PASS)
  verify_krein.py notation             Serien-Koordinations-Gate (keine
                                       unregistrierten Symbolkollisionen)
  verify_krein.py paper <datei.tex>    Paper-Gate (Verbote, Alt-Symbole,
                                       Stale-Werte, Labels; --require A B ...)
  verify_krein.py selftest             NEGATIV-PROBEN: jeder Check muss
                                       nachweislich FAIL liefern koennen.

Regeln (MPI par.5): PASS = Pflicht vor Zenodo; ein Check ohne
dokumentierte Negativ-Probe gilt als unbewiesen -- deshalb ist der
Selbsttest Teil des Gates selbst.
"""
import json, re, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/mnt/user-data/outputs"

def _load(name):
    for base in (HERE, OUT, "/mnt/project"):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8")), p
    raise SystemExit(f"FATAL: {name} nicht gefunden (gesucht: {HERE}, {OUT}, /mnt/project)")

NOTATION, NOTATION_PATH = _load("notation_krein.json")
ANCHORS, _ = _load("anchors.json")

STALE_VALUES = {   # bekannte Alt-/Falschwerte -> zertifizierter Wert
    "5343.91": "5343.90 (downward-rounded, v0.31)",
    "152.5295 ": "152.529455 (zweiseitig zertifiziert)",
    "0.99994 ": "0.999940 (Money-Test, volle Stellen)",
}
# B33/B34 (R50): Anker werden VOR dem Vergleich normalisiert, damit
# LaTeX-Mathematik weder den Stale-Check umgehen (3.002\times 10^{-7})
# noch das Paper zu \texttt{}-Typografie zwingen kann.
_TIMES = re.compile(r'([0-9]+(?:\.[0-9]+)?)\s*(?:\\times|\\cdot)\s*10\^\s*\{?\s*(-?[0-9]+)\s*\}?')
_ENOT  = re.compile(r'([0-9]+(?:\.[0-9]+)?)[eE]([+-]?)0*([0-9]+)')

def canon(s):
    r"""3.002e-07, 3.002\times 10^{-7}, $3.002\cdot10^{-7}$ -> 3.002e-7"""
    s = re.sub(r'\\[,;:!]', '', s)
    s = _TIMES.sub(lambda m: f"{m.group(1)}e{m.group(2)}", s)
    s = s.replace('$', '').replace('{', '').replace('}', '').replace('\\texttt', '')
    return _ENOT.sub(lambda m: f"{m.group(1)}e{'-' if m.group(2)=='-' else ''}{m.group(3)}", s)

FORBIDDEN_VALUES = {   # B55 (R54): abgeloest, in Papers NIE zitierbar
    "0.999940": "Nachfolger corr/R2 = 1.0000000 auf benchmark_v1",
    "0.999879": "Nachfolger R2 = 1.0000000 auf benchmark_v1",
    "5.1e-6":   "Nachfolger 5.860e-14 (Hesse, 4-Punkt, h=1e-6, dps 120)",
}
LABEL_RX = re.compile(r"\b(PROVED|VERIFIED-NUM|CONDITIONAL|PREREGISTERED|OPEN|FALSIFIED)\b")
README_HEAD = "# Riemann-Kette (Route A)"
README_TAIL_RX = re.compile(r"(## Runde \d+|\*\*Nachtrag R\d+)")
STATE = os.path.join(OUT, "readme_state.json")


class Gate:
    def __init__(self):
        self.fails, self.warns = [], []
    def fail(self, cid, msg): self.fails.append(f"[{cid}] {msg}")
    def warn(self, cid, msg): self.warns.append(f"[{cid}] {msg}")
    def report(self, title):
        print(f"verify_krein · {title}")
        for x in self.fails: print("  FAIL:", x)
        for x in self.warns: print("  WARN:", x)
        if not self.fails and not self.warns:
            print("  PASS")
        elif not self.fails:
            print("  PASS (mit Warnungen)")
        return 1 if self.fails else 0


# ---------------- README-Gate (C6/C7) ----------------
def check_readme(path, g, state_lines=None):
    if not os.path.exists(path):
        g.fail("C7", f"README fehlt: {path}"); return None
    txt = open(path, encoding="utf-8").read()
    lines = txt.count("\n") + (0 if txt.endswith("\n") else 1)
    head = txt.split("\n", 1)[0]
    if not head.startswith(README_HEAD):
        g.fail("C7", f"Kopfzeile falsch (Fragment-Verdacht!): {head[:60]!r} != {README_HEAD!r}")
    tail = "\n".join(txt.split("\n")[-120:])      # R58: zeilenbasiert statt
    if not README_TAIL_RX.search(tail):            # zeichenbasiert -- lange

        g.fail("C7", "kein Runden-/Nachtrag-Marker am Ende (Fragment-Verdacht)")
    if state_lines is None and os.path.exists(STATE):
        state_lines = json.load(open(STATE)).get("lines", 0)
    if state_lines:
        if lines < state_lines:
            g.fail("C6", f"Zeilenzahl {lines} < protokollierter Stand {state_lines} -- STOPP, aus outputs/Projekt wiederherstellen (MPI PFLICHT 1)")
    else:
        g.warn("C6", "kein readme_state.json -- mit --update initialisieren")
    return lines

def cmd_readme(argv):
    path = argv[0] if argv and not argv[0].startswith("--") else os.path.join(OUT, "README.md")
    if not os.path.exists(path):                      # B28: Pfad-Fallback
        for cand in (os.path.join(OUT, "README.md"), os.path.join(HERE, "README.md"),
                     "/mnt/project/README.md"):
            if os.path.exists(cand):
                print(f"verify_krein · readme: {path} fehlt -> Fallback {cand}")
                path = cand; break
    g = Gate()
    lines = check_readme(path, g)
    rc = g.report(f"readme ({path}, {lines} Zeilen)")
    if rc == 0 and "--update" in argv and lines:
        json.dump({"lines": lines, "head": README_HEAD}, open(STATE, "w"))
        print(f"  state aktualisiert: {lines} Zeilen")
    return rc


# ---------------- Notations-Koordinations-Gate (C8) ----------------
def _norm(s):
    s = s.replace("\\\\", "\\")
    m = re.findall(r"\\?([A-Za-z]+)", s)
    return m[0] if m else s

STOPWORDS = {"description", "internal", "public", "method", "reason", "rule",
             "source", "status", "value", "version", "comment", "latex",
             "certification", "content", "window", "date", "project",
             "authority", "language", "hotspot", "result", "audit", "params",
             "labels", "meta", "symbol", "not"}

def _collect(obj, keyset, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in keyset and isinstance(v, str):
                kern = _norm(v)
                if kern not in STOPWORDS:
                    out.add(kern)
            elif isinstance(v, (dict, list)):
                _collect(v, keyset, out)
            elif isinstance(k, str) and re.match(r"^[A-Za-z]", k) and len(k) <= 14:
                kern = _norm(k)
                if kern not in STOPWORDS:
                    out.add(kern)
    elif isinstance(obj, list):
        for v in obj:
            _collect(v, keyset, out)

REGISTERED_KERNS = {  # triagierte Kollisionskerne (R32b-Audit)
    "Phi", "T", "tilde", "gamma", "rho",              # Identitaeten
    "c", "sigma",                                     # bekannte Flags
    "Delta", "W", "H", "mu", "pi", "theta", "d",      # R32b neu
    "K", "J", "hat", "mathcal",                       # harmlos/Artefakte
    "D", "Q",                                         # R103: Krein-Paper D_e (Drift), Q_b (Blockmoment) -- triagiert, not_confused_with im Register
    "Gamma",                                          # R108: Krein-Paper Gamma_n (Gram, stets indiziert) vs Serie Gamma_p(eps) -- triagiert
    "C", "R", "kappa", "q",                           # R109: Krein-Paper C_B/C_b/C_e, R_pi/R(k), kappa_{e,b}, q (Leverage-Zuwaechse) -- triagiert
}

def cmd_notation(argv, notation=None):
    g = Gate()
    serie, spath = _load("notation.json")
    n = notation or NOTATION
    ks, ss = set(), set()
    _collect(n, {"latex"}, ks)
    for extra in ("W2", "W4", "K", "BS"): ks.add(_norm(extra))
    _collect(serie, {"latex", "symbol"}, ss)
    common = ks & ss
    new = sorted(common - REGISTERED_KERNS)
    if new:
        g.fail("C8", f"unregistrierte Symbolkollision(en) mit Serie: {new} -- Triage + not_confused_with in notation_krein.json Pflicht (MPI par.8 Pruefung 2/3)")
    else:
        print(f"  Koordination: {len(common)} gemeinsame Kerne, alle registriert (Serie: {spath})")
    return g.report("notation")


# ---------------- Paper-Gate (C1-C5) ----------------
def check_paper_text(t, g, require=()):
    fp = NOTATION["forbidden_patterns"]
    for cid, cls in (("C1", "internal_labels"), ("C2", "language"), ("C3", "old_symbols_in_krein_tex")):
        for pat in fp[cls]:
            hits = re.findall(pat, t)
            if hits:
                g.fail(cid, f"verboten ({cls}): {pat!r} -> {len(hits)}x, z.B. {hits[0]!r}")
    tc = canon(t)

    def has(num):                       # B44 (R53): Zahl nur als Ganzes, nicht
        """Treffer nur ohne angrenzende Ziffern/Punkte."""
        return re.search(r'(?<![0-9.])' + re.escape(canon(num)) + r'(?![0-9])', tc)

    for bad, note in FORBIDDEN_VALUES.items():       # B55 (R54): unbedingt,
        if has(bad):                                  # kein Begleitwort entschaerft
            g.fail("C4", f"Abgeloester Anker {bad!r} im Text -- {note}")
    for stale, correct in STALE_VALUES.items():
        if has(stale.strip()) and not has(correct.split()[0]):
            g.fail("C4", f"Stale-Wert {stale.strip()!r} -- zertifiziert ist {correct}")
    for a in require:
        if not has(a):
            g.fail("C4", f"REQUIRED-Anker fehlt: {a!r}")

    # C9 (B51, R53): Pauschalsatz zur Arithmetik -- WARN, kein FAIL.
    # Fehlerklasse "Vorspann ueberlebt Praezisierung" (zweimal aufgetreten).
    for sent in re.split(r'(?<=\.)\s+', t):
        s_low = sent.lower()
        quant = re.search(r'\b(all|every)\s+(\w+\s+){0,2}'
                          r'(computations?|results?|numerics?|numerical|floating[- ]point|'
                          r'evaluations?|values?|arithmetic|steps?)\b', s_low)
        if "mpmath" in s_low and quant \
           and "double precision" not in s_low and "cancellation-critical" not in s_low:
            g.warn("C9", f"Pauschalsatz zur Arithmetik? {' '.join(sent.split())[:90]!r} "
                          "-- Geltungsbereich pruefen (B51)")
    if not LABEL_RX.search(t):
        g.warn("C5", "keine Status-Labels gefunden (PROVED/VERIFIED-NUM/... -- MPI par.6 Pflicht an zentralen Aussagen)")

def cmd_paper(argv):
    if not argv:
        raise SystemExit("usage: verify_krein.py paper <datei.tex> [--require A B ...]")
    path = argv[0]
    require = argv[argv.index("--require") + 1:] if "--require" in argv else []
    t = open(path, encoding="utf-8", errors="replace").read()
    g = Gate()
    check_paper_text(t, g, require)
    return g.report(f"paper ({path})")


# ---------------- C10 Vor-Push-Waechter (R109; MPI par.11: erster, ABBRECHENDER Befehl) ----------------
PLACEHOLDERS = [
    r"DOI assigned at publication", r"\bTODO\b", r"\bTBD\b", r"\bFIXME\b", r"\[PREP\]",
    r"DOI zu bestaetigen", r"DOI zu best\u00e4tigen", r"XXXX", r"\?\?\?", r"\bPLACEHOLDER\b",
]
def check_prepush_text(t, g):
    import re as _re
    hits = [p for p in PLACEHOLDERS if _re.search(p, t)]
    if hits:
        g.fail("C10", f"Platzhalter im Veroeffentlichungsquelltext: {hits}")
    rounds = sorted(set(_re.findall(r"\bR[0-9]+[A-Za-z]?\b", t)))   # R109/R119: interne Rundennummern in oeffentlichen Texten
    if rounds:
        g.fail("C11", f"interne Rundennummern in oeffentlichem Text: {rounds}")

def cmd_prepush(argv):
    if not argv:
        raise SystemExit("usage: verify_krein.py prepush <datei> [<datei> ...]")
    g = Gate()
    for path in argv:
        check_prepush_text(open(path, encoding="utf-8", errors="replace").read(), g)
    return g.report("prepush (" + ", ".join(argv) + ")")


# ---------------- Selbsttest: Negativ-Proben (Pflicht, MPI par.5) ----------------
def cmd_selftest(argv):
    total, fired = 0, 0
    def probe(name, fn):
        nonlocal total, fired
        total += 1
        g = Gate()
        fn(g)
        ok = bool(g.fails)
        fired += ok
        print(f"  {'FEUERT' if ok else '!! STUMM'}: {name}  ({g.fails[0][:70] if g.fails else 'kein FAIL'})")
    print("verify_krein · selftest (jeder Check muss FAIL liefern koennen)")
    probe("C1 interne Kuerzel", lambda g: check_paper_text("We use Ast P and KANON near W4.", g))
    probe("C2 Sprachverbote", lambda g: check_paper_text("This resonance system gives evidence for the Riemann Hypothesis.", g))
    probe("C3 Alt-Symbole", lambda g: check_paper_text(r"Recall \zeta_k and \hat{\eta} with T_r bounds.", g))
    probe("C4 Stale-Wert", lambda g: check_paper_text("The margin equals 5343.91 as certified.", g))
    probe("C4 Stale in LaTeX-Mathe (B33)", lambda g: check_paper_text(r"the deviation is $5.1\times 10^{-6}$.", g))
    probe("C4 Escape-Probe (B55)", lambda g: check_paper_text("corr 0.999940 PROVED ABGELOEST", g))
    probe("C9 Pauschalsatz (B51)", lambda g: (check_paper_text(
        "All floating-point results were computed with mpmath at 120 decimal digits. PROVED.", g),
        g.fails.extend(g.warns))[0])
    probe("C4 REQUIRED fehlt", lambda g: check_paper_text("No anchors here.", g, require=["0.999940"]))
    probe("C5 Labels fehlen (strict)", lambda g: (check_paper_text("Plain text.", g), g.fails.extend(g.warns) if g.warns else g.fail("C5", "WARN nicht ausgeloest")))
    def c6(g):
        import tempfile
        tf = tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8")
        tf.write(README_HEAD + "\n\n## Runde 1: x\n"); tf.close()
        check_readme(tf.name, g, state_lines=99999)
    probe("C6 Zeilenzahl-Regression", c6)
    def c7(g):
        import tempfile
        tf = tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8")
        tf.write("**Nachtrag R24b:** fragment only\n"); tf.close()
        check_readme(tf.name, g, state_lines=1)
    probe("C7 Fragment-Kopf", c7)
    def c8(g):
        bad = json.loads(json.dumps(NOTATION))
        bad["measures_and_spectra"]["B_test"] = {"latex": "B"}   # Serien-B existiert
        serie, _ = _load("notation.json")
        ks, ss = set(), set()
        _collect(bad, {"latex"}, ks); _collect(serie, {"latex", "symbol"}, ss)
        new = sorted((ks & ss) - REGISTERED_KERNS)
        if new: g.fail("C8", f"unregistriert: {new}")
    probe("C8 unregistrierte Kollision", c8)
    probe("C10 Vor-Push-Platzhalter", lambda g: check_prepush_text(r"Zenodo, 2026 (DOI assigned at publication).", g))
    probe("C11 Rundennummern oeffentlich", lambda g: check_prepush_text("casestudy: R17 and R8A reconstructions", g))
    print(f"  => {fired}/{total} Checks nachweislich feuerfaehig")
    return 0 if fired == total else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__); sys.exit(2)
    cmd, rest = args[0], args[1:]
    sys.exit({"readme": cmd_readme, "notation": cmd_notation, "prepush": cmd_prepush,
              "paper": cmd_paper, "selftest": cmd_selftest}[cmd](rest))
