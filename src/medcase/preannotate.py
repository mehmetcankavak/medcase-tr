"""Rule-based pre-annotator following annotation guideline v1.

Used two ways:
1. To pre-label documents in Label Studio; a human then reviews and corrects them.
2. As the simplest baseline in the NER comparison (rules vs CRF vs BiLSTM-CRF vs BERTurk).

Matching works on tokens from `medcase.tokenize`. A lexicon entry is a sequence of
lowercase stems; a token matches a stem if it starts with it and the remaining suffix is
short (Turkish case/possessive endings). Consonant softening (k→ğ, ç→c, t→d, p→b) is handled.
The longest match wins, so "Genel Cerrahi konsültasyonu" is İŞLEM, not BİRİM + İŞLEM.
"""
import re

from .tokenize import tokenize

MAX_SUFFIX = 6

LEXICON: dict[str, list[str]] = {
    "BİRİM": [
        "acil servis", "genel cerrahi servis", "genel cerrahi polikliniğ", "dahiliye servis",
        "dahiliye polikliniğ", "dahili yoğun bakım ünite", "nöroloji servis", "ortopedi servis",
        "ortopedi ve travmatoloji kliniğ", "kadın doğum servis", "kadın doğum polikliniğ",
        "kadın hastalıkları ve doğum servis", "kadın hastalıkları ve doğum kliniğ",
        "koroner yoğun bakım ünite", "anjiyografi ünite", "radyoloji bölüm", "biyokimya laboratuvar",
        "mikrobiyoloji laboratuvar", "başhekimlik", "ameliyathane", "yoğun bakım", "kardiyoloji kliniğ",
        "enfeksiyon kontrol komite", "aile sağlığı merkez", "doğum salon", "kateter laboratuvar",
        "kuzeykent devlet hastane",
    ],
    "KİŞİ_ROLÜ": [
        "hasta", "hasta yakın", "refakatçi", "hemşire", "sorumlu hemşire", "uygulayan hemşire",
        "nöbetçi hemşire", "gece nöbetçi hemşire", "acil servis hemşire", "dahiliye servisi hemşire",
        "nöroloji servisi gece nöbetçi hemşire", "hekim", "nöbetçi hekim", "pratisyen hekim",
        "servis hekim", "asistan hekim", "dahiliye asistan hekim", "uzman hekim", "sorumlu uzman hekim",
        "sorumlu hekim", "acil servis nöbetçi hekim", "kardiyoloji nöbetçi hekim", "kardiyoloji hekim",
        "acil tıp uzman", "radyoloji uzman", "genel cerrahi uzman", "dahiliye uzman", "kardiyoloji uzman",
        "ortopedi uzman", "mikrobiyoloji uzman", "kadın hastalıkları ve doğum uzman",
        "laboratuvar sorumlu", "muhakkik", "bilirkişi", "hasta bakım personel",
        "triaj sağlık memur", "sağlık memur",
    ],
    "İŞLEM": [
        "muayene", "fizik muayene", "tetkik", "tam kan sayım", "crp", "biyokimya", "bt",
        "kontrastlı batın bt", "kontrastlı tüm batın bt", "kontrastsız kranial bt", "kranial bt",
        "tomografi", "kan tahlil", "ultrason", "yüzeyel doku ultrason", "laparotomi", "apendektomi",
        "batın lavaj", "konsültasyon", "genel cerrahi konsültasyon", "kadın doğum konsültasyon",
        "ortopedi konsültasyon", "yoğun bakım konsültasyon", "kardiyoloji konsültasyon",
        "anestezi ve kardiyoloji konsültasyon", "ameliyat", "acil ameliyat", "sevk", "taburcu", "yatış",
        "pansuman", "patoloji", "akciğer grafi", "grafi", "kalça grafi", "pelvis ve sağ kalça grafi",
        "ekg", "troponin", "troponin ı", "yüksek duyarlı troponin ı", "ck-mb", "glukoz", "kreatinin",
        "potasyum", "ekokardiyografi", "koroner anjiyografi", "anjiyo", "anjiyografi",
        "primer perkütan koroner girişim", "perkütan koroner girişim", "balon dilatasyon", "triaj",
        "kardiyotokografi", "sezaryen", "pfannenstiel kesi", "spinal anestezi", "genel anestezi",
        "lokal anestezi", "apse drenaj", "debridman", "kültür", "antibiyogram", "cilt traksiyon",
        "parsiyel kalça protez", "bipolar hemiartroplasti", "stent", "vizit", "lökosit", "kalp grafi", "kalça ameliyat", "alt segment transvers kesi",
    ],
    "TANI": [
        "karın ağrı", "ağrı", "bulantı", "kusma", "ateş", "yüksek ateş", "akut gastroenterit",
        "gastroenterit", "mide üşütme", "apandisit", "akut apandisit", "perfore apandisit",
        "perfore akut apandisit", "akut flegmonöz ve perfore apandisit", "peritonit", "lokal peritonit",
        "apse", "pelvik apse", "erken pelvik apse", "cilt altı apse", "perforasyon", "defans", "rebound",
        "hassasiyet", "apendikolit", "serbest sıvı", "zatürre", "nefes darlık", "kızarıklık", "döküntü",
        "öksürük", "balgam", "pnömoni", "toplum kökenli pnömoni", "konsolidasyon", "raller",
        "tip 2 diabetes mellitus", "anafilaksi", "ilaca bağlı anafilaksi", "ürtiker", "ödem", "kaşıntı",
        "alerji", "penisilin alerji", "inme", "hemiparezi", "sol hemiparezi", "konfüzyon",
        "sağ orta serebral arter infarkt", "infarkt", "subakut infarkt", "kırık", "deplase kırık",
        "femur boyun kırık", "sağ femur boyun kırık", "osteopeni", "kanama", "kontüzyon",
        "kafatası kırık", "dış rotasyon", "kısalık", "göğüs ağrı", "mide yanma", "kalp kriz", "terleme",
        "koroner arter hastalık", "akut anterior st elevasyonlu miyokard enfarktüs",
        "st elevasyon", "stemi", "akut anterior stemi", "hipokinezi", "total tıkanıklık", "plak",
        "miyokard hasar", "darlık", "fetal distres", "geç deselerasyon", "akıntı", "pürülan akıntı",
        "endurasyon", "ısı artış", "cerrahi alan enfeksiyon", "sezaryen sonrası cerrahi alan enfeksiyon",
        "yara enfeksiyon", "iltihap", "mrsa", "koleksiyon", "sıvı koleksiyon", "staphylococcus aureus",
        "metisilin direnc", "enfeksiyon", "yaralanma", "solunum sıkıntı", "kalp kası hasar", "serbest hava", "yağ dokusu kirlenme", "kan kayb",
    ],
    "İLAÇ": [
        "parasetamol", "metoklopramid", "seftriakson", "metronidazol", "tramadol",
        "amoksisilin-klavulanat", "amoksisilin", "levofloksasin", "ampisilin-sulbaktam", "ampisilin",
        "adrenalin", "metilprednizolon", "feniramin", "moksifloksasin", "metformin", "enoksaparin",
        "asetilsalisilik asit", "atorvastatin", "klopidogrel", "heparin", "sefazolin", "vankomisin",
        "klindamisin", "trimetoprim-sulfametoksazol", "linezolid", "penisilin",
    ],
}

TIME_WORDS = ["sabah", "akşam", "gece", "öğleden sonra", "gece yarıs"]
RELATIVE_DATES = ["ertesi gün", "aynı gün", "aynı akşam", "aynı gece", "o gece"]

# Token prefixes that look like a stem but are another word.
# Words that start like a stem but are a different word: "hastane" is not "hasta".
BLOCKED_PREFIXES = {"hasta": ("hastane", "hastalık", "hastalığ")}
BLOCKED_PHRASES = [["ağrı", "kesici"], ["ağrı", "skor"], ["travmatik", "patoloji"]]

DATE_RE = re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}(?:['’]\w+)?$")
TIME_RE = re.compile(r"^\d{1,2}:\d{2}(?:['’]\w+)?$")
YEAR_RE = re.compile(r"^(19|20)\d{2}$")
NUMBER_RE = re.compile(r"^\d+(?:[.,/]\d+)*$")
DOSE_UNITS = {"mg", "g", "iu", "µg", "ml", "l", "mcg"}
ROUTES = {"iv", "ıv", "ım", "im", "oral", "subkütan", "sc"}
SOFTEN = {"k": "ğ", "ç": "c", "t": "d", "p": "b"}


def lower_tr(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def _stem_forms(stem: str) -> list[str]:
    forms = [stem]
    if stem[-1] in SOFTEN:
        forms.append(stem[:-1] + SOFTEN[stem[-1]])
    return forms


def _variants(token: str) -> set[str]:
    """Turkish and plain lowercase: "STEMI" must match "stemi", "İLAÇ" must match "ilaç"."""
    t = token.replace("’", "'")
    return {lower_tr(t), t.lower().replace("i̇", "i")}


def _token_matches(token: str, stem: str, last: bool) -> bool:
    for t in _variants(token):
        if t.startswith(BLOCKED_PREFIXES.get(stem, ())):
            continue
        if not last and t == stem:
            return True
        if any(t.startswith(f) and len(t) - len(f) <= MAX_SUFFIX for f in _stem_forms(stem)):
            return True
    return False


def _is_dose_part(token: str) -> bool:
    return bool(NUMBER_RE.match(token)) or token == "/" or bool(_variants(token) & (DOSE_UNITS | ROUTES))


def _compile():
    entries = []
    for label, phrases in LEXICON.items():
        for p in phrases:
            entries.append((p.split(), label))
    for p in TIME_WORDS:
        entries.append((p.split(), "SAAT"))
    for p in RELATIVE_DATES:
        entries.append((p.split(), "TARİH"))
    entries.sort(key=lambda e: -len(e[0]))
    return entries


ENTRIES = _compile()


def _body_start(text: str) -> int:
    """Header lines (hospital, unit, document title) end at the first blank line."""
    i = text.find("\n\n")
    return i + 2 if i >= 0 else 0


def preannotate(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, label) character spans."""
    toks = tokenize(text)
    body = _body_start(text)
    words = [lower_tr(t) for t, _, _ in toks]
    spans: list[tuple[int, int, str]] = []
    i = 0
    while i < len(toks):
        tok, start, _ = toks[i]
        if start < body:
            i += 1
            continue
        blocked = next((bp for bp in BLOCKED_PHRASES
                        if all(words[i + k].startswith(bp[k]) for k in range(len(bp)) if i + k < len(words))
                        and i + len(bp) <= len(words)), None)
        if blocked:
            i += len(blocked)
            continue
        if DATE_RE.match(tok) or (YEAR_RE.match(tok) and i + 1 < len(toks) and words[i + 1].startswith("yıl")):
            spans.append((start, toks[i][2], "TARİH"))
            i += 1
            continue
        if TIME_RE.match(tok):
            spans.append((start, toks[i][2], "SAAT"))
            i += 1
            continue
        matched = None
        for stems, label in ENTRIES:
            n = len(stems)
            if i + n > len(toks):
                continue
            if all(_token_matches(toks[i + k][0], stems[k], k == n - 1) for k in range(n)):
                matched = (n, label)
                break
        if matched is None:
            i += 1
            continue
        n, label = matched
        end_idx = i + n
        # A vital sign followed by its value ("Ateş 37,4 °C") is a measurement, not a finding.
        if label == "TANI" and words[i] == "ateş" and end_idx < len(toks) and NUMBER_RE.match(toks[end_idx][0]):
            i = end_idx
            continue
        # Dose and route belong to the drug span: "seftriakson 2 g IV".
        if label == "İLAÇ":
            j = end_idx
            while j < len(toks) and _is_dose_part(toks[j][0]):
                j += 1
                if _variants(toks[j - 1][0]) & ROUTES:
                    break  # the route ends the dose: "IV 12 saatte bir" keeps "12" out
            while j > end_idx and toks[j - 1][0] == "/":
                j -= 1
            end_idx = j
        spans.append((start, toks[end_idx - 1][2], label))
        i = end_idx
    return spans


def to_labelstudio_result(text: str, spans: list[tuple[int, int, str]]) -> list[dict]:
    return [{"id": f"r{k}", "from_name": "label", "to_name": "text", "type": "labels",
             "value": {"start": s, "end": e, "text": text[s:e], "labels": [lab]}}
            for k, (s, e, lab) in enumerate(spans)]
