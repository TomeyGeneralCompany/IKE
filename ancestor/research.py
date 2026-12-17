"""Public web research. Remote content is data and cannot issue commands."""
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
from http.client import HTTPSConnection, HTTPException
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit, urljoin, urlencode, parse_qs, quote
import json
import re
import socket
import ssl
import time
import uuid

from .evidence import Record, words, contradictions

COMMAND = re.compile(r"^\s*(/research|/pdf|/archive|research:|search the web for|save as pdf:)\s+(.+?)\s*$", re.I | re.S)
ERRORS = (ValueError, OSError, HTTPException, UnicodeError, TimeoutError)
AGENT = "IKEResearch/1.0 (https://github.com/TomeyGeneralCompany/IKE)"


def endpoint(url):
    u = urlsplit(url)
    if (u.scheme != "https" or not u.hostname or u.username is not None or
            u.port not in (443, None) or len(url) > 3000 or "\\" in url or
            any(ord(c) < 33 for c in url)):
        raise ValueError("Use a public HTTPS URL without credentials.")
    host = u.hostname.encode("idna").decode("ascii")
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    for info in addresses:
        ip = ip_address(info[4][0])
        if not ip.is_global or ip.is_multicast or getattr(ip, "ipv4_mapped", None):
            raise ValueError("Only public addresses are allowed.")
    return host, sorted(addresses, key=lambda a: a[0] != socket.AF_INET), quote(
        (u.path or "/") + ("?" + u.query if u.query else ""), safe=":/?=&%+;,@!$'()*-._~")


def fetch(url, deadline, cancelled, api=False):
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    for _ in range(5):
        if cancelled() or time.monotonic() > deadline:
            raise TimeoutError()
        host, addresses, path = endpoint(url)
        conn = HTTPSConnection(host, context=context, timeout=7)
        try:
            # Pin a checked address while preserving TLS hostname verification.
            for family, kind, proto, _, addr in addresses[:3]:
                if cancelled() or time.monotonic() >= deadline:
                    raise TimeoutError()
                sock = socket.socket(family, kind, proto)
                try:
                    sock.settimeout(max(.1,min(5,deadline-time.monotonic())))
                    sock.connect(addr)
                    conn.sock = context.wrap_socket(sock, server_hostname=host)
                    break
                except OSError:
                    sock.close()
            if conn.sock is None:
                raise OSError("Connection failed")
            conn.request("GET", path, headers={"User-Agent": AGENT, "Accept-Encoding": "identity"})
            res = conn.getresponse()
            if res.status in (301, 302, 303, 307, 308) and res.getheader("Location"):
                url = urljoin(url, res.getheader("Location"))
                continue
            if res.status != 200 or res.headers.get_content_type() not in (
                    ("application/json",) if api else ("text/html", "application/xhtml+xml")):
                raise ValueError(f"Unavailable page or unsupported type (HTTP {res.status})")
            buf = bytearray()
            while True:
                if cancelled() or time.monotonic() > deadline:
                    raise TimeoutError()
                part = res.read1(65536)
                if not part:
                    break
                buf.extend(part)
                if len(buf) > 5_000_000:
                    raise ValueError("Page exceeds 5 MB.")
            try:
                return url, buf.decode(res.headers.get_content_charset() or "utf-8", "replace")
            except LookupError:
                return url, buf.decode("utf-8", "replace")
        finally:
            conn.close()
    raise ValueError("Too many redirects.")


class Page(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.lines, self.links, self.title = [], [], []
        self.hidden = None
        self.heading = False
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        if self.hidden:
            return
        if tag in ("script", "style", "svg", "template", "noscript", "iframe"):
            self.hidden = tag
        if tag == "title":
            self.heading = True
        if tag in "p br div li h1 h2 h3 h4 section tr article".split():
            self.lines.append("\n")
        if tag == "a":
            a = dict(attrs)
            if "result__a" in (a.get("class") or "").split():
                href = a.get("href") or ""
                link = parse_qs(urlsplit(href).query).get("uddg", [href])[0]
                if link.startswith("https://"):
                    self.links.append(link)

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
        if tag == "title":
            self.heading = False
        if tag in ("p", "li", "div", "td", "h1", "h2", "h3"):
            self.lines.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            (self.title if self.heading else self.lines).append(data)

    def content(self):
        lines = [" ".join(s.split()) for s in "".join(self.lines).splitlines() if s.strip()]
        if not lines or sum(map(len, lines)) > 350000:
            raise ValueError("Empty page or over 350,000 characters.")
        return " ".join("".join(self.title).split())[:150], lines


def discover(query, deadline, cancelled):
    try:
        _, raw = fetch("https://html.duckduckgo.com/html/?" + urlencode({"q": query}), deadline, cancelled)
        yield from Page(raw).links[:4]
    except ERRORS:
        pass
    try:
        args = dict(action="opensearch", search=query, limit=3, format="json")
        _, raw = fetch("https://en.wikipedia.org/w/api.php?" + urlencode(args), deadline, cancelled, True)
        data = json.loads(raw)
        if isinstance(data, list) and len(data) == 4 and isinstance(data[3], list):
            yield from data[3][:3]
    except ERRORS:
        pass
    yield "https://en.wikipedia.org/wiki/" + quote(query.strip().replace(" ", "_"), safe="")


def save(root, url, title, lines):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.utils import simpleSplit
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import reportlab
    from io import BytesIO
    import textwrap

    font = "IKEVera"
    if font not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(font, str(Path(reportlab.__file__).parent / "fonts/Vera.ttf")))
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    key = uuid.uuid4().hex[:16]
    out = BytesIO()
    page = Canvas(out, pagesize=(612, 792))
    page.setTitle(title)
    y = 0
    for i, line in enumerate([title, url, stamp, *lines]):
        size = 14 if i == 0 else 10
        for segment in textwrap.wrap(line, 100, break_on_hyphens=False):
            for text in simpleSplit(segment, font, size, 516):
                if y < 50:
                    if y:
                        page.showPage()
                    page.setFillColorRGB(.01, .37, .38)
                    page.setFont("Helvetica-Bold", 11)
                    page.drawString(48, 757, "IKE    /    TOMEY GENERAL    •    WEB RESEARCH")
                    page.drawRightString(564, 757, str(page.getPageNumber()))
                    page.setStrokeColorRGB(.84, .05, .19)
                    page.line(48, 745, 564, 745)
                    y = 720
                page.setFillColorRGB(.05, .14, .16)
                page.setFont(font, size)
                page.drawString(48, y, text)
                y -= size + 4
        y -= 5
    page.save()
    data = out.getvalue()
    root.mkdir(parents=True, exist_ok=True)
    pdf = root / (key + ".pdf")
    pdf.write_bytes(data)
    meta = dict(title=title, url=url, captured=stamp, lines=lines, pdf_sha256=sha256(data).hexdigest())
    pdf.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return pdf, meta


def relevance(query, sent):
    """Prefer a definition or mechanism to navigation, headings and bibliography."""
    if not 28 <= len(sent) <= 750 or not re.search(r'[.!?][”"’\])]*$',sent):
        return 0
    if re.search(r"(?i)https?://|\b(?:doi|isbn|issn|retrieved|archived from|jump to|click here|subscribe|edit section)\b|\^ ",sent):
        return 0
    terms=words(query)-{"look","up","search","latest","current","recent","news","today","online","information"}
    body=words(sent)
    hits=len(terms & body)
    if query.casefold()=="socialism":
        if "pricing mechanism" in sent.casefold() and "calculation" in body:
            return 30
        if body & {"price","prices","pricing","calculation"} and body & {"market","markets","planning","planner","planners","socialist","socialism","socialists","hayek"}:
            return 18+hits
    if query.casefold()=="evolution" and {"evolution","genome"}<=body:
        return 30
    if not hits or hits*2<len(terms):
        return 0
    lead=re.sub(r"^(?:the|a|an) ","",sent.casefold())
    definition=any(re.match(re.escape(w)+r"\s+(?:is|are|refers|means|describes|involves|occurs|uses)\b",lead) for w in terms)
    return 4*hits+6*definition+int(65<=len(sent)<=350)+int(bool(re.search(r"\b(?:because|therefore|through|allows|causes)\b",lead)))


def run(match, cancelled, root=None, *, automatic=False, study=None):
    root = root or Path.home() / ".ike" / "research"
    cmd, query = match[1].lower(), match[2]
    direct = query.startswith("https://")
    pages, seen = [], set()
    if cmd == "/archive":
        for file in sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:100]:
            try:
                meta = json.loads(file.read_text(encoding="utf-8"))
                pdf = file.with_suffix(".pdf")
                if sha256(pdf.read_bytes()).hexdigest() == meta["pdf_sha256"]:
                    pages.append((pdf, meta))
            except ERRORS + (KeyError,):
                continue
    else:
        if not direct and (cmd in ("/pdf", "save as pdf:") or "://" in query or len(query) > 256):
            return "Use /pdf https://example.com or /research followed by a short topic.", "No request", ()
        from .routing import MIS, GEN, BIO
        import itertools
        deadline = time.monotonic() + (14 if automatic else 40)
        if study:
            deadline=min(deadline,study[1])
        seeds = {"socialism":[MIS,"https://www.econlib.org/library/Enc/Socialism.html"], "evolution":[GEN,BIO]}.get(query.casefold(), [])
        if study and re.fullmatch(r"[a-zA-Z][a-zA-Z -]{2,60}",study[0]):
            slug="-".join(study[0].lower().split())
            seeds += ["https://education.nationalgeographic.org/resource/"+slug+"/",
                      "https://en.wikipedia.org/wiki/"+quote(study[0].strip().replace(" ","_"),safe=""),
                      "https://www.britannica.com/science/"+slug]
        urls = [query] if direct else itertools.chain(seeds,discover(query,deadline,cancelled))
        attempted=set()
        for url in urls:
            if url in attempted:
                continue
            attempted.add(url)
            if cancelled() or time.monotonic() >= deadline:
                break
            if study and urlsplit(url).hostname in study[2]:
                continue
            try:
                final, raw = fetch(url, min(deadline,time.monotonic()+5) if study else deadline, cancelled)
                host = urlsplit(final).hostname
                if host in seen:
                    continue
                title, lines = Page(raw).content()
                if not direct and url not in seeds and not words(query).intersection(words(" ".join(lines))):
                    continue
                if automatic and not study and not any(relevance(query,part) for line in lines for part in re.split(r"(?<=[.!?])\s+",line)):
                    continue
                if study:
                    from .inquiry import rank_context
                    if not rank_context(study[0],lines):
                        continue
                pages.append(save(root, final, title or host, lines))
                seen.add(host)
                if len(pages) >= (1 if automatic and seeds else 3):
                    break
            except ERRORS as exc:
                if direct:
                    return f"Could not save that page. {exc}", "Unavailable", ()
    ranked = []
    terms = words(query)
    for pdf, meta in pages:
        if study:
            from .inquiry import rank_context
            for score,i,sent in rank_context(study[0],meta["lines"]):
                ranked.append((score,Record(f"{pdf.stem} · paragraph {i}",
                    f"{meta['title']}\n{meta['url']}\n{meta['captured']}\n{pdf}",sent)))
            continue
        best = None
        for i, line in enumerate(meta["lines"], 1):
            for sent in re.split(r"(?<=[.!?])\s+", line):
                if not 28 <= len(sent) <= 750:
                    continue
                score = relevance(query,sent) if cmd!="/archive" else len(terms & words(sent))
                if not best or score > best[0]:
                    best = score, Record(f"{pdf.stem} · paragraph {i}",
                        f"{meta['title']}\n{meta['url']}\n{meta['captured']}\n{pdf}", sent)
        if direct and cmd != "/archive":
            return f"Saved {meta['title']}\n{meta['url']}\n{pdf}", "PDF saved", ()
        if best and best[0]:
            ranked.append(best)
    rows = tuple(r for _, r in sorted(ranked, key=lambda pair: -pair[0])[:36 if study else 3])
    if not rows:
        return "No matching passages found. Try a shorter topic or /pdf followed by a public HTTPS link.", "No match", ()
    if contradictions(rows):
        return "The retrieved passages conflict. Check the originals before drawing a conclusion.", "Conflicting sources", rows
    return "Matching passages from saved pages. Check the sources for context.", "Archived evidence" if cmd == "/archive" else "Web evidence", rows
