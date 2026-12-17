"""Short reference excerpts with locators. Never train on the linked pages."""
from .evidence import Record, words

EXCERPTS = {
    "Ludwig von Mises": (
        "socialism socialist calculation markets prices exchange planning property",
        Record("REF-Mises:§3","Ludwig von Mises — Economic Calculation in the Socialist Commonwealth · https://mises.org/online-book/economic-calculation-socialist-commonwealth/3-economic-calculation-socialist-commonwealth",
               "Where there is no free market, there is no pricing mechanism; without a pricing mechanism, there is no economic calculation.")),
    "Carl Menger": (
        "value subjective valuation goods economics",
        Record("REF-Menger:p121","Carl Menger — Principles of Economics · https://www.mises.ch/library/Menger_PrinciplesOfEconomics.pdf#page=121",
               "Hence value does not exist outside the consciousness of men.")),
    "Friedrich Hayek": (
        "planning knowledge local prices information society dispersed decisions",
        Record("REF-Hayek:decisions","Friedrich Hayek — The Use of Knowledge in Society · https://www.econlib.org/library/Essays/hykKnw.html",
               "the ultimate decisions must be left to the people who are familiar with these circumstances")),
    "Milton Friedman": (
        "monetary policy rates interest unemployment pegging",
        Record("REF-Friedman:limits","Milton Friedman — The Role of Monetary Policy · https://fraser.stlouisfed.org/title/american-economic-review-1161/role-monetary-policy-2352/fulltext",
               "It cannot peg interest rates for more than very limited periods; (2) It cannot peg the rate of unemployment for more than very limited periods.")),
}


def reference(name,query):
    tags,row=EXCERPTS[name]
    if words(query)&words(tags+" "+row.text):
        return row
