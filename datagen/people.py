"""Fictional people, places and companies. Nothing here is a real person or brand."""
from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass

FIRST_NAMES = [
    "Maria", "James", "Priya", "Daniel", "Aisha", "Carlos", "Emily", "Wei", "Fatima", "Michael",
    "Sofia", "Andre", "Hannah", "Rahul", "Olivia", "Jamal", "Grace", "Luis", "Natalie", "Omar",
    "Chloe", "Tyrone", "Ananya", "Brandon", "Elena", "Kevin", "Lucia", "Marcus", "Nina", "Victor",
    "Tessa", "Diego", "Amara", "Ethan", "Leila", "Samuel", "Jasmine", "Peter", "Rosa", "Trevor",
]
LAST_NAMES = [
    "Alvarez", "Brooks", "Chen", "Dawson", "Edwards", "Foster", "Gupta", "Hayes", "Ibrahim", "Jensen",
    "Kowalski", "Lopez", "Mitchell", "Nguyen", "Okafor", "Patel", "Quinn", "Ramirez", "Sandoval", "Turner",
    "Underwood", "Vargas", "Whitfield", "Xu", "Young", "Zimmerman", "Bishop", "Castillo", "Donovan", "Ellison",
    "Fitzgerald", "Garrett", "Holloway", "Iyer", "Jacobs", "Khan", "Lambert", "Moreno", "Novak", "Ortega",
]
STREET_NAMES = [
    "Meadowbrook", "Oak Hollow", "Cedar Ridge", "Willow Creek", "Maple Grove", "Sunset", "Lakeview",
    "Pecan Valley", "Heritage", "Brookside", "Prairie", "Stonegate", "Birch", "Magnolia", "Harvest",
]
STREET_SUFFIXES = ["Street", "Avenue", "Drive", "Lane", "Road", "Court"]
CITIES = [
    ("Arlington", "760"), ("Dallas", "752"), ("Fort Worth", "761"), ("Plano", "750"),
    ("Irving", "750"), ("Denton", "762"), ("Frisco", "750"), ("Garland", "750"),
]
EMPLOYERS = [
    "Northbridge Logistics", "Quartz Health Partners", "Brightline Software", "Cobalt Manufacturing",
    "Evergreen Dental Group", "Falcon Ridge Energy", "Harborview Insurance", "Ironwood Construction",
    "Juniper Retail Group", "Keystone Analytics", "Lumen Education Services", "Meridian Freight",
    "Nimbus Cloud Systems", "Orchard Food Services", "Pinnacle Staffing", "Redwood Veterinary Care",
    "Summit Auto Group", "Tidewater Engineering", "Union Square Bakery", "Vantage Property Mgmt",
]
BANKS = [
    "First Meridian Bank", "Lone Oak Credit Union", "Cardinal Trust Bank",
    "Riverbend Savings", "Beacon Federal Bank",
]
LANDLORDS = ["MAPLEWOOD APTS", "CEDAR POINT RESIDENCES", "HARBOR LANE PROPERTIES", "OAKLEAF LEASING"]
PURPOSES = ["Debt consolidation", "Home improvement", "Vehicle purchase", "Medical expenses", "Moving costs", "Education"]

LENDERS = {
    "Credit Card": ["Summit Card Services", "Crestline Bank Card", "Bluepeak Rewards Card"],
    "Auto Loan": ["Redline Auto Finance", "Roadstar Motor Credit"],
    "Student Loan": ["Keystone Student Servicing", "Scholar Trust Loans"],
    "Personal Loan": ["Harbor Personal Lending", "Clearwater Credit"],
}

DATE_FORMATS = ["%m/%d/%Y", "%d %b %Y", "%b %d, %Y"]


@dataclass
class Person:
    first: str
    middle: str  # single letter or ""
    last: str
    dob: dt.date
    street_address: str  # "1234 Meadowbrook Street"
    city: str
    zip_code: str

    @property
    def address(self) -> str:
        return f"{self.street_address}, {self.city}, TX {self.zip_code}"


def make_address(rng: random.Random) -> tuple[str, str, str]:
    street = f"{rng.randint(100, 9899)} {rng.choice(STREET_NAMES)} {rng.choice(STREET_SUFFIXES)}"
    city, zip_prefix = rng.choice(CITIES)
    return street, city, f"{zip_prefix}{rng.randint(10, 99)}"


def make_person(rng: random.Random, avoid: Person | None = None) -> Person:
    while True:
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        # a different person must differ in BOTH first and last name
        if avoid is None or (first != avoid.first and last != avoid.last):
            break
    street, city, zip_code = make_address(rng)
    dob = dt.date(2026, 6, 1) - dt.timedelta(days=rng.randint(22 * 365, 64 * 365))
    middle = rng.choice("ABCDEFGHJKLMNPRSTW") if rng.random() < 0.6 else ""
    return Person(first, middle, last, dob, street, city, zip_code)


# ---- printed-format helpers ------------------------------------------------
def format_name(p: Person, style: str) -> str:
    mid = f" {p.middle}" if p.middle else ""
    if style == "form":  # Maria G. Alvarez
        return f"{p.first}{' ' + p.middle + '.' if p.middle else ''} {p.last}"
    if style == "plain_no_mid":  # Maria Alvarez
        return f"{p.first} {p.last}"
    if style == "caps":  # MARIA G ALVAREZ
        return f"{p.first}{mid} {p.last}".upper()
    if style == "caps_no_mid":  # MARIA ALVAREZ
        return f"{p.first} {p.last}".upper()
    if style == "caps_comma":  # ALVAREZ, MARIA G
        return f"{p.last}, {p.first}{mid}".upper()
    raise ValueError(style)


_ABBR = {"Street": "St", "Avenue": "Ave", "Drive": "Dr", "Lane": "Ln", "Road": "Rd", "Court": "Ct"}


def format_address(address: str, style: str) -> str:
    if style == "full":
        return address
    abbreviated = address
    for long, short in _ABBR.items():
        abbreviated = abbreviated.replace(f" {long},", f" {short},")
    if style == "abbr":
        return abbreviated
    if style == "upper":
        return address.upper()
    if style == "upper_abbr":
        return abbreviated.upper()
    raise ValueError(style)


def format_date(d: dt.date, fmt: str) -> str:
    return d.strftime(fmt)
