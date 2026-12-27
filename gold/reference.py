"""Fixed reference data for Marigold Retail, a company that does not exist."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

FIRST_DAY = date(2025, 1, 1)
LAST_DAY = date(2026, 12, 14)


@dataclass(frozen=True)
class Store:
    key: int
    code: str
    name: str
    city: str
    state: str
    region: str
    opened_on: date
    weight: int


@dataclass(frozen=True)
class Product:
    key: int
    sku: str
    name: str
    category: str
    brand: str
    list_price: Decimal
    unit_cost: Decimal


STORES = (
    Store(1, "PNQ-01", "Kothrud", "Pune", "Maharashtra", "West", date(2016, 3, 12), 9),
    Store(2, "PNQ-02", "Viman Nagar", "Pune", "Maharashtra", "West", date(2021, 8, 28), 7),
    Store(3, "BOM-01", "Andheri", "Mumbai", "Maharashtra", "West", date(2014, 1, 18), 13),
    Store(4, "BOM-02", "Lower Parel", "Mumbai", "Maharashtra", "West", date(2019, 11, 2), 11),
    Store(5, "BLR-01", "Indiranagar", "Bengaluru", "Karnataka", "South", date(2015, 6, 20), 12),
    Store(6, "BLR-02", "Whitefield", "Bengaluru", "Karnataka", "South", date(2022, 4, 9), 8),
    Store(7, "DEL-01", "Saket", "Delhi", "Delhi", "North", date(2015, 10, 3), 12),
    Store(8, "HYD-01", "Gachibowli", "Hyderabad", "Telangana", "South", date(2018, 2, 24), 9),
    Store(9, "MAA-01", "Velachery", "Chennai", "Tamil Nadu", "South", date(2017, 7, 15), 8),
    Store(10, "CCU-01", "Salt Lake", "Kolkata", "West Bengal", "East", date(2018, 9, 8), 6),
    Store(11, "AMD-01", "Prahlad Nagar", "Ahmedabad", "Gujarat", "West", date(2020, 12, 5), 5),
    Store(12, "JAI-01", "Malviya Nagar", "Jaipur", "Rajasthan", "North", date(2023, 5, 27), 4),
)

_PRODUCTS = (
    ("EL-1001", "Wireless earbuds", "Electronics", "Sonora", 2999, 1890),
    ("EL-1002", "Bluetooth speaker", "Electronics", "Sonora", 4499, 2920),
    ("EL-1003", "43-inch smart TV", "Electronics", "Vistar", 28990, 21400),
    ("EL-1004", "Laptop sleeve and dock set", "Electronics", "Vistar", 5990, 3710),
    ("EL-1005", "Smartwatch", "Electronics", "Sonora", 7999, 5250),
    ("HA-2001", "Mixer grinder", "Home Appliances", "Kitchera", 3899, 2480),
    ("HA-2002", "Air fryer", "Home Appliances", "Kitchera", 6999, 4530),
    ("HA-2003", "Robot vacuum", "Home Appliances", "Sweepwell", 18990, 13100),
    ("HA-2004", "Water purifier", "Home Appliances", "Neerja", 12490, 8390),
    ("FU-3001", "Study desk", "Furniture", "Sagwan", 8990, 5610),
    ("FU-3002", "Ergonomic chair", "Furniture", "Sagwan", 11990, 7480),
    ("FU-3003", "Three-seat sofa", "Furniture", "Sagwan", 34990, 22900),
    ("FU-3004", "Bookshelf", "Furniture", "Sagwan", 5490, 3300),
    ("AP-4001", "Cotton kurta", "Apparel", "Dhaaga", 1299, 540),
    ("AP-4002", "Denim jacket", "Apparel", "Dhaaga", 2799, 1240),
    ("AP-4003", "Running shoes", "Apparel", "Stryde", 3499, 1790),
    ("AP-4004", "Silk saree", "Apparel", "Dhaaga", 6499, 3350),
    ("GR-5001", "Basmati rice 5 kg", "Grocery", "Annapurna", 749, 590),
    ("GR-5002", "Cold-pressed groundnut oil 1 L", "Grocery", "Annapurna", 389, 301),
    ("GR-5003", "Assam tea 500 g", "Grocery", "Annapurna", 329, 228),
    ("TY-6001", "Wooden building blocks", "Toys", "Khilona", 1499, 760),
    ("TY-6002", "Remote control car", "Toys", "Khilona", 2199, 1230),
    ("TY-6003", "Board game set", "Toys", "Khilona", 999, 480),
)
PRODUCTS = tuple(
    Product(i, sku, name, category, brand, Decimal(price), Decimal(cost))
    for i, (sku, name, category, brand, price, cost) in enumerate(_PRODUCTS, 1)
)
CITIES = tuple(dict.fromkeys(store.city for store in STORES))
CATEGORIES = tuple(dict.fromkeys(product.category for product in PRODUCTS))
