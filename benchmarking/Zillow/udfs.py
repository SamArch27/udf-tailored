"""The Python UDFs of QFusor's Zillow queries (Q11-Q14), from QFusor's artifacts/udfs.py
(https://github.com/athenarc/QFusor, GPL-3.0, see QFUSOR_LICENSE), unchanged except for the
import its code needs (the original file has none)."""
import math

def strip(val):
    return val.strip()


def to_lower(val):
    return val.lower()


def replace_o_a(val):
    return val.replace('o', 'a')


def extract_bd(val):
    try:
        max_idx = val.find(' bd')
        if max_idx < 0:
            max_idx = len(val)
        s = val[:max_idx]
        split_idx = s.rfind(',')
        if split_idx < 0:
            split_idx = 0
        else:
            split_idx += 2
        r = s[split_idx:]
        return int(r)
    except:
        return -1


def extract_offer(title):
    offer = title.lower()
    if 'sale' in offer:
        return 'sale'
    if 'rent' in offer:
        return 'rent'
    if 'sold' in offer:
        return 'sold'
    if 'foreclose' in offer:
        return 'foreclosed'
    return offer


def extract_ba(val):
    try:
        max_idx = val.find(' ba')
        if max_idx < 0:
            max_idx = len(val)
        s = val[:max_idx]
        split_idx = s.rfind(',')
        if split_idx < 0:
            split_idx = 0
        else:
            split_idx += 2
        r = s[split_idx:]
        ba = math.ceil(2.0 * float(r)) / 2.0
        return int(ba)
    except:
        return -1


def extract_sqft(val):
    try:
        max_idx = val.find(' sqft')
        if max_idx < 0:
            max_idx = len(val)
        s = val[:max_idx]
        split_idx = s.rfind('ba ,')
        if split_idx < 0:
            split_idx = 0
        else:
            split_idx += 5
        r = s[split_idx:]
        r = r.replace(',', '')
        return int(r)
    except:
        return -1


def extract_price(val):
  try:
    return int(val[1:].replace(',', ''))
  except:
    return -1


def extract_pcode(val):
  try:
    return '%05d' % int(val)
  except:
    return ''


def add_one(val):
    return val+1


def sub_one(val):
    return val-1


def to_int(val): 
    return int(val)


def strip_commas(val): 
    return val.replace(',', '')


def strip_dollar_sign(val): 
    return val.lstrip('$')
