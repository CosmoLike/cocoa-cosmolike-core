"""Number and table formatting shared by every README results table.

Every result table of a test README is written by a formatter function
from the run's records. The formatters use only these helpers, so a
number has one notation in every table of every project (the number
rules of the Cocoa maintenance skill, Section 3.1):

  dchi2_text(12.638)            -> "12.64"    (1 and above: two decimals)
  dchi2_text(0.2946)            -> "0.30"     (a maximum never rounds down)
  dchi2_text(0.2946, maximum=False) -> "0.29" (a median rounds to nearest)
  dchi2_text(0.0143)            -> "0.015"    (0.01 to 1: two significant digits)
  dchi2_text(0.000614)          -> "6.2×10⁻⁴" (below 0.01: scientific)
  with_count(0.3012, 2)         -> "0.31 (2)" (a value and the points at or above 0.2)
"""

from decimal import Decimal, ROUND_HALF_UP, ROUND_UP

# The accuracy limit of every delta chi2 test (the 0.2 rule); dchi2_text
# never prints a value on either side of it as the limit itself.
LIMIT = 0.2

# The superscript digits of the powers of ten.
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def rounded(value, decimals, maximum):
    """Return value rounded to decimals places, as a Decimal.

    The value is read from its shortest float text (repr), so a stored
    0.29 is the decimal 0.29, not the binary number just above it.

    Arguments:
      value    = a float.
      decimals = the decimal places kept (may be negative for tens).
      maximum  = True rounds away from zero (a maximum never rounds down),
                 False rounds to nearest.

    Returns:
      the rounded Decimal.
    """
    mode = ROUND_HALF_UP
    if maximum:
        mode = ROUND_UP
    return Decimal(repr(value)).quantize(Decimal(1).scaleb(-decimals), rounding=mode)


def power_text(value, maximum=True):
    """Return value as "a.b×10ⁿ" with two significant digits.

    Arguments:
      value   = a nonzero float.
      maximum = True rounds away from zero, False to nearest.

    Returns:
      the text, for example "6.1×10⁻⁴".
    """
    exponent = Decimal(repr(abs(value))).adjusted()
    mantissa = rounded(float(Decimal(repr(value)).scaleb(-exponent)), 1, maximum)
    # rounding 9.96 up gives 10.0: write it as 1.0 of the next decade
    if 10 <= abs(mantissa):
        mantissa = mantissa.scaleb(-1).quantize(Decimal("0.1"))
        exponent += 1
    return f"{mantissa}×10{str(exponent).translate(SUPERSCRIPT)}"


def dchi2_text(value, maximum=True):
    """Return a delta chi2 (or another score) as README text.

    The rule (Cocoa maintenance skill, Section 3.1):
      - 0 is "0";
      - 100 and above: an integer with thousands separators;
      - 1 to 100: two decimals;
      - 0.01 to 1: two significant digits (0.29, 0.015);
      - below 0.01: two significant digits in scientific notation.
    A maximum (the default) never rounds down: its last digit rounds away
    from zero. A median, a range's lower end or another central value
    passes maximum=False and rounds to nearest. A value that two digits
    would print as the 0.2 limit without being exactly 0.2 keeps a third
    digit, so the side of the limit stays visible (0.1955 is "0.196").
    The form is chosen after rounding, so 0.0099 that rounds to 0.01
    prints "0.010". A negative value keeps its sign.

    Arguments:
      value   = a float.
      maximum = True for a maximum (the default), False otherwise.

    Returns:
      the text.
    """
    if 0.0 == value:
        return "0"
    size = abs(value)
    if 100 <= abs(rounded(value, 2, maximum)):
        return f"{rounded(value, 0, maximum):,}"
    if 1 <= abs(rounded(value, 2, maximum)):
        return str(rounded(value, 2, maximum))
    if size < 0.01:
        text = power_text(value, maximum)
        # 0.0099 rounds up to 1.0×10⁻², which the fixed notation prints
        if not text.endswith("×10⁻²"):
            return text
    # two significant digits in fixed notation: the leading digit of 0.29
    # is at 10^-1 (two decimals), that of 0.0143 at 10^-2 (three decimals)
    leading = Decimal(repr(size)).adjusted()
    decimals = 1 - leading
    # rounding 0.0996 up gives 0.100: keep two digits, 0.10
    if decimals > 2 and abs(rounded(value, decimals, maximum)) >= Decimal(1).scaleb(leading + 1):
        decimals -= 1
    text = str(rounded(value, decimals, maximum))
    while LIMIT == float(text) and LIMIT != value:
        decimals += 1
        text = str(rounded(value, decimals, maximum))
    return text


def with_count(value, count):
    """Return "value (count)": a score and the points at or above the limit.

    Arguments:
      value = the largest score.
      count = the number of points at or above the limit.

    Returns:
      the text, for example "0.30 (2)".
    """
    return f"{dchi2_text(value)} ({int(count)})"


def row_text(value, row):
    """Return "value (row N)": a score and the record row it comes from."""
    return f"{dchi2_text(value)} (row {int(row)})"


def markdown_table(header, align, rows):
    """Return a markdown table.

    Arguments:
      header = the column titles.
      align  = one of "left", "right", "center" per column.
      rows   = lists of cell texts, one list per row.

    Returns:
      the table text: the header line, the separator and one line per
      row, ending without a newline.

    Raises:
      ValueError when a row has another number of cells than header.
    """
    marks = []
    for side in align:
        if "right" == side:
            marks.append("---:")
        elif "center" == side:
            marks.append(":---:")
        else:
            marks.append("---")
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(marks) + " |"]
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"row {row} has {len(row)} cells; the header has "
                             f"{len(header)}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def setting_text(value):
    """Return a setting as README text: 1.0 -> "1", 4e-05 -> "0.00004".

    Arguments:
      value = an int or float.

    Returns:
      the text, never in exponent notation.
    """
    if isinstance(value, int):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    # 12 significant digits remove the binary noise of 0.0002/5; Decimal
    # then writes the value without an exponent
    return format(Decimal(f"{value:.12g}"), "f")
