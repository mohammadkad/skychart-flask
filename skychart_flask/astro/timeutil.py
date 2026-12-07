"""Time scales: Julian date, delta-T, sidereal time, obliquity.

Algorithms follow Meeus, *Astronomical Algorithms* (2nd ed.) and the
Espenak & Meeus delta-T polynomials, i.e. the same family of formulas used by
Cartes du Ciel's ``u_projection.pas`` (``Jd``, ``Djd``, ``SidTim``, ``ecliptic``).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

J2000 = 2451545.0
DEG = math.pi / 180.0


def datetime_to_jd(dt: datetime) -> float:
    """Julian date (UT) of a datetime. Naive datetimes are taken as UTC."""
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    y, m = dt.year, dt.month
    day = dt.day + (dt.hour + (dt.minute + (dt.second + dt.microsecond / 1e6) / 60.0) / 60.0) / 24.0
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + day + b - 1524.5


def jd_to_datetime(jd: float) -> datetime:
    """Inverse of :func:`datetime_to_jd`; returns an aware UTC datetime."""
    jd += 0.5
    z = math.floor(jd)
    f = jd - z
    if z < 2299161:
        a = z
    else:
        alpha = math.floor((z - 1867216.25) / 36524.25)
        a = z + 1 + alpha - math.floor(alpha / 4)
    b = a + 1524
    c = math.floor((b - 122.1) / 365.25)
    d = math.floor(365.25 * c)
    e = math.floor((b - d) / 30.6001)
    day = b - d - math.floor(30.6001 * e) + f
    month = e - 1 if e < 14 else e - 13
    year = c - 4716 if month > 2 else c - 4715
    whole = int(day)
    return datetime(int(year), int(month), whole, tzinfo=timezone.utc) + timedelta(days=day - whole)


def decimal_year(jd: float) -> float:
    return 2000.0 + (jd - J2000) / 365.25


def delta_t(year: float) -> float:
    """TT - UT in seconds (Espenak & Meeus polynomial expressions)."""
    y = year
    if y < -500:
        u = (y - 1820) / 100
        return -20 + 32 * u * u
    if y < 500:
        u = y / 100
        return (10583.6 - 1014.41 * u + 33.78311 * u**2 - 5.952053 * u**3
                - 0.1798452 * u**4 + 0.022174192 * u**5 + 0.0090316521 * u**6)
    if y < 1600:
        u = (y - 1000) / 100
        return (1574.2 - 556.01 * u + 71.23472 * u**2 + 0.319781 * u**3
                - 0.8503463 * u**4 - 0.005050998 * u**5 + 0.0083572073 * u**6)
    if y < 1700:
        t = y - 1600
        return 120 - 0.9808 * t - 0.01532 * t**2 + t**3 / 7129
    if y < 1800:
        t = y - 1700
        return 8.83 + 0.1603 * t - 0.0059285 * t**2 + 0.00013336 * t**3 - t**4 / 1174000
    if y < 1860:
        t = y - 1800
        return (13.72 - 0.332447 * t + 0.0068612 * t**2 + 0.0041116 * t**3 - 0.00037436 * t**4
                + 0.0000121272 * t**5 - 0.0000001699 * t**6 + 0.000000000875 * t**7)
    if y < 1900:
        t = y - 1860
        return (7.62 + 0.5737 * t - 0.251754 * t**2 + 0.01680668 * t**3
                - 0.0004473624 * t**4 + t**5 / 233174)
    if y < 1920:
        t = y - 1900
        return -2.79 + 1.494119 * t - 0.0598939 * t**2 + 0.0061966 * t**3 - 0.000197 * t**4
    if y < 1941:
        t = y - 1920
        return 21.20 + 0.84493 * t - 0.076100 * t**2 + 0.0020936 * t**3
    if y < 1961:
        t = y - 1950
        return 29.07 + 0.407 * t - t**2 / 233 + t**3 / 2547
    if y < 1986:
        t = y - 1975
        return 45.45 + 1.067 * t - t**2 / 260 - t**3 / 718
    if y < 2005:
        t = y - 2000
        return (63.86 + 0.3345 * t - 0.060374 * t**2 + 0.0017275 * t**3
                + 0.000651814 * t**4 + 0.00002373599 * t**5)
    if y < 2050:
        t = y - 2000
        return 62.92 + 0.32217 * t + 0.005589 * t**2
    if y < 2150:
        return -20 + 32 * ((y - 1820) / 100) ** 2 - 0.5628 * (2150 - y)
    u = (y - 1820) / 100
    return -20 + 32 * u * u


def jd_ut_to_tt(jd_ut: float) -> float:
    return jd_ut + delta_t(decimal_year(jd_ut)) / 86400.0


def centuries(jd_tt: float) -> float:
    """Julian centuries from J2000.0."""
    return (jd_tt - J2000) / 36525.0


def gmst_deg(jd_ut: float) -> float:
    """Greenwich mean sidereal time in degrees (Meeus 12.4)."""
    t = (jd_ut - J2000) / 36525.0
    theta = (280.46061837 + 360.98564736629 * (jd_ut - J2000)
             + 0.000387933 * t * t - t**3 / 38710000.0)
    return theta % 360.0


def lst_deg(jd_ut: float, lon_east_deg: float) -> float:
    return (gmst_deg(jd_ut) + lon_east_deg) % 360.0


def mean_obliquity_deg(jd_tt: float) -> float:
    """Mean obliquity of the ecliptic (Laskar), degrees."""
    t = centuries(jd_tt)
    return (23.0 + 26.0 / 60.0 + 21.448 / 3600.0
            - (46.8150 * t + 0.00059 * t**2 - 0.001813 * t**3) / 3600.0)
