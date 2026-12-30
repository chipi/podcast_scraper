"""Countries by their ISO 3166 code, and the names that publishers write them with.

A name in a text means a country only as a whole: "Guinea" is not in "Papua New Guinea", and the
longest name wins.
"""

from __future__ import annotations

import re

_TABLE = """
AFG Afghanistan|ALB Albania|DZA Algeria|AND Andorra|AGO Angola|ATG Antigua and Barbuda
ARG Argentina|ARM Armenia|ABW Aruba|AUS Australia|AUT Austria|AZE Azerbaijan|BHS Bahamas
BHR Bahrain|BGD Bangladesh|BRB Barbados|BLR Belarus|BEL Belgium|BLZ Belize|BEN Benin
BMU Bermuda|BTN Bhutan|BOL Bolivia|BIH Bosnia and Herzegovina|BWA Botswana|BRA Brazil
BRN Brunei|BGR Bulgaria|BFA Burkina Faso|BDI Burundi|CPV Cabo Verde;Cape Verde|KHM Cambodia
CMR Cameroon|CAN Canada|CYM Cayman Islands|CAF Central African Republic|TCD Chad|CHL Chile
CHN China;People's Republic of China;PRC|COL Colombia|COM Comoros
COG Congo;Republic of the Congo;Republic of Congo
COD Democratic Republic of the Congo;Democratic Republic of Congo;DR Congo
CRI Costa Rica|CIV Ivory Coast;Cote d'Ivoire;Côte d'Ivoire|HRV Croatia|CUB Cuba|CUW Curacao
CYP Cyprus|CZE Czechia;Czech Republic|DNK Denmark|DJI Djibouti|DMA Dominica
DOM Dominican Republic|ECU Ecuador|EGY Egypt|SLV El Salvador|GNQ Equatorial Guinea|ERI Eritrea
EST Estonia|SWZ Eswatini;Swaziland|ETH Ethiopia|FJI Fiji|FIN Finland|FRA France
PYF French Polynesia|GAB Gabon|GMB Gambia|GEO Georgia|DEU Germany|GHA Ghana|GIB Gibraltar
GRC Greece|GRL Greenland|GRD Grenada|GLP Guadeloupe|GUM Guam|GTM Guatemala|GIN Guinea
GNB Guinea-Bissau|GUY Guyana|HTI Haiti|HND Honduras|HKG Hong Kong|HUN Hungary|ISL Iceland
IND India|IDN Indonesia|IRN Iran|IRQ Iraq|IRL Ireland|ISR Israel|ITA Italy|JAM Jamaica
JPN Japan|JOR Jordan|KAZ Kazakhstan|KEN Kenya|KIR Kiribati
PRK North Korea;Democratic People's Republic of Korea
KOR South Korea;Republic of Korea|KWT Kuwait|KGZ Kyrgyzstan|LAO Laos|LVA Latvia|LBN Lebanon
LSO Lesotho|LBR Liberia|LBY Libya|LIE Liechtenstein|LTU Lithuania|LUX Luxembourg|MAC Macau;Macao
MDG Madagascar|MWI Malawi|MYS Malaysia|MDV Maldives|MLI Mali|MLT Malta|MHL Marshall Islands
MTQ Martinique|MRT Mauritania|MUS Mauritius|MEX Mexico|FSM Micronesia|MDA Moldova|MCO Monaco
MNG Mongolia|MNE Montenegro|MAR Morocco|MOZ Mozambique|MMR Myanmar;Burma|NAM Namibia|NRU Nauru
NPL Nepal|NLD Netherlands|NCL New Caledonia|NZL New Zealand|NIC Nicaragua|NER Niger|NGA Nigeria
MKD North Macedonia|MNP Northern Mariana Islands|NOR Norway|OMN Oman|PAK Pakistan|PLW Palau
PSE Palestine|PAN Panama|PNG Papua New Guinea|PRY Paraguay|PER Peru|PHL Philippines|POL Poland
PRT Portugal|PRI Puerto Rico|QAT Qatar|REU Reunion|ROU Romania|RUS Russia;Russian Federation
RWA Rwanda|WSM Samoa|SAU Saudi Arabia|SEN Senegal|SRB Serbia|SYC Seychelles|SLE Sierra Leone
SGP Singapore|SVK Slovakia|SVN Slovenia|SLB Solomon Islands|SOM Somalia|ZAF South Africa
SSD South Sudan|ESP Spain|LKA Sri Lanka|KNA Saint Kitts and Nevis|LCA Saint Lucia
VCT Saint Vincent and the Grenadines|SDN Sudan|SUR Suriname|SWE Sweden|CHE Switzerland|SYR Syria
TWN Taiwan|TJK Tajikistan|TZA Tanzania|THA Thailand|TLS Timor-Leste;Timor Leste;East Timor|TGO Togo
TON Tonga|TTO Trinidad and Tobago;Trinidad & Tobago|TUN Tunisia|TUR Turkey;Türkiye|TKM Turkmenistan
TCA Turks and Caicos Islands|UGA Uganda|UKR Ukraine
ARE United Arab Emirates;UAE|GBR United Kingdom;Great Britain
USA United States;United States of America
URY Uruguay|UZB Uzbekistan|VUT Vanuatu|VEN Venezuela|VNM Vietnam;Viet Nam
VGB British Virgin Islands
VIR U.S. Virgin Islands|YEM Yemen|ZMB Zambia|ZWE Zimbabwe
"""

#: ``code -> name``, the name every source's data gets.
NAMES: dict[str, str] = {}
#: Every way a publisher writes a country, to its code.
CODES: dict[str, str] = {}
for _row in _TABLE.replace("\n", "|").split("|"):
    if _row:
        _code, _, _names = _row.partition(" ")
        _all = _names.split(";")
        NAMES[_code] = _all[0]
        CODES |= {n: _code for n in _all}

_ANY = re.compile(
    r"(?<![\w-])("
    + "|".join(re.escape(n) for n in sorted(CODES, key=len, reverse=True))
    + r")(?![\w-])"
)


def named_in(text: str) -> list[str]:
    """The codes of the countries a text names, in its order, each once."""
    found = _ANY.findall(text.replace("\u2019", "'"))
    return list(dict.fromkeys(CODES[n] for n in found))
