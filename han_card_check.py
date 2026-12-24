"""Audit 38 supplementary public ship cards against the selected dates.

Run with Python 3.10+ and a folder holding the HTML snapshots named
hanMO<IMO>.html. Ship records are not redistributed. The recorded fingerprints
identify dated copies. Live web pages, including position reports, may change.
The output is a diagnostic only. It never replaces a selected date.
"""
import csv
import hashlib
import re
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from sys import argv

HERE = Path(__file__).resolve().parent


class Card(HTMLParser):
    def __init__(self):
        super().__init__()
        self.url = ''
        self.lines = []

    def handle_starttag(self, name, attrs):
        values = dict(attrs)
        if name == 'link' and values.get('rel') == 'canonical':
            self.url = values['href']

    def handle_data(self, text):
        if text.strip():
            self.lines.append(text.strip())


def read(name):
    with (HERE / (name + '.csv')).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def inspect(raw, imo, selected):
    f = raw / f'hanMO{imo}.html'
    data = f.read_bytes()
    card = Card()
    card.feed(data.decode('utf-8'))
    assert f'imo:{imo}/' in card.url and f'IMO {imo}' in card.lines[0]
    assert card.lines[card.lines.index('IMO') + 1] == imo
    start = card.lines.index('Build', card.lines.index('Particulars'))
    end = card.lines.index('Classification', start)
    build = card.lines[start:end]
    delivery = ''
    if 'Delivered' in build:
        value = build[build.index('Delivered') + 1]
        delivery = datetime.strptime(value, '%d %b %Y').date().isoformat()
    match = 'field absent' if not delivery else (
        'same month' if selected[:7] == delivery[:7] else
        'different year' if selected[:4] != delivery[:4] else 'different month')
    return dict(imo=imo, selected=selected, card_delivered=delivery,
                comparison=match, january_first=int(delivery.endswith('-01-01')),
                url=card.url, locator='Particulars / Build / Delivered',
                accessed='2026-12-24', source_file=f.name,
                sha256=hashlib.sha256(data).hexdigest())


def audit(raw):
    rows = []
    for stem in ('hanmonths', 'hancross', 'hanhist'):
        for row in read(stem):
            assert re.fullmatch(r'\d{4}-\d\d(-\d\d)?', row['date'])
            rows.append(dict(group=stem, **inspect(raw, row['imo'], row['date'])))
    assert len(rows) == len({row['imo'] for row in rows}) == 38
    unreceived = read('hanwha')
    assert len(unreceived) == 6 and len({r['imo'] for r in unreceived}) == 6
    assert {int(r['hull']) for r in unreceived} == set(range(2514, 2520))
    assert all(not r['actual_delivery_date'] and r['status'] == 'reported_undelivered'
               and int(r['target']) < int(r['status_date'][:4]) for r in unreceived)
    for r in read('hanwha_sources'):
        assert hashlib.sha256((raw/r['source_file']).read_bytes()).hexdigest() == r['original_sha256']
    return rows


if __name__ == '__main__':
    if len(argv) != 2:
        raise SystemExit('Supply the local snapshot directory as a single argument.')
    results = audit(Path(argv[1]))
    with (HERE / 'han_card_check.csv').open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for result in results:
        if result['comparison'] != 'same month':
            print(result['imo'], result['comparison'], result['selected'], result['card_delivered'])

