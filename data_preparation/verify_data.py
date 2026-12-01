import argparse
import ast
import csv
from collections import Counter, defaultdict
from datetime import date, datetime
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
import re
import sys


SEQUENCE_COLUMNS = [
    'uid', 'pids', 'times', 'categorys', 'target', 'target_time', 'target_category'
]
SCHEMAS = {
    'train.csv': SEQUENCE_COLUMNS,
    'valid.csv': SEQUENCE_COLUMNS,
    'test_50.csv': SEQUENCE_COLUMNS,
    'test_300.csv': SEQUENCE_COLUMNS,
    'POI_category.csv': ['poi_id', 'category'],
    'day_of_week_mapping.csv': ['time', 'day_of_week'],
    'poi_user_counts.csv': ['poi_id', 'user_ids', 'counts'],
}
DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
TIME_PATTERN = re.compile(r'(\d{4}-\d{2}-\d{2}) (Weekday|Weekend) (\d{2}:\d{2})\Z')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == SCHEMAS[path.name], f'{path}: unexpected columns {reader.fieldnames}')
        for line, row in enumerate(reader, 2):
            require(None not in row and all(value is not None for value in row.values()), f'{path}:{line}: malformed CSV row')
            yield line, row


def integer(value, location):
    text = str(value)
    require(re.fullmatch(r'-?\d+', text) is not None, f'{location}: invalid integer {value!r}')
    return int(text)


def list_value(text, location):
    value = ast.literal_eval(text)
    require(isinstance(value, list), f'{location}: expected a serialized list')
    return value


def sequence(row, location):
    pids = list_value(row['pids'], location)
    times = list_value(row['times'], location)
    categories = list_value(row['categorys'], location)
    require(len(pids) == len(times) == len(categories), f'{location}: history lengths differ')
    require(all(isinstance(value, str) for value in times + categories), f'{location}: times and categories must contain strings')
    return (
        integer(row['uid'], location),
        tuple(integer(value, location) for value in pids),
        tuple(times),
        tuple(categories),
        integer(row['target'], location),
        row['target_time'],
        row['target_category'],
    )


def metadata(directory):
    categories = {}
    for line, row in rows(directory / 'POI_category.csv'):
        poi = integer(row['poi_id'], f'POI_category.csv:{line}')
        require(poi not in categories, f'POI_category.csv:{line}: duplicate POI {poi}')
        require(bool(row['category'].strip()), f'POI_category.csv:{line}: empty category')
        categories[poi] = row['category']
    weekdays = {}
    for line, row in rows(directory / 'day_of_week_mapping.csv'):
        day = row['time']
        require(day not in weekdays, f'day_of_week_mapping.csv:{line}: duplicate date {day}')
        expected = DAYS[date.fromisoformat(day).weekday()]
        require(row['day_of_week'] == expected, f'day_of_week_mapping.csv:{line}: expected {expected}')
        weekdays[day] = row['day_of_week']
    require(bool(categories) and bool(weekdays), 'Category and date mappings must be nonempty')
    return categories, weekdays


def verify(directory):
    categories, weekdays = metadata(directory)
    visit_counts = defaultdict(Counter)
    test_50 = []
    statistics = {}

    @lru_cache(maxsize=None)
    def check_time(value):
        match = TIME_PATTERN.fullmatch(value)
        require(match is not None, f'Invalid time format: {value!r}')
        day, kind, clock = match.groups()
        require(day in weekdays, f'Date {day} is absent from day_of_week_mapping.csv')
        expected = 'Weekend' if weekdays[day] in ('Saturday', 'Sunday') else 'Weekday'
        require(kind == expected, f'{value!r}: expected {expected}')
        return datetime.fromisoformat(f'{day}T{clock}')

    for filename in ['train.csv', 'valid.csv', 'test_50.csv', 'test_300.csv']:
        count = 0
        maximum = 0
        empty = 0
        limit = 299 if filename == 'test_300.csv' else 49
        for line, row in rows(directory / filename):
            location = f'{filename}:{line}'
            item = sequence(row, location)
            uid, pids, times, category_list, target, target_time, target_category = item
            require(len(pids) <= limit, f'{location}: history exceeds {limit} entries')
            for poi, category in zip(pids + (target,), category_list + (target_category,)):
                require(poi in categories, f'{location}: POI {poi} has no category')
                require(categories[poi] == category, f'{location}: category mismatch for POI {poi}')
            parsed_times = [check_time(value) for value in times + (target_time,)]
            require(all(a <= b for a, b in zip(parsed_times, parsed_times[1:])), f'{location}: timestamps are not chronological')
            if filename == 'train.csv':
                for poi in pids:
                    visit_counts[poi][uid] += 1
            elif filename == 'test_50.csv':
                test_50.append(item)
            elif filename == 'test_300.csv':
                require(count < len(test_50), f'{location}: extra test row')
                shorter = test_50[count]
                require((uid, target, target_time, target_category) == (shorter[0], shorter[4], shorter[5], shorter[6]), f'{location}: 50/300 target or row order differs')
                require((pids[-49:], times[-49:], category_list[-49:]) == shorter[1:4], f'{location}: 50/300 history suffix differs')
            count += 1
            maximum = max(maximum, len(pids))
            empty += not pids
        require(count > 0, f'{filename}: file is empty')
        if filename == 'test_300.csv':
            require(count == len(test_50), '50/300 test row counts differ')
        statistics[filename] = (count, maximum, empty)

    stored_counts = {}
    for line, row in rows(directory / 'poi_user_counts.csv'):
        location = f'poi_user_counts.csv:{line}'
        poi = integer(row['poi_id'], location)
        require(poi not in stored_counts, f'{location}: duplicate POI {poi}')
        users = [integer(value, location) for value in row['user_ids'].split(',')]
        counts = [integer(value, location) for value in row['counts'].split(',')]
        require(len(users) == len(counts), f'{location}: user/count lengths differ')
        actual = list(zip(users, counts))
        expected = sorted(visit_counts.get(poi, {}).items(), key=lambda pair: (-pair[1], pair[0]))
        require(actual == expected, f'{location}: counts or user ordering disagree with train.csv histories for POI {poi}')
        stored_counts[poi] = actual
    require(stored_counts.keys() == visit_counts.keys(), 'poi_user_counts.csv POI coverage differs from train.csv histories')
    return statistics, len(categories), len(weekdays), len(stored_counts)


def keyed_rows(directory, filename):
    result = {}
    for line, row in rows(directory / filename):
        values = tuple(row[column] for column in SCHEMAS[filename])
        key = values[0]
        require(key not in result, f'{filename}:{line}: duplicate metadata key {key}')
        result[key] = values
    return result


def compare(directory, reference):
    for filename in SCHEMAS:
        if filename in ['POI_category.csv', 'day_of_week_mapping.csv', 'poi_user_counts.csv']:
            actual = keyed_rows(directory, filename)
            expected = keyed_rows(reference, filename)
            require(actual == expected, f'{filename}: metadata values differ from the reference')
        else:
            pairs = zip_longest(rows(directory / filename), rows(reference / filename))
            for actual, expected in pairs:
                require(actual is not None and expected is not None, f'{filename}: row count differs from the reference')
                require(sequence(actual[1], f'{filename}:{actual[0]}') == sequence(expected[1], f'{filename}:{expected[0]}'), f'{filename}:{actual[0]}: row values or order differ from the reference')


def main():
    parser = argparse.ArgumentParser(description='Validate prepared AlignGPR data and optionally compare with a reference release.')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    statistics, categories, dates, counts = verify(args.data_dir)
    for filename, (rows_count, maximum, empty) in statistics.items():
        print(f'{filename}: {rows_count:,} rows; maximum history {maximum}; empty histories {empty}')
    print(f'Metadata: {categories:,} POI categories; {dates:,} dates; {counts:,} POI/user count rows')
    if args.reference:
        compare(args.data_dir, args.reference)
        print('Reference comparison: all seven files match in values; sequence row order is preserved')
    print('PASS: schema, categories, dates, lengths, test targets, history suffixes, and training counts')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, SyntaxError, OSError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(1)
