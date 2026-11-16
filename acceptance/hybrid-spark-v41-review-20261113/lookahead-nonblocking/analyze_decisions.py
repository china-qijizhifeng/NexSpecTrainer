"""Find the first cross-rank budget, hint, cache or graph divergence."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    ranks = {rank: json.loads((args.folder / f'decision-trace-rank-{rank}.json').read_text())
        for rank in range(8)}
    indexed = {rank: {(row['cycle'], row['event']): row for row in rows}
        for rank, rows in ranks.items()}
    common = set.intersection(*(set(rows) for rows in indexed.values()))
    fields = ('request_id', 'key', 'hint', 'cached', 'output_tokens', 'budget', 'price',
              'original', 'rows', 'status')
    differences = []
    for key in sorted(common, key=lambda value: (value[0], value[1] == 'graph')):
        for field in fields:
            values = {rank: rows[key].get(field) for rank, rows in indexed.items()}
            if len({json.dumps(value) for value in values.values()}) > 1:
                differences.append(dict(cycle=key[0], event=key[1], field=field, values=values))
    report = dict(common_records=len(common), records_per_rank={rank: len(rows) for rank, rows in ranks.items()},
        first_difference=differences[0] if differences else None, differences=differences,
        graphs_per_rank={rank: dict(Counter(str((row['original'], row['rows'], row['status']))
            for row in rows if row['event'] == 'graph')) for rank, rows in ranks.items()},
        last_per_rank={rank: rows[-4:] for rank, rows in ranks.items()})
    output = args.output or args.folder / 'decision-analysis.json'
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'differences'}, indent=2))


if __name__ == '__main__':
    main()
