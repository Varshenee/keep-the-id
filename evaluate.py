"""Score one sequence at a time with TrackEval's MOT17 pedestrian preprocessing."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import trackeval


def score(name, folder):
    versions = ['baseline', 'motion']
    with TemporaryDirectory() as tmp:
        with ZipFile(folder / 'MOT17Labels.zip') as archive:
            for suffix in ['seqinfo.ini', 'gt/gt.txt']:
                archive.extract(f'train/{name}/{suffix}', tmp)
        dataset = trackeval.datasets.MotChallenge2DBox(dict(
            GT_FOLDER=str(Path(tmp) / 'train'), TRACKERS_FOLDER='runs',
            SKIP_SPLIT_FOL=True, TRACKERS_TO_EVAL=versions, SEQ_INFO={name: None},
            BENCHMARK='MOT17', DO_PREPROC=True, PRINT_CONFIG=False))
        for version in versions:
            raw = dataset.get_raw_seq_data(version, name)
            data = dataset.get_preprocessed_seq_data(raw, 'pedestrian')
            results = {}
            for metric in [trackeval.metrics.HOTA(), trackeval.metrics.Identity(),
                           trackeval.metrics.CLEAR()]:
                results.update(metric.eval_sequence(data))
            summary = dict(HOTA=float(results['HOTA'].mean()*100),
                           IDF1=float(results['IDF1']*100),
                           MOTA=float(results['MOTA']*100), IDSW=int(results['IDSW']))
            print(name, version, {k: round(v, 2) for k, v in summary.items()})
            (Path('runs') / version / f'{name}.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    split = json.loads(Path('sequences.json').read_text(encoding='utf-8-sig'))
    parser.add_argument('sequence', choices=split['tuning'] + split['testing'])
    parser.add_argument('--data', type=Path, default=Path.home() / 'Downloads')
    args = parser.parse_args()
    score(args.sequence, args.data)
