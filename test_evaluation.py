"""A perfect track and a deliberately split identity test the scoring pipeline."""
import csv
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from evaluate import score
from visualize import read_rows


class EvaluationTest(unittest.TestCase):
    def test_split_identity(self):
        name = 'MOT17-05-FRCNN'
        with TemporaryDirectory() as tmp:
            original = Path.cwd()
            try:
                os.chdir(tmp)
                with ZipFile('MOT17Labels.zip', 'w') as z:
                    z.writestr(f'train/{name}/seqinfo.ini', '[Sequence]\nseqLength=2\n')
                    z.writestr(f'train/{name}/gt/gt.txt',
                               '1,1,1,1,20,30,1,1,1\n2,1,1,1,20,30,1,1,1\n')
                for version, second_id in [('baseline', 1), ('motion', 2)]:
                    path = Path('runs') / version / 'data' / (name+'.txt')
                    path.parent.mkdir(parents=True)
                    with path.open('w', newline='') as file:
                        for frame, identity in enumerate([1, second_id], 1):
                            csv.writer(file).writerow([frame,identity,1,1,20,30,1,-1,-1,-1])
                    self.assertEqual(read_rows(path)[1], [(1,[0,0,20,30])])
                score(name, Path.cwd())
                good, split = [json.loads((Path('runs') / v / (name+'.json')).read_text())
                               for v in ['baseline','motion']]
                self.assertEqual(good['IDF1'], 100)
                self.assertEqual(good['IDSW'], 0)
                self.assertEqual(split['IDSW'], 1)
                self.assertEqual(split['IDF1'], 50)
            finally:
                os.chdir(original)
