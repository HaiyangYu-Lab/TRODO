import contextlib
import io
import unittest

import torch
from trodo import confidence, parse, refine, summarize, transform


class TestTRODO(unittest.TestCase):
    def test_overlap(self):
        args = '--data d --benign b --positive p --output out.json --calibration 1 --test 1'
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse(args.split())

    def test_probes(self):
        x = torch.rand(32,3,32,32)
        for i in range(len(x)):
            p = transform(x,i,0)
            self.assertTrue(torch.equal(p,transform(x,i,0)))
            self.assertTrue(0 <= p.min() <= p.max() <= 1)

    def test_refinement(self):
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten())
        x = torch.full((2,3,4,4),.5)
        x[:,0] = .7
        y = refine(model,x,42)
        self.assertLessEqual(float((y-x).abs().max()),1/255+1e-7)
        self.assertTrue((confidence(model,y)>confidence(model,x)).all())

    def test_strict_cut(self):
        result = summarize([.25,.25],[.25,0],[.5,.75])
        self.assertEqual((result['auc'],result['fpr'],result['tpr']),(1,0,1))
