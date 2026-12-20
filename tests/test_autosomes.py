"""CPU-only tests for pooled chromosome handling and feature alignment."""
import importlib.util
import unittest
from build_autosomes import PARTS,QUOTA


class DesignTests(unittest.TestCase):
    def test_partition(self):
        all_chromosomes = sum(PARTS.values(),[])
        self.assertEqual(sorted(all_chromosomes),list(range(1,23)))
        self.assertIn(21,PARTS["train"])
        self.assertEqual([2*len(PARTS[k])*QUOTA[k] for k in PARTS],[120000,20000,60000])


@unittest.skipUnless(importlib.util.find_spec("sklearn"),"Install the experiment environment for numeric checks")
class AutosomalTests(unittest.TestCase):
    def test_coordinate_groups_and_stratification(self):
        import numpy as np
        from autosome_audit import groups,draws
        rows = []
        for chrom in ("chr1","chr3"):
            for gene,start in [("a",10),("b",20),("c",222)]:
                rows.extend([dict(chromosome=chrom,window_start_0based=start,
                                  window_end_0based_exclusive=start+202,gene_id=chrom+gene)]*2)
        g=groups(rows)
        self.assertEqual(len(set(g)),4)
        self.assertEqual(g[0],g[2])
        self.assertNotEqual(g[0],g[6])
        self.assertNotEqual(g[2],g[4])
        _,w=draws(rows,n=50)
        self.assertTrue(np.all(w[:,:2].sum(axis=1)==2))
        self.assertTrue(np.all(w[:,2:].sum(axis=1)==2))

    def test_onehot_and_controls(self):
        import numpy as np
        from autosome_probe import features,dna
        x=dna([dict(sequence="A"*100+"GT"+"C"*100)])
        self.assertEqual(features("oh100",x,slice(None)).shape,(1,808))
        self.assertEqual(features("outer",x,slice(None)).shape,(1,736))
        np.testing.assert_array_equal(features("oh0",x,slice(None)),[[0,0,1,0,0,0,0,1]])
        np.testing.assert_array_equal(features("gc",x,slice(None)),[[0.,1.]])

    def test_pair_ranking(self):
        import numpy as np
        from autosome_evaluate import pair_rank
        self.assertEqual(pair_rank(np.array([.2,.1,.5,.5])),.75)
