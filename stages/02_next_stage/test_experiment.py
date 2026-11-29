import unittest
import numpy as np
import torch
from experiment import Agent, Bicycle, CalibratedBicycle, Scene, SPLITS, load_arrays, features, training_returns

class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.scene=Scene();cls.arr=load_arrays()
    def test_splits_are_disjoint(self):
        groups=[set(SPLITS[k+'_vehicles']) for k in ('train','validation','test')]
        self.assertTrue(all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]))
        self.assertEqual(sum(map(len,groups)),684)
    def test_acceleration_labels_match_recorded_next_speed(self):
        a=(25*self.arr['action']-self.arr['state'][:,3:4])/.1
        np.testing.assert_allclose(self.arr['state'][:,3:4]+.1*a,self.arr['next_state'][:,3:4],atol=1e-5)
        self.assertLess(float(abs(a[SPLITS['train']]).max()),4.)
    def test_gate_removed_and_units_correct(self):
        row=self.scene.tracks[1].iloc[0].copy();row['psi_rad']=0.;row['vx']=16.;row['vy']=0.
        old=Bicycle(row);new=CalibratedBicycle(row,'acceleration');point=[row.x+10,row.y]
        old.step(1.,point);new.step(.5,point)
        self.assertAlmostEqual(old.speed,16.);self.assertAlmostEqual(new.speed,16.2)
    def test_removed_features_do_not_change_policy(self):
        s=self.arr['state'][:8].copy();f=features(self.arr['state'][SPLITS['train']]);std=f.std(0);std[std<.1]=1
        for mode in ('speed','acceleration'):
            a=Agent(f.mean(0),std,mode,device='cpu');before=a.act(s).numpy();s[:,:2]=1234
            np.testing.assert_allclose(before,a.act(s).numpy())
    def test_bc_and_cql_updates_are_finite(self):
        s=torch.tensor(self.arr['state'][:16]);ns=torch.tensor(self.arr['next_state'][:16]);target=torch.tensor(2*self.arr['action'][:16]-1)
        batch=(s,target,ns,torch.tensor(self.arr['reward'][:16]),torch.tensor(self.arr['not_done'][:16]))
        for algo in ('bc','cql'):
            agent=Agent(np.zeros(48),np.ones(48),'speed',algo,'cpu')
            for step in (1,5001):
                values=agent.update(batch,step)
                self.assertTrue(all(torch.isfinite(v).all() for v in values.values()))
                self.assertTrue((agent.act(s).abs()<=1).all())

    def test_calibration_uses_training_trajectories_only(self):
        returns=training_returns(self.arr)
        self.assertTrue((returns[SPLITS['train']]>=0).all())
        self.assertTrue((returns[SPLITS['train']]>0).any())
        self.assertEqual(float(abs(returns[SPLITS['validation']]).sum()),0.)
        self.assertEqual(float(abs(returns[SPLITS['test']]).sum()),0.)
        import pandas as pd
        from experiment import BASE
        episodes=pd.read_csv(BASE/'data/processed/episodes.csv')
        for row in episodes[episodes['split']=='train'].itertuples():
            i=row.end-1
            self.assertAlmostEqual(float(returns[i,0]),float(self.arr['reward'][i,0]),places=6)

    def test_calibrated_update_is_finite(self):
        ix=SPLITS['train'][:16];s=torch.tensor(self.arr['state'][ix])
        batch=tuple(torch.tensor(v[ix]) for v in (self.arr['state'],2*self.arr['action']-1,self.arr['next_state'],self.arr['reward'],self.arr['not_done'],training_returns(self.arr)))
        agent=Agent(np.zeros(48),np.ones(48),'speed','cql','cpu',calibrate=True)
        for step in (1,5001):
            values=agent.update(batch,step)
            self.assertTrue(all(torch.isfinite(v).all() for v in values.values()))

if __name__=='__main__':unittest.main()
