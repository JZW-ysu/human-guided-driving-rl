import math, random, unittest
import numpy as np
import torch
from experiment import Policy, seed_all
from cql_followup import CheckedAgent, action_log_prob, log_jacobian, preserve_rng
from safety_reward import risk_features, build_reward

def state(front=14.,left=0.,speed=5.,heading=0.,ego=10.):
    s=np.zeros((1,49),np.float32);s[:,2:4]=ego;s[:,6:8]=[4,2]
    s[:,8:15]=[4,2,left,front,speed,math.cos(heading),math.sin(heading)];s[:,44]=1
    return s

class SafetyTests(unittest.TestCase):
    def test_analytical_ttc(self):
        self.assertAlmostEqual(risk_features(state())['ttc_seconds'][0],2.)
        self.assertTrue(np.isinf(risk_features(state(speed=15))['ttc_seconds'][0]))
        self.assertAlmostEqual(risk_features(state(front=-14,speed=15))['ttc_seconds'][0],2.)
        self.assertTrue(np.isinf(risk_features(state(left=5))['ttc_seconds'][0]))
    def test_masks_and_overlap(self):
        s=state(front=2,speed=10);self.assertEqual(risk_features(s)['geometric_overlap'][0],1)
        s[:,44]=0;r=risk_features(s)
        self.assertEqual(r['geometric_overlap'][0],0);self.assertTrue(np.isinf(r['ttc_seconds'][0]))
        self.assertEqual(r['headway_risk'][0],0)
    def test_crossing(self):
        s=state(front=10,left=10,speed=10,heading=-math.pi/2)
        self.assertAlmostEqual(risk_features(s)['ttc_seconds'][0],.7,places=6)
    def test_geometry_random_orientations(self):
        from src.simulator import rectangle_corners, rectangles_intersect
        import inspect
        # Independent SAT projection implementation for random static poses.
        rng=np.random.default_rng(3)
        for _ in range(100):
            x,y=rng.uniform(-8,8,2);a=rng.uniform(-math.pi,math.pi);s=state(x,y,10,a)
            ego=np.array([[2,1],[2,-1],[-2,-1],[-2,1]])
            rot=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
            other=ego@rot.T+[x,y];hit=True
            for poly in (ego,other):
                for i in (0,1):
                    edge=poly[(i+1)%4]-poly[i];axis=np.array([-edge[1],edge[0]])
                    p,q=ego@axis,other@axis
                    if p.max()<q.min() or q.max()<p.min():hit=False
            self.assertEqual(bool(risk_features(s)['geometric_overlap'][0]),hit)
    def test_reward_data_audit(self):
        reward,risk,terms,scale=build_reward(False)
        self.assertTrue(np.isfinite(reward).all());self.assertGreaterEqual(float(reward.min()),-12.57)
        self.assertLessEqual(float(reward.max()),.5);self.assertGreater((reward<0).sum(),0)
        self.assertEqual(risk['geometric_overlap'].sum(),0)

class UpdateTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);seed_all(9)
    def test_stable_density(self):
        actor=Policy(np.zeros(48),np.ones(48),'acceleration');s=torch.tensor(np.repeat(state(),4,axis=0))
        a=torch.tensor([[-.8],[-.3],[.2],[.7]])
        mu,ls=actor(s)
        dist=torch.distributions.TransformedDistribution(torch.distributions.Normal(mu,ls.exp()),[torch.distributions.TanhTransform()])
        self.assertTrue(torch.allclose(action_log_prob(actor,s,a),dist.log_prob(a),atol=1e-4))
        u=torch.tensor([-100.,-20.,0.,20.,100.],requires_grad=True);v=log_jacobian(u)
        self.assertTrue(torch.isfinite(v).all());v.sum().backward();self.assertTrue(torch.isfinite(u.grad).all())
    def test_likelihood_constrains_variance(self):
        actor=Policy(np.zeros(48),np.ones(48),'acceleration');s=torch.tensor(np.repeat(state(),4,axis=0));a=torch.zeros((4,1))
        mse=(actor.deterministic(s)-a).square().mean();mse.backward()
        self.assertIsNone(actor.logstd.bias.grad)
        actor.zero_grad();(-action_log_prob(actor,s,a).mean()).backward()
        self.assertGreater(abs(float(actor.logstd.bias.grad)),.1)
    def test_rng_isolation(self):
        seed_all(17);expected=(random.random(),np.random.rand(),torch.rand(3))
        seed_all(17)
        with preserve_rng():seed_all(2026);torch.rand(15)
        self.assertEqual(random.random(),expected[0]);self.assertEqual(np.random.rand(),expected[1]);self.assertTrue(torch.equal(torch.rand(3),expected[2]))
    def test_all_updates_finite_and_target_detached(self):
        s=torch.tensor(np.repeat(state(),16,axis=0));a=torch.zeros((16,1));ns=s.clone();r=torch.ones_like(a)*.2;m=torch.ones_like(a)
        for variant in ('scaled_mse','raw_mse','raw_likelihood','raw_likelihood_safety'):
            agent=CheckedAgent(np.zeros(48),np.ones(48),variant,'cpu')
            before=agent.actor.mu.bias.detach().clone()
            for step in (1,5001):
                values=agent.update((s,a,ns,r,m,r*10),step)
                self.assertTrue(all(torch.isfinite(v) for v in values.values()))
            self.assertFalse(torch.equal(before,agent.actor.mu.bias))
            self.assertTrue(all(p.grad is None for p in agent.t1.parameters()))

if __name__=='__main__':unittest.main()
