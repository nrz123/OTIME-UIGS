import numpy as np
from recent import NFM,Replay,Trust

def test_gradient_alignment():
    X=np.array([[0,0,4.],[0,1,2.],[1,0,3.],[2,2,1.],[1,2,5.]])
    m=NFM(3,3,7,.01,dim=4,hidden=3);before=m.train(X,7,epochs=2,batch=3);u,i=X[:,:2].astype(int).T;r=X[:,2];g,_,_=m.gradients(m.p,u,i,r,m.mu);ref=[np.zeros_like(p) for p in m.p]
    for j in range(4):np.add.at(ref[j],u if j%2==0 else i,g[j]/len(X))
    ref[6]=g[6]/len(X);ref[7]=g[7]/len(X);eps=1e-6
    plus=[p+eps*d for p,d in zip(before,ref)];minus=[p-eps*d for p,d in zip(before,ref)];a=m.forward(plus,u,i,m.mu)[0];b=m.forward(minus,u,i,m.mu)[0]
    fd=((a-r)**2-(b-r)**2)/(2*eps);np.testing.assert_allclose(m.scores(X,before),fd,atol=1e-7)

def test_causal_replay():
    X=np.array([[0,0,4.],[0,1,2.],[1,0,3.],[2,2,1.]])
    m=Replay(3,3,7,.01,'MEGG-NFM',4,2);m.fit(X);p=m.predict(0,0);m.observe(1,2,5.);assert m.predict(0,0)==p;m.observe(2,1,2.);assert len(m.X)==4 and len(m.pending)==0 and np.array_equal(m.X[-2:],[[1,2,5],[2,1,2]])

def test_trust_finite():
    m=Trust(4,3,7,.03)
    for k in range(1000):
        p=m.predict(k%4,k%3);assert 1<=p<=5;m.observe(k%4,k%3,(k%5)+1)
    assert np.isfinite(m.P).all()
