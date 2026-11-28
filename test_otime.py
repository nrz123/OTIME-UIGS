import numpy as np, torch, pytest
from dataclasses import replace
from otime import OTIME, Config
from otime.memory import LocalMemory
from otime.index import LocalSTIP
from otime.data import Dataset, Event

def dataset(n=40):
    return Dataset([Event(j % 4, j % 5, 1 + j % 5, j * 0.2) for j in range(n)], 12, 12, 1.0, 5.0, 'test')

def test_run_interface_and_config():
    torch.set_num_threads(1)
    cfg = Config(warmup=10, refresh_limit=0, max_updates=6, update_error=-1.0)
    e = OTIME(dataset(), cfg, policy='off')
    r = e.run(False, True)
    assert r['tested_interactions'] == 30 and r['exact_checks'] == 30 and r['index_valid']
    assert e.refreshed_vectors == 0
    assert len(e.rows) == len(e.results) == 30
    assert r['updates'] == 6
    with pytest.raises(RuntimeError):
        e.run(False)
    with pytest.raises(ValueError):
        OTIME(dataset(), replace(cfg, warmup=40)).run(False)
    with pytest.raises(ValueError):
        replace(cfg, refresh_momentum=2.0)

def test_recommend_readonly_and_snapshot():
    torch.set_num_threads(1)
    e = OTIME(dataset(), Config(warmup=10), policy='off')
    e.warmup()
    x = Event(1, 2, 5, 3.0)
    e._prepare(x)
    s = e.search(x)
    pred = e._score(x, s)
    z = e.model(*e._tensor_ids(x))[0]
    assert abs(float(e.differentiable(z, e.snapshot).detach()) - pred) < 2e-06

    def state():
        return repr((e.bias.users, e.bias.items, e.bias.time_global, e.bias.time_users, e.bias.time_items, e.ordinal.user, e.ordinal.item, e.ordinal.recent, e.access, e.ordinal.count, e.updates, e.memory.position, e.bias.clock))
    a = state()
    pending = e.pending
    got = e.recommend(11, [1, 2, 8, 9, 10])
    assert len(got) == 5
    assert state() == a and e.pending is pending
    e.recommend(1, [0, 1, 2, 8, 9])
    assert state() == a

def test_free_pool_retire_reuse_compact():
    rng = np.random.default_rng(123)
    m = LocalMemory(90)
    idx = LocalSTIP(3, 4)
    idx.build(m)
    for j in range(256):
        rid, _ = m.upsert(j, j, 3, 0, rng.normal(size=3))
        idx.insert(rid, m)
    assert idx.validate(m)
    cap = idx.capacity
    for j in range(250):
        idx.remove(j)
        m.remove(j)
    assert idx.free_set and idx.validate(m)
    free = next(iter(idx.free_set))
    idx.counts[free] = 1
    assert not idx.validate(m)
    idx.counts[free] = 0
    for j in range(256, 280):
        rid, _ = m.upsert(j, j, 3, 0, rng.normal(size=3))
        idx.insert(rid, m)
    assert idx.validate(m)
    idx.build(m)
    assert idx.validate(m) and idx.capacity < cap and (idx.compactions == 1)
    for _ in range(20):
        q = rng.normal(size=3)
        a = idx.search(q, 0, m)
        b = idx.search(q, 0, m, brute_force=True)
        assert a.ids == b.ids and np.allclose(a.weights, b.weights)

def test_pagl_counts_and_cost_groups():
    torch.set_num_threads(1)
    e = OTIME(dataset(), Config(warmup=10, update_error=-1.0), policy='on')
    e.warmup()
    e._prune_loss = lambda event, z, traces: (z.sum() * 0, 0)
    r = e.step(e.data.events[10], audit=True)
    assert r['pagl_decision'] == 1 and r['pagl'] == 1 and (r['pagl_effective'] == 0) and (r['pagl_gradient'] == 0)
    assert e.pag_used == 1 and e.pag_effective == 0 and (len(e.cost_stats[1]) == 1)
    e._prune_loss = lambda event, z, traces: (z.sum() + 25, 1)
    r = e.step(e.data.events[11], audit=True)
    assert r['pagl_decision'] == 1 and r['pagl_effective'] == 1 and (r['pagl_gradient'] == 1)
    assert e.pag_used == 2 and e.pag_effective == 1 and (e.pag_gradient == 1)

def test_rebuild_tail_and_expiry():
    rng = np.random.default_rng(3)
    m = LocalMemory(90)
    idx = LocalSTIP(2, 4, shrink_ratio=8)
    idx.build(m)
    for j in range(48):
        rid, _ = m.upsert(j, j, 3, 0, rng.normal(size=2))
        idx.insert(rid, m)
    assert idx.validate(m)
    old = idx.capacity
    for j in range(16):
        idx.remove(j)
        m.remove(j)
    idx.build(m)
    assert idx.validate(m) and idx.capacity == old
    if len(idx.nodes) < idx.capacity:
        idx.children[len(idx.nodes), 0] = 0
        assert not idx.validate(m)
        idx.children[len(idx.nodes), 0] = -1
    assert idx.validate(m)
    for j in m.expire(100):
        idx.remove(j)
    assert idx.needs_compaction(m)
    idx.build(m)
    assert idx.capacity == 16 and idx.validate(m)
import numpy as np, torch
from otime.memory import ResidualProfiles
from otime.association import sparsemax_numpy

def test_memory_indices():
    m = LocalMemory(2)
    a, _ = m.upsert(0, 0, 3, 0, np.zeros(2))
    b, _ = m.upsert(0, 1, 4, 1, np.ones(2))
    c, _ = m.upsert(0, 0, 5, 2, np.zeros(2))
    assert a not in m.position
    assert [r.rid for r in m.recent(m.by_user, 0)] == [c, b]
    m.expire(4)
    assert m.active == [c] and m.by_item[0] == {c: None}

def test_chord():
    p = ResidualProfiles()
    p.change(0, 0, 1.0)
    p.change(1, 0, -1.0)
    p.change(2, 1, 1.0)
    d, _ = p.chord(p.users, p.un, 0, 1)
    assert d == 4.0
    a, _ = p.chord(p.users, p.un, 0, 2)
    b, _ = p.chord(p.users, p.un, 2, 1)
    assert np.sqrt(d) <= np.sqrt(a) + np.sqrt(b)
    p.change(0, 0)
    assert 0 not in p.users

def test_local_index_and_boundary():
    rng = np.random.default_rng(7)
    m = LocalMemory(3)
    idx = LocalSTIP(4, 8)
    idx.build(m)
    for j in range(100):
        rid, _ = m.upsert(j, j, 3, j / 100, rng.normal(size=4))
        idx.insert(rid, m)
    for j in range(40):
        idx.remove(j)
        m.remove(j)
    idx.refresh_batch({j: rng.normal(size=4) for j in range(40, 60)}, m)
    assert idx.validate(m)
    q = np.zeros(4)
    sr = idx.search(q, 1, m)
    f = idx.search(q, 1, m, brute_force=True)
    assert sr.ids == f.ids
    assert np.allclose(sr.weights, f.weights)
    cfg = Config(temporal_coef=0.0)
    pool = idx.boundary_pool(q, 1, m, sr.beta, cfg, cap=1000, node_cap=1000)
    expected = {j for j, r in m.records.items() if np.linalg.norm(r.vector.astype(float)) <= sr.beta + cfg.sparse_tau}
    assert set(pool) == expected

def test_revised_causality_sparse_and_drift():
    torch.set_num_threads(1)
    ds = Dataset([Event(i % 3, i % 4, 1 + i % 5, i * 0.1) for i in range(20)], 10, 10, 1.0, 5.0, 'unit')
    cfg = Config(warmup=10, max_updates=20)
    e = OTIME(ds, cfg, policy='off')
    e.warmup()
    before = e.model.user.weight[9].detach().clone()
    x = ds.events[10]
    e._prepare(x)
    s = e.search(x)
    p = e._score(x, s)
    z = e.model(*e._tensor_ids(x))[0]
    assert abs(float(e.differentiable(z, e.snapshot).detach()) - p) < 2e-06
    old = e.model.user.weight[9].detach().clone()
    e.step(x)
    assert torch.equal(old, e.model.user.weight[9])
    assert torch.equal(before, old)
    for r in e.memory.records.values():
        assert np.linalg.norm(e._encode_numpy(Event(r.user, r.item, 0, r.time)) - r.vector) <= e.drift_bound(r.rid) + 2e-06
    count = e.ordinal.count
    updates = e.updates
    e.recommend(0, range(10))
    assert e.ordinal.count == count and e.updates == updates
    assert e.index.validate(e.memory)

def test_sparse_previously_touched_row_stays_fixed():
    torch.set_num_threads(1)
    ds = Dataset([], 4, 4, 1.0, 5.0, 'unit')
    e = OTIME(ds, Config(warmup=0), policy='off')
    e.index.build(e.memory)
    a = Event(0, 0, 5, 0)
    e._prepare(a)
    e._score(a, e.search(a))
    e._train_one(a, [], [], True, False)
    old = e.model.user.weight[0].detach().clone()
    b = Event(1, 1, 2, 1)
    e._prepare(b)
    e._score(b, e.search(b))
    e._train_one(b, [], [], True, False)
    assert torch.equal(old, e.model.user.weight[0])

def test_exact_deletion_boundary_and_safe_skip():
    m = LocalMemory(90)
    idx = LocalSTIP(1, 2)
    for j, d in enumerate([0.0, 0.1, 0.21, 2.0]):
        m.upsert(j, j, 3, 0, np.array([d]))
    idx.build(m)
    cfg = Config(temporal_coef=0.0)
    q = np.zeros(1)
    sr = idx.search(q, 0, m)
    assert sr.ids == [0, 1]
    pool = idx.boundary_pool(q, 0, m, sr.beta, cfg)
    assert set(pool) == {0, 1, 2}
    remain = [j for j in pool if j != 0]
    w, _ = sparsemax_numpy(np.array([float(m.records[j].vector[0]) for j in remain]), 0.3)
    assert np.allclose(dict(zip(remain, w))[2], 0.3166667)
    assert idx.boundary_pool(q, 0, m, sr.beta, cfg, cap=1) is None


def test_product_distance_and_diagnostic_causality():
    from geometry import audit_geometry, compare_geometry
    torch.set_num_threads(1)
    e = OTIME(dataset(), Config(warmup=10), policy='off')
    e.warmup()
    event = e.data.events[10]
    e._prepare(event)
    sr = e.search(event)
    pred = e._score(event, sr)
    # Direct distance uses explicit query residual, independent of hidden rating.
    changed = Event(event.user,event.item,6-event.rating,event.time)
    assert e.search(changed).ids == sr.ids
    assert e._score(changed,e.search(changed)) == pred
    for r in e.memory.records.values():
        assert e.relationship(event,r,0.) == e.relationship(changed,r,0.)
    state = repr((e.bias.users,e.bias.items,e.rprofiles.users,e.memory.active,e.access,e.rng.getstate(),e.updates))
    x = audit_geometry(e,event,sr)
    assert repr((e.bias.users,e.bias.items,e.rprofiles.users,e.memory.active,e.access,e.rng.getstate(),e.updates)) == state
    assert x['uigs_error_sq'] == pytest.approx((pred-event.rating)**2, abs=1e-6)
    assert compare_geometry([0,1,2],[0,1,2])['stress'] == 0
    assert compare_geometry([0,1,2],[0,1,2])['top5_agreement'] == 1
    assert compare_geometry([],[]) == {}
    with pytest.raises(ValueError):
        Config(geometry_fresh_fraction=1.1)


def test_exact_indexed_topk_dynamic_and_ties():
    from otime.association import time_penalty
    rng = np.random.default_rng(19)
    memory = LocalMemory(90)
    idx = LocalSTIP(4,8)
    idx.build(memory)
    for j in range(128):
        rid,_=memory.upsert(j,j,3,j/10,np.round(rng.normal(size=4),1))
        idx.insert(rid,memory)
    for j in range(45):
        idx.remove(j); memory.remove(j)
    idx.refresh_batch({j: np.zeros(4) for j in range(45,53)},memory)
    for q in [np.zeros(4),*rng.normal(size=(6,4))]:
        ids=list(memory.records)
        vectors=np.stack([memory.records[j].vector for j in ids]).astype(float)
        times=np.array([memory.records[j].time for j in ids])
        for coef in [0.,.02]:
            d=np.linalg.norm(vectors-q,axis=1)+time_penalty(20,times,coef,30)
            for k in [0,1,5,10,200]:
                expected=np.lexsort((ids,d))[:k]
                got,dist,scanned=idx.topk(q,20,memory,k,coef,30)
                assert got==[ids[j] for j in expected]
                assert np.allclose(dist,d[expected],atol=1e-10)
                assert scanned<=len(memory)
    assert idx.validate(memory)


def test_compiled_projection_matches_reference():
    from benchmark import active_threshold
    from otime.association import sparsemax_threshold
    rng = np.random.default_rng(13)
    for d in [np.zeros(1), np.zeros(20), np.array([0.,.1,.21]), *[rng.random(n)*3 for n in (5,32,100,1000)]]:
        for tau in (.02,.3,1.):
            assert active_threshold(d,tau)==pytest.approx(sparsemax_threshold(d,tau),abs=1e-12)


def test_baselines_rating_not_used_in_prediction():
    from baselines import OnlineBaseline, GRID
    ds=dataset()
    for kind,params in GRID.items():
        model=OnlineBaseline(ds,kind,params[0],7)
        for e in ds.events[:10]:
            model.expire(e.time);p,_,x,base=model.predict(e);model.observe(e,p,x,base)
        e=ds.events[10];model.expire(e.time)
        altered=Event(e.user,e.item,6-e.rating,e.time)
        p,mode,_,_=model.predict(e);p2,mode2,_,_=model.predict(altered)
        assert p==p2 and mode==mode2


def test_temporal_geometry_modes_and_time_invariance():
    import math
    cfg = Config()
    m = OTIME(dataset(), cfg, policy='off')
    for gap in (0., 7., 12., 30.):
        target, weight = m.geometry_supervision(.4,.8,gap)
        assert target == .4
        assert weight == .8 * math.exp(-gap/12)
        assert m.geometry_supervision(.4,0.,gap)[1] == 0
    u = OTIME(dataset(), replace(cfg,geometry_time_mode='uniform'), policy='off')
    assert u.geometry_supervision(.4,.8,30.) == (.4,.8)
    x = OTIME(dataset(), replace(cfg,geometry_time_mode='explicit'), policy='off')
    assert x.geometry_supervision(.4,.8,30.) == (math.hypot(.4,1.),.8)
    assert x.geometry_supervision(2.,.8,30.) == (2.,.8)
    a,b=Event(1,2,3,2.),Event(1,2,5,70.)
    assert np.array_equal(m._encode_numpy(a),m._encode_numpy(b))
    with pytest.raises(ValueError):
        replace(cfg, geometry_time_mode='invalid')
    with pytest.raises(ValueError):
        replace(cfg, metric_gap_days=0.)


def test_temporal_diagnostics_read_only_and_exact_search():
    from temporal_study import diagnose
    torch.set_num_threads(1)
    for mode in ('weighted','uniform','explicit'):
        m=OTIME(dataset(),Config(warmup=10,geometry_time_mode=mode),policy='off')
        m.warmup(); e=m.data.events[10]; m._prepare(e)
        sr=m.search(e); pred=m._score(e,sr)
        before=(m.rng.getstate(), m.pending, m.snapshot, list(m.memory.records), m.updates)
        age,cross=diagnose(m,e,0)
        assert m.rng.getstate()==before[0] and m.pending is before[1] and m.snapshot is before[2]
        assert list(m.memory.records)==before[3] and m.updates==before[4]
        assert all(r['old_hit']<=r['n_old_target'] for r in cross)
        assert all(r['sum_sq']>=0 for r in age)
        assert abs(m._score(Event(e.user,e.item,6-e.rating,e.time),m.search(e))-pred)<1e-10
        row=m.step(e,audit=True)
        assert row['weight_error']<1e-8 and m.index.validate(m.memory)


def test_temporal_weight_floor():
    import math
    cfg = Config(metric_min_weight=.2)
    m = OTIME(dataset(), cfg, policy='off')
    weights = [m.geometry_supervision(.4,.8,g)[1] for g in (0,7,15,30,90,10000)]
    assert weights[0] == .8
    assert all(a >= b >= .8*.2 for a,b in zip(weights,weights[1:]))
    assert weights[3] == pytest.approx(.8*(.2+.8*math.exp(-30/12)))
    assert m.geometry_supervision(.4,0,30) == (.4,0)
    assert m.geometry_supervision(.4,.8,-30) == m.geometry_supervision(.4,.8,30)
    for floor in (-.01,1.01,float('nan'),float('inf')):
        with pytest.raises(ValueError):
            replace(cfg,metric_min_weight=floor)
    full = OTIME(dataset(),replace(cfg,metric_min_weight=1),policy='off')
    assert full.geometry_supervision(.4,.8,30) == (.4,.8)


def test_coupled_kernel_and_penalty():
    from otime.association import temporal_multiplier, time_penalty, penalty_scalar
    age = np.array([0., 1., 7., 30., 90., 10000.])
    for floor in (0., .2, .5, 1.):
        cfg = Config(metric_min_weight=floor)
        m = OTIME(dataset(), cfg, policy='off')
        p = time_penalty(0., -age, *cfg.penalty_args)
        assert np.allclose(p, [penalty_scalar(a, *cfg.penalty_args) for a in age])
        assert p[0] == 0 and np.all(np.diff(p) >= 0)
        g = temporal_multiplier(age, cfg.metric_tau_days, floor)
        assert np.allclose(np.exp(-p/cfg.temporal_coef), g)
        for a, b in zip(age, g):
            assert m.geometry_supervision(.4,.8,a) == pytest.approx((.4,.8*b))
        if floor > 0:
            assert p[-1] == pytest.approx(-cfg.temporal_coef*np.log(floor))
    for bad in (float('nan'), float('inf')):
        with pytest.raises(ValueError): Config(temporal_coef=bad)


def test_coupled_index_topk_bounds_and_boundary():
    from otime.association import time_penalty, sparsemax_numpy
    from otime.index import lower
    rng = np.random.default_rng(13)
    mem = LocalMemory(1000)
    for j in range(80):
        mem.upsert(j,0,3.,float(j),rng.normal(size=4)*.2)
    ix = LocalSTIP(4,8); ix.build(mem)
    q = rng.normal(size=4)*.2
    for floor in (0., .2, .5, 1.):
        cfg = Config(metric_min_weight=floor, temporal_coef=.08)
        coef,scale,f = cfg.penalty_args
        sr = ix.search(q,80.,mem,cfg.sparse_tau,coef,scale,temporal_floor=f)
        records = list(mem.records.values()); ids=np.array([r.rid for r in records]); d=np.linalg.norm(np.stack([r.vector for r in records]).astype(float)-q,axis=1)+time_penalty(80.,np.array([r.time for r in records]),*cfg.penalty_args)
        w,beta=sparsemax_numpy(d,cfg.sparse_tau)
        assert dict(zip(sr.ids,sr.weights)) == pytest.approx(dict(zip(ids[w>1e-12],w[w>1e-12])))
        got, dist, _=ix.topk(q,80.,mem,5,*cfg.penalty_args)
        order=np.lexsort((ids,d))[:5]; assert got==ids[order].tolist() and np.allclose(dist,d[order])
        assert lower(q,ix.nodes[0].center,ix.nodes[0].lo,ix.nodes[0].hi,ix.nodes[0].radius,ix.nodes[0].latest,80.,*cfg.penalty_args)<=d.min()+1e-12
        pool=ix.boundary_pool(q,80.,mem,beta,cfg,cap=80)
        assert set(pool)==set(ids[d<=beta+cfg.sparse_tau+1e-10])


def test_invalid_temporal_configuration_and_index_inputs():
    """NaN must not silently bypass the positive-scale or index guards."""
    for name in ('metric_gap_days','window_days','time_bias_tau_days','metric_tau_days','temporal_coef','temporal_scale'):
        for val in (float('nan'),float('inf')):
            with pytest.raises(ValueError): Config(**{name:val})
    with pytest.raises(ValueError): Config(time_bias_tau_days=0.)
    mem=LocalMemory(90);mem.upsert(0,0,3.,0.,np.zeros(2));ix=LocalSTIP(2);ix.build(mem)
    for name in ('temporal_coef','temporal_scale','temporal_floor'):
        with pytest.raises(ValueError):ix.search(np.zeros(2),1.,mem,**{name:float('nan')})
        with pytest.raises(ValueError):ix.topk(np.zeros(2),1.,mem,**{name:float('nan')})


def test_advanced_prediction_cannot_read_current_rating():
    from advanced import GRID_ADV, MODELS
    torch.set_num_threads(1)
    for kind, cls in MODELS.items():
        model=cls(dataset(),GRID_ADV[kind][0],7)
        a=Event(0,1,1,2.0);b=Event(0,1,5,2.0)
        p,mode,_,_=model.predict(a)
        q,other,_,_=model.predict(b)
        assert (p,mode)==(q,other)
        pred,mode,x,ctx=model.predict(b)
        model.observe(b,pred,x,ctx)
        assert np.isfinite(model.predict(Event(0,2,3,3.0))[0])


def test_frozen_relation_scores_invariant_to_heldout_label_permutation(tmp_path):
    import pandas as pd
    from extended_study import relation
    torch.set_num_threads(1)
    train=[Event(j,j,1+j%5,float(j)) for j in range(6)]
    hold=[Event(j,(j+1)%6,1+j%5,10.+j) for j in range(6)]
    data=Dataset(train+hold,6,6,1.,5.,'masked')
    model=OTIME(data,Config(warmup=6),policy='off');model.warmup()
    a=tmp_path/'a';b=tmp_path/'b';a.mkdir();b.mkdir()
    before=[v.detach().clone() for v in model.model.parameters()]
    count=model.updates;records=list(model.memory.records)
    relation(model,data,6,a)
    changed=Dataset(train+[replace(e,rating=6-e.rating) for e in hold],6,6,1.,5.,'permuted')
    relation(model,changed,6,b)
    pd.testing.assert_frame_equal(pd.read_csv(a/'relation_scores_unlabeled.csv'),pd.read_csv(b/'relation_scores_unlabeled.csv'))
    assert all(torch.equal(x,y) for x,y in zip(before,model.model.parameters()))
    assert model.updates==count and list(model.memory.records)==records


def test_random_batch_warmup_budget_and_causality():
    torch.set_num_threads(1)
    ds = dataset(80)
    cfg = Config(warmup=40, warmup_mode='random_batch', warmup_sample_size=15,
                 warmup_batch_size=4, warmup_steps=6, max_updates=2)
    m = OTIME(ds, cfg, policy='off'); m.warmup()
    assert m.warmup_info['selected'] == 15 and m.warmup_info['optimizer_steps'] == 6
    assert m.bias.clock == ds.events[39].time and m.updates == 0
    assert m.index.validate(m.memory)
    for r in m.memory.records.values():
        assert r.time <= ds.events[39].time
        assert np.allclose(r.vector, m._encode_numpy(Event(r.user,r.item,r.rating,r.time)), atol=1e-6)
    assert m.step(ds.events[40], audit=True)['weight_error'] < 1e-8
    changed = Dataset(ds.events[:40] + [Event(e.user,e.item,6-e.rating,e.time) for e in ds.events[40:]], ds.num_users,ds.num_items,1.,5.,'changed')
    other = OTIME(changed,cfg,policy='off'); other.warmup()
    ref = OTIME(ds,cfg,policy='off'); ref.warmup()
    assert all(torch.equal(p,q) for p,q in zip(ref.model.parameters(),other.model.parameters()))
    assert np.array_equal(ref.theta,other.theta)


def test_random_batch_empty_and_invalid():
    with pytest.raises(ValueError):
        Config(warmup_mode='random_batch',warmup_batch_size=0)
    m=OTIME(dataset(),Config(warmup=0,warmup_mode='random_batch'),policy='off');m.warmup()
    assert m.warmup_info['optimizer_steps']==0 and len(m.memory)==0
    m.step(m.data.events[0],audit=True)
