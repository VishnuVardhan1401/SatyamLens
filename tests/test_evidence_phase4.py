import json
from zipfile import ZipFile
import pytest
from src.evidence.core import (BM25, clean_claim, decide, evidence_groups, parse_page,
                               retrieval_metrics, rrf, strict_hit, sha256, read_jsonl)
from src.evidence.corpus import build
from src.evidence.evaluate import sample_dev, evaluate


def doc(page, sid, text):
    return next(parse_page({'id':page, 'lines':f'{sid}\t{text}'}))


def gold(label='SUPPORTS', id=1, claim='Example'):
    return {'id':id,'claim':claim,'label':label,'evidence':[[[1,2,'Earth',0],[1,3,'Earth',1]],[[1,4,'Moon',0]]] if label != 'NOT ENOUGH INFO' else [[[1,2,None,None]]]}


def dump(path, rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return path


@pytest.mark.parametrize('bad',['','   ',None,'a'*2001])
def test_claim_invalid(bad):
    with pytest.raises(ValueError): clean_claim(bad)


def test_claim_preserves_negation():
    assert clean_claim('Earth   is NOT flat.') == 'Earth is NOT flat.'


def test_parse_page():
    rows=list(parse_page({'id':'Earth_-LRB-planet-RRB-', 'lines':'0\tEarth\tlink\n3\tMoon\ninvalid\n4\t'}))
    assert [r['sentence_id'] for r in rows]==[0,3]
    assert rows[0]['id']=='Earth_-LRB-planet-RRB-#0'
    assert rows[0]['title']=='Earth (planet)'
    assert rows[0]['text']=='Earth'


def test_gold_groups():
    assert evidence_groups(gold()) == [{'Earth#0','Earth#1'},{'Moon#0'}]
    assert evidence_groups(gold('NOT ENOUGH INFO')) == []


def test_bm25():
    b=BM25([doc('Earth',0,'Earth is a planet'),doc('Cat',0,'A feline animal')])
    assert b.search('Earth planet')[0]=='Earth#0'
    assert b.search('xyz')==[]


def test_rrf():
    assert rrf(['a','b'],['b','c'])[0]=='b'
    assert rrf(['a','a'],[])==['a']


def prob(key, e, c):
    return {'id':key,'nli':{'entailment':e,'contradiction':c,'neutral':1-e-c}}


@pytest.mark.parametrize('rows,label', [([prob('a',.9,.05)],'SUPPORTS'),([prob('a',.05,.9)],'REFUTES'),([prob('a',.6,.1)],'NOT ENOUGH INFO'),([], 'NOT ENOUGH INFO'),([prob('a',.9,.05),prob('b',.05,.9)],'NOT ENOUGH INFO')])
def test_verdict(rows,label):
    assert decide(rows)[0]==label


def test_invalid_threshold():
    with pytest.raises(ValueError): decide([], .5)


def test_metrics_and_strict():
    g=gold()
    assert retrieval_metrics(evidence_groups(g),['bad','Moon#0'],2)=={'recall':1/3,'mrr':.5,'complete_group':1.}
    assert not strict_hit(g,'SUPPORTS',['Earth#0'])
    assert strict_hit(g,'SUPPORTS',['Moon#0'])
    assert not strict_hit(g,'REFUTES',['Moon#0'])


def test_corpus(tmp_path):
    train=dump(tmp_path/'train.jsonl',[gold()])
    wiki=tmp_path/'wiki.zip'
    with ZipFile(wiki,'w') as z:
        z.writestr('wiki-pages/wiki-001.jsonl','\n'.join(json.dumps({'id':p,'lines':'0\tFirst sentence\n1\tSecond sentence'}) for p in ['Earth','Moon','Background','Other']))
    output=tmp_path/'corpus.jsonl'
    m=build(train,wiki,output,pages=2,background=1)
    assert m['sentences']==6 and m['matched_train_pages']==2 and m['background_pages']==1
    assert m['corpus_sha256']==sha256(output)
    assert len(list(read_jsonl(output)))==6
    assert not m['evaluation_gold_used_for_selection']
    assert build(train,wiki,output,pages=2,background=1)['corpus_sha256']==m['corpus_sha256']


def test_sample_dev(tmp_path):
    train=dump(tmp_path/'train.jsonl',[gold(claim='Overlap')])
    dev=dump(tmp_path/'dev.jsonl',[gold(id=2,claim=' overlap '),gold(id=3,claim='s'),gold('REFUTES',4,'r'),gold('NOT ENOUGH INFO',5,'n')])
    rows,excluded=sample_dev(train,dev,1,42)
    assert {r['id'] for r in rows}=={3,4,5}
    assert excluded['train_overlap']==1
    assert sample_dev(train,dev,1,42)[0]==rows


def test_eval_mock():
    pytest.importorskip('sklearn')
    class FakeEngine:
        docs={'Moon#0':{}}
        def investigate(self,claim,k,candidates,threshold):
            return {'label':'SUPPORTS','rankings':{m:['Moon#0'] for m in ('bm25','dense','hybrid','reranked')},'cited_evidence_ids':['Moon#0']}
    r=evaluate(FakeEngine(),[gold()])
    assert r['accuracy']==1 and r['strict_evidence_and_label_accuracy']==1
    assert r['complete_gold_group_in_corpus_rate']==1
    assert r['retrieval_all_verifiable']['dense']['recall']==1/3


def test_engine_qdrant_mock_models(tmp_path, monkeypatch):
    pytest.importorskip('qdrant_client')
    np=pytest.importorskip('numpy')
    from src.evidence import engine
    class FakeEmbed:
        def get_sentence_embedding_dimension(self): return 2
        def encode(self,texts,**kwargs): return np.array([[1.,0.] if 'earth' in t.lower() else [0.,1.] for t in texts])
    class FakePair:
        def __init__(self,*args): pass
        def logits(self,pairs): return [[1. if 'Earth' in b else 0.] for a,b in pairs]
        def nli(self,pairs): return [{'entailment':.95,'contradiction':.02,'neutral':.03} for p in pairs]
    monkeypatch.setattr(engine,'embedder',lambda device:FakeEmbed())
    monkeypatch.setattr(engine,'PairModel',FakePair)
    corpus=dump(tmp_path/'docs.jsonl',[doc('Earth',0,'Earth is a planet'),doc('Cat',0,'A feline')])
    index_path=tmp_path/'index'
    assert engine.index(corpus,index_path)['count']==2
    with engine.Engine(corpus,index_path) as e:
        result=e.investigate('Earth is a planet',k=1)
        assert result['label']=='SUPPORTS'
        assert result['cited_evidence_ids']==['Earth#0']
