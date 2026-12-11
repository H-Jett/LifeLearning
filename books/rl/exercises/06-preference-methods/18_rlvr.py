"""CPU受控答案协议：严格整数/有理数checker与宽松substring反例。"""
from fractions import Fraction
import re
import numpy as np


def verify(text,target):
    text=text.strip()
    if not text or len(text)>32: return False
    match=re.fullmatch(r'(-?\d+)(?:/(\d+))?',text)
    if match is None: return False
    denominator=int(match.group(2) or '1')
    if denominator==0: return False
    return Fraction(int(match.group(1)),denominator)==target


def main():
    cases=[('5',True),('10/2',True),(' 5 ',True),('15',False),('5 or 7',False),
           ('answer: 5',False),('NaN',False),('5/0',False),('100/20',True),
           ('0005',True),('-5',False),('5.0',False),('',False),('5'*100,False)]
    target=Fraction(2+3); strict=np.array([verify(text,target) for text,_ in cases])
    gold=np.array([label for _,label in cases]); loose=np.array(['5' in text for text,_ in cases])
    assert np.array_equal(strict,gold)
    print(f'actual CPU declared integer/rational protocol cases={len(cases)}, valid_correct={gold.sum()}, strict_false_accepts={(strict&~gold).sum()}, strict_false_rejects={(~strict&gold).sum()}, substring_false_accepts={(loose&~gold).sum()}, substring_false_rejects={(~loose&gold).sum()}')
    print('cases:',[(text if len(text)<32 else '<over-limit>',verify(text,target)) for text,_ in cases])
    rng=np.random.default_rng(18); groups=50000; size=8
    for p in (.01,.5,.99):
        rewards=rng.random((groups,size))<p
        informative=(rewards.any(1)&(~rewards).any(1)).mean()
        exact=1-p**size-(1-p)**size
        print(f'actual binary reward simulation p={p},G8: informative_group_fraction={informative:.6f}, analytical={exact:.6f}')
        assert abs(informative-exact)<.01
    print('没有执行候选代码、调用AI judge或训练RLVR；数学oracle仅覆盖整数/有理数等值，不检查推理过程。')


if __name__=='__main__': main()
