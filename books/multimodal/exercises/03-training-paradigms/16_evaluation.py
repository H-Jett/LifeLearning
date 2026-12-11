"""自拟评测协议与模拟bootstrap；无真实VLM/benchmark分数。"""
from decimal import Decimal,InvalidOperation
import re
import numpy as np


def choice(response):
    match=re.fullmatch(r'\s*Answer:\s*([ABCD])\s*',response,flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def number(response):
    value=response.strip(); percent=value.endswith('%')
    try: answer=Decimal(value[:-1] if percent else value)
    except InvalidOperation: return None
    if not answer.is_finite(): return None
    return answer/100 if percent else answer


def edit_distance(a,b):
    previous=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        current=[i]
        for j,cb in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(ca!=cb)))
        previous=current
    return previous[-1]


def anls_like(prediction,truth):
    a=prediction.strip().casefold(); b=truth.strip().casefold()
    distance=edit_distance(a,b)/max(len(a),len(b),1)
    return 1-distance if distance<.5 else 0.


def main():
    assert choice('Answer: B')=='B' and choice('Answer: B because A is wrong') is None
    assert number('50%')==number('0.5') and number('NaN') is None
    assert abs(anls_like('AB12S','AB123')-.8)<1e-12
    assert anls_like('ab','cd')==0 and anls_like('ab','ac')==0
    print('custom choice protocol: Answer: B -> B; appended rationale -> invalid; no guessing from substring')
    print('custom ratio protocol: 50% == 0.5; NaN rejected; OCR exact AB12S/AB123=0, ANLS-like=.8; normalized edit distance exactly .5 ->0')
    tasks=[('choice',choice('Answer: B')=='B'),('choice',choice('Answer: B because A is wrong')=='B'),
           ('OCR',anls_like('AB12S','AB123')),('OCR',anls_like('blue','blue')),
           ('ratio',number('50%')==Decimal('.5')),('ratio',number('0.7')==Decimal('.5'))]
    values=np.array([float(score) for _,score in tasks])
    print(f'toy scores={values.tolist()}, all_rows_mean={values.mean():.6f}; mixed metrics not comparable to official leaderboard')
    missing=np.array([False,True,False,False,False,False])
    assert values[missing].sum()==0
    print(f'format-invalid kept as failures: denominator={len(values)}, score={values.mean():.6f}; silently dropping invalid denominator={(~missing).sum()}, inflated_score={values[~missing].mean():.6f}')
    # 同一组两条记录完全相关，16组一半得1一半得0。
    group_scores=np.array([1.]*8+[0.]*8); rows=np.repeat(group_scores,2)
    rng=np.random.default_rng(16); repeats=5000
    independent=rows[rng.integers(0,len(rows),size=(repeats,len(rows)))].mean(1)
    grouped=group_scores[rng.integers(0,len(group_scores),size=(repeats,len(group_scores)))].mean(1)
    row_interval=np.quantile(independent,[.025,.975]); group_interval=np.quantile(grouped,[.025,.975])
    assert group_interval[1]-group_interval[0]>row_interval[1]-row_interval[0]
    print(f'simulation rows=32, source_groups=16, mean={rows.mean():.3f}, percentile bootstrap repeats={repeats}; row_interval={row_interval.tolist()}, group_interval={group_interval.tolist()}')
    print('所有prediction/score为自拟或模拟；未下载MMMU/MathVista/DocVQA/MMBench，未调用评审模型，未证明无评测污染。')


if __name__=='__main__': main()
